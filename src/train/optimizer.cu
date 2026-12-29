/**
 *  @file src/train/optimizer.cu
 *  @author Ash Vardanian
 *  @date July 4, 2026
 *  @brief Device kernels and heavy method bodies of the Adafactor optimizer declared in
 *      @ref optimizer.hpp — the translation unit compiled into the @c uform_train static library
 *      beside @ref multimodal_batch.cu and @ref contrastive_segments.cu .
 */
#include <bit>   // `std::bit_cast`
#include <cmath> // `sqrtf`, `rsqrtf`, `expf`, `std::pow` — the decay schedule

#include <cuda.h> // `cuMemsetD8`, `cuEventRecord`, `cuStreamWaitEvent`

#include "uform/train/optimizer.hpp"
#include "uform/train/base.cuh" // `new_temperature_group_k`

using namespace unum::uform::train;
namespace ut = unum::uform::train;
using namespace unum::uform::utilities;

/** Read one gradient scalar at @p row , @p column : the reduced Float32 world sum when present —
 *  through a rank-2 view over this state's block of the packed world tape — the local BFloat16
 *  buffer otherwise, read straight through its rank-2 handle. */
[[nodiscard]] __device__ inline f32_t adafactor_gradient_(adafactor_state_t const& state, f32r1_view_t reduced,
                                                          u32_t row, u32_t column) noexcept {
    if (!reduced.empty()) {
        std::size_t const rows = state.weights_grad.extent(0), cols = state.weights_grad.extent(1);
        f32r2_view_t const block {reduced.data() + state.gradient_offset, rows, cols};
        return block[row, column];
    }
    return __bfloat162float(state.weights_grad[row, column]);
}

/**
 *  @brief Update one state's row and column moments — a CTA per warp-wide column tile, whose
 *      warps each fold an interleaved band of rows before warp 0 folds the bands in warp order,
 *      then a CTA per row for the row means; both fixed-order.
 *
 *  __grid_size__ @c [column_tiles+rows,1,1] , a tile per warp of columns; the first CTAs own column
 *  tiles, so their longer walks start first, and the rest own rows; no dynamic shared memory.
 */
static __global__ void __launch_bounds__(kernel_block_size_default_k, 1)
    adafactor_moments_kernel_(adafactor_state_t state, f32r1_span_t moments, f32r1_view_t reduced_gradients,
                              f32_t beta2, f32_t epsilon1) {
    constexpr unsigned warps_k = kernel_block_size_default_k / warp_size_k;
    __shared__ f32_t band_totals[warps_k][warp_size_k];
    u32_t const rows = static_cast<u32_t>(state.weights.extent(0));
    u32_t const cols = static_cast<u32_t>(state.weights.extent(1));
    u32_t const column_tiles = static_cast<u32_t>(divide_round_up(cols, warp_size_k));
    if (blockIdx.x < column_tiles) {
        unsigned const lane_index = threadIdx.x % warp_size_k, warp_index = threadIdx.x / warp_size_k;
        u32_t const column = blockIdx.x * warp_size_k + lane_index;
        f32_t band_total = 0.0f;
        if (column < cols) {
#pragma unroll band_loads_in_flight_k
            for (u32_t row = warp_index; row < rows; row += warps_k) {
                f32_t const gradient = adafactor_gradient_(state, reduced_gradients, row, column);
                band_total += gradient * gradient;
            }
        }
        band_totals[warp_index][lane_index] = band_total;
        __syncthreads();
        if (warp_index != 0u || column >= cols) return;
        for (unsigned band = 1; band != warps_k; ++band) band_total += band_totals[band][lane_index];
        f32_t const mean = band_total / f32_t(rows);
        moments[state.column_moment_offset + column] = beta2 * moments[state.column_moment_offset + column] +
                                                       (1.0f - beta2) * (mean + epsilon1);
        return;
    }
    u32_t const row = blockIdx.x - column_tiles;
    f32_t thread_partial = 0.0f;
    for (u32_t column = threadIdx.x; column < cols; column += blockDim.x) {
        f32_t const gradient = adafactor_gradient_(state, reduced_gradients, row, column);
        thread_partial += gradient * gradient;
    }
    f32_t const mean = block_reduce_broadcast<kernel_block_size_default_k>(thread_partial) / f32_t(cols);
    if (threadIdx.x == 0u)
        moments[state.row_moment_offset + row] = beta2 * moments[state.row_moment_offset + row] +
                                                 (1.0f - beta2) * (mean + epsilon1);
}

/** The mean of @p state 's row moments, folded by the whole CTA in a fixed order, so every CTA of
 *  every pass that calls it gets the same bits. */
[[nodiscard]] __device__ inline f32_t adafactor_row_mean_(adafactor_state_t const& state,
                                                          f32r1_view_t moments) noexcept {
    u32_t const rows = static_cast<u32_t>(state.weights.extent(0));
    f32_t thread_row_sum = 0.0f;
    for (u32_t row = threadIdx.x; row < rows; row += blockDim.x)
        thread_row_sum += moments[state.row_moment_offset + row];
    return block_reduce_broadcast<kernel_block_size_default_k>(thread_row_sum) / f32_t(rows);
}

/**
 *  @brief The squared-update energy of one state row into @p row_energies at its row-moment offset,
 *      the first level of the clip's RMS; the apply pass folds the rows in order.
 *
 *  __grid_size__ @c [rows,1,1] ; threads stripe the row's columns; no dynamic shared memory.
 */
static __global__ void adafactor_scale_kernel_(adafactor_state_t state, f32r1_view_t moments,
                                               f32r1_view_t reduced_gradients, f32r1_span_t row_energies) {
    u32_t const row = blockIdx.x;
    u32_t const cols = static_cast<u32_t>(state.weights.extent(1));
    f32_t const row_mean = adafactor_row_mean_(state, moments);
    f32_t thread_update_energy = 0.0f;
    for (u32_t column = threadIdx.x; column < cols; column += blockDim.x) {
        // Divide before multiplying: a zero gradient leaves both moments at (1-beta2)*epsilon1 ~
        // 1e-33, and the raw r*c product underflows Float32 to zero - rsqrt(0) is Inf and 0*Inf
        // poisons the whole matrix with NaN. The paper's own normalization (r/mean(r))*c keeps
        // every factor representable, so a zero-gradient step is a clean no-op.
        f32_t const variance = moments[state.row_moment_offset + row] / row_mean *
                               moments[state.column_moment_offset + column];
        f32_t const gradient = adafactor_gradient_(state, reduced_gradients, row, column);
        f32_t const update = gradient * rsqrt(variance);
        thread_update_energy += update * update;
    }
    f32_t const update_energy = block_reduce_broadcast<kernel_block_size_default_k>(thread_update_energy);
    if (threadIdx.x == 0u) row_energies[state.row_moment_offset + row] = update_energy;
}

/** Round the finite @p value into BFloat16 up in magnitude with the probability the dropped 16 bits
 *  weigh, against the keyed uniform draw of @p index under @p key , so the rounding is unbiased and
 *  identical on every replica. */
[[nodiscard]] __device__ inline bf16_t round_stochastically_(f32_t value, u64_t key, std::size_t index) noexcept {
    u32_t const noise = static_cast<u32_t>(splitmix64_hash_t {}(key, index)) & 0xFFFFu;
    return __ushort_as_bfloat16(static_cast<unsigned short>((__float_as_uint(value) + noise) >> 16));
}

/**
 *  @brief Apply the clipped update @c W -= @c lr · scale · G/√v , or its running mean under
 *      @p beta1 divided by @p first_moment_correction when @p first_moments are kept.
 *
 *  The update lands through the Float32 master for vector weights (the norm scales) and straight
 *  into BFloat16 otherwise, rounded stochastically under @p rounding_key .
 *
 *  Every CTA folds the row-moment mean and the @p row_energies into the clip scale in the same
 *  order, so all of them agree bitwise.
 *
 *  __grid_size__ grid-stride over the state's scalars; no dynamic shared memory.
 */
static __global__ void adafactor_apply_kernel_(adafactor_state_t state, f32r1_view_t moments,
                                               f32r1_view_t reduced_gradients, f32r1_view_t row_energies,
                                               f32r1_span_t masters, f32_t learning_rate, f32_t clip_threshold,
                                               u64_t rounding_key, f32r1_span_t first_moments, f32_t beta1,
                                               f32_t first_moment_correction) {
    u32_t const rows = static_cast<u32_t>(state.weights.extent(0));
    u32_t const cols = static_cast<u32_t>(state.weights.extent(1));
    std::size_t const scalars = static_cast<std::size_t>(rows) * cols;
    f32_t const row_mean = adafactor_row_mean_(state, moments);
    f32_t thread_update_energy = 0.0f;
    for (u32_t row = threadIdx.x; row < rows; row += blockDim.x)
        thread_update_energy += row_energies[state.row_moment_offset + row];
    f32_t const update_rms = std::sqrt(block_reduce_broadcast<kernel_block_size_default_k>(thread_update_energy) /
                                       f32_t(scalars));
    f32_t const clip_scale = 1.0f / std::fmax(1.0f, update_rms / clip_threshold);
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < scalars;
         index += stride) {
        u32_t const row = static_cast<u32_t>(index / cols), column = static_cast<u32_t>(index % cols);
        // The same divide-before-multiply order as the scale pass, as the raw r*c product
        // underflows to 0*Inf=NaN on zero-gradient matrices; see the scale kernel's note.
        f32_t const variance = moments[state.row_moment_offset + row] / row_mean *
                               moments[state.column_moment_offset + column];
        f32_t const gradient = adafactor_gradient_(state, reduced_gradients, row, column);
        f32_t step = learning_rate * clip_scale * gradient * rsqrt(variance);
        if (!first_moments.empty()) {
            f32_t& moment = first_moments[state.gradient_offset + index];
            moment = beta1 * moment + (1.0f - beta1) * clip_scale * gradient * rsqrt(variance);
            step = learning_rate * moment / first_moment_correction;
        }
        if (rows == 1u) {
            f32_t const updated = masters[state.master_offset + index] - step;
            masters[state.master_offset + index] = updated;
            state.weights[row, column] = __float2bfloat16_rn(updated);
        }
        else
            state.weights[row, column] = round_stochastically_(__bfloat162float(state.weights[row, column]) - step,
                                                               rounding_key, index);
    }
}

/**
 *  @brief Materialise the deterministic domain-reduced gradient into this rank's own buffer — the
 *      peer tier's fixed-order serial fold over this consumer's window at @p shard_begin ; the
 *      switch tier's fused loads live in @c multimem_switch.cu .
 *
 *  The result is scaled by @p world_scale , the @c 1/gpus_per_colocated_domain that turns the world
 *  @b sum into the world @b mean : the learning-rate semantics stay world-size-invariant, and the
 *  cross-domain all-reduce of domain terms each pre-scaled by @c 1/world sums to exactly the world
 *  mean (the scale is linear, so applying it before or after the sum is the same value).
 *  __grid_size__ grid-stride; no dynamic shared memory.
 */
static __global__ void adafactor_reduce_gradient_peer_kernel_(multimem_member_t member, f32r1_span_t destination,
                                                              std::size_t shard_begin, f32_t world_scale) {
    std::size_t const total = destination.extent(0);
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += stride) {
        f32_t total_value = 0.0f;
        for (u32_t peer = 0; peer != member.member_count; ++peer) {
            f32_t const* peer_payload = member.peer_payload(peer);
            total_value = __fadd_rn(total_value, peer_payload[shard_begin + index]);
        }
        destination[index] = total_value * world_scale;
    }
}

/** Enqueue the domain-reduced gradient of member @p member into @p destination on the tier
 *  @p domain runs. */
[[nodiscard]] static expected_t reduce_gradient_(multimem_domain_t& domain, std::size_t member,
                                                 f32r1_span_t destination, std::size_t shard_begin, f32_t world_scale,
                                                 executor_stream_t& stream) noexcept {
    dim3 const grid_shape {grid_size_for(destination.extent(0)), 1u, 1u};
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    switch (domain.tier()) {
    case multimem_tier_t::switch_reduced_k:
        return launch_function(domain.switch_kernels(member).reduce_gradient, grid_shape, block_shape, stream,
                               domain.member(member), destination, shard_begin, world_scale);
    case multimem_tier_t::peer_read_k:
        return launch_kernel(&adafactor_reduce_gradient_peer_kernel_, grid_shape, block_shape, stream,
                             domain.member(member), destination, shard_begin, world_scale);
    }
    return expected_t::fail(status_code_t::invalid_argument_k, "unknown multimem tier {}",
                            static_cast<u32_t>(domain.tier()));
}

/** Enqueue the seeding of @p state 's Float32 master inside @p masters from its
 *  live BFloat16 weights. */
[[nodiscard]] static expected_t seed_master_(adafactor_state_t const& state, f32r1_tensor_arena_t& masters,
                                             ut::gpu_numerics_t const& numerics, executor_stream_t& stream) noexcept {
    std::size_t const cols = state.weights.extent(1);
    return numkong_result(numerics.cast(state.weights.data(), nk_bf16_k, masters.data() + state.master_offset, nk_f32_k,
                                        cols, numkong_stream(stream)),
                          "master seeding");
}

expected<adafactor_t> adafactor_t::make(cuda_arena_t& arena, std::span<differentiable_weights_t const> weights,
                                        adafactor_config_t config, ut::gpu_numerics_t const& numerics,
                                        executor_stream_t& stream) noexcept {
    using result_t = expected<adafactor_t>;
    std::size_t const count = weights.size();
    if (count == 0) return result_t::fail(status_code_t::invalid_argument_k, "An optimizer needs weights");
    adafactor_t optimizer;
    optimizer.config_ = config;
    optimizer.numerics_ = numerics;
    if (st::failed(optimizer.states_.resize(count)) || st::failed(optimizer.names_.resize(count)))
        return result_t::fail(status_code_t::out_of_memory_k, "state table allocation failed ({})", count);
    std::size_t moment_scalars = 0, master_scalars = 0, gradient_scalars = 0;
    for (std::size_t index = 0; index != count; ++index) {
        differentiable_weights_t const& matrix = weights[index];
        std::size_t const rows = matrix.weights.extent(0), cols = matrix.weights.extent(1);
        if (rows == 0 || cols == 0 || matrix.weights_grad.extent(0) != rows || matrix.weights_grad.extent(1) != cols)
            return result_t::fail(status_code_t::unsupported_k, "weights {} [{}x{}] disagree with grads [{}x{}]", index,
                                  rows, cols, matrix.weights_grad.extent(0), matrix.weights_grad.extent(1));
        if (sz::failed(optimizer.names_[index].assign(matrix.name.view())))
            return result_t::fail(status_code_t::out_of_memory_k, "weight name copy failed: {}", matrix.name.view());
        adafactor_state_t& state = optimizer.states_[index];
        state.weights = matrix.weights;
        state.weights_grad = matrix.weights_grad;
        state.row_moment_offset = moment_scalars;
        moment_scalars += rows;
        state.column_moment_offset = moment_scalars;
        moment_scalars += cols;
        state.gradient_offset = gradient_scalars;
        gradient_scalars += rows * cols;
        if (rows == 1u) {
            state.master_offset = master_scalars;
            master_scalars += cols;
        }
    }
    cuda_arena_allocator<f32_t> f32_allocator {arena};
    bool const state_allocated = allocate_uninitialized(optimizer.moments_, {moment_scalars}, f32_allocator) &&
                                 allocate_uninitialized(optimizer.masters_, {master_scalars != 0 ? master_scalars : 1},
                                                        f32_allocator) &&
                                 allocate_uninitialized(optimizer.row_energies_, {moment_scalars}, f32_allocator);
    if (config.beta1 != 0.0f) {
        if (!allocate_uninitialized(optimizer.first_moments_, {gradient_scalars}, f32_allocator))
            return result_t::fail(status_code_t::out_of_memory_k, "first moment allocation failed ({} scalars)",
                                  gradient_scalars);
        if (expected_t zeroed = zero_async(optimizer.first_moments_.span(), stream); !zeroed)
            return result_t::fail(std::move(zeroed));
    }
    if (!state_allocated)
        return result_t::fail(status_code_t::out_of_memory_k, "optimizer state allocation failed ({} moments)",
                              moment_scalars);
    if (expected_t zeroed = zero_async(optimizer.moments_.span(), stream); !zeroed)
        return result_t::fail(std::move(zeroed));
    for (adafactor_state_t const& state : optimizer.states_)
        if (state.weights.extent(0) == 1u)
            if (expected_t seeded = seed_master_(state, optimizer.masters_, numerics, stream); !seeded)
                return result_t::fail(std::move(seeded));
    return result_t {std::move(optimizer)};
}

expected_t adafactor_t::save(checkpoint_to_save_t& checkpoint, executor_stream_t& stream) const noexcept {
    st::basic_vector<f32_t> moments, masters, first_moments;
    if (st::failed(moments.resize(st::assume_uninitialized, moments_.numel())) ||
        st::failed(masters.resize(st::assume_uninitialized, masters_.numel())) ||
        st::failed(first_moments.resize(st::assume_uninitialized, first_moments_.numel())))
        return expected_t::fail(status_code_t::out_of_memory_k, "Optimizer state staging failed");
    expected_t staged = copy_device_to_host(moments_.view(), std::span<f32_t> {moments}, stream);
    if (staged) staged = copy_device_to_host(masters_.view(), std::span<f32_t> {masters}, stream);
    if (staged && !first_moments_.empty())
        staged = copy_device_to_host(first_moments_.view(), std::span<f32_t> {first_moments}, stream);
    if (!staged) return staged;
    if (CUresult result = cuStreamSynchronize(native_stream(stream)); result != CUDA_SUCCESS)
        return cuda_failure(result, "optimizer state download failed");
    for (std::size_t index = 0; index != states_.size(); ++index) {
        adafactor_state_t const& state = states_[index];
        auto insert = [&](char const* part, std::span<f32_t const> values) noexcept {
            sz::string_t name;
            if (!format_into(name, "optimizer.{}.{}", names_[index].view(), part))
                return expected_t::fail(status_code_t::out_of_memory_k, "Optimizer state name format failed");
            return checkpoint.insert(name.view(), f32r2_view_t {values.data(), 1, values.size()});
        };
        std::size_t const rows = state.weights.extent(0), cols = state.weights.extent(1);
        expected_t inserted = insert("row_moments", {moments.data() + state.row_moment_offset, rows});
        if (inserted) inserted = insert("column_moments", {moments.data() + state.column_moment_offset, cols});
        if (inserted && rows == 1u) inserted = insert("master", {masters.data() + state.master_offset, cols});
        if (inserted && !first_moments_.empty())
            inserted = insert("first_moment", {first_moments.data() + state.gradient_offset, rows * cols});
        if (!inserted) return inserted;
    }
    return {};
}

expected_t adafactor_t::load(checkpoint_to_load_t const& checkpoint, executor_stream_t& stream) noexcept {
    for (std::size_t index = 0; index != states_.size(); ++index) {
        adafactor_state_t const& state = states_[index];
        // Upload the saved part into `destination`, or `restart` it when the file misses that part.
        auto restore = [&](char const* part, f32r1_span_t destination, auto const& restart) noexcept {
            sz::string_t name;
            if (!format_into(name, "optimizer.{}.{}", names_[index].view(), part))
                return expected_t::fail(status_code_t::out_of_memory_k, "Optimizer state name format failed");
            f32r2_view_t const saved = checkpoint.float32(name.view());
            if (saved.empty()) return restart();
            if (saved.extent(0) != 1u || saved.extent(1) != destination.extent(0))
                return expected_t::fail(status_code_t::unsupported_k, "{} holds [{},{}], the live state [1,{}]",
                                        name.view(), saved.extent(0), saved.extent(1), destination.extent(0));
            return copy_host_to_device(saved.flatten<1>(), destination, stream);
        };
        std::size_t const rows = state.weights.extent(0), cols = state.weights.extent(1);
        f32r1_span_t const row_moments {moments_.data() + state.row_moment_offset, rows};
        f32r1_span_t const column_moments {moments_.data() + state.column_moment_offset, cols};
        f32r1_span_t const master {masters_.data() + state.master_offset, cols};
        expected_t restored = restore("row_moments", row_moments,
                                      [&]() noexcept { return zero_async(row_moments, stream); });
        if (restored)
            restored = restore("column_moments", column_moments,
                               [&]() noexcept { return zero_async(column_moments, stream); });
        if (restored && rows == 1u)
            restored = restore("master", master,
                               [&]() noexcept { return seed_master_(state, masters_, numerics_, stream); });
        if (restored && !first_moments_.empty()) {
            f32r1_span_t const first_moment {first_moments_.data() + state.gradient_offset, rows * cols};
            restored = restore("first_moment", first_moment,
                               [&]() noexcept { return zero_async(first_moment, stream); });
        }
        if (!restored) return restored;
    }
    return {};
}

expected_t adafactor_t::step(optimizer_step_t optimizer_step, f32_t learning_rate, executor_stream_t& stream,
                             f32r1_view_t reduced_gradients) noexcept {
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    u64_t const applied_steps = u64_t {optimizer_step.ordinal} + 1u;
    f32_t const decay = fu::min_of(config_.beta2,
                                   1.0f - std::pow(static_cast<f32_t>(applied_steps), -config_.decay_exponent));
    // Adam's bias correction, so the first steps move as far as steps without momentum.
    f32_t const first_moment_correction = 1.0f - std::pow(config_.beta1, static_cast<f32_t>(applied_steps));
    for (std::size_t index = 0; index != states_.size(); ++index) {
        adafactor_state_t const& state = states_[index];
        u32_t const rows = static_cast<u32_t>(state.weights.extent(0));
        std::size_t const cols = state.weights.extent(1);
        u32_t const column_tiles = static_cast<u32_t>(divide_round_up(cols, warp_size_k));
        expected_t staged = launch_kernel(&adafactor_moments_kernel_, dim3 {column_tiles + rows, 1u, 1u}, block_shape,
                                          stream, state, moments_.span(), reduced_gradients, decay, config_.epsilon1);
        if (staged)
            staged = launch_kernel(&adafactor_scale_kernel_, dim3 {rows, 1u, 1u}, block_shape, stream, state,
                                   moments_.view(), reduced_gradients, row_energies_.span());
        if (staged)
            staged = launch_kernel(&adafactor_apply_kernel_, dim3 {grid_size_for(rows * cols), 1u, 1u}, block_shape,
                                   stream, state, moments_.view(), reduced_gradients, row_energies_.view(),
                                   masters_.span(), learning_rate, config_.clip_threshold,
                                   splitmix64_hash_t {}(applied_steps, index), first_moments_.span(), config_.beta1,
                                   first_moment_correction);
        if (!staged) return staged;
    }
    return {};
}

expected<distributed_adafactor_t> distributed_adafactor_t::make(
    multimem_domain_t& domain, infiniband_all_reduce<f32_t>& world_reduce, std::span<cuda_arena_t> arenas,
    std::span<differentiable_weights_t const> weights, std::size_t weights_per_rank, adafactor_config_t config,
    ut::gpu_numerics_t const& numerics, cuda_executor_t& streams, telemetry_ledger_t& ledger) noexcept {
    using result_t = expected<distributed_adafactor_t>;
    std::size_t const gpus = arenas.size();
    bool const single_domain = world_reduce.identity();
    if (gpus == 0 || streams.size() != gpus || domain.local_member_count() != gpus ||
        weights.size() != gpus * weights_per_rank)
        return result_t::fail(status_code_t::invalid_argument_k,
                              "every rank needs an arena, stream, local domain member, and weights table ({} ranks)",
                              gpus);
    distributed_adafactor_t optimizer;
    optimizer.domain_ = &domain;
    optimizer.ledger_ = &ledger;
    optimizer.world_reduce_ = &world_reduce;
    if (optimizer.ranks_.resize(gpus) != status_code_t::success_k)
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the rank table");
    auto [window, reserve_status] = domain.reserve(payload_scalars_needed(weights.subspan(0, weights_per_rank)));
    if (!reserve_status) return result_t::fail(std::move(reserve_status));
    optimizer.window_ = window;

    for (std::size_t rank = 0; rank != gpus; ++rank) {
        [[maybe_unused]] status_t const gpu_scope = (streams.stream(rank)).bind();
        if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "context entry failed (rank={})", rank);
        auto [state, make_status] = adafactor_t::make(arenas[rank],
                                                      weights.subspan(rank * weights_per_rank, weights_per_rank),
                                                      config, numerics, streams.stream(rank));
        if (!make_status) return result_t::fail(std::move(make_status));
        optimizer.ranks_[rank].state = std::move(state);
        if (single_domain) {
            cuda_arena_allocator<f32_t> f32_allocator {arenas[rank]};
            std::size_t const scalars = optimizer.ranks_[rank].state.gradient_scalars();
            if (!allocate_uninitialized(optimizer.ranks_[rank].reduced, {scalars}, f32_allocator))
                return result_t::fail(status_code_t::out_of_memory_k, "reduced-gradient allocation failed (rank={})",
                                      rank);
        }
        // The rank's gradient-boundary probes — inert zero handles when the signals channel is
        // dark. A zero gradient is a legal clean no-op, so every boundary registers as finite-only.
        auto signal_probe = [&](sz::string_view_t stage, telemetry_probe_t& into) -> expected_t {
            sz::string_t name;
            if (!format_into(name, "adafactor/{}/{}", stage, domain.member_offset() + rank))
                return expected_t::fail(status_code_t::out_of_memory_k, "Probe name formatting failed");
            auto [probe, register_status] = ledger.register_probe(name.view(), telemetry_signals_k, finite_signal_k);
            if (!register_status) return expected_t::fail(std::move(register_status));
            into = probe;
            return {};
        };
        if (expected_t probed = signal_probe("staged_window", optimizer.ranks_[rank].staged_window); !probed)
            return result_t::fail(std::move(probed));
        if (expected_t probed = signal_probe("world_payload", optimizer.ranks_[rank].world_payload); !probed)
            return result_t::fail(std::move(probed));
        if (expected_t probed = signal_probe("world_readback", optimizer.ranks_[rank].world_readback); !probed)
            return result_t::fail(std::move(probed));
    }

    // The gateway's world buffer, owned by the composition root, must fit this optimizer's
    // gradient; the unread tail beyond it is harmless, since the reduce is elementwise.
    if (!single_domain && domain.member_offset() == 0) {
        std::size_t const gradient_scalars = optimizer.ranks_[0].state.gradient_scalars();
        if (world_reduce.payload().extent(0) < gradient_scalars)
            return result_t::fail(status_code_t::invalid_argument_k,
                                  "the shared world all-reduce is too small: payload {} < gradient {} scalars",
                                  world_reduce.payload().extent(0), gradient_scalars);
    }
    return result_t {std::move(optimizer)};
}

/** Add a matrix's BFloat16 @p gradients onto its Float32 @p sums . __grid_size__ grid-stride. */
static __global__ void adafactor_add_gradient_kernel_(bf16r1_view_t gradients, f32r1_span_t sums) {
    std::size_t const stride = std::size_t {gridDim.x} * blockDim.x;
    for (std::size_t index = std::size_t {blockIdx.x} * blockDim.x + threadIdx.x; index < sums.extent(0);
         index += stride)
        sums[index] = __fadd_rn(sums[index], __bfloat162float(gradients[index]));
}

expected_t distributed_adafactor_t::accumulate(std::size_t rank, gradient_accumulation_t accumulation,
                                               executor_stream_t& stream) noexcept {
    if (rank >= ranks_.size())
        return expected_t::fail(status_code_t::invalid_argument_k, "rank {} of {}", rank, ranks_.size());
    if (stream.bind().failed()) return expected_t::fail(status_code_t::device_k, "context entry failed ({})", rank);
    f32r1_span_t const sums {domain_->payload(domain_->member_offset() + rank).data() + window_.offset,
                             ranks_[rank].state.gradient_scalars()};
    ut::gpu_numerics_t const& numerics = ranks_[rank].state.numerics_;
    nk::tensor_view<adafactor_state_t, 1> const states = ranks_[rank].state.states();
    expected_t added {};
    for (std::size_t index = 0; added && index != states.extent(0); ++index) {
        adafactor_state_t const& state = states[index];
        std::size_t const scalars = state.weights.extent(0) * state.weights.extent(1);
        f32r1_span_t const sum = sums[nk::range(state.gradient_offset, state.gradient_offset + scalars), nk::slice];
        switch (accumulation) {
        case gradient_accumulation_t::overwrite_k:
            added = numkong_result(numerics.cast(state.weights_grad.data(), nk_bf16_k, sum.data(), nk_f32_k, scalars,
                                                 numkong_stream(stream)),
                                   "gradient staging");
            break;
        case gradient_accumulation_t::add_k:
            added = launch_kernel(&adafactor_add_gradient_kernel_, dim3 {grid_size_for(scalars), 1u, 1u},
                                  dim3 {kernel_block_size_default_k, 1u, 1u}, stream,
                                  bf16r1_view_t {state.weights_grad.flatten<1>()}, sum);
            break;
        }
    }
    return added;
}

expected_t distributed_adafactor_t::step(std::size_t rank, optimizer_step_t optimizer_step, f32_t learning_rate,
                                         executor_stream_t& stream) noexcept {
    std::size_t const gpus = ranks_.size();
    if (rank >= gpus) return expected_t::fail(status_code_t::invalid_argument_k, "rank {} of {}", rank, gpus);
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "context entry failed ({})", rank);
    std::size_t const member = domain_->member_offset() + rank;
    gpu_fault_t* const fault = domain_->member(member).fault;
    expected_t staged = domain_->barrier(member, stream);
    if (staged) staged = ledger_->probe_signal(ranks_[rank].staged_window, accumulated(rank), fault, stream);
    if (!staged) return staged;
    // The mean over gpus_per_colocated_domain, so the update's learning-rate semantics are
    // world-size-invariant — the same scalar on every rank, keeping the replicas bitwise identical.
    f32_t const world_scale = 1.0f /
                              static_cast<f32_t>(domain_->member_count() * world_reduce_->multimem_domain_count());
    if (world_reduce_->identity()) {
        // Materialise the domain mean locally; the world IS the domain.
        staged = reduce_gradient_(*domain_, member, ranks_[rank].reduced.span(), window_.offset, world_scale, stream);
        // Every peer reads this member's window in its reduce, so no member accumulates the next
        // step until all have.
        if (staged) staged = domain_->barrier(member, stream);
        if (staged)
            staged = ledger_->probe_signal(ranks_[rank].world_payload, ranks_[rank].reduced.view(), fault, stream);
        if (staged)
            staged = ranks_[rank].state.step(optimizer_step, learning_rate, stream, ranks_[rank].reduced.view());
        return staged;
    }
    return world_gradient_step_(rank, optimizer_step, learning_rate, stream);
}

expected_t distributed_adafactor_t::load(checkpoint_to_load_t const& checkpoint, cuda_executor_t& streams) noexcept {
    std::size_t const gpus = ranks_.size();
    if (streams.size() != gpus)
        return expected_t::fail(status_code_t::invalid_argument_k, "every rank needs its stream ({} ranks)", gpus);
    for (std::size_t rank = 0; rank != gpus; ++rank) {
        [[maybe_unused]] status_t const gpu_scope = (streams.stream(rank)).bind();
        if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "context entry failed ({})", rank);
        if (expected_t loaded = ranks_[rank].state.load(checkpoint, streams.stream(rank)); !loaded) return loaded;
    }
    return {};
}

expected_t distributed_adafactor_t::world_gradient_step_(std::size_t rank, optimizer_step_t optimizer_step,
                                                         f32_t learning_rate, executor_stream_t& stream) noexcept {
    std::size_t const scalars = ranks_[rank].state.gradient_scalars();
    std::size_t const member = domain_->member_offset() + rank;
    gpu_fault_t* const fault = domain_->member(member).fault;
    f32r1_span_t const world_mean {domain_->payload(0).data() + window_.offset, scalars};
    expected_t staged {};
    if (member == 0) {
        // Each domain stages its sum pre-scaled by 1/world; the elementwise cross-domain sum of
        // those terms lands exactly on the world mean (the scale is linear either side of the sum).
        f32_t* const world_gradient = world_reduce_->payload().data();
        f32_t const world_scale = 1.0f /
                                  static_cast<f32_t>(domain_->member_count() * world_reduce_->multimem_domain_count());
        staged = reduce_gradient_(*domain_, member, f32r1_span_t {world_gradient, scalars}, window_.offset, world_scale,
                                  stream);
        if (staged) staged = (*world_reduce_)(stream);
        if (staged)
            staged = ledger_->probe_signal(ranks_[rank].world_payload, f32r1_view_t {world_gradient, scalars}, fault,
                                           stream);
        if (staged) staged = copy_device_to_device(f32r1_view_t {world_gradient, scalars}, world_mean, stream);
    }
    if (staged) staged = domain_->barrier(member, stream);
    if (staged && member != 0) // reads the mean out of the gateway's window, peer-mapped wherever its process sits
        staged = ledger_->probe_signal(ranks_[rank].world_readback, f32r1_view_t {world_mean}, fault, stream);
    if (staged) staged = ranks_[rank].state.step(optimizer_step, learning_rate, stream, f32r1_view_t {world_mean});
    // Every member has read the mean before the gateway's next gradient overwrites it.
    if (staged) staged = domain_->barrier(member, stream);
    return staged;
}

/**
 *  @brief One Adafactor step of the temperature scalars: the full second moment, the RMS
 *      clip over all @b [2·groups] updates, then β in log space and the bias additively —
 *      one CTA, fixed order.
 *
 *  __grid_size__ @c [1,1,1] ; threads stripe the scalars; no dynamic shared memory.
 */
static __global__ void adafactor_temperatures_kernel_(f32r1_span_t inverse_temperatures, f32r1_span_t biases,
                                                      f32r1_view_t gradients, f32r1_span_t moments,
                                                      adafactor_config_t config, f32_t decay, f32_t learning_rate) {
    std::size_t const groups = inverse_temperatures.extent(0), scalars = 2u * groups;
    f32_t thread_update_energy = 0.0f;
    for (std::size_t index = threadIdx.x; index < scalars; index += blockDim.x) {
        f32_t const gradient = gradients[index];
        f32_t const moment = decay * moments[index] + (1.0f - decay) * (gradient * gradient + config.epsilon1);
        moments[index] = moment;
        f32_t const update = gradient * rsqrt(moment);
        thread_update_energy += update * update;
    }
    f32_t const update_rms = std::sqrt(block_reduce_broadcast<kernel_block_size_default_k>(thread_update_energy) /
                                       f32_t(scalars));
    f32_t const clip_scale = 1.0f / std::fmax(1.0f, update_rms / config.clip_threshold);
    for (std::size_t index = threadIdx.x; index < scalars; index += blockDim.x) {
        f32_t const step = learning_rate * clip_scale * gradients[index] * rsqrt(moments[index]);
        if (index < groups) inverse_temperatures[index] *= std::exp(-step);
        else biases[index - groups] -= step;
    }
}

/** Upload the @p saved_groups of the @c {prefix}.{suffix} entry @p checkpoint holds into the
 *  @p destination of @b [columns·groups] scalars, if it holds one; a new group is left alone. */
[[nodiscard]] static expected_t restore_groups_(checkpoint_to_load_t const& checkpoint, sz::string_view_t prefix,
                                                sz::string_view_t suffix, std::span<u32_t const> saved_groups,
                                                f32r1_span_t destination, executor_stream_t& stream) noexcept {
    sz::string_t name;
    if (!format_into(name, "{}.{}", prefix, suffix))
        return expected_t::fail(status_code_t::out_of_memory_k, "Temperature name formatting failed");
    f32r2_view_t const saved = checkpoint.float32(name.view());
    if (saved.empty()) return {};
    std::size_t const groups = saved_groups.size(), columns = destination.extent(0) / groups;
    std::size_t const held = saved.extent(1) / columns;
    f32r2_view_t const from_rows {saved.data(), columns, held};
    f32r2_span_t const to_rows {destination.data(), columns, groups};
    for (std::size_t group = 0; group != groups; ++group) {
        std::size_t const from = saved_groups[group];
        if (from == new_temperature_group_k) continue;
        if (saved.extent(0) != 1u || from >= held)
            return expected_t::fail(status_code_t::unsupported_k, "{} is [{},{}] and misses group {}", name.view(),
                                    saved.extent(0), saved.extent(1), from);
        for (std::size_t column = 0; column != columns; ++column)
            if (expected_t copied = copy_host_to_device(f32r1_view_t {&from_rows[column, from], 1},
                                                        f32r1_span_t {&to_rows[column, group], 1}, stream);
                !copied)
                return copied;
    }
    return {};
}

/** Download the device vector @p values into @p checkpoint as the @b [1,n] Float32 entry
 *  @c {prefix}.{suffix} . */
[[nodiscard]] static expected_t insert_groups_(checkpoint_to_save_t& checkpoint, sz::string_view_t prefix,
                                               sz::string_view_t suffix, f32r1_view_t values,
                                               executor_stream_t& stream) noexcept {
    sz::string_t name;
    st::basic_vector<f32_t> staging;
    if (!format_into(name, "{}.{}", prefix, suffix) ||
        st::failed(staging.resize(st::assume_uninitialized, values.extent(0))))
        return expected_t::fail(status_code_t::out_of_memory_k, "{}.{} staging failed", prefix, suffix);
    if (expected_t copied = copy_device_to_host(values, std::span<f32_t> {staging}, stream); !copied) return copied;
    if (CUresult result = cuStreamSynchronize(native_stream(stream)); result != CUDA_SUCCESS)
        return cuda_failure(result, "{} download failed", name.view());
    return checkpoint.insert(name.view(), f32r2_view_t {staging.data(), 1, staging.size()});
}

expected<learnable_temperatures_t> learnable_temperatures_t::make(cuda_arena_t& arena, u32_t groups,
                                                                  f32_t inverse_temperature, f32_t bias,
                                                                  adafactor_config_t config, sz::string_view_t prefix,
                                                                  executor_stream_t& stream) noexcept {
    using result_t = expected<learnable_temperatures_t>;
    learnable_temperatures_t temperatures;
    temperatures.inverse_temperature_ = inverse_temperature, temperatures.bias_ = bias;
    temperatures.config_ = config;
    cuda_arena_allocator<f32_t> f32_allocator {arena};
    if (groups == 0 || !format_into(temperatures.prefix_, "{}", prefix) ||
        !allocate_uninitialized(temperatures.inverse_temperatures_, {groups}, f32_allocator) ||
        !allocate_uninitialized(temperatures.biases_, {groups}, f32_allocator) ||
        !allocate_uninitialized(temperatures.moments_, {2u * std::size_t {groups}}, f32_allocator))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the {} temperatures of {} groups", prefix,
                              groups);
    if (expected_t seeded = temperatures.seed(stream); !seeded) return result_t::fail(std::move(seeded));
    return result_t {std::move(temperatures)};
}

expected_t learnable_temperatures_t::seed(executor_stream_t& stream) noexcept {
    auto fill = [&](f32r1_span_t values, f32_t value) noexcept -> expected_t {
        if (CUresult result = cuMemsetD32Async(device_address(values.data()), std::bit_cast<u32_t>(value),
                                               values.extent(0), native_stream(stream));
            result != CUDA_SUCCESS)
            return cuda_failure(result, "{} temperatures seeding failed", prefix_.view());
        return {};
    };
    expected_t seeded = fill(inverse_temperatures_.span(), inverse_temperature_);
    if (seeded) seeded = fill(biases_.span(), bias_);
    if (seeded) seeded = zero_async(moments_.span(), stream);
    return seeded;
}

expected_t learnable_temperatures_t::step(f32r1_view_t gradients, f32_t learning_rate, optimizer_step_t optimizer_step,
                                          executor_stream_t& stream) noexcept {
    if (gradients.extent(0) != moments_.numel())
        return expected_t::fail(status_code_t::unsupported_k, "gradients [{}] disagree with {} moments",
                                gradients.extent(0), moments_.numel());
    return launch_kernel(&adafactor_temperatures_kernel_, dim3 {1u, 1u, 1u}, dim3 {kernel_block_size_default_k, 1u, 1u},
                         stream, inverse_temperatures_.span(), biases_.span(), gradients, moments_.span(), config_,
                         fu::min_of(config_.beta2, 1.0f - std::pow(static_cast<f32_t>(optimizer_step.ordinal + 1u),
                                                                   -config_.decay_exponent)),
                         learning_rate);
}

expected_t learnable_temperatures_t::save(checkpoint_to_save_t& checkpoint, executor_stream_t& stream) const noexcept {
    expected_t saved = insert_groups_(checkpoint, prefix_.view(), "inverse_temperatures", inverse_temperatures_.view(),
                                      stream);
    if (saved) saved = insert_groups_(checkpoint, prefix_.view(), "biases", biases_.view(), stream);
    if (saved) saved = insert_groups_(checkpoint, prefix_.view(), "temperature_moments", moments_.view(), stream);
    return saved;
}

expected_t learnable_temperatures_t::load(checkpoint_to_load_t const& checkpoint, std::span<u32_t const> saved_groups,
                                          executor_stream_t& stream) noexcept {
    expected_t loaded = zero_async(moments_.span(), stream);
    if (loaded)
        loaded = restore_groups_(checkpoint, prefix_.view(), "inverse_temperatures", saved_groups,
                                 inverse_temperatures_.span(), stream);
    if (loaded) loaded = restore_groups_(checkpoint, prefix_.view(), "biases", saved_groups, biases_.span(), stream);
    if (loaded)
        loaded = restore_groups_(checkpoint, prefix_.view(), "temperature_moments", saved_groups, moments_.span(),
                                 stream);
    return loaded;
}

/** Add @p shift to every bias. __grid_size__ @c [1,1,1] ; threads stripe the groups. */
static __global__ void shift_biases_kernel_(f32r1_span_t biases, f32_t shift) {
    for (std::size_t group = threadIdx.x; group < biases.extent(0); group += blockDim.x) biases[group] += shift;
}

expected_t learnable_temperatures_t::shift_biases(f32_t shift, executor_stream_t& stream) noexcept {
    return launch_kernel(&shift_biases_kernel_, dim3 {1u, 1u, 1u}, dim3 {kernel_block_size_default_k, 1u, 1u}, stream,
                         biases_.span(), shift);
}
