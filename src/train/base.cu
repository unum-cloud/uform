/**
 *  @file src/train/base.cu
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief The implementation of the Base pre-training library declared in @c uform/train/base.cuh :
 *      the synthetic-mixture kernels, the weight seeding and checkpoint helpers, and every
 *      out-of-line body of @ref trainer_config_t and @ref base_replica_t .
 *
 *  No @c main lives here — the binary's thin entry is @c tools/base.cu , and the conformance test
 *  is @c test/base.cu .
 *
 *  @section base_impl_mixture The synthetic mixture, drawn like the real mixer composes
 *
 *  Each step partitions the row budget across the live modalities with a keyed draw — any counts,
 *  no per-modality caps — and assigns the rows in the @ref modality_t order (tokens, image, video,
 *  audio), each row modality-uniform with one segment, so projections tile contiguous row runs. The
 *  partition, the contents, and the corruption are all pure functions of
 *  @b (seed,data_step,gpu_index_in_colocated_domain) — the mesh's global world coordinate, so every
 *  world GPU trains on distinct data: every run and the capture-vs-eager parity re-run draw
 *  bitwise-identically, with no files.
 *
 *  @section base_impl_schedule The learning-rate schedule
 *
 *  The rate is the trainer's policy, computed on host per step (legal because the optimizer region
 *  is eager): a linear ramp from zero to the peak over @c warmup_steps , then a cosine decay to
 *  @c min_learning_rate over the run's remainder — the validated draft envelope's shape. Both count
 *  from @c cycle_start , so a finished run can train on through a second ramp and decay.
 */
#include <cmath> // `std::cos`, `std::sqrt`, `std::ceil`

#include <unistd.h> // `::write`, `STDOUT_FILENO` — the host diagnostic channel

#include <algorithm> // `std::clamp`, `std::equal`
#include <limits>    // `std::numeric_limits` — the i16 coordinate ceiling
#include <numbers>   // `std::numbers::pi_v` — the decay's half-period
#include <numeric>   // `std::iota`

#include <cuda.h> // `cuMemcpyHtoDAsync`, `cuMemcpyDtoHAsync`, `cuStreamSynchronize`, `cuMemsetD8`

#include <stringzilla/compare.hpp> // `sz::starts_with`, `sz::ends_with`

#include "uform/train/base.cuh"

namespace ue = unum::uform::encoder;
using ue::audio_batch_shape_t;
using ue::byte_vocabulary_k;
using ue::image_batch_shape_t;
using ue::image_shape_span_t;
using ue::late_interaction_side_t;
using ue::modality_span_t;
using ue::modality_t;
using ue::modality_view_t;
using ue::multimodal_batch_on_gpu_t;
using ue::multimodal_batch_shape_t;
using ue::pad_choices;
using ue::patch_scalars;
using ue::tube_scalars;
using ue::video_batch_shape_t;
using ue::video_shape_span_t;
using namespace unum::uform::utilities;
using namespace unum::uform::train;
namespace ut = unum::uform::train;

/**
 *  @brief Fill the token grid with a keyed synthetic byte corpus — every row, media rows included
 *      (their bytes are simply never read); the draw is a pure function of @p seed , @p data_step ,
 *      the row, the column and the @b world GPU coordinate.
 *
 *  @b grid_size @c [rows,1,1] , one CTA per row; no dynamic shared memory.
 */
static __global__ void synthetic_tokens_kernel_(nk::tensor_span<token_id_t, 2> tokens, u64_t seed,
                                                data_step_t data_step, u32_t gpu_index_in_colocated_domain) {
    u32_t const columns = static_cast<u32_t>(tokens.extent(1));
    u32_t const row = blockIdx.x;
    for (u32_t column = threadIdx.x; column < columns; column += blockDim.x) {
        u64_t const draw = splitmix64_hash_t {}(seed, data_step.ordinal, gpu_index_in_colocated_domain, row, column);
        tokens[row, column] = static_cast<token_id_t>(draw % 256u);
    }
}

/**
 *  @brief Write every row's segment descriptor from the host-drawn partition: rows below
 *      @p image_begin are tokens, then the image / video / audio runs in @ref modality_t order (an
 *      empty run leaves consecutive begins equal).
 *
 *  A token row splits into equal slices, as many as the segment budget gives each row, so the
 *  envelope probe runs at the real batch's density. A media row is one full-width segment with
 *  the near-square @c (patch_rows,patch_cols) aspect the coordinate adapter reads, then PAD.
 *
 *  @b grid_size @c [rows,1,1] , one CTA per row; only thread 0 writes; no dynamic shared memory.
 */
static __global__ void synthetic_segments_kernel_(u32r1_span_t segment_offsets, u32r1_span_t segment_lengths,
                                                  modality_span_t segment_modality, image_shape_span_t image_shapes,
                                                  video_shape_span_t video_shapes, u32_t columns, u32_t image_begin,
                                                  u32_t video_begin, u32_t audio_begin, u16_t patch_rows,
                                                  u16_t patch_cols) {
    u32_t const segments = static_cast<u32_t>(segment_lengths.extent(0)), rows = gridDim.x;
    u32_t const row = blockIdx.x, per_row = segments / rows, first = row * per_row;
    if (threadIdx.x != 0u) return;
    modality_t modality = modality_t::text_k;
    if (row >= audio_begin) modality = modality_t::audio_k;
    else if (row >= video_begin) modality = modality_t::video_k;
    else if (row >= image_begin) modality = modality_t::image_k;
    u32_t const live = modality == modality_t::text_k ? per_row : 1u, slice = columns / live;
    for (u32_t index = 0; index != per_row; ++index) {
        // The last live slice takes the row's remainder; PAD repeats the row's end with no length.
        u32_t const begin = index < live ? index * slice : columns;
        u32_t const end = index + 1u == live ? columns : fu::min_of(begin + slice, columns);
        segment_offsets[first + index] = row * columns + begin;
        segment_lengths[first + index] = index < live ? end - begin : 0u;
        segment_modality[first + index] = index < live ? modality : modality_t::text_k;
    }
    if (modality == modality_t::image_k) {
        image_shapes[first, 0] = patch_rows;
        image_shapes[first, 1] = patch_cols;
    }
    if (modality == modality_t::video_k) {
        video_shapes[first, 0] = 1u;
        video_shapes[first, 1] = patch_rows;
        video_shapes[first, 2] = patch_cols;
    }
    if (row != 0u) return;
    // The segments past the rows' shares PAD at the grid's end.
    for (u32_t index = rows * per_row; index != segments; ++index) {
        segment_offsets[index] = rows * columns;
        segment_lengths[index] = 0u;
        segment_modality[index] = modality_t::text_k;
    }
    segment_offsets[segments] = rows * columns;
}

/**
 *  @brief Fill one media pixel tensor (flattened @b [rows, patch_scalars] ) with keyed byte noise —
 *      the raw image / video content the tower re-patchifies, identical across runs.
 *
 *  @b grid_size capped grid-stride over @c rows · patch_scalars scalars; no dynamic shared memory.
 */
static __global__ void synthetic_pixels_kernel_(nk::tensor_span<pixel_t, 2> media, u64_t seed, data_step_t data_step,
                                                u32_t gpu_index_in_colocated_domain, u32_t salt) {
    u32_t const width = static_cast<u32_t>(media.extent(1));
    std::size_t const total = static_cast<std::size_t>(media.extent(0)) * width;
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += stride) {
        u32_t const row = static_cast<u32_t>(index / width);
        u32_t const column = static_cast<u32_t>(index % width);
        u64_t const draw = splitmix64_hash_t {}(seed, data_step.ordinal + salt, gpu_index_in_colocated_domain, row,
                                                column);
        media[row, column] = static_cast<pixel_t>(draw & 0xFFu);
    }
}

/**
 *  @brief Fill the audio waveform tensor (flattened @b [frames, chunk_samples] ) with keyed noise
 *      in @b [-1,1] — the raw samples the tower's learnable frontend projects.
 *
 *  @b grid_size capped grid-stride over @c frames · chunk_samples scalars; no
 *      dynamic shared memory.
 */
static __global__ void synthetic_audio_kernel_(f32r2_span_t frames, u64_t seed, data_step_t data_step,
                                               u32_t gpu_index_in_colocated_domain, u32_t salt) {
    u32_t const width = static_cast<u32_t>(frames.extent(1));
    std::size_t const total = static_cast<std::size_t>(frames.extent(0)) * width;
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += stride) {
        u32_t const row = static_cast<u32_t>(index / width);
        u32_t const column = static_cast<u32_t>(index % width);
        u64_t const draw = splitmix64_hash_t {}(seed, data_step.ordinal + salt, gpu_index_in_colocated_domain, row,
                                                column);
        f32_t const uniform = static_cast<f32_t>(draw >> 40) * 0x1.0p-24f;
        frames[row, column] = uniform * 2.0f - 1.0f;
    }
}

void ut::report_line(sz::string_view_t line) noexcept {
    ::write(STDOUT_FILENO, line.data(), line.size());
    ::write(STDOUT_FILENO, "\n", 1);
}

/** One media row's @c (patch_rows,patch_cols) grid factorization — the aspect descriptor the
 *  coordinate adapter reads. */
struct grid_factor_t {
    u16_t patch_rows = 0, patch_cols = 0;
};

/** The near-square factorization of one media row's @p columns patches. Picks the largest
 *  divisor no greater than the square root as the column count, so the grid stays as square as
 *  the budget allows. */
[[nodiscard]] static grid_factor_t square_factor_(u32_t columns) noexcept {
    u32_t side = 1u;
    while ((side + 1u) * (side + 1u) <= columns) ++side;
    while (side > 1u && columns % side != 0u) --side;
    return grid_factor_t {static_cast<u16_t>(columns / side), static_cast<u16_t>(side)};
}

/** Deterministic uniform weight fill matched to ~N(0,std²) variance, identical on every replica —
 *  replica identity is an initialization invariant the conformance tests assert. */
[[nodiscard]] static f32_t hash_fill_(std::size_t index, u32_t salt, f32_t std) noexcept {
    u64_t const mixed = splitmix64_hash_t {}(salt, 0u, 1u, static_cast<u32_t>(index), 0u);
    f32_t const uniform = static_cast<f32_t>(mixed >> 40) * 0x1.0p-24f;
    return (uniform - 0.5f) * 3.4641016f * std;
}

/** Whether @p matrix projects back into the residual stream: each block's attention
 *  and MLP output. */
[[nodiscard]] static bool writes_residual_(differentiable_weights_t const& matrix) noexcept {
    return sz::ends_with(matrix.name, ".out") || sz::ends_with(matrix.name, ".down");
}

multimodal_batch_shape_t ut::batch_capacity(multimodal_batch_shape_t shape, std::size_t rows,
                                            f64_t segments_per_row) noexcept {
    // Whole segments per row keep every footprint polynomial in rows, so the envelope's small
    // probes see the segments² curvature instead of a rounding step.
    f64_t const per_row = std::clamp(std::ceil(segments_per_row), 1.0, static_cast<f64_t>(shape.max_columns_per_row));
    u32_t const segments = static_cast<u32_t>(static_cast<f64_t>(rows) * per_row);
    if (shape.max_segments_per_gpu) // the cliques keep their share of the segments, as each needs one
        shape.max_cliques_per_gpu = static_cast<u32_t>(divide_round_up(
            std::size_t {shape.max_cliques_per_gpu} * segments, std::size_t {shape.max_segments_per_gpu}));
    shape.max_rows_per_gpu = static_cast<u32_t>(rows);
    shape.max_segments_per_gpu = segments;
    return shape;
}

/** How many matrices of @p list project back into the residual stream, splitting one
 *  unit of variance. */
[[nodiscard]] static std::size_t residual_writers_(std::span<differentiable_weights_t const> list) noexcept {
    std::size_t residual_writers = 0;
    for (differentiable_weights_t const& matrix : list) residual_writers += writes_residual_(matrix) ? 1u : 0u;
    return residual_writers;
}

/** Seed matrix @p weight_index of @p list to its deterministic init, the salt keyed by its
 *  position, so a matrix re-seeded alone matches the one a whole-list seed writes. */
[[nodiscard]] static expected_t seed_matrix_(std::span<differentiable_weights_t const> list, std::size_t weight_index,
                                             std::size_t residual_writers, executor_stream_t& stream) noexcept {
    differentiable_weights_t const& matrix = list[weight_index];
    std::size_t const rows = matrix.weights.extent(0), columns = matrix.weights.extent(1);
    // Matrices are [outputs,inputs]; the residual writers split one unit of variance
    // across the stack.
    std::size_t const fan_in = writes_residual_(matrix) ? columns * residual_writers : columns;
    f32_t const deviation = 1.0f / std::sqrt(static_cast<f32_t>(fan_in));
    nk::tensor<bf16_t, cuda_pinned_allocator<bf16_t>, 1> staging;
    if (!allocate_uninitialized(staging, {rows * columns}, cuda_pinned_allocator<bf16_t> {}))
        return expected_t::fail(status_code_t::out_of_memory_k, "weight staging failed (matrix={})", weight_index);
    bf16r1_span_t const host = staging.span();
    for (std::size_t index = 0; index != host.extent(0); ++index)
        host[index] = __float2bfloat16( //
            rows == 1 ? 1.0f : hash_fill_(index, static_cast<u32_t>(weight_index) + 11u, deviation));
    if (expected_t copied = copy_host_to_device(staging.view(), matrix.weights.flatten<1>(), stream); !copied)
        return copied;
    // The staging tensor dies with this call — the enqueued copy must land first.
    if (CUresult drained = cuStreamSynchronize(native_stream(stream)); drained != CUDA_SUCCESS)
        return cuda_failure(drained, "weight upload drain failed (matrix={})", weight_index);
    return {};
}

expected_t ut::seed_weights(st::basic_vector<differentiable_weights_t> const& weights,
                            executor_stream_t& stream) noexcept {
    std::span<differentiable_weights_t const> const list {weights};
    std::size_t const residual_writers = residual_writers_(list);
    for (std::size_t weight_index = 0; weight_index != list.size(); ++weight_index)
        if (expected_t seeded = seed_matrix_(list, weight_index, residual_writers, stream); !seeded) return seeded;
    return {};
}

f32_t trainer_config_t::learning_rate_for(optimizer_step_t optimizer_step) const noexcept {
    u32_t const cycle_steps = steps - cycle_start, ordinal = optimizer_step.ordinal - cycle_start;
    u32_t const warmup = warmup_steps ? warmup_steps : fu::min_of(400u, cycle_steps / 10u);
    if (ordinal < warmup) return learning_rate * static_cast<f32_t>(ordinal + 1u) / static_cast<f32_t>(warmup);
    u32_t const decay_steps = cycle_steps > warmup ? cycle_steps - warmup : 1u;
    f32_t const progress = static_cast<f32_t>(ordinal - warmup) / static_cast<f32_t>(decay_steps);
    f32_t const cosine = 0.5f * (1.0f + std::cos(std::numbers::pi_v<f32_t> * fu::min_of(progress, 1.0f)));
    return min_learning_rate + (learning_rate - min_learning_rate) * cosine;
}

/** The masking corruptor's keyed recipe — the run's knobs, its seed derived once from
 *  the run seed. */
[[nodiscard]] static masking_recipe_t masking_recipe_(trainer_config_t const& config) noexcept {
    masking_recipe_t recipe = config.masking;
    recipe.seed = config.seed * 2654435761u + 17u;
    return recipe;
}

/** One step's keyed row partition: the live modalities in @ref modality_t order, each with its row
 *  count and the first row of its contiguous run. */
struct row_partition_t {

    /** Rows per modality, indexed by @ref modality_t — zero for absent modalities. */
    u32_t rows[4] = {};

    /** The first row of each modality's run — prefix sums of @ref rows in modality order. */
    u32_t begins[4] = {};
};

/** Partition the row budget across the live modalities — any counts, no per-modality caps, exactly
 *  the freedom the real mixer has. Every live modality gets the floor share; the keyed draw rotates
 *  which ones take the remainder, so every mixture recurs across passes (and a one-row omni batch
 *  deterministically leaves most heads with zero live rows — the dynamic-M edge). */
[[nodiscard]] static row_partition_t partition_rows_(trainer_config_t const& config,
                                                     u32_t gpu_index_in_colocated_domain,
                                                     data_step_t data_step) noexcept {
    multimodal_batch_shape_t const& shape = config.batch;
    bool const live[4] = {true, shape.contains(modality_t::image_k), shape.contains(modality_t::video_k),
                          shape.contains(modality_t::audio_k)};
    u32_t live_count = 0;
    for (bool flag : live) live_count += flag ? 1u : 0u;
    u32_t const total = shape.max_rows_per_gpu;
    u32_t const floor_rows = total / live_count, extra = total % live_count;
    u64_t const draw = splitmix64_hash_t {}(config.seed, data_step.ordinal, gpu_index_in_colocated_domain, 5u, 0u);
    u32_t const rotation = static_cast<u32_t>(draw % live_count);

    row_partition_t partition;
    u32_t position = 0;
    for (std::size_t modality = 0; modality != 4; ++modality) {
        if (!live[modality]) continue;
        u32_t const bonus = ((position + live_count - rotation) % live_count) < extra ? 1u : 0u;
        partition.rows[modality] = floor_rows + bonus;
        ++position;
    }
    u32_t cursor = 0;
    for (std::size_t modality = 0; modality != 4; ++modality) {
        partition.begins[modality] = cursor;
        cursor += partition.rows[modality];
    }
    return partition;
}

/** Fold the run description into the tower's make-config: the block geometry from the batch
 *  envelope, one media entry per live batch slice — the batch shape stays the single source of
 *  modality presence. The rotary tables cover the largest coordinate a row reaches: its column
 *  count, or the absolute source frame the last tube of a one-patch clip starts at. */
[[nodiscard]] static encoder_tower_config_t tower_config_(trainer_config_t const& config) noexcept {
    multimodal_batch_shape_t const& batch = config.batch;
    u32_t const max_tokens = batch.max_rows_per_gpu * batch.max_columns_per_row;
    encoder_tower_config_t tower;
    tower.vocabulary = byte_vocabulary_k;
    tower.depth = config.depth;
    tower.block.hidden = config.hidden;
    tower.block.max_tokens = max_tokens;
    tower.block.max_segments = batch.max_segments_per_gpu;
    tower.block.max_segment_tokens = batch.max_columns_per_row;
    u64_t positions = batch.max_columns_per_row;
    if (batch.contains(modality_t::image_k)) {
        tower.image_patch_height = batch.image.patch_side;
        tower.image_patch_width = batch.image.patch_side;
        tower.image_channels = batch.image.channels;
    }
    if (batch.contains(modality_t::video_k)) {
        tower.video_tube_frames = batch.video.tube_frames;
        tower.video_frame_stride = batch.video.frame_stride;
        tower.video_frames = batch.video.frames;
        tower.video_patch_height = batch.video.patch_side;
        tower.video_patch_width = batch.video.patch_side;
        tower.video_channels = batch.video.channels;
        u64_t const last_tube = static_cast<u64_t>(batch.max_columns_per_row - 1u) * batch.video.tube_frames + 1u;
        positions = fu::max_of(positions, last_tube);
    }
    if (batch.contains(modality_t::audio_k)) tower.audio_chunk_samples = batch.audio.chunk_samples;
    tower.rope_max_positions = saturating_narrow<u32_t>(positions);
    tower.token_width = config.late_interacts() ? config.late_interaction.width : 0u;
    return tower;
}

expected_t ut::load_weights(checkpoint_to_load_t const& checkpoint,
                            st::basic_vector<differentiable_weights_t> const& weights,
                            executor_stream_t& stream) noexcept {
    std::span<differentiable_weights_t const> const list {weights};
    std::size_t const residual_writers = residual_writers_(list);
    sz::string_t name_text;
    for (std::size_t weight_index = 0; weight_index != list.size(); ++weight_index) {
        differentiable_weights_t const& matrix = list[weight_index];
        name_text.clear();
        if (!format_into(name_text, "model.{}", matrix.name))
            return expected_t::fail(status_code_t::out_of_memory_k, "matrix name format failed ({})", matrix.name);
        nk::tensor_view<nk_bf16_t, 2> const saved = checkpoint[name_text.view()];
        // A base without a decoder, the token head or a modality warm-starts a run adding it.
        sz::string_view_t const name = matrix.name.view();
        bool const optional = sz::starts_with(name, "masked_") || sz::starts_with(name, "token_head.") ||
                              (name == "image_projection" && checkpoint.metadata("image_patch_side") == "0") ||
                              (name == "video_projection" && checkpoint.metadata("video_patch_side") == "0") ||
                              (name == "audio_projection" && checkpoint.metadata("audio_chunk_samples") == "0");
        if (saved.empty() && optional) {
            if (expected_t seeded = seed_matrix_(list, weight_index, residual_writers, stream); !seeded) return seeded;
            continue;
        }
        if (saved.empty())
            return expected_t::fail(status_code_t::invalid_argument_k, "the checkpoint misses {}", name_text.view());
        if (saved.extent(0) != matrix.weights.extent(0) || saved.extent(1) != matrix.weights.extent(1))
            return expected_t::fail(status_code_t::unsupported_k, "{} is [{},{}] in the checkpoint, [{},{}] live",
                                    name_text.view(), saved.extent(0), saved.extent(1), matrix.weights.extent(0),
                                    matrix.weights.extent(1));
        if (CUresult result = cuMemcpyHtoDAsync(device_address(matrix.weights.data()), saved.data(),
                                                saved.numel() * sizeof(nk_bf16_t), native_stream(stream));
            result != CUDA_SUCCESS)
            return cuda_failure(result, "{} upload failed", name_text.view());
    }
    return {};
}

expected<st::basic_vector<u32_t>> ut::match_temperature_groups(checkpoint_to_load_t const& checkpoint,
                                                               trainer_config_t const& config) noexcept {
    using result_t = expected<st::basic_vector<u32_t>>;
    std::size_t const live_groups = fu::max_of(config.contrastive.temperature_groups, 1u);
    std::size_t const saved_groups = checkpoint.float32("contrastive.inverse_temperatures").extent(1);
    st::basic_vector<u32_t> matched;
    if (st::failed(matched.resize(live_groups, 0u)))
        return result_t::fail(status_code_t::out_of_memory_k, "temperature group table allocation failed");
    if (!config.contrasts() || saved_groups <= 1u) return result_t {std::move(matched)};

    sz::string_view_t const records[4] = {"", "image_patch_side", "video_patch_side", "audio_chunk_samples"};
    bool saved[4] = {}, live[4] = {};
    std::size_t saved_media = 0, live_media = 0;
    for (std::size_t modality = 1; modality != 4; ++modality) {
        sz::string_view_t const record = checkpoint.metadata(records[modality]);
        saved[modality] = !record.empty() && record != "0";
        live[modality] = config.batch.contains(static_cast<modality_t>(modality));
        saved_media += saved[modality], live_media += live[modality];
    }
    if (saved_groups == live_groups && std::equal(std::begin(saved), std::end(saved), live)) {
        std::iota(matched.begin(), matched.end(), 0u);
        return result_t {std::move(matched)};
    }
    saved[0] = saved_groups == saved_media + 1u, live[0] = live_groups == live_media + 1u;
    if (saved_groups != saved_media + saved[0] || live_groups != live_media + live[0])
        return result_t::fail(status_code_t::unsupported_k,
                              "the checkpoint holds {} temperature groups over {} media modalities, the run {} over {}",
                              saved_groups, saved_media, live_groups, live_media);
    u32_t from = 0;
    std::size_t to = 0;
    for (std::size_t modality = 0; modality != 4; ++modality) {
        if (live[modality]) matched[to++] = saved[modality] ? from : new_temperature_group_k;
        from += saved[modality];
    }
    return result_t {std::move(matched)};
}

expected_t ut::save_weights(checkpoint_to_save_t& checkpoint, trainer_config_t const& config,
                            st::basic_vector<differentiable_weights_t> const& weights, u32_t steps,
                            executor_stream_t& stream) noexcept {
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "Context entry failed");
    std::span<differentiable_weights_t const> const list {weights};
    u64_t largest_scalars = 0;
    for (differentiable_weights_t const& matrix : list)
        if (matrix.weights.numel() > largest_scalars) largest_scalars = matrix.weights.numel();
    st::basic_vector<nk_bf16_t> staging;
    if (st::failed(staging.resize(st::assume_uninitialized, largest_scalars)))
        return expected_t::fail(status_code_t::out_of_memory_k, "checkpoint staging failed ({} scalars)",
                                largest_scalars);
    sz::string_t name_text;
    for (differentiable_weights_t const& matrix : list) {
        name_text.clear();
        if (!format_into(name_text, "model.{}", matrix.name))
            return expected_t::fail(status_code_t::out_of_memory_k, "matrix name format failed ({})", matrix.name);
        std::size_t const rows = matrix.weights.extent(0), cols = matrix.weights.extent(1);
        if (CUresult result = cuMemcpyDtoHAsync(staging.data(), device_address(matrix.weights.data()),
                                                rows * cols * sizeof(nk_bf16_t), native_stream(stream));
            result != CUDA_SUCCESS)
            return cuda_failure(result, "{} download failed", name_text.view());
        if (CUresult result = cuStreamSynchronize(native_stream(stream)); result != CUDA_SUCCESS)
            return cuda_failure(result, "{} download drain failed", name_text.view());
        if (expected_t inserted = checkpoint.insert(name_text.view(), {staging.data(), rows, cols}); !inserted)
            return inserted;
    }

    encoder_tower_config_t const tower = tower_config_(config);
    sz::string_t text; // every value is a string, and lists join their channels with commas
    auto record = [&](sz::string_view_t key, auto value) noexcept {
        text.clear();
        return format_into(text, "{}", value) && static_cast<bool>(checkpoint.metadata(key, text.view()));
    };
    auto record_list = [&](sz::string_view_t key, std::span<f32_t const> values) noexcept {
        text.clear();
        bool formatted = true;
        for (std::size_t index = 0; index != values.size(); ++index)
            formatted = formatted && (index == 0 || format_into(text, ",")) && format_into(text, "{}", values[index]);
        return formatted && static_cast<bool>(checkpoint.metadata(key, text.view()));
    };
    bool const recorded =
        record("step", steps) && record("depth", tower.depth) && record("hidden", tower.block.hidden) &&
        record("ffn_expansion", tower.block.ffn_expansion) && record("head_width", transformer_head_dim_k) &&
        record("rms_epsilon", tower.block.rms_eps) && record("rope_temporal", tower.rope.temporal) &&
        record("rope_height", tower.rope.height) && record("rope_width", tower.rope.width) &&
        record("rope_base", tower.rope_base) && record("context", tower.rope_max_positions) &&
        record("columns", config.batch.max_columns_per_row) &&
        record("video_cells", media_cells(modality_t::video_k, config.batch.max_columns_per_row)) &&
        record("image_patch_side", tower.image_patch_height) && record("image_channels", tower.image_channels) &&
        record_list("image_pixel_mean", {tower.image_pixel_mean, tower.image_channels}) &&
        record_list("image_pixel_std", {tower.image_pixel_std, tower.image_channels}) &&
        record("video_patch_side", tower.video_patch_height) && record("video_tube_frames", tower.video_tube_frames) &&
        record("video_frame_stride", tower.video_frame_stride) && record("video_frames", tower.video_frames) &&
        record("video_channels", tower.video_channels) &&
        record_list("video_pixel_mean", {tower.video_pixel_mean, tower.video_channels}) &&
        record_list("video_pixel_std", {tower.video_pixel_std, tower.video_channels}) &&
        record("audio_chunk_samples", tower.audio_chunk_samples) &&
        record("audio_sample_rate", config.batch.audio.sample_rate);
    if (!recorded) return expected_t::fail(status_code_t::out_of_memory_k, "Checkpoint metadata staging failed");
    return {};
}

/** Add every count of @p added onto @p totals . __grid_size__ @b 1 , one thread per count. */
static __global__ void add_counts_kernel_(u32r1_view_t added, u32r1_span_t totals) {
    if (threadIdx.x < totals.extent(0)) totals[threadIdx.x] += added[threadIdx.x];
}

expected<loss_window_t> loss_window_t::make(cuda_arena_t& arena, executor_stream_t& stream) noexcept {
    using result_t = expected<loss_window_t>;
    loss_window_t window;
    for (f32r1_tensor_arena_t* pair : {&window.tokens, &window.image, &window.video, &window.audio, &window.choices}) {
        if (!allocate_uninitialized(*pair, {2}, cuda_arena_allocator<f32_t> {arena}))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the loss window");
        if (expected_t cleared = zero_async(pair->span(), stream); !cleared) return result_t::fail(std::move(cleared));
    }
    if (!allocate_uninitialized(window.dropped, {3}, cuda_arena_allocator<u32_t> {arena}))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the loss window");
    if (expected_t cleared = zero_async(window.dropped.span(), stream); !cleared)
        return result_t::fail(std::move(cleared));
    return result_t {std::move(window)};
}

expected_t loss_window_t::add_dropped(u32r1_view_t batch_dropped, executor_stream_t& stream) noexcept {
    return launch_kernel(&add_counts_kernel_, dim3 {1u, 1u, 1u}, dim3 {warp_size_k, 1u, 1u}, stream, batch_dropped,
                         dropped.span());
}

expected<loss_reading_t> loss_window_t::read_window(executor_stream_t& stream) noexcept {
    using result_t = expected<loss_reading_t>;
    f32r1_tensor_arena_t* const pairs[] = {&tokens, &image, &video, &audio, &choices};
    f32_t sums[std::size(pairs)][2] = {}; // pageable, so each copy has landed once its call returns
    u32_t counts[3] = {};
    expected_t read = copy_device_to_host(dropped.view(), std::span<u32_t> {counts}, stream);
    for (std::size_t pair = 0; read && pair != std::size(pairs); ++pair)
        read = copy_device_to_host(pairs[pair]->view(), std::span<f32_t> {sums[pair]}, stream);
    for (f32r1_tensor_arena_t* pair : pairs)
        if (read) read = zero_async(pair->span(), stream);
    if (read) read = zero_async(dropped.span(), stream);
    if (!read) return result_t::fail(std::move(read));
    auto summands = [&](std::size_t pair) noexcept { return summand_pair_t {sums[pair][0], sums[pair][1]}; };
    return result_t {loss_reading_t {summands(0), summands(1), summands(2), summands(3), summands(4), counts[0],
                                     counts[1], counts[2]}};
}

expected<base_replica_t> base_replica_t::make(cuda_arena_t& arena, trainer_config_t const& config,
                                              std::size_t vertices_per_mesh, ut::gpu_numerics_t const& numerics,
                                              executor_stream_t& stream) noexcept {
    using result_t = expected<base_replica_t>;
    multimodal_batch_shape_t const& shape = config.batch;
    u32_t const max_tokens = shape.max_rows_per_gpu * shape.max_columns_per_row;
    encoder_tower_config_t const tower_config = tower_config_(config);
    if (tower_config.rope_max_positions > static_cast<u32_t>((std::numeric_limits<i16_t>::max)()))
        return result_t::fail(status_code_t::unsupported_k,
                              "coordinates reach {} positions, past the i16 ceiling of {} (columns={} tube_frames={})",
                              tower_config.rope_max_positions, (std::numeric_limits<i16_t>::max)(),
                              shape.max_columns_per_row, shape.video.tube_frames);

    base_replica_t replica;
    auto [tower, make_tower_status] = encoder_tower_bf16_t::make(arena, tower_config, shape, numerics, stream);
    if (!make_tower_status) return result_t::fail(std::move(make_tower_status));
    replica.tower = std::move(tower);
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!make_batch_status) return result_t::fail(std::move(make_batch_status));
    replica.batch = std::move(batch);
    cuda_arena_allocator<token_id_t> token_allocator {arena};
    cuda_arena_allocator<u32_t> u32_allocator {arena};
    cuda_arena_allocator<f32_t> f32_allocator {arena};
    cuda_arena_allocator<bf16_t> bf16_allocator {arena};

    bool const reconstructs = config.reconstructs(), chooses = config.chooses();
    bool const image_live = reconstructs && shape.contains(modality_t::image_k);
    bool const video_live = reconstructs && shape.contains(modality_t::video_k);
    bool const audio_live = reconstructs && shape.contains(modality_t::audio_k);
    if (chooses && shape.max_choices_per_segment == 0)
        return result_t::fail(status_code_t::invalid_argument_k, "Choices need the batch's max_choices_per_segment");
    if (reconstructs || chooses) {
        masked_tokens_config_t tokens_config;
        tokens_config.hidden = config.hidden;
        tokens_config.max_tokens = max_tokens;
        tokens_config.weight = config.text_weight;
        tokens_config.max_segments = chooses ? shape.max_segments_per_gpu : 0u;
        auto [tokens, make_tokens_status] = masked_tokens_t::make(arena, tokens_config, numerics);
        if (!make_tokens_status) return result_t::fail(std::move(make_tokens_status));
        replica.tokens = std::move(tokens);
        if (!allocate_uninitialized(replica.normalized_grad, {max_tokens, config.hidden}, bf16_allocator))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the decoder scratch");
    }
    if (reconstructs) {
        bool const allocated = allocate_uninitialized(replica.clean_tokens, {max_tokens}, token_allocator) &&
                               allocate_uninitialized(replica.token_loss_weights, {max_tokens}, u32_allocator);
        if (!allocated) return result_t::fail(status_code_t::out_of_memory_k, "No room for the masked scratch");
    }
    auto [losses, make_losses_status] = loss_window_t::make(arena, stream);
    if (!make_losses_status) return result_t::fail(std::move(make_losses_status));
    replica.losses = std::move(losses);

    // Each live media head with its clean target — the same order on every replica.
    if (image_live) {
        masked_patches_config_t head_config;
        head_config.hidden = config.hidden;
        head_config.patch_pixels = patch_scalars(shape.image.patch_side, shape.image.channels);
        head_config.max_patches = max_tokens;
        head_config.mask_ratio = config.image_mask_ratio;
        head_config.weight = config.image_weight;
        head_config.modality = modality_t::image_k;
        auto [head, make_head_status] = masked_patches_t::make(arena, head_config, numerics);
        if (!make_head_status) return result_t::fail(std::move(make_head_status));
        replica.image = std::move(head);
        if (!allocate_uninitialized(replica.clean_image_patches, {max_tokens, head_config.patch_pixels},
                                    bf16_allocator))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the image scratch");
    }
    if (video_live) {
        masked_patches_config_t head_config;
        head_config.hidden = config.hidden;
        head_config.patch_pixels = tube_scalars(shape.video.tube_frames, shape.video.patch_side, //
                                                shape.video.channels);
        head_config.max_patches = max_tokens;
        head_config.mask_ratio = config.video_mask_ratio;
        head_config.weight = config.video_weight;
        head_config.modality = modality_t::video_k;
        auto [head, make_head_status] = masked_patches_t::make(arena, head_config, numerics);
        if (!make_head_status) return result_t::fail(std::move(make_head_status));
        replica.video = std::move(head);
        if (!allocate_uninitialized(replica.clean_video_patches, {max_tokens, head_config.patch_pixels},
                                    bf16_allocator))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the video scratch");
    }
    if (audio_live) {
        masked_frames_config_t head_config;
        head_config.hidden = config.hidden;
        head_config.chunk_samples = shape.audio.chunk_samples;
        head_config.max_frames = max_tokens;
        head_config.mask_ratio = config.audio_mask_ratio;
        head_config.weight = config.audio_weight;
        auto [head, make_head_status] = masked_frames_t::make(arena, head_config, numerics);
        if (!make_head_status) return result_t::fail(std::move(make_head_status));
        replica.audio = std::move(head);
        if (!allocate_uninitialized(replica.clean_audio, {max_tokens, shape.audio.chunk_samples}, f32_allocator))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the audio scratch");
    }

    if (config.contrasts()) {
        u32_t const segments = shape.max_segments_per_gpu;
        u32_t const groups = fu::max_of(config.contrastive.temperature_groups, 1u);
        u32_t const step_segments = config.max_step_segments_per_gpu();
        u32_t const edges = config.contrastive.max_edges_per_gpu
                                ? config.contrastive.max_edges_per_gpu
                                : relation_edges_capacity(step_segments, shape.max_clique_segments);
        bool allocated = allocate_uninitialized(replica.vertices, {segments, config.hidden}, bf16_allocator) &&
                         allocate_uninitialized(replica.vertices_grad, {segments, config.hidden}, bf16_allocator) &&
                         allocate_uninitialized(replica.temperature_groups, {step_segments},
                                                cuda_arena_allocator<temperature_group_t> {arena}) &&
                         allocate_uninitialized(replica.to_vertex_lengths, {vertices_per_mesh}, u32_allocator);
        if (config.batches_per_step > 1u)
            allocated = allocated &&
                        allocate_uninitialized(replica.step_vertices, {step_segments, config.hidden}, bf16_allocator) &&
                        allocate_uninitialized(replica.step_vertices_grad, {step_segments, config.hidden},
                                               bf16_allocator);
        if (!allocated) return result_t::fail(status_code_t::out_of_memory_k, "No room for the contrastive scratch");
        for (u32_t kept = 1; kept != config.batches_per_step; ++kept) {
            auto [kept_batch, make_kept_status] = multimodal_batch_on_cpu_t::make(cuda_pinned_allocator_t {}, shape);
            if (!make_kept_status) return result_t::fail(std::move(make_kept_status));
            if (st::failed(replica.kept_batches.push_back(std::move(kept_batch))))
                return result_t::fail(status_code_t::out_of_memory_k, "No room for {} kept batches", kept);
        }
        auto [relations, make_relations_status] = contrastive_relations_t::make(arena, step_segments, edges);
        if (!make_relations_status) return result_t::fail(std::move(make_relations_status));
        replica.relations = std::move(relations);
        auto [temperatures, make_temperatures_status] = learnable_temperatures_t::make(
            arena, groups, config.contrastive.inverse_temperature, config.contrastive.bias, adafactor_config_t {},
            "contrastive", stream);
        if (!make_temperatures_status) return result_t::fail(std::move(make_temperatures_status));
        replica.temperatures = std::move(temperatures);
    }
    if (config.late_interacts()) {
        if (!config.contrasts())
            return result_t::fail(status_code_t::invalid_argument_k,
                                  "Late interaction reads the contrastive relations");
        if (!allocate_uninitialized(replica.token_vectors_grad, {max_tokens, config.late_interaction.width},
                                    bf16_allocator))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the late-interaction scratch");
        auto [temperatures, make_temperatures_status] = learnable_temperatures_t::make(
            arena, fu::max_of(config.contrastive.temperature_groups, 1u), config.late_interaction.inverse_temperature,
            config.late_interaction.bias, adafactor_config_t {}, "late_interaction", stream);
        if (!make_temperatures_status) return result_t::fail(std::move(make_temperatures_status));
        replica.token_temperatures = std::move(temperatures);
    }

    // The registration list — tower first, then each live head, identical order on every replica.
    // The tower spells its own weight names; the heads take their instance names here, where the
    // modalities are told apart.
    if (expected_t listed = replica.tower.fill(replica.weights); !listed) return result_t::fail(std::move(listed));
    if (reconstructs || chooses)
        if (expected_t listed = replica.tokens.fill("masked_tokens", replica.weights); !listed)
            return result_t::fail(std::move(listed));
    if (image_live)
        if (expected_t listed = replica.image.fill("masked_image", replica.weights); !listed)
            return result_t::fail(std::move(listed));
    if (video_live)
        if (expected_t listed = replica.video.fill("masked_video", replica.weights); !listed)
            return result_t::fail(std::move(listed));
    if (audio_live)
        if (expected_t listed = replica.audio.fill("masked_audio", replica.weights); !listed)
            return result_t::fail(std::move(listed));
    return result_t {std::move(replica)};
}

expected_t base_replica_t::draw(trainer_config_t const& config, u32_t gpu_index_in_colocated_domain,
                                data_step_t data_step, executor_stream_t& stream) noexcept {
    multimodal_batch_shape_t const& shape = config.batch;
    row_partition_t const partition = partition_rows_(config, gpu_index_in_colocated_domain, data_step);
    grid_factor_t const factor = square_factor_(shape.max_columns_per_row);
    dim3 const row_grid {shape.max_rows_per_gpu, 1u, 1u};
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    std::size_t const max_tokens = static_cast<std::size_t>(shape.max_rows_per_gpu) * shape.max_columns_per_row;

    // The keyed byte grid, then every row's segment descriptor from the drawn partition.
    if (expected_t drawn = launch_kernel(&synthetic_tokens_kernel_, row_grid, block_shape, stream, batch.tokens.span(),
                                         config.seed, data_step, gpu_index_in_colocated_domain);
        !drawn)
        return drawn;
    if (expected_t laid = launch_kernel(&synthetic_segments_kernel_, row_grid, block_shape, stream,
                                        batch.segment_offsets.span(), batch.segment_lengths.span(),
                                        batch.segment_modality.span(), batch.image_shapes.span(),
                                        batch.video_shapes.span(), shape.max_columns_per_row, partition.begins[1],
                                        partition.begins[2], partition.begins[3], factor.patch_rows, factor.patch_cols);
        !laid)
        return laid;
    // Every synthetic segment queries and is queried with no prefix, so late interaction
    // retrieves each segment's own tokens, as the self-edge relations pair them.
    if (CUresult result = cuMemsetD8Async(device_address(batch.segment_side.data()),
                                          static_cast<u8_t>(late_interaction_side_t::query_and_document_k),
                                          batch.segment_side.numel(), native_stream(stream));
        result != CUDA_SUCCESS)
        return cuda_failure(result, "synthetic side fill failed");
    if (expected_t cleared = zero_async(batch.segment_prefix_length.span(), stream); !cleared) return cleared;
    // No synthetic segment is dropped.
    if (expected_t cleared = zero_async(batch.dropped.span(), stream); !cleared) return cleared;
    // No synthetic segment makes a choice.
    if (expected_t padded = pad_choices(batch, stream); !padded) return padded;

    // Each live modality's raw content — filled across the whole tensor, keyed
    // identically every run.
    if (shape.contains(modality_t::image_k)) {
        u32_t const patch_pixels = patch_scalars(shape.image.patch_side, shape.image.channels);
        nk::tensor_span<pixel_t, 2> const raw = batch.images.span().reshape<2>({max_tokens, patch_pixels});
        dim3 const grid {grid_size_for(raw.extent(0) * raw.extent(1)), 1u, 1u};
        if (expected_t filled = launch_kernel(&synthetic_pixels_kernel_, grid, block_shape, stream, raw, config.seed,
                                              data_step, gpu_index_in_colocated_domain, 101u);
            !filled)
            return filled;
    }
    if (shape.contains(modality_t::video_k)) {
        u32_t const patch_pixels = tube_scalars(shape.video.tube_frames, shape.video.patch_side, //
                                                shape.video.channels);
        nk::tensor_span<pixel_t, 2> const raw = batch.videos.span().reshape<2>({max_tokens, patch_pixels});
        dim3 const grid {grid_size_for(raw.extent(0) * raw.extent(1)), 1u, 1u};
        if (expected_t filled = launch_kernel(&synthetic_pixels_kernel_, grid, block_shape, stream, raw, config.seed,
                                              data_step, gpu_index_in_colocated_domain, 202u);
            !filled)
            return filled;
    }
    if (shape.contains(modality_t::audio_k)) {
        f32r2_span_t const raw = batch.audio_samples.span().reshape<2>({max_tokens, shape.audio.chunk_samples});
        dim3 const grid {grid_size_for(raw.extent(0) * raw.extent(1)), 1u, 1u};
        if (expected_t filled = launch_kernel(&synthetic_audio_kernel_, grid, block_shape, stream, raw, config.seed,
                                              data_step, gpu_index_in_colocated_domain, 303u);
            !filled)
            return filled;
    }
    return {};
}

expected_t base_replica_t::prepare(trainer_config_t const& config, data_step_t data_step,
                                   executor_stream_t& stream) noexcept {
    if (clean_tokens.empty()) return {}; // only a run that reconstructs keeps the clean tokens
    multimodal_batch_shape_t const& shape = config.batch;
    bool const image_live = clean_image_patches.data() != nullptr;
    bool const video_live = clean_video_patches.data() != nullptr;
    bool const audio_live = clean_audio.data() != nullptr;
    masking_recipe_t const recipe = masking_recipe_(config);
    tokens_span_t const tokens_flat = batch.tokens.span().flatten<1>();
    std::size_t const max_tokens = tokens_flat.extent(0);

    // The token target and its distortion — clean snapshot first, then the keyed span corruption.
    if (expected_t snapshot = copy_device_to_device<token_id_t>(tokens_flat, clean_tokens.span(), stream); !snapshot)
        return snapshot;
    if (expected_t corrupted = tokens.corrupt(clean_tokens.view(), tokens_flat, token_loss_weights.span(),
                                              batch.segment_offsets.view(), batch.segment_lengths.view(),
                                              batch.segment_modality.view(), batch.segment_choices.view(), recipe,
                                              data_step, stream);
        !corrupted)
        return corrupted;
    if (!image_live && !video_live && !audio_live) return {};

    // The media clean targets — staged from the still-pristine batch, before any raw row is zeroed.
    if (image_live || video_live) {
        bf16r2_span_t const image_target = image_live ? clean_image_patches.span() : bf16r2_span_t {};
        bf16r2_span_t const video_target = video_live ? clean_video_patches.span() : bf16r2_span_t {};
        if (expected_t staged = tower.patchify_media_targets(batch, image_target, video_target, stream); !staged)
            return staged;
    }
    if (audio_live)
        if (expected_t snapshot = copy_device_to_device<f32_t>(batch.audio_samples.span().flatten<1>(),
                                                               clean_audio.span().flatten<1>(), stream);
            !snapshot)
            return snapshot;

    // The media masks and the in-place raw corruption — sampled eagerly so the masks persist into
    // the captured forward region.
    u32r1_view_t const segment_offsets = batch.segment_offsets.view();
    u32r1_view_t const segment_lengths = batch.segment_lengths.view();
    modality_view_t const segment_modality = batch.segment_modality.view();
    if (image_live) {
        if (expected_t sampled = image.sample_mask(recipe, data_step, segment_offsets, segment_lengths,
                                                   segment_modality, stream);
            !sampled)
            return sampled;
        u32_t const patch_pixels = patch_scalars(shape.image.patch_side, shape.image.channels);
        nk::tensor_span<pixel_t, 2> const raw = batch.images.span().reshape<2>({max_tokens, patch_pixels});
        if (expected_t corrupted = image.corrupt_raw(raw, stream); !corrupted) return corrupted;
    }
    if (video_live) {
        if (expected_t sampled = video.sample_mask(recipe, data_step, segment_offsets, segment_lengths,
                                                   segment_modality, stream);
            !sampled)
            return sampled;
        u32_t const patch_pixels = tube_scalars(shape.video.tube_frames, shape.video.patch_side, //
                                                shape.video.channels);
        nk::tensor_span<pixel_t, 2> const raw = batch.videos.span().reshape<2>({max_tokens, patch_pixels});
        if (expected_t corrupted = video.corrupt_raw(raw, stream); !corrupted) return corrupted;
    }
    if (audio_live) {
        if (expected_t sampled = audio.sample_mask(recipe, data_step, segment_offsets, segment_lengths,
                                                   segment_modality, stream);
            !sampled)
            return sampled;
        f32r2_span_t const raw = batch.audio_samples.span().reshape<2>({max_tokens, shape.audio.chunk_samples});
        if (expected_t corrupted = audio.corrupt_raw(raw, stream); !corrupted) return corrupted;
    }
    return {};
}

expected_t base_replica_t::forward_region(trainer_config_t const& config, executor_stream_t& stream) noexcept {
    // A head is live iff its clean target was allocated at make.
    bool const reconstructs = clean_tokens.data() != nullptr, chooses = config.chooses();
    bool const image_live = clean_image_patches.data() != nullptr;
    bool const video_live = clean_video_patches.data() != nullptr;
    bool const audio_live = clean_audio.data() != nullptr;

    if (expected_t packed = tower.pack_weights(stream); !packed) return packed;
    if (reconstructs || chooses)
        if (expected_t packed = tokens.pack_weights(stream); !packed) return packed;
    if (image_live)
        if (expected_t packed = image.pack_weights(stream); !packed) return packed;
    if (video_live)
        if (expected_t packed = video.pack_weights(stream); !packed) return packed;
    if (audio_live)
        if (expected_t packed = audio.pack_weights(stream); !packed) return packed;
    if (expected_t encoded = tower.forward(batch, vertices.span(), stream); !encoded) return encoded;
    if (!reconstructs && !chooses) return {};

    // The shared d(normalized) and the decoder's gradient: the token head overwrites both first, so
    // the reset matters only when it does not run and the others add.
    if (!reconstructs || image_live || video_live || audio_live)
        if (expected_t reset = zero_async(normalized_grad.span(), stream); !reset) return reset;
    if (!reconstructs)
        if (expected_t reset = zero_async(tokens.decoder_gradients(), stream); !reset) return reset;
    if (reconstructs)
        if (expected_t scored = tokens(tower.normalized(), clean_tokens.view(), token_loss_weights.view(),
                                       losses.tokens.span(), normalized_grad.span(), stream);
            !scored)
            return scored;
    if (chooses)
        if (expected_t scored = tokens.choose(tower.normalized(), batch.view(), config.choices, losses.choices.span(),
                                              normalized_grad.span(), stream);
            !scored)
            return scored;
    if (image_live)
        if (expected_t scored = image(tower.normalized(), clean_image_patches.view(), losses.image.span(),
                                      normalized_grad.span(), stream);
            !scored)
            return scored;
    if (video_live)
        if (expected_t scored = video(tower.normalized(), clean_video_patches.view(), losses.video.span(),
                                      normalized_grad.span(), stream);
            !scored)
            return scored;
    if (audio_live)
        if (expected_t scored = audio(tower.normalized(), clean_audio.view(), losses.audio.span(),
                                      normalized_grad.span(), stream);
            !scored)
            return scored;
    return {};
}

expected_t base_replica_t::backward_region(executor_stream_t& stream) noexcept {
    return tower.backward(vertices_grad.view(), normalized_grad.view(), batch, stream, token_vectors_grad.view());
}

expected_t base_replica_t::gather_vertices(u32_t begin, u32_t end, executor_stream_t& stream) noexcept {
    if (step_vertices.empty()) return {};
    expected_t gathered {};
    if (begin == 0u) gathered = zero_async(step_vertices.span(), stream);
    if (gathered)
        gathered = copy_device_to_device(bf16r1_view_t {vertices[nk::range(0u, end - begin), nk::slice].flatten<1>()},
                                         step_vertices[nk::range(begin, end), nk::slice].flatten<1>(), stream);
    return gathered;
}

expected_t base_replica_t::scatter_vertices_grad(u32_t begin, u32_t end, executor_stream_t& stream) noexcept {
    if (step_vertices_grad.empty()) return {};
    expected_t scattered = zero_async(vertices_grad.span(), stream);
    if (scattered)
        scattered = copy_device_to_device(
            bf16r1_view_t {step_vertices_grad[nk::range(begin, end), nk::slice].flatten<1>()},
            vertices_grad[nk::range(0u, end - begin), nk::slice].flatten<1>(), stream);
    return scattered;
}

contrastive_recipe_t base_replica_t::recipe(trainer_config_t const& config) const noexcept {
    contrastive_recipe_t recipe;
    recipe.inverse_temperature = config.contrastive.inverse_temperature;
    recipe.bias = config.contrastive.bias;
    recipe.ambient_repulsion_weight = config.contrastive.ambient_repulsion_weight;
    recipe.inverse_temperature_device = temperatures.inverse_temperatures();
    recipe.bias_device = temperatures.biases();
    recipe.from_vertex_temperature_group = temperature_groups.view();
    return recipe;
}

contrastive_recipe_t base_replica_t::token_recipe(trainer_config_t const& config) const noexcept {
    contrastive_recipe_t recipe;
    recipe.inverse_temperature = config.late_interaction.inverse_temperature;
    recipe.bias = config.late_interaction.bias;
    recipe.ambient_repulsion_weight = config.contrastive.ambient_repulsion_weight;
    recipe.inverse_temperature_device = token_temperatures.inverse_temperatures();
    recipe.bias_device = token_temperatures.biases();
    recipe.from_vertex_temperature_group = temperature_groups.view();
    return recipe;
}
