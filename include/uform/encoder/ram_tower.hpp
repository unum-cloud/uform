/**
 *  @file include/uform/encoder/ram_tower.hpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The encoder tower in host memory: weights packed by the products kit it is handed, every
 *      step of @c encode_steps split across a thread pool.
 *
 *  Products run in 64-row tiles, attention in equal task windows, element-wise steps in row
 *  slices, and the host entries of @ref ram_kits.hpp one row or one segment per task, each in its
 *  thread's Float32 row of the call's scratch. The tower names no class and no capability: the
 *  class unit instantiating it hands it its kits and its atomic reference.
 */
#pragma once

#include <cstring> // `std::memcpy`, `std::memset`

#include <concepts> // `std::convertible_to`
#include <span>     // `std::span` — the scratch a call writes, owned by its caller

#include "uform/encoder/ram_kits.hpp"     // the host entries
#include "uform/encoder/tower.hpp"        // `tower_weights_t`, `pack_weights`, `encode_steps`
#include "uform/utilities/ram_device.hpp" // `status_from_`, `fu::dispatched_status`

namespace unum::uform::encoder {

/** The Float32 rows the host entries work in, reserved in a call's scratch
 *  before its activations. */
struct entries_rows_t {

    /** @b [threads,width] each thread's row, as wide as the widest row an entry widens. */
    f32r2_span_t workers {};

    /** @b [threads·product_tile_rows_k,width] each thread's strip of Float32 sums, as wide as the
     *  widest block product, which a fused product finishes before it moves on. */
    f32r2_span_t tiles {};

    /** @b [2·patch_scalars] the gain and bias rows of @c fill_patch_affine , refilled
     *  per staged modality. */
    f32r1_span_t affine {};
};

/** Reserve the entries rows of @p threads threads for a tower of @p geometry behind @p cursor :
 *  each as wide as the widest block product, which also holds M-RoPE's angle, cosine and sine rows
 *  and a widened head behind them, or the widest patch. */
[[nodiscard]] inline static entries_rows_t reserve_entries(scratch_cursor_t& cursor, geometry_t const& geometry,
                                                           std::size_t threads) noexcept {
    std::size_t const patch = patch_scalars(geometry);
    std::size_t const products = fu::max_of<std::size_t>(3 * geometry.hidden, 2 * geometry.ffn());
    f32r2_span_t const workers = cursor.take<f32_t>(threads, fu::max_of<std::size_t>(products, patch));
    f32r2_span_t const tiles = cursor.take<f32_t>(threads * product_tile_rows_k, products);
    return {workers, tiles, cursor.take<f32_t>(2 * patch)};
}

/** Places a tower's arrays in NumKong's aligned heap, copying with @c memcpy . */
struct ram_placer_t {

    /** Host products read their weights in checkpoint order. */
    static constexpr pack_order_t pack_order_k = pack_order_t::checkpoint_k;

    [[no_unique_address]] nk::allocator<b8_t> allocator {};
    nk_stream_t stream = nullptr;

    /** Copy @p values into @p target , a fresh array in host memory. */
    template <typename value_type_>
    [[nodiscard]] expected_t place(std::span<value_type_ const> values, placed_array<value_type_>& target,
                                   sz::string_view_t what) const noexcept {
        target = placed_array<value_type_> {nk::allocator<value_type_> {allocator}};
        if (values.empty()) return {};
        if (st::failed(target.resize(st::assume_uninitialized, values.size())))
            return expected_t::fail(util::status_code_t::out_of_memory_k, "{} allocation failed ({} bytes)", what,
                                    values.size_bytes());
        std::memcpy(target.data(), values.data(), values.size_bytes());
        return {};
    }
};

/** The thread a pool runs a task on, by its index in the pool and that of its compute domain. */
template <typename thread_type_>
concept a_placed_thread = requires(thread_type_ const& at) {
    { at.thread } -> std::convertible_to<std::size_t>;
    { at.compute_domain } -> std::convertible_to<std::size_t>;
};

/** The steps of @c encode_steps over host memory, split across the threads of a @p pool_type_ ,
 *  through the kits a CPU class picked; a step's first failure latches through
 *  @p atomic_ref_template_ . The host entries are @c inline @c static templates over the
 *  element-wise kit, so no two class units share a copy. */
template <a_products_kit products_kit_type_, an_attention_kit attention_kit_type_,
          a_products_kit block_products_kit_type_, an_attention_kit block_attention_kit_type_,
          a_host_elementwise_kit elementwise_kit_type_, template <typename> class atomic_ref_template_,
          typename pool_type_>
    requires std::same_as<typename products_kit_type_::scalar_t, nk_bf16_t> &&
             std::same_as<typename attention_kit_type_::scalar_t, nk_bf16_t> &&
             std::same_as<typename block_products_kit_type_::scalar_t, typename block_attention_kit_type_::scalar_t>
struct ram_steps {
    using products_kit_t = products_kit_type_;
    using attention_kit_t = attention_kit_type_;
    using block_products_kit_t = block_products_kit_type_;
    using block_attention_kit_t = block_attention_kit_type_;
    using elementwise_kit_t = elementwise_kit_type_;

    pool_type_& pool;
    entries_rows_t rows;

    /** @ref ram_placement_t::near_copies of the tower. */
    std::span<u32_t const> near_copies {};

    [[nodiscard]] nk_stream_t stream() const noexcept { return nullptr; }

    /** The tile that gives every thread one equal share of @p tasks . */
    [[nodiscard]] std::size_t share(std::size_t tasks) noexcept {
        return fu::max_of<std::size_t>(util::divide_round_up(tasks, fu::max_of<std::size_t>(pool.threads_count(), 1)),
                                       1);
    }

    /** Run @p body once per task of @p tasks , each with its thread's row of
     *  @ref entries_rows_t::workers , reporting the first NumKong failure. */
    template <typename body_type_>
    [[nodiscard]] expected_t each(std::size_t tasks, sz::string_view_t what, body_type_ const& body) noexcept {
        std::size_t const width = rows.workers.extent(1);
        nk_status_t failure = nk_success_k;
        fu::status_t const status = fu::dispatched_status(
            pool.for_n(tasks, [&](std::size_t task, std::size_t thread) noexcept {
                nk_status_t const step = body(task, f32r1_span_t {rows.workers.row(thread).data(), width});
                if (step != nk_success_k)
                    atomic_ref_template_<nk_status_t> {failure}.store(step, std::memory_order_relaxed);
            }));
        if (expected_t refused = dispatched(status, what); !refused) return refused;
        return checked(failure, what); // `for_n` joined every worker
    }

    /** Run @p body over @p tasks in tiles of @p tile on every thread, reporting the
     *  first NumKong failure. */
    template <typename body_type_>
    [[nodiscard]] expected_t split(std::size_t tasks, std::size_t tile, sz::string_view_t what,
                                   body_type_ const& body) noexcept {
        return each(util::divide_round_up(tasks, tile), what, [&](std::size_t index, f32r1_span_t) noexcept {
            std::size_t const first = index * tile;
            return body(first, fu::min_of(tile, tasks - first));
        });
    }

    /** Run @p body over @p tasks rows in strips of up to @ref product_tile_rows_k , each with its
     *  first row, its rows, its thread's strip of @ref entries_rows_t::tiles , its thread's row of
     *  @ref entries_rows_t::workers and the copy of the block products nearest its thread,
     *  reporting the first NumKong failure. */
    template <typename body_type_>
    [[nodiscard]] expected_t tiles(std::size_t tasks, sz::string_view_t what, body_type_ const& body) noexcept {
        std::size_t const tile = fu::min_of<std::size_t>(product_tile_rows_k, share(tasks));
        std::size_t const width = rows.tiles.extent(1), workers_width = rows.workers.extent(1);
        nk_status_t failure = nk_success_k;
        fu::status_t const status = fu::dispatched_status(
            pool.for_n(util::divide_round_up(tasks, tile), [&](std::size_t index, a_placed_thread auto at) noexcept {
                std::size_t const first = index * tile;
                f32r2_span_t const strip {rows.tiles.row(at.thread * product_tile_rows_k).data(), product_tile_rows_k,
                                          width};
                f32r1_span_t const wide {rows.workers.row(at.thread).data(), workers_width};
                std::size_t const copy = at.compute_domain < near_copies.size() ? near_copies[at.compute_domain] : 0;
                nk_status_t const step = body(first, fu::min_of(tile, tasks - first), strip, wide, copy);
                if (step != nk_success_k)
                    atomic_ref_template_<nk_status_t> {failure}.store(step, std::memory_order_relaxed);
            }));
        if (expected_t refused = dispatched(status, what); !refused) return refused;
        return checked(failure, what);
    }

    /** @c silu(gate) · up of @p a against the @c [gate|up] pack @p packed into @p silu_up . */
    [[nodiscard]] expected_t swiglu_product(scaled_rows_view<typename block_products_kit_type_::scalar_t> a,
                                            packed_weight_t const& packed, bf16r2_span_t silu_up) noexcept {
        return tiles(
            a.values.extent(0), "SwiGLU product",
            [&](std::size_t first, std::size_t count, f32r2_span_t tile, f32r1_span_t, std::size_t copy) noexcept {
                return swiglu_product_tile<block_products_kit_type_, elementwise_kit_type_>(a, packed.view(copy), first,
                                                                                            count, tile, silu_up);
            });
    }

    /** @c a · Bᵀ plus @p residual into @p output , Float32 for BFloat16 blocks and BFloat16 for
     *  E4M3 ones. */
    template <typename residual_type_>
    [[nodiscard]] expected_t residual_product(scaled_rows_view<typename block_products_kit_type_::scalar_t> a,
                                              packed_weight_t const& packed,
                                              nk::tensor_view<residual_type_, 2> residual,
                                              nk::tensor_span<residual_type_, 2> output) noexcept {
        return tiles(
            a.values.extent(0), "residual product",
            [&](std::size_t first, std::size_t count, f32r2_span_t tile, f32r1_span_t wide, std::size_t copy) noexcept {
                return residual_product_tile<block_products_kit_type_, elementwise_kit_type_>(
                    a, packed.view(copy), first, count, tile, residual, output, wide);
            });
    }

    /** The Q|K|V product into @p qkv , every Q and K head RMS-normalized and turned by M-RoPE, in
     *  BFloat16 for BFloat16 blocks and E4M3 for E4M3 ones. */
    [[nodiscard]] expected_t qk_norm_rope_product(
        scaled_rows_view<typename block_products_kit_type_::scalar_t> a, packed_weight_t const& packed,
        rope_grids_t angles, i16r2_view_t coords, std::size_t head_width, f32_t epsilon,
        nk::tensor_span<typename block_products_kit_type_::scalar_t, 2> qkv) noexcept {
        return tiles(
            a.values.extent(0), "QK-norm product",
            [&](std::size_t first, std::size_t count, f32r2_span_t tile, f32r1_span_t wide, std::size_t copy) noexcept {
                return qk_norm_rope_product_tile<block_products_kit_type_, elementwise_kit_type_>(
                    a, packed.view(copy), first, count, tile, angles, coords, head_width, epsilon, qkv, wide);
            });
    }

    [[nodiscard]] expected_t zero(util::bytes_span_t target) noexcept {
        std::memset(target.data(), 0, target.size());
        return {};
    }

    [[nodiscard]] expected_t copy(util::bytes_span_t target, util::bytes_view_t source) noexcept {
        std::memcpy(target.data(), source.data(), source.size());
        return {};
    }

    [[nodiscard]] expected_t fill_layout(u32r1_view_t lengths, u32r1_span_t packed_offsets,
                                         u32r1_span_t pool_offsets) noexcept {
        std::size_t const segments = lengths.extent(0);
        packed_offsets[0] = 0;
        for (std::size_t segment = 0; segment != segments; ++segment) {
            packed_offsets[segment + 1] = packed_offsets[segment] + lengths[segment];
            pool_offsets[segment] = static_cast<u32_t>(segment);
        }
        pool_offsets[segments] = static_cast<u32_t>(segments);
        return {};
    }

    /** The host @c mrope clamps each coordinate itself, so @p positions goes unused. */
    [[nodiscard]] expected_t fill_coords(segment_layout_t const& layout, nk::tensor_view<u16_t, 2> image_shapes,
                                         nk::tensor_view<u16_t, 2> video_shapes, u32_t tube_frames, u32_t,
                                         i16r2_span_t coords) noexcept {
        return dispatched(encoder::fill_coords(layout, image_shapes, video_shapes, tube_frames, coords, pool),
                          "coordinate fill");
    }

    [[nodiscard]] expected_t gather_bytes(segment_layout_t const& layout, nk::tensor_view<token_id_t, 1> tokens,
                                          bf16r2_view_t table, bf16r2_span_t rows) noexcept {
        return dispatched(encoder::gather_bytes(layout, tokens, table, rows, pool), "byte gather");
    }

    /** @p status of a pool dispatch for step @p what , a failure naming the step. */
    [[nodiscard]] static expected_t dispatched(fu::status_t status, sz::string_view_t what) noexcept {
        if (!fu::failed(status)) return {};
        return expected_t::fail(util::status_from_(status), "{} dispatch was refused by the pool", what);
    }

    [[nodiscard]] expected_t stage_patches(segment_layout_t const& layout, modality_t target,
                                           nk::tensor_view<pixel_t, 3> pixels, f32r1_view_t mean,
                                           f32r1_view_t inverse_std, bf16r2_span_t patches) noexcept {
        f32r2_span_t const affine {rows.affine.data(), 2, pixels.extent(1) * pixels.extent(2)};
        fill_patch_affine(mean, inverse_std, affine);
        return each(layout.lengths.extent(0), "patch staging", [&](std::size_t segment, f32r1_span_t wide) noexcept {
            return encoder::stage_patches<elementwise_kit_t>(layout, segment, target, pixels, affine, wide, patches);
        });
    }

    [[nodiscard]] expected_t stage_frames(segment_layout_t const& layout, nk::tensor_view<f32_t, 2> samples,
                                          bf16r2_span_t frames) noexcept {
        return each(layout.lengths.extent(0), "frame staging", [&](std::size_t segment, f32r1_span_t) noexcept {
            return encoder::stage_frames<elementwise_kit_t>(layout, segment, samples, frames);
        });
    }

    [[nodiscard]] expected_t mrope(bf16r2_span_t values, u32_t role_offset, u32_t heads, u32_t head_width,
                                   i16r2_view_t coords, rope_grids_t angles) noexcept {
        return each(values.extent(0), "M-RoPE", [&](std::size_t row, f32r1_span_t wide) noexcept {
            return encoder::mrope<elementwise_kit_t>(values, row, role_offset, heads, head_width, coords, angles, wide);
        });
    }

    template <typename values_type_>
    [[nodiscard]] expected_t quantize(values_type_ values, e4m3r2_span_t shadow, f32r1_span_t token_scales) noexcept {
        return each(values.extent(0), "quantization", [&](std::size_t row, f32r1_span_t wide) noexcept {
            return encoder::quantize_tokens_e4m3<elementwise_kit_t>(values, row, shadow, token_scales, wide);
        });
    }

    [[nodiscard]] expected_t rescale(f32r2_view_t products, f32r1_view_t token_scales, f32_t weight_descale,
                                     bf16r2_view_t residual, bf16r2_span_t values) noexcept {
        return each(values.extent(0), "rescale", [&](std::size_t row, f32r1_span_t wide) noexcept {
            return encoder::rescale_tokens<elementwise_kit_t>(products, row, token_scales, weight_descale, residual,
                                                              values, wide);
        });
    }
};

/** The forward-only encoder on host memory, its entries, pool and heads on the BFloat16 products
 *  and attention kits it is handed, its blocks on the block precision's, its element-wise steps on
 *  @p elementwise_kit_type_ , and its shared words through @p atomic_ref_template_ . */
template <a_products_kit products_kit_type_, an_attention_kit attention_kit_type_,
          a_products_kit block_products_kit_type_, an_attention_kit block_attention_kit_type_,
          a_host_elementwise_kit elementwise_kit_type_, template <typename> class atomic_ref_template_>
    requires std::same_as<typename products_kit_type_::scalar_t, nk_bf16_t> &&
             std::same_as<typename attention_kit_type_::scalar_t, nk_bf16_t> &&
             std::same_as<typename block_products_kit_type_::scalar_t, typename block_attention_kit_type_::scalar_t>
struct ram_tower {

    /** The steps one call runs on the threads of a @p pool_type_ . */
    template <typename pool_type_>
    using steps = ram_steps<products_kit_type_, attention_kit_type_, block_products_kit_type_,
                            block_attention_kit_type_, elementwise_kit_type_, atomic_ref_template_, pool_type_>;

    /**
     *  @brief Pack every weight of @p checkpoint where @p placement names, the block products in
     *      the scalar of @p block_products_kit_type_ and copied onto each domain past the first.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k A tensor is missing or misshapen.
     */
    [[nodiscard]] static expected<ram_tower> make(util::checkpoint_to_load_t const& checkpoint,
                                                  geometry_t const& geometry, ram_placement_t placement) noexcept {
        std::span<fu_memory_domain_id_t const> const domains {placement.memory_domains};
        nk_allocator_t policy {};
        if (nk_status_t const status = nk_allocator_init_heap(&policy, nk_default_alignment_k); status != nk_success_k)
            return expected<ram_tower>::fail(tower_status_of(status), "tower memory setup failed: {}",
                                             nk_status_name(status));
        if (!domains.empty()) policy = util::memory_domain_policy(domains.front());
        ram_placer_t const placer {nk::allocator<b8_t> {policy, nullptr}, nullptr};
        auto [weights, pack_status] = pack_weights<products_kit_type_, block_products_kit_type_, elementwise_kit_type_>(
            checkpoint, geometry, placer);
        if (!pack_status) return expected<ram_tower>::fail(std::move(pack_status));
        for (std::size_t index = 1; index < domains.size(); ++index)
            if (expected_t copied = copy_products(weights, util::memory_domain_policy(domains[index])); !copied)
                return expected<ram_tower>::fail(std::move(copied));
        ram_tower tower;
        tower.weights_ = std::move(weights);
        tower.near_copies_ = std::move(placement.near_copies);
        return expected<ram_tower> {std::move(tower)};
    }

    /** The scratch bytes one call over @p tokens live tokens in @p segments items needs on
     *  @p threads threads: their entries rows, then the activations. */
    [[nodiscard]] expected<std::size_t> scratch_bytes(std::size_t tokens, std::size_t segments,
                                                      std::size_t threads) const noexcept {
        scratch_cursor_t measure;
        [[maybe_unused]] entries_rows_t const unplaced = reserve_entries(measure, weights_.geometry, threads);
        auto [activations, status] = scratch_bytes_of<attention_kit_type_, block_attention_kit_type_>(weights_, tokens,
                                                                                                      segments);
        if (!status) return expected<std::size_t>::fail(std::move(status));
        return expected<std::size_t> {measure.used + activations};
    }

    /** Encode @p batch in host memory on @p pool 's threads. */
    template <typename pool_type_>
    [[nodiscard]] expected_t encode(multimodal_batch_view_t batch, outputs_t outputs, bytes_span_t scratch,
                                    pool_type_& pool) const noexcept {
        scratch_cursor_t cursor {scratch};
        steps<pool_type_> pooled {pool, reserve_entries(cursor, weights_.geometry, pool.threads_count()),
                                  std::span<u32_t const> {near_copies_}};
        if (scratch.size() < cursor.used)
            return expected_t::fail(util::status_code_t::out_of_memory_k,
                                    "the scratch holds {} bytes, the entries need {}", scratch.size(), cursor.used);
        return encode_steps(pooled, weights_, batch, outputs, scratch.subspan(cursor.used));
    }

    [[nodiscard]] tower_weights_t const& weights() const noexcept { return weights_; }

  private:
    /** Appends a copy of every block product of @p weights in memory @p policy allocates. */
    [[nodiscard]] static expected_t copy_products(tower_weights_t& weights, nk_allocator_t policy) noexcept {
        for (block_weights_t& block : weights.blocks)
            for (packed_weight_t& product : block.products) {
                packed_bytes_t copy {nk::allocator<b8_t> {policy, nullptr}};
                if (st::failed(copy.resize(st::assume_uninitialized, product.bytes.size())))
                    return expected_t::fail(util::status_code_t::out_of_memory_k,
                                            "pack copy allocation failed ({} bytes)", product.bytes.size());
                std::memcpy(copy.data(), product.bytes.data(), copy.size());
                if (st::failed(product.copies.push_back(std::move(copy))))
                    return expected_t::fail(util::status_code_t::out_of_memory_k,
                                            "The pack copies could not be listed");
            }
        return {};
    }

    tower_weights_t weights_ {};
    st::basic_vector<u32_t> near_copies_ {};
};

} // namespace unum::uform::encoder
