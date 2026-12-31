/**
 *  @file include/uform/encoder/vram_tower.hpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The encoder tower in one GPU's memory, shared by NVIDIA, AMD and Apple: weights packed by
 *      the products kit it is handed, every step of @c encode_steps queued once on a stream.
 *
 *  The steps NumKong has no kernel for, and the copies weights move with, come from the vendor's
 *  entries kit, @ref unum::uform::encoder::vram_nvidia_entries_kit_t ,
 *  @ref unum::uform::encoder::vram_amd_entries_kit_t or
 *  @ref unum::uform::encoder::vram_apple_entries_kit_t ; nothing here names a vendor or a class.
 *  Every call returns once its steps are queued, and the caller synchronizes the stream before
 *  reading the outputs.
 */
#pragma once

#include <span> // `std::span` — the scratch a call writes, owned by its caller

#include "uform/encoder/tower.hpp"     // `tower_weights_t`, `pack_weights`, `encode_steps`
#include "uform/encoder/vram_kits.hpp" // `an_entries_kit`

namespace unum::uform::encoder {
using namespace unum::uform::utilities;

/** Places a tower's arrays in one device's memory, copying on its stream through the
 *  vendor's entries kit. */
template <an_entries_kit entries_kit_type_>
struct vram_placer {
    using stream_t = typename entries_kit_type_::stream_t;

    /** A device's fused products read their weights paired. */
    static constexpr pack_order_t pack_order_k = pack_order_t::paired_k;

    [[no_unique_address]] nk::policy_allocator<b8_t> allocator {};

    /** The raw handle of @c stream_record , which the packs queue on. */
    nk_stream_t stream = nullptr;
    stream_t* stream_record = nullptr;

    /** Copy @p values into @p target , a fresh array in device memory. */
    template <a_trivially_copyable value_type_>
    [[nodiscard]] expected_t place(std::span<value_type_ const> values, placed_array<value_type_>& target,
                                   sz::string_view_t what) const noexcept {
        target = placed_array<value_type_> {nk::policy_allocator<value_type_> {allocator}};
        if (values.empty()) return {};
        if (st::failed(target.resize(st::assume_uninitialized, values.size())))
            return expected_t::fail(status_code_t::out_of_memory_k, "{} allocation failed ({} bytes)", what,
                                    values.size_bytes());
        return checked(entries_kit_type_::copy(std::as_writable_bytes(std::span<value_type_> {target}),
                                               std::as_bytes(values), *stream_record),
                       what);
    }
};

/** The steps of @c encode_steps over one device's memory, each queued once on its stream through
 *  the kits a GPU class picked and its vendor's entries kit. */
template <a_products_kit products_kit_type_, an_attention_kit attention_kit_type_,
          a_products_kit block_products_kit_type_, an_attention_kit block_attention_kit_type_,
          an_elementwise_kit elementwise_kit_type_, an_entries_kit entries_kit_type_>
    requires std::same_as<typename products_kit_type_::scalar_t, nk_bf16_t> &&
             std::same_as<typename attention_kit_type_::scalar_t, nk_bf16_t> &&
             std::same_as<typename block_products_kit_type_::scalar_t, typename block_attention_kit_type_::scalar_t>
struct vram_steps {
    using products_kit_t = products_kit_type_;
    using attention_kit_t = attention_kit_type_;
    using block_products_kit_t = block_products_kit_type_;
    using block_attention_kit_t = block_attention_kit_type_;
    using elementwise_kit_t = elementwise_kit_type_;
    using entries_kit_t = entries_kit_type_;

    using stream_t = typename entries_kit_t::stream_t;

    /** Whether this tower's blocks run fused products: a block products kit carrying them. */
    static constexpr bool fused_k = a_fused_products_kit<block_products_kit_t>;

    /** The scalar of a block product's inputs, and of the Q|K|V rows its QK-norm writes. */
    using block_scalar_t = typename block_products_kit_t::scalar_t;

    /** The residual a fused product adds: Float32 beside BFloat16 blocks, BFloat16 beside E4M3. */
    using fused_residual_t = std::conditional_t<std::same_as<block_scalar_t, nk_bf16_t>, f32_t, nk_bf16_t>;

    /** The head width the fused QK-norm product tiles. */
    static constexpr std::size_t fused_head_width_k = 128;

    /** The stream record every step queues on; the products, attention and elementwise kits take
     *  its raw handle. */
    stream_t* stream_record = nullptr;

    /** The fused product kernels the tower loaded with its weights. */
    typename entries_kit_t::products_t const* products = nullptr;

    [[nodiscard]] nk_stream_t stream() const noexcept { return entries_kit_t::raw(*stream_record); }

    [[nodiscard]] std::size_t share(std::size_t tasks) noexcept { return fu::max_of<std::size_t>(tasks, 1); }

    template <typename body_type_>
    [[nodiscard]] expected_t split(std::size_t tasks, std::size_t, sz::string_view_t what,
                                   body_type_ const& body) noexcept {
        return checked(body(0, tasks), what);
    }

    [[nodiscard]] expected_t zero(bytes_span_t target) noexcept {
        return checked(entries_kit_t::zero(target, *stream_record), "zeroing");
    }

    [[nodiscard]] expected_t copy(bytes_span_t target, bytes_view_t source) noexcept {
        return checked(entries_kit_t::copy(target, source, *stream_record), "copying");
    }

    [[nodiscard]] expected_t fill_layout(u32r1_view_t lengths, u32r1_span_t packed_offsets,
                                         u32r1_span_t pool_offsets) noexcept {
        return checked(entries_kit_t::fill_layout(lengths, packed_offsets, pool_offsets, *stream_record), "layout");
    }

    [[nodiscard]] expected_t fill_coords(segment_layout_t const& layout, nk::tensor_view<u16_t, 2> image_shapes,
                                         nk::tensor_view<u16_t, 2> video_shapes, u32_t tube_frames, u32_t positions,
                                         i16r2_span_t coords) noexcept {
        return checked(entries_kit_t::fill_coords(layout, image_shapes, video_shapes, tube_frames, positions, coords,
                                                  *stream_record),
                       "coordinates");
    }

    [[nodiscard]] expected_t gather_bytes(segment_layout_t const& layout, nk::tensor_view<token_id_t, 1> tokens,
                                          bf16r2_view_t table, bf16r2_span_t rows) noexcept {
        return checked(entries_kit_t::gather_bytes(layout, tokens, table, rows, *stream_record), "byte gather");
    }

    [[nodiscard]] expected_t stage_patches(segment_layout_t const& layout, modality_t target,
                                           nk::tensor_view<pixel_t, 3> pixels, f32r1_view_t mean,
                                           f32r1_view_t inverse_std, bf16r2_span_t patches) noexcept {
        return checked(entries_kit_t::stage_patches(layout, target, pixels, mean, inverse_std, patches, *stream_record),
                       "patch staging");
    }

    [[nodiscard]] expected_t stage_frames(segment_layout_t const& layout, nk::tensor_view<f32_t, 2> samples,
                                          bf16r2_span_t frames) noexcept {
        return checked(entries_kit_t::stage_frames(layout, samples, frames, *stream_record), "frame staging");
    }

    [[nodiscard]] expected_t mrope(bf16r2_span_t values, u32_t role_offset, u32_t heads, u32_t head_width,
                                   i16r2_view_t coords, rope_grids_t angles) noexcept {
        return checked(entries_kit_t::mrope(values, role_offset, heads, head_width, coords, angles, *stream_record),
                       "M-RoPE");
    }

    template <typename values_type_>
        requires std::same_as<values_type_, f32r2_view_t> || std::same_as<values_type_, bf16r2_view_t>
    [[nodiscard]] expected_t quantize(values_type_ values, e4m3r2_span_t shadow, f32r1_span_t token_scales) noexcept {
        return checked(entries_kit_t::quantize_tokens_e4m3(values, shadow, token_scales, *stream_record),
                       "quantization");
    }

    [[nodiscard]] expected_t rescale(f32r2_view_t products, f32r1_view_t token_scales, f32_t weight_descale,
                                     bf16r2_view_t residual, bf16r2_span_t values) noexcept {
        return checked(
            entries_kit_t::rescale_tokens(products, token_scales, weight_descale, residual, values, *stream_record),
            "rescale");
    }

    /** @c silu(gate) · up of @p a against the paired @c [gate|up] pack @p packed , into
     *  @p silu_up . */
    [[nodiscard]] expected_t swiglu_product(scaled_rows_view<block_scalar_t> a, packed_weight_t const& packed,
                                            bf16r2_span_t silu_up) noexcept
        requires fused_k
    {
        return checked(block_products_kit_t::swiglu_product(*products, a, packed.view(), silu_up, {}, *stream_record),
                       "SwiGLU product");
    }

    /** @c a · Bᵀ plus @p residual into @p output , Float32 for BFloat16 blocks and BFloat16 for
     *  E4M3 ones. */
    template <std::same_as<fused_residual_t> residual_type_>
    [[nodiscard]] expected_t residual_product(scaled_rows_view<block_scalar_t> a, packed_weight_t const& packed,
                                              nk::tensor_view<residual_type_, 2> residual,
                                              nk::tensor_span<residual_type_, 2> output) noexcept
        requires fused_k
    {
        return checked(
            block_products_kit_t::residual_product(*products, a, packed.view(), residual, output, *stream_record),
            "residual product");
    }

    /** The Q|K|V product into @p qkv over the paired pack @p packed , every Q and K head
     *  RMS-normalized and turned by M-RoPE; the kernels tile whole 128-wide heads, the only width
     *  @ref vram_tower::make lets a fused tower load. */
    [[nodiscard]] expected_t qk_norm_rope_product(scaled_rows_view<block_scalar_t> a, packed_weight_t const& packed,
                                                  rope_grids_t angles, i16r2_view_t coords, std::size_t, f32_t epsilon,
                                                  nk::tensor_span<block_scalar_t, 2> qkv) noexcept
        requires fused_k
    {
        return checked(
            block_products_kit_t::qk_norm_rope_product(*products, a, packed.view(), angles.temporal, angles.height,
                                                       angles.width, coords, epsilon, qkv, {}, *stream_record),
            "QK-norm product");
    }
};

/** The forward-only encoder on one GPU, its entries, pool and heads on the BFloat16 products and
 *  attention kits it is handed, its blocks on the block precision's, its element-wise steps on
 *  @p elementwise_kit_type_ , its own steps from its vendor's entries kit, and its load's host
 *  staging through @p staging_kit_type_ , the element-wise kit of its unit's CPU class. */
template <a_products_kit products_kit_type_, an_attention_kit attention_kit_type_,
          a_products_kit block_products_kit_type_, an_attention_kit block_attention_kit_type_,
          an_elementwise_kit elementwise_kit_type_, an_entries_kit entries_kit_type_,
          a_host_elementwise_kit staging_kit_type_>
    requires std::same_as<typename products_kit_type_::scalar_t, nk_bf16_t> &&
             std::same_as<typename attention_kit_type_::scalar_t, nk_bf16_t> &&
             std::same_as<typename block_products_kit_type_::scalar_t, typename block_attention_kit_type_::scalar_t>
struct vram_tower {
    using steps_t = vram_steps<products_kit_type_, attention_kit_type_, block_products_kit_type_,
                               block_attention_kit_type_, elementwise_kit_type_, entries_kit_type_>;

    /**
     *  @brief Pack every weight of @p checkpoint on @p stream into memory @p policy allocates, the
     *      block products in the scalar of @p block_products_kit_type_ , and return once every copy
     *      into them landed, on success or failure.
     *
     *  So neither a freed partial tower nor a finished one awaits @p stream ; the tower frees on
     *  its device with no stream, so it may outlive @p stream .
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k A tensor is missing or misshapen.
     *  - @c status_code_t::device_k The device failed the copies.
     */
    [[nodiscard]] static expected<vram_tower> make(checkpoint_to_load_t const& checkpoint, geometry_t const& geometry,
                                                   nk_allocator_t policy,
                                                   typename entries_kit_type_::stream_t& stream) noexcept {
        if constexpr (steps_t::fused_k)
            if (geometry.head_width != steps_t::fused_head_width_k)
                return expected<vram_tower>::fail(status_code_t::unsupported_k,
                                                  "fused device products tile {}-wide heads, not {}",
                                                  steps_t::fused_head_width_k, geometry.head_width);
        // The weights allocate and free on no stream, outliving the one their packs queue on
        vram_placer<entries_kit_type_> const placer {nk::policy_allocator<b8_t> {policy, nullptr},
                                                     entries_kit_type_::raw(stream), &stream};
        auto [weights, status] = pack_weights<products_kit_type_, block_products_kit_type_, staging_kit_type_>(
            checkpoint, geometry, placer);
        // The copies queued into the weights land before any path frees them or hands them out
        status_t const landed = stream.wait();
        if (!status) return expected<vram_tower>::fail(std::move(status));
        if (landed.failed()) return expected<vram_tower>::fail(landed.code, landed.note);
        vram_tower tower;
        tower.weights_ = std::move(weights);
        if constexpr (steps_t::fused_k)
            if (nk_status_t const loaded = block_products_kit_type_::load_products(tower.products_, stream);
                loaded != nk_success_k)
                return expected<vram_tower>::fail(tower_status_of(loaded), "fused product kernels failed to load: {}",
                                                  nk_status_name(loaded));
        return expected<vram_tower> {std::move(tower)};
    }

    /** The scratch bytes one call over @p tokens live tokens in @p segments items needs. */
    [[nodiscard]] expected<std::size_t> scratch_bytes(std::size_t tokens, std::size_t segments) const noexcept {
        return scratch_bytes_of<attention_kit_type_, block_attention_kit_type_>(weights_, tokens, segments);
    }

    /**
     *  @brief Encode @p batch on @p stream and return once every step is queued.
     *
     *  The batch's tokens, pixels, samples and shapes sit in memory the device addresses, and its
     *  segment offsets, lengths and modalities in memory both the host and the device address, as
     *  the host sizes the call from them. The scratch and @p outputs are device memory.
     */
    [[nodiscard]] expected_t encode(multimodal_batch_view_t batch, outputs_t outputs, bytes_span_t scratch,
                                    typename entries_kit_type_::stream_t& stream) const noexcept {
        steps_t steps {&stream, &products_};
        return encode_steps(steps, weights_, batch, outputs, scratch);
    }

    [[nodiscard]] tower_weights_t const& weights() const noexcept { return weights_; }

  private:
    tower_weights_t weights_ {};
    typename entries_kit_type_::products_t products_ {};
};

} // namespace unum::uform::encoder
