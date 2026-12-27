/**
 *  @file include/uform/encoder/entries.hpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief What the tower steps NumKong has no kernel for share across residencies: the packed
 *      layout of a batch, the rotary angle grids, and the E4M3 scaling constants.
 *
 *  The steps themselves are the host entries of @ref ram_kits.hpp and the vendor entries kits of
 *  @ref vram_kits.hpp . Each mirrors one NVIDIA kernel of the training tower element for element,
 *  so a checkpoint encodes the same on every residency:
 *
 *  @verbatim
 *  gather_bytes          tower_text_entry_kernel_
 *  stage_patches         tower_normalize_segment_kernel_
 *  stage_frames          tower_audio_segment_kernel_
 *  fill_coords           fill_coords_kernel_
 *  mrope                 transformer_rope_kernel_ and transformer_rope_angle_
 *  quantize_tokens_e4m3  transformer_token_quantize_kernel_
 *  rescale_tokens        transformer_token_rescale_kernel_
 *  @endverbatim
 *
 *  The batch grid keeps an item's cells at its segment offset; the tower runs on @b packed rows
 *  instead, every segment's live cells back to back, so the zero cells of short items cost nothing.
 *  @ref unum::uform::encoder::segment_layout_t maps one onto the other, and each step reads the
 *  grid and writes the packed rows.
 */
#pragma once

#include <concepts>    // `std::same_as`, `std::convertible_to`
#include <span>        // `std::span` — the angles a tower copies
#include <type_traits> // `std::conditional_t`, `std::type_identity`, `std::is_same_v`

#include <numkong/capabilities.h> // `nk_capability_t`, `nk_stream_t`
#include <numkong/types.h>        // `nk_bf16_t`, `nk_e4m3_t`

#include "uform/encoder/multimodal_batch.hpp" // `modality_t`, the shape views
#include "uform/encoder/tower_kernels.cuh"    // `e4m3_range_k`, `e4m3_descale_floor_k`
#include "uform/utilities/types.hpp"          // the scalar aliases and the rank-tagged views, `st::basic_vector`

namespace unum::uform::encoder {

namespace nk = ashvardanian::numkong;
namespace st = ashvardanian::smashtable;

using util::expected;
using util::f32_t;
using util::i16_t;
using util::pixel_t;
using util::token_id_t;
using util::u16_t;
using util::u32_t;
using util::u64_t;
using util::u8_t;

using util::b8r1_view_t;
using util::f32r1_span_t;
using util::f32r1_view_t;
using util::f32r2_span_t;
using util::f32r2_view_t;
using util::i16r2_span_t;
using util::i16r2_view_t;
using util::u32r1_span_t;
using util::u32r1_view_t;

/** BFloat16 and E4M3 views and spans into memory owned elsewhere, in NumKong's vendor-neutral
 *  scalars. */
using bf16r1_view_t = nk::tensor_view<nk_bf16_t, 1>;
using bf16r1_span_t = nk::tensor_span<nk_bf16_t, 1>;
using bf16r2_view_t = nk::tensor_view<nk_bf16_t, 2>;
using bf16r2_span_t = nk::tensor_span<nk_bf16_t, 2>;
using e4m3r1_span_t = nk::tensor_span<nk_e4m3_t, 1>;
using e4m3r2_view_t = nk::tensor_view<nk_e4m3_t, 2>;
using e4m3r2_span_t = nk::tensor_span<nk_e4m3_t, 2>;

/** What each item of a choice offers, and at which scale: item @c i the bytes
 *  @c [offsets[i],offsets[i+1]) of its call's, whose probabilities land at the same places. */
struct offered_choices_t {
    nk::tensor_view<std::size_t, 1> offsets {};
    nk::tensor_view<u8_t, 1> bytes {};
    f32r1_view_t inverse_temperatures {};
};

/** Where every segment's live cells sit in the batch grid, and where they land in
 *  the packed rows. */
struct segment_layout_t {

    /** @b [segments] the first grid cell of each segment, the batch's own @c segment_offsets . */
    u32r1_view_t grid_offsets {};

    /** @b [segments] live cells per segment, zero for PAD. */
    u32r1_view_t lengths {};

    /** @b [segments+1] the first packed row of each segment, prefix sums of @ref lengths . */
    u32r1_view_t packed_offsets {};

    /** @b [segments] each segment's modality. */
    nk::tensor_view<modality_t, 1> modality {};
};

/** The three rotary angle grids @b [positions,pairs] one call reads, temporal first,
 *  in any memory. */
struct rope_grids_t {
    f32r2_view_t temporal {}, height {}, width {};
};

/** The three rotary angle grids, @c angle[position,pair]=position · base^(−2 · pair/denominator) ,
 *  temporal pairs first; the temporal denominator is the whole head width, so text coordinates
 *  match 1-D RoPE. */
struct rope_angles_t {

    /** Fill the grids for @p positions positions of each axis, @p temporal / @p height /
     *  @p width channels. */
    [[nodiscard]] static expected<rope_angles_t> make(u32_t positions, u32_t temporal, u32_t height, u32_t width,
                                                      f32_t base) noexcept;

    /** Every angle, the three grids back to back, for a copy into the memory a tower runs from. */
    [[nodiscard]] std::span<f32_t const> scalars() const noexcept { return angles_; }

    /** The three grids over @p copy , a copy of @ref scalars in any memory. */
    [[nodiscard]] rope_grids_t grids(f32_t const* copy) const noexcept {
        std::size_t const temporal = static_cast<std::size_t>(positions_) * pairs_[0];
        std::size_t const height = static_cast<std::size_t>(positions_) * pairs_[1];
        return {{copy, positions_, pairs_[0]},
                {copy + temporal, positions_, pairs_[1]},
                {copy + temporal + height, positions_, pairs_[2]}};
    }

  private:
    st::basic_vector<f32_t> angles_ {};
    u32_t positions_ = 0;
    u32_t pairs_[3] = {};
};

/** Threads per block of every vendor kernel, a power of two the quantize reduction halves. */
inline constexpr unsigned entries_block_threads_k = 256;

/** Most blocks a grid-stride entries kernel launches on any vendor; NVIDIA's training kernels
 *  cap at @c kernel_grid_cap_k instead. */
inline constexpr std::size_t entries_grid_blocks_max_k = 1024;

/** The rung a build leaves out, and the pick of a ladder whose hardware mask holds none of its
 *  rungs: no capability, so @ref highest_kit passes over it and no tower runs it. */
struct uncompiled_kit_t {
    static constexpr nk_capability_t capability_k = 0;
};

/** A rung of a kit ladder, @ref uncompiled_kit_t included: it names the capabilities it needs. */
template <typename kit_type_>
concept a_ladder_rung = requires {
    { kit_type_::capability_k } -> std::convertible_to<nk_capability_t>;
};

/** The first of @p kits_ whose every capability bit @p caps_ holds and whose kernels this build
 *  compiled, else @p floor_ . Reading order is the priority order. */
template <nk_capability_t caps_, a_ladder_rung floor_, a_ladder_rung... kits_>
struct highest_kit {
    using type = floor_;
};

template <nk_capability_t caps_, a_ladder_rung floor_, a_ladder_rung head_, a_ladder_rung... tail_>
struct highest_kit<caps_, floor_, head_, tail_...> {
    using type = std::conditional_t<head_::capability_k != 0 && (caps_ & head_::capability_k) == head_::capability_k,
                                    head_, typename highest_kit<caps_, floor_, tail_...>::type>;
};

/** The floor of a products or attention ladder: @p serial_kit_ on the serial class's mask alone,
 *  so no hardware class runs a @c _serial kernel in place of a missing rung. */
template <nk_capability_t caps_, a_ladder_rung serial_kit_>
using serial_floor = std::conditional_t<caps_ == nk_cap_serial_k, serial_kit_, uncompiled_kit_t>;

/** The scalars NumKong's packed products and attention multiply. */
template <typename scalar_>
concept a_product_scalar = std::same_as<scalar_, nk_bf16_t> || std::same_as<scalar_, nk_e4m3_t>;

/** The scalars whose values carry their own range, so they travel with no scale, as residual
 *  streams do. */
template <typename scalar_>
concept an_unscaled_scalar = std::same_as<scalar_, nk_f32_t> || std::same_as<scalar_, nk_bf16_t>;

/** A kit of packed products: NumKong's pack size, pack and multiply for one scalar. */
template <typename kit_type_>
concept a_products_kit = requires {
    typename kit_type_::scalar_t;
    kit_type_::pack_size;
    kit_type_::pack;
    kit_type_::multiply;
};

/** A kit of packed attention: NumKong's pack size, pack and attend for one scalar. */
template <typename kit_type_>
concept an_attention_kit = requires {
    typename kit_type_::scalar_t;
    kit_type_::pack_size;
    kit_type_::pack;
    kit_type_::attend;
};

/** The element-wise kernels a device tower's steps call. */
template <typename kit_type_>
concept an_elementwise_kit = requires {
    kit_type_::cast;
    kit_type_::sum_f32;
    kit_type_::rmscast_bf16;
    kit_type_::rmsnorm_bf16;
    kit_type_::swiglu_f32;
    kit_type_::swiglu_bf16;
};

/** The element-wise kernels a host tower's steps and a device load's staging call: the device set
 *  plus the scaling, blending, reduction, trigonometry and Float32 RMS-norm that device towers run
 *  inside their entries kits instead. */
template <typename kit_type_>
concept a_host_elementwise_kit = an_elementwise_kit<kit_type_> && requires {
    kit_type_::scale_f32;
    kit_type_::blend_f32;
    kit_type_::fma_f32;
    kit_type_::reduce_f32;
    kit_type_::sine_f32;
    kit_type_::cosine_f32;
    kit_type_::rmsnorm_f32;
};

/** Rows of @p scalar_ values beside the per-row @c scales they were quantized with, which stay
 *  empty where the rows carry their own range, as BFloat16 ones do. */
template <a_product_scalar scalar_>
struct scaled_rows_view {
    nk::tensor_view<scalar_, 2> values {};
    f32r1_view_t scales {};
};

/** A packed B operand beside the one @c descale its values were divided by, a one-scalar view that
 *  stays empty where the pack is unscaled, as a BFloat16 one is. */
struct scaled_pack_view_t {
    b8r1_view_t bytes {};
    f32r1_view_t descale {};
};

/** The numerics of a block stack: the @p scalar_ its products and attention multiply, and the
 *  @p residual_ its residual stream keeps between blocks. */
template <a_product_scalar scalar_, an_unscaled_scalar residual_>
struct block_precision {
    using scalar_t = scalar_;
    using residual_t = residual_;
};

/** A products kit carrying UForm's fused products, which run the kit's own mainloop:
 *  SwiGLU, the residual add and the QK-norm with M-RoPE folded into the product's epilogue. */
template <typename kit_type_>
concept a_fused_products_kit = requires {
    kit_type_::load_products;
    kit_type_::swiglu_product;
    kit_type_::residual_product;
    kit_type_::qk_norm_rope_product;
};

/** The row order a placer packs a block's Q|K|V and gate|up products in: the checkpoint's, or
 *  paired, each 128-wide head's channels @c k and @c k+64 and each gate with its up interleaved,
 *  so a fused product's epilogue holds a pair in one thread. */
enum class pack_order_t : u8_t {
    checkpoint_k,
    paired_k,
};

/** A block precision: the scalar its products and attention multiply and the residual its stream
 *  keeps between blocks. */
template <typename precision_type_>
concept a_block_precision = requires {
    typename precision_type_::scalar_t;
    typename precision_type_::residual_t;
};

/** One @p record_ per precision of @p precisions_ , in their order, each read through @c of by its
 *  precision, and @c for_each visiting the precisions in that order. */
template <template <a_block_precision> typename record_, a_block_precision... precisions_>
struct precision_records {
    template <typename visitor_type_>
    static constexpr void for_each(visitor_type_&& visitor) noexcept {
        (visitor.template operator()<precisions_>(), ...);
    }
};

template <template <a_block_precision> typename record_, a_block_precision precision_, a_block_precision... rest_>
struct precision_records<record_, precision_, rest_...> {
    record_<precision_> first {};
    [[no_unique_address]] precision_records<record_, rest_...> rest {};

    template <typename visitor_type_>
    static constexpr void for_each(visitor_type_&& visitor) noexcept {
        visitor.template operator()<precision_>();
        precision_records<record_, rest_...>::for_each(visitor);
    }

    template <a_block_precision wanted_>
    [[nodiscard]] constexpr record_<wanted_>& of() noexcept {
        if constexpr (std::is_same_v<wanted_, precision_>) return first;
        else return rest.template of<wanted_>();
    }

    template <a_block_precision wanted_>
    [[nodiscard]] constexpr record_<wanted_> const& of() const noexcept {
        if constexpr (std::is_same_v<wanted_, precision_>) return first;
        else return rest.template of<wanted_>();
    }
};

/** The BFloat16 blocks over a Float32 residual stream, the precision of training. */
using bf16_block_precision_t = block_precision<nk_bf16_t, nk_f32_t>;

/** The E4M3 blocks over a BFloat16 residual stream, the quantized inference precision. */
using e4m3_block_precision_t = block_precision<nk_e4m3_t, nk_bf16_t>;

/** Every block precision, one @p record_ each, in the order every dispatch folds over them; the
 *  default record holds nothing, for a fold over the precisions alone. */
template <template <a_block_precision> typename record_ = std::type_identity>
using block_precisions = precision_records<record_, bf16_block_precision_t, e4m3_block_precision_t>;

} // namespace unum::uform::encoder
