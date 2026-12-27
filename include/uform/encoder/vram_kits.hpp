/**
 *  @file include/uform/encoder/vram_kits.hpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The GPU kits the encoder tower runs on: NumKong's packed products, packed attention and
 *      element-wise steps per NVIDIA, AMD and Apple generation, and a ladder per family whose floor
 *      is the vendor's generic kit.
 *
 *  Every kernel a kit names queues on the stream it is handed. A products or attention kit holds
 *  one dtype's kernels of one generation, and @c capability_k is that generation's bit, as in
 *  @ref ram_kits.hpp , so a generation without a dtype's kernels has no kit for it and that dtype's
 *  ladder falls to an older rung. NVIDIA, AMD and Apple masks never overlap, so one ladder per
 *  family and dtype serves every vendor.
 *
 *  UForm's own steps come from one entries kit per vendor, declared here and defined by the
 *  vendor's unit beside the bundle of kernels it launches by name, so every class of a vendor
 *  shares one copy. The Metal kits take only NumKong's pack and workspace sizes, which are host
 *  arithmetic, and declare the rest, which @c vram_entries_apple.cpp defines by dispatching
 *  NumKong's MSL kernels on UForm's own buffers.
 */
#pragma once

#include <array>    // `std::array` — a tower's fused product functions
#include <concepts> // `std::same_as` — the entries kit concept

#include <numkong/attention.h> // `nk_attention_pack_*`, `nk_attention_packed_*`
#include <numkong/cast.h>      // `nk_cast_*`
#include <numkong/dots.h>      // `nk_dots_pack_*`, `nk_dots_packed_*`
#include <numkong/each.h>      // `nk_each_*`
#include <numkong/memory.h>    // `nk_allocator_t`

#include "uform/encoder/entries.hpp" // `highest_kit`, `segment_layout_t`, `scaled_rows_view`, `scaled_pack_view_t`
#include "uform/utilities/types.hpp" // `gpu_device_t`
#include "uform/utilities/vram_device.hpp" // `cuda_executor_t`, `hip_executor_t`, `metal_executor_t`

namespace unum::uform::encoder {

#pragma region Entries

/**
 *  @brief NVIDIA's own encoder steps, the copies weights move with, and the classes it runs, which
 *      @c vram_entries_nvidia.cpp defines over the kernels it launches by name.
 *
 *  Every step queues on @p stream over device-addressable views and returns without waiting,
 *  @c nk_device_code_mismatch_k when the launch fails. Each mirrors the host entry of
 *  @ref ram_kits.hpp of the same name.
 */
struct vram_nvidia_entries_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cuda_k;

    /** Whether the host and the device share one memory, so neither needs a copy of the other's. */
    static constexpr bool shares_host_memory_k = false;

    /** The executor whose streams every step queues on, and one stream record of it. */
    using executor_t = util::cuda_executor_t;
    using stream_t = executor_t::stream_t;

    /** The raw handle of @p stream that NumKong's kernels take. */
    static nk_stream_t raw(stream_t& stream) noexcept {
        return static_cast<nk_stream_t>(static_cast<void*>(stream.handle)); // vendor-boundary: an opaque handle
    }

    /** Makes the vendor's device @p vendor_ordinal current on the calling thread, where memory made
     *  on it frees, outside any executor. */
    static void bind(std::size_t vendor_ordinal) noexcept;

    /** The allocation policy a tower's weights take on the device @p stream queues on: its memory,
     *  through the vendor's own driver with the device bound, freed in the order of the stream they
     *  were made on; an empty policy when the build or the machine lacks them. */
    static nk_allocator_t policy(stream_t& stream) noexcept;

    /** What this build holds NumKong code for that the device's loader runs, its vendor's group
     *  bit included; zero when the runtime refuses. */
    static nk_capability_t capabilities_compiled(util::gpu_device_t const& device) noexcept;

    /** @p source into @p target , as long, either side in host or device memory. */
    static nk_status_t copy(util::bytes_span_t target, util::bytes_view_t source, stream_t& stream) noexcept;

    /** Zeros into device memory at @p target . */
    static nk_status_t zero(util::bytes_span_t target, stream_t& stream) noexcept;

    /** Prefix sums of @p lengths into @p packed_offsets @b [segments+1] , and @c pool_offsets[s]=s
     *  over @b [segments+1] , the one query row per item the pool attends with. */
    static nk_status_t fill_layout(u32r1_view_t lengths, u32r1_span_t packed_offsets, u32r1_span_t pool_offsets,
                                   stream_t& stream) noexcept;

    /** Coordinates clamp below @p positions , so @c mrope reads no grid out of range. */
    static nk_status_t fill_coords(segment_layout_t layout, nk::tensor_view<u16_t, 2> image_shapes,
                                   nk::tensor_view<u16_t, 2> video_shapes, u32_t tube_frames, u32_t positions,
                                   i16r2_span_t coords, stream_t& stream) noexcept;
    static nk_status_t gather_bytes(segment_layout_t layout, nk::tensor_view<token_id_t, 1> grid_tokens,
                                    bf16r2_view_t table, bf16r2_span_t rows, stream_t& stream) noexcept;
    static nk_status_t stage_patches(segment_layout_t layout, modality_t target,
                                     nk::tensor_view<pixel_t, 3> grid_pixels, f32r1_view_t mean,
                                     f32r1_view_t inverse_std, bf16r2_span_t patches, stream_t& stream) noexcept;
    static nk_status_t stage_frames(segment_layout_t layout, nk::tensor_view<f32_t, 2> grid_samples,
                                    bf16r2_span_t frames, stream_t& stream) noexcept;
    static nk_status_t mrope(bf16r2_span_t values, u32_t role_offset, u32_t heads, u32_t head_width,
                             i16r2_view_t coords, rope_grids_t angles, stream_t& stream) noexcept;

    /** The probabilities of every item's @p choices , the softmax of its row of @p logits at their
     *  bytes alone and at its own scale, as the host's @ref choose_bytes_item . */
    static nk_status_t choose_bytes(f32r2_view_t logits, offered_choices_t choices, f32r1_span_t probabilities,
                                    stream_t& stream) noexcept;
    static nk_status_t quantize_tokens_e4m3(bf16r2_view_t values, e4m3r2_span_t shadow, f32r1_span_t token_scales,
                                            stream_t& stream) noexcept;
    static nk_status_t quantize_tokens_e4m3(f32r2_view_t values, e4m3r2_span_t shadow, f32r1_span_t token_scales,
                                            stream_t& stream) noexcept;
    static nk_status_t rescale_tokens(f32r2_view_t products, f32r1_view_t token_scales, f32_t weight_descale,
                                      bf16r2_view_t residual, bf16r2_span_t values, stream_t& stream) noexcept;

    /** One owner's fused product kernels: the products bundle loaded on one device, and the
     *  function of each product, which the module frees with it. */
    struct products_t {

        /** Six BFloat16 kernels, training's stashing twins of the SwiGLU and the QK-norm and its
         *  SwiGLU backward among them, and three E4M3 ones, over Ampere's tile and then over
         *  datacenter Blackwell's tensor memory. */
        static constexpr std::size_t count_k = 18;

        util::cuda_module_t module {};
        std::array<util::cuda_function_handle_t, count_k> functions {};

        /** Threads of each product's block: the four warps of NumKong's Ampere tile, or the two
         *  warpgroups of its Hopper one. */
        unsigned threads = 0;
    };

    /** Loads the products bundle into @p products on @p stream 's device, an Ampere or newer one,
     *  once and ahead of any capture, as every product launches from a loaded table. */
    static nk_status_t load_products(products_t& products, stream_t const& stream) noexcept;

    /** Loads the Hopper twins of the six BFloat16 products into their places in @p products on
     *  @p stream 's device, a Hopper one, from the bundle's @c 90a code. */
    static nk_status_t load_hopper_products(products_t& products, stream_t const& stream) noexcept;

    /** As @ref load_products , then the datacenter Blackwell kernels, which the products launch
     *  from then on, refusing a code object without them. */
    static nk_status_t load_blackwell_products(products_t& products, stream_t const& stream) noexcept;

    /** SwiGLU of @c a · Bᵀ over the gate and up rows @p packed holds interleaved: SiLU of each gate
     *  times its up into @p silu_up @b [tokens,ffn] , rounded once, and the Float32 gate then up
     *  products into @p gate_up ; the gate and up rows together fill whole tiles of 128. */
    static nk_status_t swiglu_product_bf16(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                           scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                           stream_t& stream) noexcept;

    /** @c a · Bᵀ plus @p residual into the Float32 @p output , whose columns fill whole tiles of
     *  128; @p output may not alias @p residual . */
    static nk_status_t residual_product_bf16(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                             scaled_pack_view_t packed, f32r2_view_t residual, f32r2_span_t output,
                                             stream_t& stream) noexcept;

    /** The Q|K|V product @c a · Bᵀ into @p qkv @b [tokens,3·hidden] , B each 128-wide head's
     *  channels @c k and @c k+64 interleaved: every Q and K head unit-RMS-normalized with
     *  @p epsilon and rotated by the M-RoPE angles of its token's @p coords , from the three grids
     *  of @ref rope_grids_t , before its one rounding, its inverse RMS into @p inverse_rms
     *  @b [tokens,2·heads] , and V rounded as it is. */
    static nk_status_t qk_norm_rope_product_bf16(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                                 scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                                 f32r2_view_t height_angles, f32r2_view_t width_angles,
                                                 i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv,
                                                 f32r2_span_t inverse_rms, stream_t& stream) noexcept;

    /** The SwiGLU backward over the gradient @c a · Bᵀ of its output, against the Float32 gate and
     *  up products @p gate_up the forward stashed: their gradients into @p gate_up_grad , rounded
     *  once, which may not alias @p a . */
    static nk_status_t swiglu_backward_product_bf16(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                                    scaled_pack_view_t packed, f32r2_view_t gate_up,
                                                    bf16r2_span_t gate_up_grad, stream_t& stream) noexcept;

    /** SwiGLU of the E4M3 @c a · Bᵀ over the gate and up rows @p packed holds interleaved into
     *  @p silu_up @b [tokens,ffn] , each Float32 sum first rescaled by its token's scale and the
     *  pack's descale, then rounded once; @p gate_up stays empty, as only training stashes its
     *  gate and up products. */
    static nk_status_t swiglu_product_e4m3(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                           scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                           stream_t& stream) noexcept;

    /** The E4M3 @c a · Bᵀ rescaled as @ref swiglu_product_e4m3 rescales it, plus the BFloat16
     *  @p residual , into the BFloat16 @p output , rounded once; @p output may not alias
     *  @p residual . */
    static nk_status_t residual_product_e4m3(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                             scaled_pack_view_t packed, bf16r2_view_t residual, bf16r2_span_t output,
                                             stream_t& stream) noexcept;

    /** The E4M3 Q|K|V product into @p qkv @b [tokens,3·hidden] , B interleaved as
     *  @ref qk_norm_rope_product_bf16 reads it and every sum rescaled as
     *  @ref swiglu_product_e4m3 rescales it: each Q and K head unit-RMS-normalized and rotated
     *  before one rounding to E4M3, and V rounded once to E4M3; @p inverse_rms stays empty, as
     *  only training stashes it. */
    static nk_status_t qk_norm_rope_product_e4m3(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                                 scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                                 f32r2_view_t height_angles, f32r2_view_t width_angles,
                                                 i16r2_view_t coords, f32_t epsilon, e4m3r2_span_t qkv,
                                                 f32r2_span_t inverse_rms, stream_t& stream) noexcept;
};

/** AMD's twin of @ref vram_nvidia_entries_kit_t , which @c vram_entries_amd.cpp defines. */
struct vram_amd_entries_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rocm_k;
    static constexpr bool shares_host_memory_k = false;
    using executor_t = util::hip_executor_t;
    using stream_t = executor_t::stream_t;
    static nk_stream_t raw(stream_t& stream) noexcept {
        return static_cast<nk_stream_t>(static_cast<void*>(stream.handle)); // vendor-boundary: an opaque handle
    }
    static void bind(std::size_t vendor_ordinal) noexcept;
    static nk_allocator_t policy(stream_t& stream) noexcept;
    static nk_capability_t capabilities_compiled(util::gpu_device_t const& device) noexcept;
    static nk_status_t copy(util::bytes_span_t target, util::bytes_view_t source, stream_t& stream) noexcept;
    static nk_status_t zero(util::bytes_span_t target, stream_t& stream) noexcept;
    static nk_status_t fill_layout(u32r1_view_t lengths, u32r1_span_t packed_offsets, u32r1_span_t pool_offsets,
                                   stream_t& stream) noexcept;
    static nk_status_t fill_coords(segment_layout_t layout, nk::tensor_view<u16_t, 2> image_shapes,
                                   nk::tensor_view<u16_t, 2> video_shapes, u32_t tube_frames, u32_t positions,
                                   i16r2_span_t coords, stream_t& stream) noexcept;
    static nk_status_t gather_bytes(segment_layout_t layout, nk::tensor_view<token_id_t, 1> grid_tokens,
                                    bf16r2_view_t table, bf16r2_span_t rows, stream_t& stream) noexcept;
    static nk_status_t stage_patches(segment_layout_t layout, modality_t target,
                                     nk::tensor_view<pixel_t, 3> grid_pixels, f32r1_view_t mean,
                                     f32r1_view_t inverse_std, bf16r2_span_t patches, stream_t& stream) noexcept;
    static nk_status_t stage_frames(segment_layout_t layout, nk::tensor_view<f32_t, 2> grid_samples,
                                    bf16r2_span_t frames, stream_t& stream) noexcept;
    static nk_status_t mrope(bf16r2_span_t values, u32_t role_offset, u32_t heads, u32_t head_width,
                             i16r2_view_t coords, rope_grids_t angles, stream_t& stream) noexcept;
    static nk_status_t choose_bytes(f32r2_view_t logits, offered_choices_t choices, f32r1_span_t probabilities,
                                    stream_t& stream) noexcept;
    static nk_status_t quantize_tokens_e4m3(bf16r2_view_t values, e4m3r2_span_t shadow, f32r1_span_t token_scales,
                                            stream_t& stream) noexcept;
    static nk_status_t quantize_tokens_e4m3(f32r2_view_t values, e4m3r2_span_t shadow, f32r1_span_t token_scales,
                                            stream_t& stream) noexcept;
    static nk_status_t rescale_tokens(f32r2_view_t products, f32r1_view_t token_scales, f32_t weight_descale,
                                      bf16r2_view_t residual, bf16r2_span_t values, stream_t& stream) noexcept;

    /** One owner's fused product kernels, as @ref vram_nvidia_entries_kit_t::products_t holds
     *  them, from the products bundle of the device's CDNA generation. */
    struct products_t {

        /** The three BFloat16 inference kernels and three E4M3 ones, which only CDNA4 and CDNA5
         *  carry; training runs on NVIDIA alone. */
        static constexpr std::size_t count_k = 6;

        util::hip_module_t module {};
        std::array<util::hip_function_handle_t, count_k> functions {};
    };

    static nk_status_t load_products(products_t& products, stream_t const& stream) noexcept;

    /** As @ref load_products , refusing a code object without the E4M3 products as well. */
    static nk_status_t load_products_e4m3(products_t& products, stream_t const& stream) noexcept;

    /** As @ref vram_nvidia_entries_kit_t::swiglu_product_bf16 ; a stash in @p gate_up is refused,
     *  as only NVIDIA trains. */
    static nk_status_t swiglu_product_bf16(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                           scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                           stream_t& stream) noexcept;
    static nk_status_t residual_product_bf16(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                             scaled_pack_view_t packed, f32r2_view_t residual, f32r2_span_t output,
                                             stream_t& stream) noexcept;

    /** As @ref vram_nvidia_entries_kit_t::qk_norm_rope_product_bf16 ; a stash in @p inverse_rms
     *  is refused, as only NVIDIA trains. */
    static nk_status_t qk_norm_rope_product_bf16(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                                 scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                                 f32r2_view_t height_angles, f32r2_view_t width_angles,
                                                 i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv,
                                                 f32r2_span_t inverse_rms, stream_t& stream) noexcept;

    /** As @ref vram_nvidia_entries_kit_t::swiglu_product_e4m3 , on CDNA4 and CDNA5. */
    static nk_status_t swiglu_product_e4m3(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                           scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                           stream_t& stream) noexcept;
    static nk_status_t residual_product_e4m3(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                             scaled_pack_view_t packed, bf16r2_view_t residual, bf16r2_span_t output,
                                             stream_t& stream) noexcept;
    static nk_status_t qk_norm_rope_product_e4m3(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                                 scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                                 f32r2_view_t height_angles, f32r2_view_t width_angles,
                                                 i16r2_view_t coords, f32_t epsilon, e4m3r2_span_t qkv,
                                                 f32r2_span_t inverse_rms, stream_t& stream) noexcept;
};

/**
 *  @brief Apple's twin of @ref vram_nvidia_entries_kit_t , which @c vram_entries_apple.cpp defines.
 *
 *  Its memory is shared buffers the device's context records, which a launch resolves its operands
 *  through and makes resident: device memory by GPU address, as CUDA hands out device pointers,
 *  and pinned pages by host address. It waits through Metal, as UForm commits its command buffers.
 */
struct vram_apple_entries_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_metal_k;
    static constexpr bool shares_host_memory_k = true;
    using executor_t = util::metal_executor_t;
    using stream_t = executor_t::stream_t;

    /** @p stream as the opaque handle Apple's kits take, which they turn back into the record to
     *  reach its queue, its device and its kernel tables. */
    static nk_stream_t raw(stream_t& stream) noexcept {
        return static_cast<nk_stream_t>(static_cast<void*>(&stream)); // vendor-boundary: NumKong's opaque handle
    }

    /** Binds nothing, as every Metal queue names its own device. */
    static void bind(std::size_t) noexcept {}

    static nk_allocator_t policy(stream_t& stream) noexcept;

    /** The Metal families the device's newest family reaches, as its kernels compile there at
     *  first use. */
    static nk_capability_t capabilities_compiled(util::gpu_device_t const& device) noexcept;
    static nk_status_t copy(util::bytes_span_t target, util::bytes_view_t source, stream_t& stream) noexcept;
    static nk_status_t zero(util::bytes_span_t target, stream_t& stream) noexcept;
    static nk_status_t fill_layout(u32r1_view_t lengths, u32r1_span_t packed_offsets, u32r1_span_t pool_offsets,
                                   stream_t& stream) noexcept;
    static nk_status_t fill_coords(segment_layout_t layout, nk::tensor_view<u16_t, 2> image_shapes,
                                   nk::tensor_view<u16_t, 2> video_shapes, u32_t tube_frames, u32_t positions,
                                   i16r2_span_t coords, stream_t& stream) noexcept;
    static nk_status_t gather_bytes(segment_layout_t layout, nk::tensor_view<token_id_t, 1> grid_tokens,
                                    bf16r2_view_t table, bf16r2_span_t rows, stream_t& stream) noexcept;
    static nk_status_t stage_patches(segment_layout_t layout, modality_t target,
                                     nk::tensor_view<pixel_t, 3> grid_pixels, f32r1_view_t mean,
                                     f32r1_view_t inverse_std, bf16r2_span_t patches, stream_t& stream) noexcept;
    static nk_status_t stage_frames(segment_layout_t layout, nk::tensor_view<f32_t, 2> grid_samples,
                                    bf16r2_span_t frames, stream_t& stream) noexcept;
    static nk_status_t mrope(bf16r2_span_t values, u32_t role_offset, u32_t heads, u32_t head_width,
                             i16r2_view_t coords, rope_grids_t angles, stream_t& stream) noexcept;
    static nk_status_t choose_bytes(f32r2_view_t logits, offered_choices_t choices, f32r1_span_t probabilities,
                                    stream_t& stream) noexcept;
    static nk_status_t quantize_tokens_e4m3(bf16r2_view_t values, e4m3r2_span_t shadow, f32r1_span_t token_scales,
                                            stream_t& stream) noexcept;
    static nk_status_t quantize_tokens_e4m3(f32r2_view_t values, e4m3r2_span_t shadow, f32r1_span_t token_scales,
                                            stream_t& stream) noexcept;

    /** One tower's fused product kernels, which this vendor's bundle does not carry yet. */
    struct products_t {};

    static nk_status_t rescale_tokens(f32r2_view_t products, f32r1_view_t token_scales, f32_t weight_descale,
                                      bf16r2_view_t residual, bf16r2_span_t values, stream_t& stream) noexcept;
};

/** A vendor's entries kit: its stream and the device steps every tower of the vendor queues. */
template <typename kit_type_>
concept an_entries_kit = requires(typename kit_type_::stream_t& stream, bf16r2_view_t bf16_rows, f32r2_view_t f32_rows,
                                  e4m3r2_span_t codes, f32r1_span_t scales) {
    { kit_type_::raw(stream) } -> std::same_as<nk_stream_t>;
    { kit_type_::quantize_tokens_e4m3(bf16_rows, codes, scales, stream) } -> std::same_as<nk_status_t>;
    { kit_type_::quantize_tokens_e4m3(f32_rows, codes, scales, stream) } -> std::same_as<nk_status_t>;
    kit_type_::copy;
    kit_type_::zero;
    kit_type_::rescale_tokens;
    kit_type_::stage_patches;
    kit_type_::stage_frames;
    kit_type_::gather_bytes;
    kit_type_::fill_coords;
    kit_type_::fill_layout;
    kit_type_::mrope;
    kit_type_::choose_bytes;
};

#pragma endregion Entries

/** A products kit training runs on: the transposed packs of the data gradients, the depth-split
 *  workspace and the Gram products. */
template <typename kit_type_>
concept a_differentiable_products_kit = requires {
    kit_type_::pack_transposed;
    kit_type_::multiply_workspace;
    kit_type_::symmetric;
};

/** A fused products kit training runs on, which also folds the SwiGLU backward into its product. */
template <typename kit_type_>
concept a_differentiable_fused_products_kit = a_fused_products_kit<kit_type_> &&
                                              a_differentiable_products_kit<kit_type_> &&
                                              requires { kit_type_::swiglu_backward_product; };

/** An attention kit training runs on, with the gradients of its attention. */
template <typename kit_type_>
concept a_differentiable_attention_kit = requires { kit_type_::attend_gradients; };

#pragma region Products

#if NUMKONG_TARGET_CUDA
struct bf16_cuda_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cuda_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_cuda;
    static constexpr auto pack = nk_dots_pack_bf16_cuda;
    static constexpr auto pack_transposed = nk_dots_pack_transposed_bf16_cuda;
    static constexpr auto multiply = nk_dots_packed_bf16_cuda;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_cuda;
    static constexpr auto symmetric = nk_dots_symmetric_bf16_cuda;
};
#else
using bf16_cuda_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CUDA

#if NUMKONG_TARGET_CUDA
struct e4m3_cuda_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cuda_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_cuda;
    static constexpr auto pack = nk_dots_pack_e4m3_cuda;
    static constexpr auto multiply = nk_dots_packed_e4m3_cuda;
};
#else
using e4m3_cuda_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CUDA

#if NUMKONG_TARGET_AMPERE

/** Ampere's BFloat16 products, and UForm's fused ones over the same @c mma.sync mainloop. */
struct bf16_ampere_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_ampere_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_ampere;
    static constexpr auto pack = nk_dots_pack_bf16_ampere;
    static constexpr auto pack_transposed = nk_dots_pack_transposed_bf16_ampere;
    static constexpr auto multiply = nk_dots_packed_bf16_ampere;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_ampere;
    static constexpr auto symmetric = nk_dots_symmetric_bf16_ampere;
    static constexpr auto load_products = vram_nvidia_entries_kit_t::load_products;
    static constexpr auto swiglu_product = vram_nvidia_entries_kit_t::swiglu_product_bf16;
    static constexpr auto residual_product = vram_nvidia_entries_kit_t::residual_product_bf16;
    static constexpr auto qk_norm_rope_product = vram_nvidia_entries_kit_t::qk_norm_rope_product_bf16;
    static constexpr auto swiglu_backward_product = vram_nvidia_entries_kit_t::swiglu_backward_product_bf16;
};
#else
using bf16_ampere_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_AMPERE

#if NUMKONG_TARGET_AMPERE

/** Ampere's E4M3 products, and UForm's fused ones over the same mainloop. */
struct e4m3_ampere_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_ampere_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_ampere;
    static constexpr auto pack = nk_dots_pack_e4m3_ampere;
    static constexpr auto multiply = nk_dots_packed_e4m3_ampere;
    static constexpr auto load_products = vram_nvidia_entries_kit_t::load_products;
    static constexpr auto swiglu_product = vram_nvidia_entries_kit_t::swiglu_product_e4m3;
    static constexpr auto residual_product = vram_nvidia_entries_kit_t::residual_product_e4m3;
    static constexpr auto qk_norm_rope_product = vram_nvidia_entries_kit_t::qk_norm_rope_product_e4m3;
};
#else
using e4m3_ampere_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_AMPERE

#if NUMKONG_TARGET_HOPPER

/** Hopper's BFloat16 products, and UForm's fused ones over the same warpgroup-MMA mainloop. */
struct bf16_hopper_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_hopper_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_hopper;
    static constexpr auto pack = nk_dots_pack_bf16_hopper;
    static constexpr auto pack_transposed = nk_dots_pack_transposed_bf16_hopper;
    static constexpr auto multiply = nk_dots_packed_bf16_hopper;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_hopper;
    static constexpr auto symmetric = nk_dots_symmetric_bf16_hopper;
    static constexpr auto load_products = vram_nvidia_entries_kit_t::load_hopper_products;
    static constexpr auto swiglu_product = vram_nvidia_entries_kit_t::swiglu_product_bf16;
    static constexpr auto residual_product = vram_nvidia_entries_kit_t::residual_product_bf16;
    static constexpr auto qk_norm_rope_product = vram_nvidia_entries_kit_t::qk_norm_rope_product_bf16;
    static constexpr auto swiglu_backward_product = vram_nvidia_entries_kit_t::swiglu_backward_product_bf16;
};
#else
using bf16_hopper_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HOPPER

#if NUMKONG_TARGET_BLACKWELL

/** Datacenter Blackwell's BFloat16 products, and UForm's fused ones over the same @c tcgen05
 *  mainloop, their sums drained from tensor memory. */
struct bf16_blackwell_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_blackwell_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_blackwell;
    static constexpr auto pack = nk_dots_pack_bf16_blackwell;
    static constexpr auto pack_transposed = nk_dots_pack_transposed_bf16_blackwell;
    static constexpr auto multiply = nk_dots_packed_bf16_blackwell;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_blackwell;
    static constexpr auto symmetric = nk_dots_symmetric_bf16_blackwell;
    static constexpr auto load_products = vram_nvidia_entries_kit_t::load_blackwell_products;
    static constexpr auto swiglu_product = vram_nvidia_entries_kit_t::swiglu_product_bf16;
    static constexpr auto residual_product = vram_nvidia_entries_kit_t::residual_product_bf16;
    static constexpr auto qk_norm_rope_product = vram_nvidia_entries_kit_t::qk_norm_rope_product_bf16;
    static constexpr auto swiglu_backward_product = vram_nvidia_entries_kit_t::swiglu_backward_product_bf16;
};
#else
using bf16_blackwell_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_BLACKWELL

#if NUMKONG_TARGET_BLACKWELL

/** Datacenter Blackwell's E4M3 products, and UForm's fused ones over the same FP8 @c tcgen05
 *  mainloop. */
struct e4m3_blackwell_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_blackwell_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_blackwell;
    static constexpr auto pack = nk_dots_pack_e4m3_blackwell;
    static constexpr auto multiply = nk_dots_packed_e4m3_blackwell;
    static constexpr auto load_products = vram_nvidia_entries_kit_t::load_blackwell_products;
    static constexpr auto swiglu_product = vram_nvidia_entries_kit_t::swiglu_product_e4m3;
    static constexpr auto residual_product = vram_nvidia_entries_kit_t::residual_product_e4m3;
    static constexpr auto qk_norm_rope_product = vram_nvidia_entries_kit_t::qk_norm_rope_product_e4m3;
};
#else
using e4m3_blackwell_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_BLACKWELL

#if NUMKONG_TARGET_BLACKWELLRTX

/** Consumer Blackwell's E4M3 products, and UForm's fused ones over the same mainloop. */
struct e4m3_blackwellrtx_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_blackwellrtx_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_blackwellrtx;
    static constexpr auto pack = nk_dots_pack_e4m3_blackwellrtx;
    static constexpr auto multiply = nk_dots_packed_e4m3_blackwellrtx;
    static constexpr auto load_products = vram_nvidia_entries_kit_t::load_products;
    static constexpr auto swiglu_product = vram_nvidia_entries_kit_t::swiglu_product_e4m3;
    static constexpr auto residual_product = vram_nvidia_entries_kit_t::residual_product_e4m3;
    static constexpr auto qk_norm_rope_product = vram_nvidia_entries_kit_t::qk_norm_rope_product_e4m3;
};
#else
using e4m3_blackwellrtx_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_BLACKWELLRTX

#if NUMKONG_TARGET_ROCM
struct bf16_rocm_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rocm_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_rocm;
    static constexpr auto pack = nk_dots_pack_bf16_rocm;
    static constexpr auto pack_transposed = nk_dots_pack_transposed_bf16_rocm;
    static constexpr auto multiply = nk_dots_packed_bf16_rocm;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_rocm;
    static constexpr auto symmetric = nk_dots_symmetric_bf16_rocm;
};
#else
using bf16_rocm_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ROCM

#if NUMKONG_TARGET_ROCM
struct e4m3_rocm_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rocm_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_rocm;
    static constexpr auto pack = nk_dots_pack_e4m3_rocm;
    static constexpr auto multiply = nk_dots_packed_e4m3_rocm;
};
#else
using e4m3_rocm_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ROCM

#if NUMKONG_TARGET_CDNA3

/** CDNA3's BFloat16 products, and UForm's fused ones over the same MFMA mainloop. */
struct bf16_cdna3_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_cdna3;
    static constexpr auto pack = nk_dots_pack_bf16_cdna3;
    static constexpr auto pack_transposed = nk_dots_pack_transposed_bf16_cdna3;
    static constexpr auto multiply = nk_dots_packed_bf16_cdna3;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_cdna3;
    static constexpr auto symmetric = nk_dots_symmetric_bf16_cdna3;
    static constexpr auto load_products = vram_amd_entries_kit_t::load_products;
    static constexpr auto swiglu_product = vram_amd_entries_kit_t::swiglu_product_bf16;
    static constexpr auto residual_product = vram_amd_entries_kit_t::residual_product_bf16;
    static constexpr auto qk_norm_rope_product = vram_amd_entries_kit_t::qk_norm_rope_product_bf16;
};
#else
using bf16_cdna3_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA3

#if NUMKONG_TARGET_CDNA3
struct e4m3_cdna3_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_cdna3;
    static constexpr auto pack = nk_dots_pack_e4m3_cdna3;
    static constexpr auto multiply = nk_dots_packed_e4m3_cdna3;
};
#else
using e4m3_cdna3_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA3

#if NUMKONG_TARGET_CDNA4

/** CDNA4's BFloat16 products, and UForm's fused ones over the same MFMA mainloop. */
struct bf16_cdna4_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna4_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_cdna4;
    static constexpr auto pack = nk_dots_pack_bf16_cdna4;
    static constexpr auto pack_transposed = nk_dots_pack_transposed_bf16_cdna4;
    static constexpr auto multiply = nk_dots_packed_bf16_cdna4;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_cdna4;
    static constexpr auto symmetric = nk_dots_symmetric_bf16_cdna4;
    static constexpr auto load_products = vram_amd_entries_kit_t::load_products;
    static constexpr auto swiglu_product = vram_amd_entries_kit_t::swiglu_product_bf16;
    static constexpr auto residual_product = vram_amd_entries_kit_t::residual_product_bf16;
    static constexpr auto qk_norm_rope_product = vram_amd_entries_kit_t::qk_norm_rope_product_bf16;
};
#else
using bf16_cdna4_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA4

#if NUMKONG_TARGET_CDNA4

/** CDNA4's E4M3 products, and UForm's fused ones over the same MFMA mainloop. */
struct e4m3_cdna4_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna4_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_cdna4;
    static constexpr auto pack = nk_dots_pack_e4m3_cdna4;
    static constexpr auto multiply = nk_dots_packed_e4m3_cdna4;
    static constexpr auto load_products = vram_amd_entries_kit_t::load_products_e4m3;
    static constexpr auto swiglu_product = vram_amd_entries_kit_t::swiglu_product_e4m3;
    static constexpr auto residual_product = vram_amd_entries_kit_t::residual_product_e4m3;
    static constexpr auto qk_norm_rope_product = vram_amd_entries_kit_t::qk_norm_rope_product_e4m3;
};
#else
using e4m3_cdna4_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA4

#if NUMKONG_TARGET_CDNA5

/** CDNA5's BFloat16 products, and UForm's fused ones over the same WMMA mainloop. */
struct bf16_cdna5_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_cdna5;
    static constexpr auto pack = nk_dots_pack_bf16_cdna5;
    static constexpr auto pack_transposed = nk_dots_pack_transposed_bf16_cdna5;
    static constexpr auto multiply = nk_dots_packed_bf16_cdna5;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_cdna5;
    static constexpr auto symmetric = nk_dots_symmetric_bf16_cdna5;
    static constexpr auto load_products = vram_amd_entries_kit_t::load_products;
    static constexpr auto swiglu_product = vram_amd_entries_kit_t::swiglu_product_bf16;
    static constexpr auto residual_product = vram_amd_entries_kit_t::residual_product_bf16;
    static constexpr auto qk_norm_rope_product = vram_amd_entries_kit_t::qk_norm_rope_product_bf16;
};
#else
using bf16_cdna5_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA5

#if NUMKONG_TARGET_CDNA5

/** CDNA5's E4M3 products, and UForm's fused ones over the same WMMA mainloop. */
struct e4m3_cdna5_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_cdna5;
    static constexpr auto pack = nk_dots_pack_e4m3_cdna5;
    static constexpr auto multiply = nk_dots_packed_e4m3_cdna5;
    static constexpr auto load_products = vram_amd_entries_kit_t::load_products_e4m3;
    static constexpr auto swiglu_product = vram_amd_entries_kit_t::swiglu_product_e4m3;
    static constexpr auto residual_product = vram_amd_entries_kit_t::residual_product_e4m3;
    static constexpr auto qk_norm_rope_product = vram_amd_entries_kit_t::qk_norm_rope_product_e4m3;
};
#else
using e4m3_cdna5_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA5

#if NUMKONG_TARGET_METAL

/** The generic Metal BFloat16 products, from Apple7 on: NumKong's pack sizes, and the packs and
 *  tiles of its kernels that @c vram_entries_apple.cpp dispatches on UForm's own buffers, and
 *  UForm's fused products over the same tile. */
struct bf16_metal_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_metal_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_metal;
    static nk_status_t pack(nk_bf16_t const* b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride, void* b_packed,
                            nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) noexcept;
    static nk_status_t multiply(nk_bf16_t const* a, void const* b_packed, nk_f32_t* c, nk_size_t rows,
                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_metal;
    static nk_status_t symmetric(nk_bf16_t const* vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride,
                                 nk_f32_t* result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end,
                                 void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    using products_t = vram_apple_entries_kit_t::products_t;
    using stream_t = vram_apple_entries_kit_t::stream_t;
    static nk_status_t load_products(products_t& products, stream_t const& stream) noexcept;
    static nk_status_t swiglu_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                      scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                      stream_t& stream) noexcept;
    static nk_status_t residual_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                        scaled_pack_view_t packed, f32r2_view_t residual, f32r2_span_t output,
                                        stream_t& stream) noexcept;
    static nk_status_t qk_norm_rope_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                            scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                            f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
                                            f32_t epsilon, bf16r2_span_t qkv, f32r2_span_t inverse_rms,
                                            stream_t& stream) noexcept;
};
#else
using bf16_metal_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_METAL

#if NUMKONG_TARGET_METAL

/** The generic Metal E4M3 products, from Apple7 on: NumKong's pack sizes, and the packs and tiles
 *  of its kernels that @c vram_entries_apple.cpp dispatches on UForm's own buffers, and UForm's
 *  fused products over the same tile. */
struct e4m3_metal_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_metal_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_metal;
    static nk_status_t pack(nk_e4m3_t const* b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride, void* b_packed,
                            nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) noexcept;
    static nk_status_t multiply(nk_e4m3_t const* a, void const* b_packed, nk_f32_t* c, nk_size_t rows,
                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    using products_t = vram_apple_entries_kit_t::products_t;
    using stream_t = vram_apple_entries_kit_t::stream_t;
    static nk_status_t load_products(products_t& products, stream_t const& stream) noexcept;
    static nk_status_t swiglu_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                      scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                      stream_t& stream) noexcept;
    static nk_status_t residual_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                        scaled_pack_view_t packed, bf16r2_view_t residual, bf16r2_span_t output,
                                        stream_t& stream) noexcept;
    static nk_status_t qk_norm_rope_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                            scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                            f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
                                            f32_t epsilon, e4m3r2_span_t qkv, f32r2_span_t inverse_rms,
                                            stream_t& stream) noexcept;
};
#else
using e4m3_metal_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_METAL

#if NUMKONG_TARGET_APPLE9

/** The Apple9 BFloat16 products of the M3 and M4 GPUs, dispatched as the generic Metal ones are,
 *  with UForm's fused products over the same tile. */
struct bf16_apple9_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_apple9_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_apple9;
    static nk_status_t pack(nk_bf16_t const* b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride, void* b_packed,
                            nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) noexcept;
    static nk_status_t multiply(nk_bf16_t const* a, void const* b_packed, nk_f32_t* c, nk_size_t rows,
                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_apple9;
    static nk_status_t symmetric(nk_bf16_t const* vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride,
                                 nk_f32_t* result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end,
                                 void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    using products_t = vram_apple_entries_kit_t::products_t;
    using stream_t = vram_apple_entries_kit_t::stream_t;
    static nk_status_t load_products(products_t& products, stream_t const& stream) noexcept;
    static nk_status_t swiglu_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                      scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                      stream_t& stream) noexcept;
    static nk_status_t residual_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                        scaled_pack_view_t packed, f32r2_view_t residual, f32r2_span_t output,
                                        stream_t& stream) noexcept;
    static nk_status_t qk_norm_rope_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                            scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                            f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
                                            f32_t epsilon, bf16r2_span_t qkv, f32r2_span_t inverse_rms,
                                            stream_t& stream) noexcept;
};
#else
using bf16_apple9_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_APPLE9

#if NUMKONG_TARGET_APPLE9

/** The Apple9 E4M3 products of the M3 and M4 GPUs, dispatched as the generic Metal ones are, with
 *  UForm's fused products over the same tile. */
struct e4m3_apple9_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_apple9_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_apple9;
    static nk_status_t pack(nk_e4m3_t const* b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride, void* b_packed,
                            nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) noexcept;
    static nk_status_t multiply(nk_e4m3_t const* a, void const* b_packed, nk_f32_t* c, nk_size_t rows,
                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    using products_t = vram_apple_entries_kit_t::products_t;
    using stream_t = vram_apple_entries_kit_t::stream_t;
    static nk_status_t load_products(products_t& products, stream_t const& stream) noexcept;
    static nk_status_t swiglu_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                      scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                      stream_t& stream) noexcept;
    static nk_status_t residual_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                        scaled_pack_view_t packed, bf16r2_view_t residual, bf16r2_span_t output,
                                        stream_t& stream) noexcept;
    static nk_status_t qk_norm_rope_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                            scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                            f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
                                            f32_t epsilon, e4m3r2_span_t qkv, f32r2_span_t inverse_rms,
                                            stream_t& stream) noexcept;
};
#else
using e4m3_apple9_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_APPLE9

#if NUMKONG_TARGET_APPLE10

/** The Apple10 BFloat16 products of the M5 GPUs on Metal 4 tensors, dispatched as the generic ones
 *  are, with UForm's fused products over the same tile. */
struct bf16_apple10_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_apple10_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_apple10;
    static nk_status_t pack(nk_bf16_t const* b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride, void* b_packed,
                            nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) noexcept;
    static nk_status_t multiply(nk_bf16_t const* a, void const* b_packed, nk_f32_t* c, nk_size_t rows,
                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    static constexpr auto multiply_workspace = nk_dots_packed_workspace_bf16_apple10;
    static nk_status_t symmetric(nk_bf16_t const* vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride,
                                 nk_f32_t* result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end,
                                 void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    using products_t = vram_apple_entries_kit_t::products_t;
    using stream_t = vram_apple_entries_kit_t::stream_t;
    static nk_status_t load_products(products_t& products, stream_t const& stream) noexcept;
    static nk_status_t swiglu_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                      scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                      stream_t& stream) noexcept;
    static nk_status_t residual_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                        scaled_pack_view_t packed, f32r2_view_t residual, f32r2_span_t output,
                                        stream_t& stream) noexcept;
    static nk_status_t qk_norm_rope_product(products_t const& products, scaled_rows_view<nk_bf16_t> a,
                                            scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                            f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
                                            f32_t epsilon, bf16r2_span_t qkv, f32r2_span_t inverse_rms,
                                            stream_t& stream) noexcept;
};
#else
using bf16_apple10_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_APPLE10

#if NUMKONG_TARGET_APPLE10

/** The Apple10 E4M3 products of the M5 GPUs on Metal 4 tensors, dispatched as the generic ones
 *  are, with UForm's fused products over the same tile. */
struct e4m3_apple10_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_apple10_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_apple10;
    static nk_status_t pack(nk_e4m3_t const* b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride, void* b_packed,
                            nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) noexcept;
    static nk_status_t multiply(nk_e4m3_t const* a, void const* b_packed, nk_f32_t* c, nk_size_t rows,
                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                void* workspace, nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
    using products_t = vram_apple_entries_kit_t::products_t;
    using stream_t = vram_apple_entries_kit_t::stream_t;
    static nk_status_t load_products(products_t& products, stream_t const& stream) noexcept;
    static nk_status_t swiglu_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                      scaled_pack_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up,
                                      stream_t& stream) noexcept;
    static nk_status_t residual_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                        scaled_pack_view_t packed, bf16r2_view_t residual, bf16r2_span_t output,
                                        stream_t& stream) noexcept;
    static nk_status_t qk_norm_rope_product(products_t const& products, scaled_rows_view<nk_e4m3_t> a,
                                            scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                            f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
                                            f32_t epsilon, e4m3r2_span_t qkv, f32r2_span_t inverse_rms,
                                            stream_t& stream) noexcept;
};
#else
using e4m3_apple10_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_APPLE10

/** The products kit for one scalar and one device mask, its vendor's generic kit the last rung; a
 *  generation without products of the scalar falls to an older rung. */
template <a_product_scalar scalar_type_, nk_capability_t caps_>
struct vram_products_ladder;

template <nk_capability_t caps_>
struct vram_products_ladder<nk_bf16_t, caps_> {
    using kit_t =
        typename highest_kit<caps_, uncompiled_kit_t, bf16_blackwell_products_kit_t, bf16_hopper_products_kit_t,
                             bf16_ampere_products_kit_t, bf16_cdna5_products_kit_t, bf16_cdna4_products_kit_t,
                             bf16_cdna3_products_kit_t, bf16_apple10_products_kit_t, bf16_apple9_products_kit_t,
                             bf16_cuda_products_kit_t, bf16_rocm_products_kit_t, bf16_metal_products_kit_t>::type;
};

template <nk_capability_t caps_>
struct vram_products_ladder<nk_e4m3_t, caps_> {
    using kit_t =
        typename highest_kit<caps_, uncompiled_kit_t, e4m3_blackwell_products_kit_t, e4m3_blackwellrtx_products_kit_t,
                             e4m3_ampere_products_kit_t, e4m3_cdna5_products_kit_t, e4m3_cdna4_products_kit_t,
                             e4m3_cdna3_products_kit_t, e4m3_apple10_products_kit_t, e4m3_apple9_products_kit_t,
                             e4m3_cuda_products_kit_t, e4m3_rocm_products_kit_t, e4m3_metal_products_kit_t>::type;
};

#pragma endregion Products

#pragma region Attention

#if NUMKONG_TARGET_CUDA
struct bf16_cuda_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cuda_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_cuda;
    static constexpr auto pack = nk_attention_pack_bf16_cuda;
    static constexpr auto attend = nk_attention_packed_bf16_cuda;
    static constexpr auto attend_gradients = nk_attention_packed_gradients_bf16_cuda;
};
#else
using bf16_cuda_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CUDA

#if NUMKONG_TARGET_CUDA
struct e4m3_cuda_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cuda_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_cuda;
    static constexpr auto pack = nk_attention_pack_e4m3_cuda;
    static constexpr auto attend = nk_attention_packed_e4m3_cuda;
};
#else
using e4m3_cuda_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CUDA

#if NUMKONG_TARGET_AMPERE
struct bf16_ampere_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_ampere_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_ampere;
    static constexpr auto pack = nk_attention_pack_bf16_ampere;
    static constexpr auto attend = nk_attention_packed_bf16_ampere;
    static constexpr auto attend_gradients = nk_attention_packed_gradients_bf16_ampere;
};
#else
using bf16_ampere_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_AMPERE

#if NUMKONG_TARGET_AMPERE
struct e4m3_ampere_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_ampere_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_ampere;
    static constexpr auto pack = nk_attention_pack_e4m3_ampere;
    static constexpr auto attend = nk_attention_packed_e4m3_ampere;
};
#else
using e4m3_ampere_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_AMPERE

#if NUMKONG_TARGET_HOPPER
struct bf16_hopper_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_hopper_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_hopper;
    static constexpr auto pack = nk_attention_pack_bf16_hopper;
    static constexpr auto attend = nk_attention_packed_bf16_hopper;
    static constexpr auto attend_gradients = nk_attention_packed_gradients_bf16_hopper;
};
#else
using bf16_hopper_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HOPPER

#if NUMKONG_TARGET_HOPPER
struct e4m3_hopper_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_hopper_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_hopper;
    static constexpr auto pack = nk_attention_pack_e4m3_hopper;
    static constexpr auto attend = nk_attention_packed_e4m3_hopper;
};
#else
using e4m3_hopper_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HOPPER

#if NUMKONG_TARGET_BLACKWELL
struct bf16_blackwell_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_blackwell_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_blackwell;
    static constexpr auto pack = nk_attention_pack_bf16_blackwell;
    static constexpr auto attend = nk_attention_packed_bf16_blackwell;
    static constexpr auto attend_gradients = nk_attention_packed_gradients_bf16_blackwell;
};
#else
using bf16_blackwell_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_BLACKWELL

#if NUMKONG_TARGET_BLACKWELL
struct e4m3_blackwell_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_blackwell_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_blackwell;
    static constexpr auto pack = nk_attention_pack_e4m3_blackwell;
    static constexpr auto attend = nk_attention_packed_e4m3_blackwell;
};
#else
using e4m3_blackwell_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_BLACKWELL

#if NUMKONG_TARGET_BLACKWELLRTX
struct e4m3_blackwellrtx_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_blackwellrtx_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_blackwellrtx;
    static constexpr auto pack = nk_attention_pack_e4m3_blackwellrtx;
    static constexpr auto attend = nk_attention_packed_e4m3_blackwellrtx;
};
#else
using e4m3_blackwellrtx_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_BLACKWELLRTX

#if NUMKONG_TARGET_ROCM
struct bf16_rocm_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rocm_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_rocm;
    static constexpr auto pack = nk_attention_pack_bf16_rocm;
    static constexpr auto attend = nk_attention_packed_bf16_rocm;
    static constexpr auto attend_gradients = nk_attention_packed_gradients_bf16_rocm;
};
#else
using bf16_rocm_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ROCM

#if NUMKONG_TARGET_ROCM
struct e4m3_rocm_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rocm_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_rocm;
    static constexpr auto pack = nk_attention_pack_e4m3_rocm;
    static constexpr auto attend = nk_attention_packed_e4m3_rocm;
};
#else
using e4m3_rocm_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ROCM

#if NUMKONG_TARGET_CDNA3
struct bf16_cdna3_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_cdna3;
    static constexpr auto pack = nk_attention_pack_bf16_cdna3;
    static constexpr auto attend = nk_attention_packed_bf16_cdna3;
    static constexpr auto attend_gradients = nk_attention_packed_gradients_bf16_cdna3;
};
#else
using bf16_cdna3_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA3

#if NUMKONG_TARGET_CDNA4
struct bf16_cdna4_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna4_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_cdna4;
    static constexpr auto pack = nk_attention_pack_bf16_cdna4;
    static constexpr auto attend = nk_attention_packed_bf16_cdna4;
    static constexpr auto attend_gradients = nk_attention_packed_gradients_bf16_cdna4;
};
#else
using bf16_cdna4_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA4

#if NUMKONG_TARGET_CDNA4
struct e4m3_cdna4_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna4_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_cdna4;
    static constexpr auto pack = nk_attention_pack_e4m3_cdna4;
    static constexpr auto attend = nk_attention_packed_e4m3_cdna4;
};
#else
using e4m3_cdna4_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA4

#if NUMKONG_TARGET_CDNA5
struct bf16_cdna5_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_cdna5;
    static constexpr auto pack = nk_attention_pack_bf16_cdna5;
    static constexpr auto attend = nk_attention_packed_bf16_cdna5;
    static constexpr auto attend_gradients = nk_attention_packed_gradients_bf16_cdna5;
};
#else
using bf16_cdna5_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA5

#if NUMKONG_TARGET_CDNA5
struct e4m3_cdna5_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_cdna5;
    static constexpr auto pack = nk_attention_pack_e4m3_cdna5;
    static constexpr auto attend = nk_attention_packed_e4m3_cdna5;
};
#else
using e4m3_cdna5_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CDNA5

#if NUMKONG_TARGET_METAL

/** The generic Metal BFloat16 attention, from Apple7 on: NumKong's pack sizes, and the packs and
 *  passes of its kernels that @c vram_entries_apple.cpp dispatches on UForm's own buffers. */
struct bf16_metal_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_metal_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_metal;
    static nk_status_t pack(nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const* key_offsets,
                            nk_u32_t const* key_lengths, nk_size_t segment_count, nk_bf16_t const* keys,
                            nk_size_t key_stride, nk_bf16_t const* values, nk_size_t value_stride,
                            void* key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                            nk_stream_t stream) noexcept;
    static nk_status_t attend(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                              nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                              nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const* queries,
                              nk_size_t query_stride, void const* key_value_packed, nk_f32_t* output,
                              nk_size_t output_stride, nk_f32_t* log_sum_exp, nk_size_t tasks_begin,
                              nk_size_t tasks_end, void* workspace, nk_size_t workspace_bytes,
                              nk_stream_t stream) noexcept;
    static nk_status_t attend_gradients(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                                        nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                                        nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const* queries,
                                        nk_size_t query_stride, void const* key_value_packed, nk_f32_t const* output,
                                        nk_f32_t const* output_gradient, nk_size_t output_stride,
                                        nk_f32_t const* log_sum_exp, nk_f32_t* query_gradient,
                                        nk_size_t query_gradient_stride, nk_f32_t* key_gradient,
                                        nk_f32_t* value_gradient, nk_size_t key_value_gradient_stride,
                                        nk_size_t tasks_begin, nk_size_t tasks_end, void* workspace,
                                        nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
};
#else
using bf16_metal_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_METAL

#if NUMKONG_TARGET_METAL

/** The generic Metal E4M3 attention, from Apple7 on: NumKong's pack sizes, and the packs and passes
 *  of its kernels that @c vram_entries_apple.cpp dispatches on UForm's own buffers. */
struct e4m3_metal_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_metal_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_metal;
    static nk_status_t pack(nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const* key_offsets,
                            nk_u32_t const* key_lengths, nk_size_t segment_count, nk_e4m3_t const* keys,
                            nk_size_t key_stride, nk_e4m3_t const* values, nk_size_t value_stride,
                            void* key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                            nk_stream_t stream) noexcept;
    static nk_status_t attend(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                              nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                              nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const* queries,
                              nk_size_t query_stride, void const* key_value_packed, nk_f32_t* output,
                              nk_size_t output_stride, nk_f32_t* log_sum_exp, nk_size_t tasks_begin,
                              nk_size_t tasks_end, void* workspace, nk_size_t workspace_bytes,
                              nk_stream_t stream) noexcept;
};
#else
using e4m3_metal_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_METAL

#if NUMKONG_TARGET_APPLE9

/** The Apple9 BFloat16 attention of the M3 and M4 GPUs, dispatched as the generic Metal ones
 *  are. */
struct bf16_apple9_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_apple9_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_apple9;
    static nk_status_t pack(nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const* key_offsets,
                            nk_u32_t const* key_lengths, nk_size_t segment_count, nk_bf16_t const* keys,
                            nk_size_t key_stride, nk_bf16_t const* values, nk_size_t value_stride,
                            void* key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                            nk_stream_t stream) noexcept;
    static nk_status_t attend(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                              nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                              nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const* queries,
                              nk_size_t query_stride, void const* key_value_packed, nk_f32_t* output,
                              nk_size_t output_stride, nk_f32_t* log_sum_exp, nk_size_t tasks_begin,
                              nk_size_t tasks_end, void* workspace, nk_size_t workspace_bytes,
                              nk_stream_t stream) noexcept;
    static nk_status_t attend_gradients(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                                        nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                                        nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const* queries,
                                        nk_size_t query_stride, void const* key_value_packed, nk_f32_t const* output,
                                        nk_f32_t const* output_gradient, nk_size_t output_stride,
                                        nk_f32_t const* log_sum_exp, nk_f32_t* query_gradient,
                                        nk_size_t query_gradient_stride, nk_f32_t* key_gradient,
                                        nk_f32_t* value_gradient, nk_size_t key_value_gradient_stride,
                                        nk_size_t tasks_begin, nk_size_t tasks_end, void* workspace,
                                        nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
};
#else
using bf16_apple9_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_APPLE9

#if NUMKONG_TARGET_APPLE9

/** The Apple9 E4M3 attention of the M3 and M4 GPUs, dispatched as the generic Metal ones are. */
struct e4m3_apple9_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_apple9_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_apple9;
    static nk_status_t pack(nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const* key_offsets,
                            nk_u32_t const* key_lengths, nk_size_t segment_count, nk_e4m3_t const* keys,
                            nk_size_t key_stride, nk_e4m3_t const* values, nk_size_t value_stride,
                            void* key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                            nk_stream_t stream) noexcept;
    static nk_status_t attend(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                              nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                              nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const* queries,
                              nk_size_t query_stride, void const* key_value_packed, nk_f32_t* output,
                              nk_size_t output_stride, nk_f32_t* log_sum_exp, nk_size_t tasks_begin,
                              nk_size_t tasks_end, void* workspace, nk_size_t workspace_bytes,
                              nk_stream_t stream) noexcept;
};
#else
using e4m3_apple9_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_APPLE9

#if NUMKONG_TARGET_APPLE10

/** The Apple10 BFloat16 attention of the M5 GPUs on Metal 4 tensors, dispatched as the generic ones
 *  are. */
struct bf16_apple10_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_apple10_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_apple10;
    static nk_status_t pack(nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const* key_offsets,
                            nk_u32_t const* key_lengths, nk_size_t segment_count, nk_bf16_t const* keys,
                            nk_size_t key_stride, nk_bf16_t const* values, nk_size_t value_stride,
                            void* key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                            nk_stream_t stream) noexcept;
    static nk_status_t attend(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                              nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                              nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const* queries,
                              nk_size_t query_stride, void const* key_value_packed, nk_f32_t* output,
                              nk_size_t output_stride, nk_f32_t* log_sum_exp, nk_size_t tasks_begin,
                              nk_size_t tasks_end, void* workspace, nk_size_t workspace_bytes,
                              nk_stream_t stream) noexcept;
    static nk_status_t attend_gradients(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                                        nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                                        nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const* queries,
                                        nk_size_t query_stride, void const* key_value_packed, nk_f32_t const* output,
                                        nk_f32_t const* output_gradient, nk_size_t output_stride,
                                        nk_f32_t const* log_sum_exp, nk_f32_t* query_gradient,
                                        nk_size_t query_gradient_stride, nk_f32_t* key_gradient,
                                        nk_f32_t* value_gradient, nk_size_t key_value_gradient_stride,
                                        nk_size_t tasks_begin, nk_size_t tasks_end, void* workspace,
                                        nk_size_t workspace_bytes, nk_stream_t stream) noexcept;
};
#else
using bf16_apple10_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_APPLE10

#if NUMKONG_TARGET_APPLE10

/** The Apple10 E4M3 attention of the M5 GPUs on Metal 4 tensors, dispatched as the generic ones
 *  are. */
struct e4m3_apple10_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_apple10_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_apple10;
    static nk_status_t pack(nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const* key_offsets,
                            nk_u32_t const* key_lengths, nk_size_t segment_count, nk_e4m3_t const* keys,
                            nk_size_t key_stride, nk_e4m3_t const* values, nk_size_t value_stride,
                            void* key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                            nk_stream_t stream) noexcept;
    static nk_status_t attend(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                              nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                              nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const* queries,
                              nk_size_t query_stride, void const* key_value_packed, nk_f32_t* output,
                              nk_size_t output_stride, nk_f32_t* log_sum_exp, nk_size_t tasks_begin,
                              nk_size_t tasks_end, void* workspace, nk_size_t workspace_bytes,
                              nk_stream_t stream) noexcept;
};
#else
using e4m3_apple10_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_APPLE10

/** The attention kit for one scalar and one device mask, its vendor's generic kit the last rung;
 *  a generation without attention over the scalar falls to an older rung. */
template <a_product_scalar scalar_type_, nk_capability_t caps_>
struct vram_attention_ladder;

template <nk_capability_t caps_>
struct vram_attention_ladder<nk_bf16_t, caps_> {
    using kit_t =
        typename highest_kit<caps_, uncompiled_kit_t, bf16_blackwell_attention_kit_t, bf16_hopper_attention_kit_t,
                             bf16_ampere_attention_kit_t, bf16_cdna5_attention_kit_t, bf16_cdna4_attention_kit_t,
                             bf16_cdna3_attention_kit_t, bf16_apple10_attention_kit_t, bf16_apple9_attention_kit_t,
                             bf16_cuda_attention_kit_t, bf16_rocm_attention_kit_t, bf16_metal_attention_kit_t>::type;
};

template <nk_capability_t caps_>
struct vram_attention_ladder<nk_e4m3_t, caps_> {
    using kit_t =
        typename highest_kit<caps_, uncompiled_kit_t, e4m3_blackwell_attention_kit_t, e4m3_blackwellrtx_attention_kit_t,
                             e4m3_hopper_attention_kit_t, e4m3_ampere_attention_kit_t, e4m3_cdna5_attention_kit_t,
                             e4m3_cdna4_attention_kit_t, e4m3_apple10_attention_kit_t, e4m3_apple9_attention_kit_t,
                             e4m3_cuda_attention_kit_t, e4m3_rocm_attention_kit_t, e4m3_metal_attention_kit_t>::type;
};

#pragma endregion Attention

#pragma region Elementwise

#if NUMKONG_TARGET_CUDA
struct cuda_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cuda_k;
    static constexpr auto cast = nk_cast_cuda;
    static constexpr auto sum_f32 = nk_each_sum_f32_cuda;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_cuda;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_cuda;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_cuda;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_cuda;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_cuda;
};
#else
using cuda_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CUDA

#if NUMKONG_TARGET_CUDA && NUMKONG_TARGET_AMPERE

/** Ampere's casts, norms and BFloat16 gates over the generic CUDA sums, Float32
 *  gates and rotation. */
struct ampere_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cuda_k | nk_cap_ampere_k;
    static constexpr auto cast = nk_cast_ampere;
    static constexpr auto sum_f32 = nk_each_sum_f32_cuda;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_ampere;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_ampere;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_cuda;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_ampere;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_cuda;
};
#else
using ampere_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CUDA && NUMKONG_TARGET_AMPERE

#if NUMKONG_TARGET_CUDA && NUMKONG_TARGET_AMPERE && NUMKONG_TARGET_ADA

/** Ada's FP8 casts over Ampere's norms and gates. */
struct ada_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_cuda_k | nk_cap_ampere_k | nk_cap_ada_k;
    static constexpr auto cast = nk_cast_ada;
    static constexpr auto sum_f32 = nk_each_sum_f32_cuda;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_ampere;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_ampere;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_cuda;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_ampere;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_cuda;
};
#else
using ada_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_CUDA && NUMKONG_TARGET_AMPERE && NUMKONG_TARGET_ADA

#if NUMKONG_TARGET_ROCM

/** The generic ROCm kernels, without a rotation, as NumKong ships no RoPE for ROCm. */
struct rocm_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rocm_k;
    static constexpr auto cast = nk_cast_rocm;
    static constexpr auto sum_f32 = nk_each_sum_f32_rocm;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_rocm;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_rocm;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_rocm;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_rocm;
};
#else
using rocm_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ROCM

#if NUMKONG_TARGET_METAL

/** The generic Metal kernels, which every later Apple family runs as they are, dispatched by
 *  @c vram_entries_apple.cpp on UForm's own buffers. */
struct metal_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_metal_k;
    static nk_status_t cast(void const* from, nk_dtype_t from_dtype, void* to, nk_dtype_t to_dtype, nk_size_t count,
                            nk_stream_t stream) noexcept;
    static nk_status_t sum_f32(nk_f32_t const* a, nk_f32_t const* b, nk_size_t n, nk_f32_t* result,
                               nk_stream_t stream) noexcept;
    static nk_status_t rmscast_bf16(nk_f32_t const* x, nk_f32_t const* gamma, nk_bf16_t* y, nk_size_t rows,
                                    nk_size_t groups, nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                    nk_f32_t epsilon, nk_stream_t stream) noexcept;
    static nk_status_t rmsnorm_bf16(nk_bf16_t const* x, nk_f32_t const* gamma, nk_bf16_t* y, nk_size_t rows,
                                    nk_size_t groups, nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                    nk_f32_t epsilon, nk_stream_t stream) noexcept;
    static nk_status_t swiglu_f32(nk_f32_t const* gate, nk_f32_t const* up, nk_f32_t* y, nk_size_t rows,
                                  nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride, nk_size_t y_stride,
                                  nk_f32_t gate_scale, nk_f32_t output_scale, nk_stream_t stream) noexcept;
    static nk_status_t swiglu_bf16(nk_bf16_t const* gate, nk_bf16_t const* up, nk_bf16_t* y, nk_size_t rows,
                                   nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride, nk_size_t y_stride,
                                   nk_f32_t gate_scale, nk_f32_t output_scale, nk_stream_t stream) noexcept;
    static nk_status_t rope_bf16(nk_bf16_t const* x, nk_f32_t const* cos, nk_f32_t const* sin, nk_bf16_t* y,
                                 nk_size_t rows, nk_size_t head_count, nk_size_t depth, nk_size_t x_stride,
                                 nk_size_t y_stride, nk_stream_t stream) noexcept;
};
#else
using metal_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_METAL

/** The element-wise kit for one device mask, its vendor's generic kit the last rung. */
template <nk_capability_t caps_>
struct vram_elementwise_ladder {
    using kit_t = typename highest_kit<caps_, uncompiled_kit_t, ada_elementwise_kit_t, ampere_elementwise_kit_t,
                                       cuda_elementwise_kit_t, rocm_elementwise_kit_t, metal_elementwise_kit_t>::type;
};

#pragma endregion Elementwise

} // namespace unum::uform::encoder
