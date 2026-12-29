/**
 *  @file include/uform/train/numerics.cuh
 *  @author Ash Vardanian
 *  @date October 8, 2026
 *  @brief The NumKong kernels the training engine calls, one record per block precision, and the
 *      BFloat16 pack, product and weight-gradient helpers built on them.
 *
 *  @c src/train/numerics.hpp maps a mesh's capabilities onto
 *  @ref unum::uform::train::gpu_numerics_t , and @c src/train/numerics.cu defines the helpers.
 */
#pragma once

#include <cstddef> // `std::size_t`

#include <numkong/capabilities.h> // `nk_dots_pack_size_punned_t`, `nk_kernel_cast_punned_t` — the untyped kernel shapes
#include <numkong/tensor.hpp>     // `nk::tensor_view`, `nk::tensor_span`

#include "uform/encoder/entries.hpp"                // `scaled_rows_view`, `scaled_pack_view_t`, `block_precisions`
#include "uform/encoder/vram_kits.hpp"              // `vram_nvidia_entries_kit_t::products_t`
#include "uform/utilities/vram_nvidia_schedule.cuh" // `executor_stream_t`, `cuda_arena_t`
#include "uform/utilities/types.hpp"                // `expected`, `expected_t`, the rank-tagged views

namespace unum::uform::train {
using namespace unum::uform::utilities;

#pragma region Numerics

/** NumKong's per-capability kernel shapes the training engine calls, where they
 *  take typed scalars. */
template <encoder::a_product_scalar scalar_>
using dots_pack_kernel = nk_status_t (*)(scalar_ const* b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                         void* b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                         nk_stream_t stream);
template <encoder::a_product_scalar scalar_>
using dots_packed_kernel = nk_status_t (*)(scalar_ const* a, void const* b_packed, nk_f32_t* c, nk_size_t rows,
                                           nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                           void* workspace, nk_size_t workspace_bytes, nk_stream_t stream);
template <encoder::a_product_scalar scalar_>
using dots_symmetric_kernel = nk_status_t (*)(scalar_ const* vectors, nk_size_t vector_count, nk_size_t depth,
                                              nk_size_t stride, nk_f32_t* result, nk_size_t result_stride,
                                              nk_size_t rows_begin, nk_size_t rows_end, void* workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream);
template <encoder::a_product_scalar scalar_>
using attention_pack_kernel = nk_status_t (*)(nk_size_t key_value_head_count, nk_size_t depth,
                                              nk_u32_t const* key_offsets, nk_u32_t const* key_lengths,
                                              nk_size_t segment_count, scalar_ const* keys, nk_size_t key_stride,
                                              scalar_ const* values, nk_size_t value_stride, void* key_value_packed,
                                              nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
template <encoder::a_product_scalar scalar_>
using attention_packed_kernel = nk_status_t (*)(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                                                nk_u32_t const* query_offsets, nk_size_t query_token_count,
                                                nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
                                                scalar_ const* queries, nk_size_t query_stride,
                                                void const* key_value_packed, nk_f32_t* output, nk_size_t output_stride,
                                                nk_f32_t* log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                void* workspace, nk_size_t workspace_bytes, nk_stream_t stream);
template <encoder::a_product_scalar scalar_>
using attention_packed_gradients_kernel = nk_status_t (*)(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const* query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, scalar_ const* queries,
    nk_size_t query_stride, void const* key_value_packed, nk_f32_t const* output, nk_f32_t const* output_gradient,
    nk_size_t output_stride, nk_f32_t const* log_sum_exp, nk_f32_t* query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t* key_gradient, nk_f32_t* value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void* workspace, nk_size_t workspace_bytes, nk_stream_t stream);
using attention_rope_bf16_kernel_t = nk_status_t (*)(nk_bf16_t const* x, nk_f32_t const* cos, nk_f32_t const* sin,
                                                     nk_bf16_t* y, nk_size_t rows, nk_size_t head_count,
                                                     nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                     nk_stream_t stream);
using each_sum_f32_kernel_t = nk_status_t (*)(nk_f32_t const* a, nk_f32_t const* b, nk_size_t count, nk_f32_t* result,
                                              nk_stream_t stream);
using each_rmsnorm_bf16_kernel_t = nk_status_t (*)(nk_bf16_t const* x, nk_f32_t const* gamma, nk_bf16_t* y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
using each_rmscast_bf16_kernel_t = nk_status_t (*)(nk_f32_t const* x, nk_f32_t const* gamma, nk_bf16_t* y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
using each_swiglu_f32_kernel_t = nk_status_t (*)(nk_f32_t const* gate, nk_f32_t const* up, nk_f32_t* y, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                 nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                 nk_stream_t stream);
using each_swiglu_bf16_kernel_t = nk_status_t (*)(nk_bf16_t const* gate, nk_bf16_t const* up, nk_bf16_t* y,
                                                  nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                  nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                  nk_f32_t output_scale, nk_stream_t stream);

/*  The shapes of UForm's fused products, one per operation across block precisions: the scales ride
 *  inside the operands, and the training-only stashes stay empty where nothing trains; the BFloat16
 *  views take NumKong's scalar, as the encoder's kits do. */

/** One owner's loaded fused product kernels. */
using products_t = encoder::vram_nvidia_entries_kit_t::products_t;
using load_products_kernel_t = nk_status_t (*)(products_t& products, executor_stream_t const& stream);
template <encoder::a_product_scalar scalar_>
using swiglu_product_kernel = nk_status_t (*)(products_t const& products, encoder::scaled_rows_view<scalar_> a,
                                              encoder::scaled_pack_view_t packed, nk::tensor_span<nk_bf16_t, 2> silu_up,
                                              f32r2_span_t gate_up, executor_stream_t& stream);
template <encoder::a_block_precision precision_>
using residual_product_kernel = nk_status_t (*)(products_t const& products,
                                                encoder::scaled_rows_view<typename precision_::scalar_t> a,
                                                encoder::scaled_pack_view_t packed,
                                                nk::tensor_view<typename precision_::residual_t, 2> residual,
                                                nk::tensor_span<typename precision_::residual_t, 2> output,
                                                executor_stream_t& stream);
template <encoder::a_product_scalar scalar_>
using qk_norm_rope_product_kernel = nk_status_t (*)(products_t const& products, encoder::scaled_rows_view<scalar_> a,
                                                    encoder::scaled_pack_view_t packed, f32r2_view_t temporal_angles,
                                                    f32r2_view_t height_angles, f32r2_view_t width_angles,
                                                    i16r2_view_t coords, f32_t epsilon, nk::tensor_span<scalar_, 2> qkv,
                                                    f32r2_span_t inverse_rms, executor_stream_t& stream);
template <encoder::a_product_scalar scalar_>
using swiglu_backward_product_kernel = nk_status_t (*)(products_t const& products, encoder::scaled_rows_view<scalar_> a,
                                                       encoder::scaled_pack_view_t packed, f32r2_view_t gate_up,
                                                       nk::tensor_span<nk_bf16_t, 2> gate_up_grad,
                                                       executor_stream_t& stream);

/** The products and attention kernels one block precision runs, each its GPU class's own kit's,
 *  null where that kit lacks them: the training-only ones in a precision nothing trains, and the
 *  fused products in a kit without them, so its blocks take the split path. */
template <encoder::a_block_precision precision_>
struct precision_numerics {
    using scalar_t = typename precision_::scalar_t;

    nk_dots_pack_size_punned_t pack_size = nullptr;
    dots_pack_kernel<scalar_t> pack = nullptr;
    dots_pack_kernel<scalar_t> pack_transposed = nullptr;
    dots_packed_kernel<scalar_t> multiply = nullptr;
    nk_dots_packed_workspace_punned_t multiply_workspace = nullptr;
    dots_symmetric_kernel<scalar_t> symmetric = nullptr;
    nk_attention_pack_size_punned_t attention_pack_size = nullptr;
    attention_pack_kernel<scalar_t> attention_pack = nullptr;
    attention_packed_kernel<scalar_t> attend = nullptr;
    attention_packed_gradients_kernel<scalar_t> attend_gradients = nullptr;
    load_products_kernel_t load_products = nullptr;
    swiglu_product_kernel<scalar_t> swiglu_product = nullptr;
    residual_product_kernel<precision_> residual_product = nullptr;
    qk_norm_rope_product_kernel<scalar_t> qk_norm_rope_product = nullptr;
    swiglu_backward_product_kernel<scalar_t> swiglu_backward_product = nullptr;
};

/** One @ref precision_numerics record per block precision the engine runs. */
using block_precisions_t = encoder::block_precisions<precision_numerics>;

/** The NumKong kernels the training engine calls, each the GPU class's own: the element-wise ones
 *  every precision shares, and one record per block precision, read as @c of<precision_t>() ;
 *  @c src/ fills it. */
struct gpu_numerics_t {
    attention_rope_bf16_kernel_t rope_bf16 = nullptr;
    nk_kernel_cast_punned_t cast = nullptr;
    each_sum_f32_kernel_t sum_f32 = nullptr;
    each_rmsnorm_bf16_kernel_t rmsnorm_bf16 = nullptr;
    each_rmscast_bf16_kernel_t rmscast_bf16 = nullptr;
    each_swiglu_f32_kernel_t swiglu_f32 = nullptr;
    each_swiglu_bf16_kernel_t swiglu_bf16 = nullptr;
    block_precisions_t precisions {};

    template <encoder::a_block_precision precision_>
    constexpr precision_numerics<precision_>& of() noexcept {
        return precisions.template of<precision_>();
    }
    template <encoder::a_block_precision precision_>
    constexpr precision_numerics<precision_> const& of() const noexcept {
        return precisions.template of<precision_>();
    }
};

#pragma endregion Numerics

/** The bytes the pack of a @b [columns,depth] BFloat16 B operand takes under @p numerics . */
[[nodiscard]] expected<std::size_t> pack_bytes_bf16(std::size_t columns, std::size_t depth,
                                                    gpu_numerics_t const& numerics) noexcept;

/** Allocate off @p arena a buffer for the NumKong pack of a @b [columns,depth]
 *  BFloat16 B operand. */
[[nodiscard]] expected<b8r1_tensor_arena_t> allocate_pack_bf16(std::size_t columns, std::size_t depth,
                                                               gpu_numerics_t const& numerics,
                                                               cuda_arena_t& arena) noexcept;

/** Enqueue NumKong's pack of @p b , read row-major as the @b [columns,depth] B operand of
 *  @ref multiply_bf16 , into @p packed , sized by @ref pack_bytes_bf16 . */
[[nodiscard]] expected_t pack_bf16(bf16r2_view_t b, b8r1_span_t packed, gpu_numerics_t const& numerics,
                                   executor_stream_t& stream) noexcept;

/** Enqueue NumKong's pack of the @b [columns,depth] B operand whose transpose @p b_transposed
 *  holds, read row-major as @b [depth,columns] , into @p packed : the bytes @ref pack_bf16 writes
 *  for B itself, without staging B. */
[[nodiscard]] expected_t pack_transposed_bf16(bf16r2_view_t b_transposed, b8r1_span_t packed,
                                              gpu_numerics_t const& numerics, executor_stream_t& stream) noexcept;

/** Enqueue the Float32 product @c c=a · Bᵀ against @p packed_b , the pack of a @b [columns,depth]
 *  B with @c columns=c.extent(1) and @c depth=a.extent(1) , splitting the depth as far as
 *  @p workspace , sized by @ref multiply_workspace_bytes_bf16 , allows; an empty one keeps it
 *  whole. NumKong products replay bit-identically. */
[[nodiscard]] expected_t multiply_bf16(bf16r2_view_t a, b8r1_view_t packed_b, f32r2_span_t c, b8r1_span_t workspace,
                                       gpu_numerics_t const& numerics, executor_stream_t& stream) noexcept;

/** Pack @p weight @b [outputs,inputs] as the B operand of its forward product into @p packed , and
 *  its transpose as that of its data gradient into @p packed_transposed . Call once per optimizer
 *  step, after the weights change. */
[[nodiscard]] expected_t pack_weight_bf16(bf16r2_view_t weight, b8r1_span_t packed, b8r1_span_t packed_transposed,
                                          gpu_numerics_t const& numerics, executor_stream_t& stream) noexcept;

/** The workspace bytes @ref multiply_bf16 runs fastest with for a @b [rows,depth] A against a
 *  @b [columns,depth] B under @p numerics on @p stream 's device, where NumKong splits the depth
 *  into slices it sums in a fixed order. */
[[nodiscard]] expected<std::size_t> multiply_workspace_bytes_bf16(std::size_t rows, std::size_t columns,
                                                                  std::size_t depth, gpu_numerics_t const& numerics,
                                                                  executor_stream_t const& stream) noexcept;

/**
 *  @brief One weight gradient @c dW=dYᵀ · X : transposes @p output_grad with token rows padded
 *      to 8, since NumKong reads A row-major, packs @c Xᵀ straight from @p input , multiplies
 *      @c dYᵀ by it, and narrows the Float32 product into @p weight_grad .
 *  @param[in] output_grad @b [tokens,outputs] the product's BFloat16 output gradient.
 *  @param[in] input @b [tokens,inputs] the product's forward A operand.
 *  @param[out] weight_grad @b [outputs,inputs] the contiguous BFloat16 weight gradient.
 *  @param[in] transposed_grad At least <tt>outputs × round_up(tokens,8)</tt> scalars of scratch.
 *  @param[in] packed_input At least @ref pack_bytes_bf16 of @c [inputs,tokens] .
 *  @param[in] product At least @c outputs · inputs Float32 scalars of scratch.
 *  @param[in] workspace At least @ref multiply_workspace_bytes_bf16 of @c [outputs,inputs,tokens] ,
 *      or empty for the unsplit product.
 *  @param[in,out] stream The stream every launch enqueues on.
 */
[[nodiscard]] expected_t weight_gradient_bf16(bf16r2_view_t output_grad, bf16r2_view_t input, bf16r2_span_t weight_grad,
                                              bf16r1_span_t transposed_grad, b8r1_span_t packed_input,
                                              f32r1_span_t product, b8r1_span_t workspace,
                                              gpu_numerics_t const& numerics, executor_stream_t& stream) noexcept;

} // namespace unum::uform::train
