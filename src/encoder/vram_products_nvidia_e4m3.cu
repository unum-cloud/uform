/**
 *  @file src/encoder/vram_products_nvidia_e4m3.cu
 *  @author Ash Vardanian
 *  @date December 19, 2026
 *  @brief The @c uform_products_nvidia bundle of a build whose @c UFORM_ENCODER_DTYPES keeps E4M3:
 *      every product of @c vram_products_nvidia.cuh , plus the E4M3 products of the inference twin,
 *      which CMake compiles in place of @c vram_products_nvidia.cu .
 *
 *  The twin's activations carry one scale per token and its weights one descale each. Each entry
 *  is one composition of NumKong's own kernels: the E4M3 product into Float32, its rescale, then
 *  SwiGLU, the residual sum or the QK-norm and rotation, rounded once.
 */
#include "encoder/vram_products_nvidia.cuh" // the products every build shares, and NumKong's E4M3 helpers

#if (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && \
     __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300) ||                                           \
    (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1200 && __CUDA_ARCH_SPECIFIC__ < 1300)

/** The power of two scaling an E4M3 sum: consumer Blackwell's FP8 MMA multiplies the codes as
 *  they are. */
static constexpr int e4m3_product_exponent_k = 0;

/** The E4M3 tier: consumer Blackwell's FP8 MMA. */
using e4m3_ampere_tier_t = ampere_tier<nk_cross_tile_mainloop_e4m3_blackwellrtx_>;

#else

/** The power of two scaling an E4M3 sum: Ampere's F16 MMA multiplies codes widened at 2⁻⁸ each,
 *  so a sum is the product over 2¹⁶. */
static constexpr int e4m3_product_exponent_k = 16;

/** The E4M3 tier: Ampere's F16 MMA over widened codes. */
using e4m3_ampere_tier_t = ampere_tier<nk_cross_tile_mainloop_e4m3_ampere_>;

#endif // the consumer Blackwell family, by family or by its specific codes

/** The rescale of one launch's E4M3 sums, by @p token_scales and the weight's one @p descale . */
[[nodiscard]] static __device__ token_rescale<nvidia_scalars_t> rescaled(f32r1_view_t token_scales,
                                                                         f32r1_view_t descale) noexcept {
    return {token_scales, descale[0], e4m3_product_exponent_k};
}

/** SwiGLU over the E4M3 @c a · Bᵀ , both products rescaled by @p token_scales and @p descale in
 *  Float32, into @p silu_up , rounded once to BFloat16. */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_swiglu_product_e4m3_ampere_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                            f32r1_view_t descale, bf16r2_span_t silu_up) {
    swiglu_product<e4m3_ampere_tier_t>(a, packed, rescaled(token_scales, descale), silu_up, no_stash_t {});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_residual_product_e4m3_ampere_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                              f32r1_view_t descale, bf16r2_view_t residual, bf16r2_span_t output) {
    residual_product_e4m3<e4m3_ampere_tier_t>(a, packed, rescaled(token_scales, descale), residual, output);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_qk_norm_rope_product_e4m3_ampere_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                                  f32r1_view_t descale, rope_grids_t angles, i16r2_view_t coords,
                                                  f32_t epsilon, e4m3r2_span_t qkv) {
    qk_norm_rope_product<e4m3_ampere_tier_t>(a, packed, rescaled(token_scales, descale), angles, coords, epsilon,
                                             qkv.extent(1), no_stash_t {}, e4m3_heads_store<nvidia_scalars_t> {qkv});
}

#if UFORM_PRODUCTS_BLACKWELL_

/** The datacenter Blackwell E4M3 tier, whose FP8 @c tcgen05 products leave the codes' own sums. */
using e4m3_blackwell_tier_t = blackwell_tier<nk_cross_tile_mainloop_e4m3_blackwell_>;

/** The rescale of one launch's E4M3 sums on datacenter Blackwell, which leaves no power of two. */
[[nodiscard]] static __device__ token_rescale<nvidia_scalars_t> blackwell_rescaled(f32r1_view_t token_scales,
                                                                                   f32r1_view_t descale) noexcept {
    return {token_scales, descale[0], 0};
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_swiglu_product_e4m3_blackwell_kernel(e4m3r2_view_t a,
                                               __grid_constant__ nk_cross_tile_arguments_blackwell_t const record,
                                               f32r1_view_t token_scales, f32r1_view_t descale, bf16r2_span_t silu_up) {
    swiglu_product<e4m3_blackwell_tier_t>(a, &record, blackwell_rescaled(token_scales, descale), silu_up,
                                          no_stash_t {});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_residual_product_e4m3_blackwell_kernel(e4m3r2_view_t a,
                                                 __grid_constant__ nk_cross_tile_arguments_blackwell_t const record,
                                                 f32r1_view_t token_scales, f32r1_view_t descale,
                                                 bf16r2_view_t residual, bf16r2_span_t output) {
    residual_product_e4m3<e4m3_blackwell_tier_t>(a, &record, blackwell_rescaled(token_scales, descale), residual,
                                                 output);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_qk_norm_rope_product_e4m3_blackwell_kernel(e4m3r2_view_t a,
                                                     __grid_constant__ nk_cross_tile_arguments_blackwell_t const record,
                                                     f32r1_view_t token_scales, f32r1_view_t descale,
                                                     rope_grids_t angles, i16r2_view_t coords, f32_t epsilon,
                                                     e4m3r2_span_t qkv) {
    qk_norm_rope_product<e4m3_blackwell_tier_t>(a, &record, blackwell_rescaled(token_scales, descale), angles, coords,
                                                epsilon, qkv.extent(1), no_stash_t {},
                                                e4m3_heads_store<nvidia_scalars_t> {qkv});
}

#endif // UFORM_PRODUCTS_BLACKWELL_
