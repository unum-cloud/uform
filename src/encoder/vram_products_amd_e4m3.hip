/**
 *  @file src/encoder/vram_products_amd_e4m3.hip
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The @c uform_products_amd bundle of a build whose @c UFORM_ENCODER_DTYPES keeps E4M3:
 *      every product of @c vram_products_amd.cuh , plus the E4M3 products of the inference twin
 *      on CDNA4 and CDNA5, which CMake compiles in place of @c vram_products_amd.hip .
 *
 *  The twin's activations carry one scale per token and its weights one descale each. CDNA3's
 *  E4M3 mainloop folds 64-wide tiles that hold no whole head, so its code object carries none of
 *  these products and its towers compose NumKong's product with UForm's own rescale.
 */
#include "encoder/vram_products_amd.cuh" // the CDNA tiers, their BFloat16 kernels and NumKong's mainloops

#if defined(__gfx1250__) || defined(__gfx1251__) || defined(__gfx950__)

#if defined(__gfx950__)
using e4m3_cdna_tier_t = cdna3_tier<nk_cross_tile_mainloop_e4m3_cdna4_>;
#else
using e4m3_cdna_tier_t = cdna5_tier<nk_cross_tile_mainloop_e4m3_cdna5_>;
#endif // the gfx target this code object compiles for

/** The rescale of one launch's E4M3 sums, by @p token_scales and the weight's one @p descale ;
 *  CDNA4's MFMA and CDNA5's WMMA multiply the codes as they are, so no power of two remains. */
[[nodiscard]] static __device__ token_rescale<amd_scalars_t> rescaled(f32r1_view_t token_scales,
                                                                      f32r1_view_t descale) noexcept {
    return {token_scales, descale[0], 0};
}

/** SwiGLU over the E4M3 @c a · Bᵀ , both products rescaled by @p token_scales and @p descale in
 *  Float32, into @p silu_up , rounded once to BFloat16. */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_cdna3_k, 1)
    uform_swiglu_product_e4m3_cdna_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                          f32r1_view_t descale, bf16r2_span_t silu_up) {
    swiglu_product<e4m3_cdna_tier_t>(a, packed, rescaled(token_scales, descale), silu_up, no_stash_t {});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_cdna3_k, 1)
    uform_residual_product_e4m3_cdna_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                            f32r1_view_t descale, bf16r2_view_t residual, bf16r2_span_t output) {
    residual_product_e4m3<e4m3_cdna_tier_t>(a, packed, rescaled(token_scales, descale), residual, output);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_cdna3_k, 1)
    uform_qk_norm_rope_product_e4m3_cdna_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                                f32r1_view_t descale, rope_grids_t angles, i16r2_view_t coords,
                                                f32_t epsilon, e4m3r2_span_t qkv) {
    qk_norm_rope_product<e4m3_cdna_tier_t>(a, packed, rescaled(token_scales, descale), angles, coords, epsilon,
                                           qkv.extent(1), no_stash_t {}, e4m3_heads_store<amd_scalars_t> {qkv});
}

#endif // CDNA4 and CDNA5, whose E4M3 mainloops tile whole heads
