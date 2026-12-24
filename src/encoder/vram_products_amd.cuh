/**
 *  @file src/encoder/vram_products_amd.cuh
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The CDNA tiers of the fused products of @c vram_products.cuh : NumKong's MFMA and WMMA
 *      mainloops, the place of each of their sums, and AMD's conversions.
 *
 *  They compile device-only by HIP-Clang into the @c uform_products_amd bundle, one code object
 *  per gfx target, each running its own generation's mainloop under the same kernel names.
 *
 *  On CDNA3 and CDNA4 four 64-lane wavefronts own a @b [128,128] output tile, and lane @c lane of
 *  wavefront @c wave holds element @c element of row tile @c row_tile and column tile
 *  @c column_tile of its 16 × 16 MFMA outputs at
 *
 *  @verbatim
 *  row    = 64 · (wave >> 1) + 16 · row_tile + 4 · (lane >> 4) + element
 *  column = 64 · (wave & 1) + 16 · column_tile + (lane & 15)
 *  @endverbatim
 *
 *  and on CDNA5 eight 32-lane wavefronts hold their 16 × 16 WMMA outputs at
 *
 *  @verbatim
 *  row    = 64 · (wave >> 2) + 16 · row_tile + 8 · (lane >> 4) + element
 *  column = 32 · (wave & 3) + 16 · column_tile + (lane & 15)
 *  @endverbatim
 */
#pragma once
#include <cmath>   // `std::frexp`, `std::fma`
#include <cstdint> // `std::uint32_t`

#include <bit> // `std::bit_cast` — the rescale's powers of two

#include <hip/hip_runtime.h> // `__global__`, `blockIdx`, `__syncthreads`

#include <numkong/types.h> // `NUMKONG_TARGET_ROCM`, which the bundle turns off below

#undef NUMKONG_TARGET_ROCM
#define NUMKONG_TARGET_ROCM 0 // NumKong's entries ship in its own units; this bundle takes its device helpers
#undef NUMKONG_TARGET_CDNA3
#define NUMKONG_TARGET_CDNA3 0
#undef NUMKONG_TARGET_CDNA4
#define NUMKONG_TARGET_CDNA4 0
#undef NUMKONG_TARGET_CDNA5
#define NUMKONG_TARGET_CDNA5 0

#include <numkong/cast/simt.cuh>  // `nk_f32_to_bf16_simt_`, `nk_f32_to_e4m3_simt_`
#include <numkong/dots/cdna5.cuh> // `nk_cross_tile_mainloop_bf16_cdna{3,4,5}_`, the piece walk
#include <numkong/each/rocm.cuh>  // `nk_swiglu_scaled_rocm_`, `nk_each_rms_scale_f32_simt_`

#include "encoder/vram_products.cuh" // the product bodies every tier shares

/** AMD's conversions and the math the product bodies call. */
struct amd_scalars_t {
    [[nodiscard]] static __device__ __forceinline__ nk_bf16_t narrow(f32_t value) noexcept {
        nk_bf16_t narrow {};
        nk_f32_to_bf16_simt_(&value, &narrow);
        return narrow;
    }
    [[nodiscard]] static __device__ __forceinline__ f32_t widen(nk_bf16_t value) noexcept {
        f32_t wide = 0;
        nk_bf16_to_f32_simt_(&value, &wide);
        return wide;
    }
    [[nodiscard]] static __device__ __forceinline__ nk_e4m3_t narrow_e4m3(f32_t value) noexcept {
        nk_e4m3_t narrow {};
        nk_f32_to_e4m3_simt_(&value, &narrow);
        return narrow;
    }
    [[nodiscard]] static __device__ __forceinline__ f32_t swiglu(f32_t gate, f32_t up) noexcept {
        return nk_swiglu_scaled_rocm_(gate, 1.0f, up, 1.0f);
    }
    static __device__ __forceinline__ void sincos(f32_t angle, f32_t* sine, f32_t* cosine) noexcept {
        sincosf(angle, sine, cosine);
    }
    [[nodiscard]] static __device__ __forceinline__ f32_t fma(f32_t a, f32_t b, f32_t c) noexcept {
        return std::fma(a, b, c);
    }
    [[nodiscard]] static __device__ __forceinline__ f32_t frexp(f32_t value, int* exponent) noexcept {
        return std::frexp(value, exponent);
    }
    [[nodiscard]] static __device__ __forceinline__ f32_t power_of_two(int exponent) noexcept {
        return std::bit_cast<f32_t>(static_cast<std::uint32_t>(exponent + 127) << 23);
    }
};

/** The CDNA3 and CDNA4 tier over the MFMA mainloop @p mainloop_ of one input scalar. */
template <auto mainloop_>
struct cdna3_tier {
    using shared_t = nk_cross_shared_cdna3_t;
    using scalars_t = amd_scalars_t;
    using accumulators_t = nk_cross_accumulators_cdna3_t;
    static constexpr unsigned tile_k = nk_cross_tile_cdna3_k, threads_k = nk_cross_threads_cdna3_k;
    static constexpr unsigned step_bytes_k = nk_cross_slab_bytes_cdna3_k;

    [[nodiscard]] static __device__ __forceinline__ bool mainloop(shared_t* shared,
                                                                  nk_cross_tile_arguments_t const* arguments,
                                                                  nk_cross_piece_t const& piece,
                                                                  accumulators_t& accumulators,
                                                                  nk_cross_tile_position_t* position) noexcept {
        return mainloop_(shared, nk_cross_metric_dot_k, whole_band_k, arguments, piece, &accumulators, position);
    }

    template <typename visit_type_>
    static __device__ __forceinline__ void for_each_sum(accumulators_t const& accumulators,
                                                        visit_type_ const& visit) noexcept {
        unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
#pragma unroll 4
                for (unsigned element = 0; element != 4; ++element)
                    visit((wave >> 1) * 64 + row_tile * 16 + (lane >> 4) * 4 + element,
                          (wave & 1) * 64 + column_tile * 16 + (lane & 15),
                          accumulators.sums[row_tile][column_tile][element].f);
    }
};

/** The CDNA5 tier over the WMMA mainloop @p mainloop_ of one input scalar. */
template <auto mainloop_>
struct cdna5_tier {
    using shared_t = nk_cross_shared_cdna3_t;
    using scalars_t = amd_scalars_t;
    using accumulators_t = nk_cross_accumulators_cdna5_t;
    static constexpr unsigned tile_k = nk_cross_tile_cdna5_k, threads_k = nk_cross_threads_cdna5_k;
    static constexpr unsigned step_bytes_k = nk_cross_slab_bytes_cdna3_k;

    [[nodiscard]] static __device__ __forceinline__ bool mainloop(shared_t* shared,
                                                                  nk_cross_tile_arguments_t const* arguments,
                                                                  nk_cross_piece_t const& piece,
                                                                  accumulators_t& accumulators,
                                                                  nk_cross_tile_position_t* position) noexcept {
        return mainloop_(shared, nk_cross_metric_dot_k, whole_band_k, arguments, piece, &accumulators, position);
    }

    template <typename visit_type_>
    static __device__ __forceinline__ void for_each_sum(accumulators_t const& accumulators,
                                                        visit_type_ const& visit) noexcept {
        unsigned const lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 2
            for (unsigned column_tile = 0; column_tile != 2; ++column_tile)
#pragma unroll 8
                for (unsigned element = 0; element != 8; ++element)
                    visit((wave >> 2) * 64 + row_tile * 16 + (lane >> 4) * 8 + element,
                          (wave & 3) * 32 + column_tile * 16 + (lane & 15),
                          accumulators.sums[row_tile][column_tile][element].f);
    }
};

#if defined(__gfx1250__) || defined(__gfx1251__)
using bf16_cdna_tier_t = cdna5_tier<nk_cross_tile_mainloop_bf16_cdna5_>;
#elif defined(__gfx950__)
using bf16_cdna_tier_t = cdna3_tier<nk_cross_tile_mainloop_bf16_cdna4_>;
#else
using bf16_cdna_tier_t = cdna3_tier<nk_cross_tile_mainloop_bf16_cdna3_>;
#endif // the gfx target this code object compiles for

/** __grid_size__ @c [tiles,1,1] of 256 threads and the tier's static shared memory, as every
 *  kernel of this bundle. */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_cdna3_k, 1)
    uform_swiglu_product_bf16_cdna_kernel(bf16r2_view_t a, b8r1_view_t packed, bf16r2_span_t silu_up) {
    swiglu_product<bf16_cdna_tier_t>(a, packed, unscaled_t {}, silu_up, no_stash_t {});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_cdna3_k, 1)
    uform_residual_product_bf16_cdna_kernel(bf16r2_view_t a, b8r1_view_t packed, f32r2_view_t residual,
                                            f32r2_span_t output) {
    residual_product<bf16_cdna_tier_t>(a, packed, residual, output);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_cdna3_k, 1)
    uform_qk_norm_rope_product_bf16_cdna_kernel(bf16r2_view_t a, b8r1_view_t packed, rope_grids_t angles,
                                                i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv) {
    qk_norm_rope_product<bf16_cdna_tier_t>(a, packed, unscaled_t {}, angles, coords, epsilon, qkv.extent(1),
                                           no_stash_t {}, bf16_heads_store<amd_scalars_t> {qkv});
}
