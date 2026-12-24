/**
 *  @file src/encoder/vram_products_nvidia.cuh
 *  @author Ash Vardanian
 *  @date December 18, 2026
 *  @brief The NVIDIA tiers of the fused products of @c vram_products.cuh : NumKong's @c mma.sync ,
 *      Hopper @c wgmma and datacenter Blackwell @c tcgen05 mainloops, where each of their sums
 *      lands, and the conversions NVIDIA's instructions run.
 *
 *  They compile device-only into the @c uform_products_nvidia bundle, which each caller loads per
 *  device. Both bundle units include this header: @c vram_products_nvidia.cu alone, and
 *  @c vram_products_nvidia_e4m3.cu with the E4M3 products of the inference twin.
 *
 *  Four warps own a @b [128,128] output tile, and thread @c lane of warp @c warp holds accumulator
 *  @c element of row tile @c row_tile and column tile @c column_tile at
 *
 *  @verbatim
 *  row    = 64 · (warp >> 1) + 16 · row_tile + 8 · (element >> 1) + lane / 4
 *  column = 64 · (warp & 1) + 8 · column_tile + 2 · (lane & 3) + (element & 1)
 *  @endverbatim
 */
#pragma once
#include <cmath>   // `std::frexp`, `std::fma`
#include <cstdint> // `std::uint32_t`

#include <bit> // `std::bit_cast` — the rescale's powers of two

#include <numkong/types.h> // `NUMKONG_TARGET_CUDA`, which the bundle turns off below

#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0 // NumKong's entries ship in its own units; this bundle takes its device helpers
#undef NUMKONG_TARGET_AMPERE
#define NUMKONG_TARGET_AMPERE 0
#undef NUMKONG_TARGET_ADA
#define NUMKONG_TARGET_ADA 0
#undef NUMKONG_TARGET_BLACKWELLRTX
#define NUMKONG_TARGET_BLACKWELLRTX 0
#undef NUMKONG_TARGET_HOPPER
#define NUMKONG_TARGET_HOPPER 0
#undef NUMKONG_TARGET_BLACKWELL
#define NUMKONG_TARGET_BLACKWELL 0

#include <numkong/cast/ada.cuh>          // `nk_f32_to_e4m3_ada_`, for the E4M3 unit
#include <numkong/cast/ampere.cuh>       // `nk_f32_to_bf16_ampere_`
#include <numkong/dots/ampere.cuh>       // `nk_cross_tile_mainloop_bf16_ampere_`, the piece walk
#include <numkong/dots/blackwell.cuh>    // `nk_cross_tile_mainloop_bf16_blackwell_`, its tensor memory
#include <numkong/dots/blackwellrtx.cuh> // `nk_cross_tile_mainloop_e4m3_blackwellrtx_`, for the E4M3 unit
#include <numkong/dots/hopper.cuh>       // `nk_cross_tile_mainloop_bf16_hopper_`, for the Hopper tier
#include <numkong/each/cuda.cuh>         // `nk_swiglu_scaled_cuda_`, `nk_each_rms_scale_f32_simt_`

#include "encoder/vram_products.cuh" // the product bodies every tier shares

/** NVIDIA's conversions and the math the product bodies call. */
struct nvidia_scalars_t {
    [[nodiscard]] static __device__ __forceinline__ nk_bf16_t narrow(f32_t value) noexcept {
        nk_bf16_t narrow {};
        nk_f32_to_bf16_ampere_(&value, &narrow);
        return narrow;
    }
    [[nodiscard]] static __device__ __forceinline__ f32_t widen(nk_bf16_t value) noexcept {
        f32_t wide = 0;
        nk_bf16_to_f32_simt_(&value, &wide);
        return wide;
    }
    [[nodiscard]] static __device__ __forceinline__ nk_e4m3_t narrow_e4m3(f32_t value) noexcept {
        nk_e4m3_t narrow {};
        // Ada's one saturating instruction, where the device has it
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        nk_f32_to_e4m3_ada_(&value, &narrow);
#else
        nk_f32_to_e4m3_simt_(&value, &narrow);
#endif
        return narrow;
    }
    [[nodiscard]] static __device__ __forceinline__ f32_t swiglu(f32_t gate, f32_t up) noexcept {
        return nk_swiglu_scaled_cuda_(gate, 1.0f, up, 1.0f);
    }
    static __device__ __forceinline__ void sincos(f32_t angle, f32_t* sine, f32_t* cosine) noexcept {
        ::sincos(angle, sine, cosine);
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

/** The Ampere-class tier over the mainloop @p mainloop_ of one input scalar. */
template <auto mainloop_>
struct ampere_tier {
    using shared_t = nk_cross_shared_ampere_t;
    using scalars_t = nvidia_scalars_t;
    struct accumulators_t {
        nk_fui32_t sums[4][8][4];
    };
    static constexpr unsigned tile_k = nk_cross_tile_ampere_k, threads_k = nk_cross_threads_ampere_k;
    static constexpr unsigned step_bytes_k = nk_cross_slab_bytes_ampere_k;

    [[nodiscard]] static __device__ __forceinline__ bool mainloop(shared_t* shared,
                                                                  nk_cross_tile_arguments_t const* arguments,
                                                                  nk_cross_piece_t const& piece,
                                                                  accumulators_t& accumulators,
                                                                  nk_cross_tile_position_t* position) noexcept {
        return mainloop_(shared, nk_cross_metric_dot_k, whole_band_k, arguments, piece, accumulators.sums, position);
    }

    template <typename visit_type_>
    static __device__ __forceinline__ void for_each_sum(accumulators_t const& accumulators,
                                                        visit_type_ const& visit) noexcept {
        unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 8
            for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
#pragma unroll 4
                for (unsigned element = 0; element != 4; ++element)
                    visit((warp >> 1) * 64 + row_tile * 16 + (element >> 1) * 8 + (lane >> 2),
                          (warp & 1) * 64 + column_tile * 8 + (lane & 3) * 2 + (element & 1),
                          accumulators.sums[row_tile][column_tile][element].f);
    }
};

using bf16_ampere_tier_t = ampere_tier<nk_cross_tile_mainloop_bf16_ampere_>;

/** __grid_size__ @c [tiles,1,1] of 128 threads, 48 KiB of static shared memory, as every kernel
 *  of this tier. */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_swiglu_product_bf16_ampere_kernel(bf16r2_view_t a, b8r1_view_t packed, bf16r2_span_t silu_up) {
    swiglu_product<bf16_ampere_tier_t>(a, packed, unscaled_t {}, silu_up, no_stash_t {});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_swiglu_product_stash_bf16_ampere_kernel(bf16r2_view_t a, b8r1_view_t packed, bf16r2_span_t silu_up,
                                                  f32r2_span_t gate_up) {
    swiglu_product<bf16_ampere_tier_t>(a, packed, unscaled_t {}, silu_up, gate_up);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_residual_product_bf16_ampere_kernel(bf16r2_view_t a, b8r1_view_t packed, f32r2_view_t residual,
                                              f32r2_span_t output) {
    residual_product<bf16_ampere_tier_t>(a, packed, residual, output);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_qk_norm_rope_product_bf16_ampere_kernel(bf16r2_view_t a, b8r1_view_t packed, rope_grids_t angles,
                                                  i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv) {
    qk_norm_rope_product<bf16_ampere_tier_t>(a, packed, unscaled_t {}, angles, coords, epsilon, qkv.extent(1),
                                             no_stash_t {}, bf16_heads_store<nvidia_scalars_t> {qkv});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_qk_norm_rope_product_stash_bf16_ampere_kernel(bf16r2_view_t a, b8r1_view_t packed, rope_grids_t angles,
                                                        i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv,
                                                        f32r2_span_t inverse_rms) {
    qk_norm_rope_product<bf16_ampere_tier_t>(a, packed, unscaled_t {}, angles, coords, epsilon, qkv.extent(1),
                                             inverse_rms, bf16_heads_store<nvidia_scalars_t> {qkv});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_swiglu_backward_product_bf16_ampere_kernel(bf16r2_view_t a, b8r1_view_t packed, f32r2_view_t gate_up,
                                                     bf16r2_span_t gate_up_grad) {
    swiglu_backward_product<bf16_ampere_tier_t>(a, packed, gate_up, gate_up_grad);
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)

/**
 *  @brief Hopper's tier over the warpgroup-MMA mainloop @p mainloop_ of one input scalar.
 *
 *  Two warpgroups own a @b [128,128] output tile, and thread @c thread holds accumulator
 *  @c [column_tile,half,element] where NumKong's own tile store reads it:
 *
 *  @verbatim
 *  row    = 64 · (thread >> 7) + 16 · warp + 8 · half + lane / 4
 *  column = 8 · column_tile + 2 · (lane & 3) + element
 *  @endverbatim
 */
template <auto mainloop_>
struct hopper_tier {

    /** NumKong's Ampere ring, every stage of which starts on the 1024-byte boundary its swizzle
     *  needs. */
    struct alignas(1024) shared_t {
        nk_cross_shared_ampere_t mainloop;
    };
    using scalars_t = nvidia_scalars_t;
    struct accumulators_t {
        nk_fui32_t sums[64];
    };
    static constexpr unsigned tile_k = nk_cross_tile_hopper_k, threads_k = nk_cross_threads_hopper_k;
    static constexpr unsigned step_bytes_k = nk_cross_slab_bytes_bf16_hopper_k;

    [[nodiscard]] static __device__ __forceinline__ bool mainloop(shared_t* shared,
                                                                  nk_cross_tile_arguments_t const* arguments,
                                                                  nk_cross_piece_t const& piece,
                                                                  accumulators_t& accumulators,
                                                                  nk_cross_tile_position_t* position) noexcept {
        return mainloop_(&shared->mainloop, nk_cross_metric_dot_k, whole_band_k, arguments, piece, accumulators.sums,
                         position);
    }

    template <typename visit_type_>
    static __device__ __forceinline__ void for_each_sum(accumulators_t const& accumulators,
                                                        visit_type_ const& visit) noexcept {
        unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3;
        unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
        nk::tensor_view<nk_fui32_t, 3> const sums {accumulators.sums, {16, 2, 2}};
#pragma unroll 16
        for (unsigned column_tile = 0; column_tile != 16; ++column_tile)
#pragma unroll 2
            for (unsigned half = 0; half != 2; ++half)
#pragma unroll 2
                for (unsigned element = 0; element != 2; ++element)
                    visit(warpgroup_row + warp * 16 + half * 8 + (lane >> 2),
                          column_tile * 8 + (lane & 3) * 2 + element, sums[column_tile, half, element].f);
    }
};

using bf16_hopper_tier_t = hopper_tier<nk_cross_tile_mainloop_bf16_hopper_>;

/** __grid_size__ @c [tiles,1,1] of 256 threads, as every kernel of this tier, which only the
 *  @c 90a code carries. */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_hopper_k, 1)
    uform_swiglu_product_bf16_hopper_kernel(bf16r2_view_t a, b8r1_view_t packed, bf16r2_span_t silu_up) {
    swiglu_product<bf16_hopper_tier_t>(a, packed, unscaled_t {}, silu_up, no_stash_t {});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_hopper_k, 1)
    uform_swiglu_product_stash_bf16_hopper_kernel(bf16r2_view_t a, b8r1_view_t packed, bf16r2_span_t silu_up,
                                                  f32r2_span_t gate_up) {
    swiglu_product<bf16_hopper_tier_t>(a, packed, unscaled_t {}, silu_up, gate_up);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_hopper_k, 1)
    uform_residual_product_bf16_hopper_kernel(bf16r2_view_t a, b8r1_view_t packed, f32r2_view_t residual,
                                              f32r2_span_t output) {
    residual_product<bf16_hopper_tier_t>(a, packed, residual, output);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_hopper_k, 1)
    uform_qk_norm_rope_product_bf16_hopper_kernel(bf16r2_view_t a, b8r1_view_t packed, rope_grids_t angles,
                                                  i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv) {
    qk_norm_rope_product<bf16_hopper_tier_t>(a, packed, unscaled_t {}, angles, coords, epsilon, qkv.extent(1),
                                             no_stash_t {}, bf16_heads_store<nvidia_scalars_t> {qkv});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_hopper_k, 1)
    uform_qk_norm_rope_product_stash_bf16_hopper_kernel(bf16r2_view_t a, b8r1_view_t packed, rope_grids_t angles,
                                                        i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv,
                                                        f32r2_span_t inverse_rms) {
    qk_norm_rope_product<bf16_hopper_tier_t>(a, packed, unscaled_t {}, angles, coords, epsilon, qkv.extent(1),
                                             inverse_rms, bf16_heads_store<nvidia_scalars_t> {qkv});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_hopper_k, 1)
    uform_swiglu_backward_product_bf16_hopper_kernel(bf16r2_view_t a, b8r1_view_t packed, f32r2_view_t gate_up,
                                                     bf16r2_span_t gate_up_grad) {
    swiglu_backward_product<bf16_hopper_tier_t>(a, packed, gate_up, gate_up_grad);
}

#endif // defined(__CUDA_ARCH_FEAT_SM90_ALL)

/** Whether this code object is datacenter Blackwell's, by family or by its specific codes, the only
 *  one whose tensor cores run NumKong's @c tcgen05 mainloops. */
#if (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000 && \
     __CUDA_ARCH_FAMILY_SPECIFIC__ < 1100) ||                                           \
    (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1000 && __CUDA_ARCH_SPECIFIC__ < 1100)
#define UFORM_PRODUCTS_BLACKWELL_ 1
#else
#define UFORM_PRODUCTS_BLACKWELL_ 0
#endif

#if UFORM_PRODUCTS_BLACKWELL_

/**
 *  @brief The datacenter Blackwell tier over the @c tcgen05 mainloop @p mainloop_ of one input
 *      scalar, its @b [128,128] sums in tensor memory, unpaired, so a tile stays one head wide.
 *
 *  Warp 0 loads, warp 1 multiplies, warps 2 to 5 stage and warps 6 to 9 drain, each of their 128
 *  threads one row of the tile, read 32 columns at a time with @c tcgen05.ld . The block's tensor
 *  memory, barriers and ring are NumKong's, opened with the first piece and freed when the
 *  accumulators leave scope, and the epilogues stage through the ring, which the products have
 *  consumed by the time a tile's sums land.
 */
template <auto mainloop_>
struct blackwell_tier {
    struct shared_t {};
    using scalars_t = nvidia_scalars_t;
    using record_t = nk_cross_tile_arguments_blackwell_t;
    static constexpr unsigned tile_k = nk_cross_rows_blackwell_k, threads_k = nk_cross_threads_blackwell_k;
    static constexpr unsigned step_bytes_k = nk_cross_slab_bytes_blackwell_k;

    /** One thread's hold on its block: the host's record, NumKong's schedule and shared pointers,
     *  which the first piece opens, and its place in the ring and accumulators. */
    struct accumulators_t {
        record_t const* record = nullptr;
        nk_cross_shared_blackwell_t shared {};
        nk_cross_accumulators_blackwell_t sums {};

        __device__ ~accumulators_t() noexcept {
            if (shared.control) nk_cross_release_blackwell_(&shared);
        }

        [[nodiscard]] __device__ unsigned char* ring() const noexcept { return shared.stages; }
    };

    [[nodiscard]] static __device__ __forceinline__ bool mainloop(shared_t*, nk_cross_tile_arguments_t const*,
                                                                  nk_cross_piece_t const& piece, accumulators_t& block,
                                                                  nk_cross_tile_position_t* position) noexcept {
        if (!block.shared.control) {
            block.shared.schedule = nk_cross_schedule_blackwell_(&block.record->tile, nk_cross_metric_dot_k,
                                                                 whole_band_k, nk_cross_staging_none_k, 0, 0, 0, 0, 0,
                                                                 0, 1.0f, nk_cross_norm_f32_k, 1.0f);
            nk_cross_initialize_blackwell_(&block.shared);
        }
        // The epilogues drained the last tile, so its accumulator goes back to the products
        else if (threadIdx.x >> 5 >= 6)
            nk_cross_drain_release_blackwell_(&block.shared.schedule, block.shared.control, &block.sums.cursor);
        bool const walked = mainloop_(&block.shared, nk_cross_metric_dot_k, whole_band_k, block.record, piece,
                                      &block.sums, position);
        // Loads and products stay in flight on the ring until the epilogue warps see the sums land
        __syncthreads();
        return walked;
    }

    template <typename visit_type_>
    static __device__ __forceinline__ void for_each_sum(accumulators_t const& block,
                                                        visit_type_ const& visit) noexcept {
        // Only the epilogue warps hold sums, a row of the tile each
        if (threadIdx.x >> 5 < 6) return;
        unsigned const row = nk_cross_drain_row_blackwell_();
        nk_u32_t const lanes = nk_tmem_offset_blackwell_(block.shared.tensor_memory, row / 32 * 32, 0);
        // Rolled, so one load of 32 sums is live in registers at a time, as in NumKong's drain
#pragma unroll 1
        for (unsigned column = 0; column != tile_k; column += 32) {
            nk_u32_t bits[32];
            nk_tmem_load_x32_blackwell_(lanes + block.sums.base + column, bits);
#pragma unroll 32
            for (unsigned index = 0; index != 32; ++index)
                visit(row, column + index, std::bit_cast<f32_t>(bits[index]));
        }
    }
};

using bf16_blackwell_tier_t = blackwell_tier<nk_cross_tile_mainloop_bf16_blackwell_>;

/** __grid_size__ @c [tiles,1,1] of 320 threads and @c nk_cross_shared_bytes_blackwell_k of dynamic
 *  shared memory, as every kernel of this tier, @p record the host's maps of A and the pack. */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_swiglu_product_bf16_blackwell_kernel(bf16r2_view_t a,
                                               __grid_constant__ nk_cross_tile_arguments_blackwell_t const record,
                                               bf16r2_span_t silu_up) {
    swiglu_product<bf16_blackwell_tier_t>(a, &record, unscaled_t {}, silu_up, no_stash_t {});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_swiglu_product_stash_bf16_blackwell_kernel(bf16r2_view_t a,
                                                     __grid_constant__ nk_cross_tile_arguments_blackwell_t const record,
                                                     bf16r2_span_t silu_up, f32r2_span_t gate_up) {
    swiglu_product<bf16_blackwell_tier_t>(a, &record, unscaled_t {}, silu_up, gate_up);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_residual_product_bf16_blackwell_kernel(bf16r2_view_t a,
                                                 __grid_constant__ nk_cross_tile_arguments_blackwell_t const record,
                                                 f32r2_view_t residual, f32r2_span_t output) {
    residual_product<bf16_blackwell_tier_t>(a, &record, residual, output);
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_qk_norm_rope_product_bf16_blackwell_kernel(bf16r2_view_t a,
                                                     __grid_constant__ nk_cross_tile_arguments_blackwell_t const record,
                                                     rope_grids_t angles, i16r2_view_t coords, f32_t epsilon,
                                                     bf16r2_span_t qkv) {
    qk_norm_rope_product<bf16_blackwell_tier_t>(a, &record, unscaled_t {}, angles, coords, epsilon, qkv.extent(1),
                                                no_stash_t {}, bf16_heads_store<nvidia_scalars_t> {qkv});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_qk_norm_rope_product_stash_bf16_blackwell_kernel(
        bf16r2_view_t a, __grid_constant__ nk_cross_tile_arguments_blackwell_t const record, rope_grids_t angles,
        i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv, f32r2_span_t inverse_rms) {
    qk_norm_rope_product<bf16_blackwell_tier_t>(a, &record, unscaled_t {}, angles, coords, epsilon, qkv.extent(1),
                                                inverse_rms, bf16_heads_store<nvidia_scalars_t> {qkv});
}

extern "C" __global__ void __launch_bounds__(nk_cross_threads_blackwell_k, 1)
    uform_swiglu_backward_product_bf16_blackwell_kernel(
        bf16r2_view_t a, __grid_constant__ nk_cross_tile_arguments_blackwell_t const record, f32r2_view_t gate_up,
        bf16r2_span_t gate_up_grad) {
    swiglu_backward_product<bf16_blackwell_tier_t>(a, &record, gate_up, gate_up_grad);
}

#endif // UFORM_PRODUCTS_BLACKWELL_
