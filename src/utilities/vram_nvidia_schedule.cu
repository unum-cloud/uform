/**
 *  @file src/utilities/vram_nvidia_schedule.cu
 *  @author Ash Vardanian
 *  @date July 5, 2026
 *  @brief The bodies declared in @ref vram_nvidia_schedule.cuh : the barrier-round increment that
 *      lets a captured collective region self-advance its round, and the BFloat16 transpose.
 */
#include <cuda.h>      // `CUdeviceptr`, driver launch surface
#include <cuda/memory> // `cuda::is_aligned` — the transpose's 16-byte fast-path test

#include "uform/utilities/vram_nvidia_schedule.cuh" // `barrier_round_t`, `launch_kernel`, `transpose_bf16`

namespace util = unum::uform::utilities;

/**
 *  @brief One thread advances the round scalar and publishes it system-wide, so a captured replay
 *      re-runs the bump on every launch instead of freezing at the capture-time value.
 *
 *  __grid_size__ @c [1,1,1] , one thread; no dynamic shared memory.
 */
static __global__ void barrier_round_increment_kernel_(util::u32r1_span_t round, util::u32_t increment) {
    if (threadIdx.x == 0u) {
        round[0] += increment;
        __threadfence_system();
    }
}

util::expected_t util::barrier_round_t::advance(util::executor_stream_t& stream) noexcept {
    return util::launch_kernel(&barrier_round_increment_kernel_, dim3 {1, 1, 1}, dim3 {1, 1, 1}, stream, device_round_,
                               increment_);
}

/** Whether a transpose's rows start and stride on 16-byte boundaries, so they load in vectors. */
enum class transpose_alignment_t : bool {
    unaligned_k,
    aligned_k,
};

/** Loads the eight elements at @p column of @p row as four packed words; out-of-range
 *  cells read zero. */
[[nodiscard]] static __device__ inline uint4 transpose_load_(util::bf16_t const* row_start,
                                                             std::size_t column, // device-boundary
                                                             std::size_t columns,
                                                             transpose_alignment_t alignment) noexcept {
    if (alignment == transpose_alignment_t::aligned_k && column + 8u <= columns) {
        uint4 vector;
        asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(vector.x), "=r"(vector.y), "=r"(vector.z), "=r"(vector.w)
            : "l"(row_start + column));
        return vector;
    }
    util::u32_t words[4] = {0u, 0u, 0u, 0u};
    for (util::u32_t lane = 0; lane != 8u && column + lane < columns; ++lane)
        words[lane >> 1] |= static_cast<util::u32_t>(__bfloat16_as_ushort(row_start[column + lane]))
                            << (16u * (lane & 1u));
    return make_uint4(words[0], words[1], words[2], words[3]);
}

__global__ void __launch_bounds__(256) util::transpose_bf16_kernel(util::bf16r2_view_t source,
                                                                   util::bf16r2_span_t destination) {
    __shared__ util::u32_t tile[64][33];
    std::size_t const rows = source.extent(0), columns = source.extent(1);
    std::size_t const source_stride = source.stride_bytes(0) / sizeof(util::bf16_t);
    std::size_t const destination_stride = destination.stride_bytes(0) / sizeof(util::bf16_t);
    bool const aligned = cuda::is_aligned(source.data(), 16u) && cuda::is_aligned(destination.data(), 16u) &&
                         ((source.stride_bytes(0) | destination.stride_bytes(0)) & 15) == 0;
    transpose_alignment_t const alignment = aligned ? transpose_alignment_t::aligned_k
                                                    : transpose_alignment_t::unaligned_k;
    std::size_t const row_start = static_cast<std::size_t>(blockIdx.y) * 64u;
    std::size_t const column_start = static_cast<std::size_t>(blockIdx.x) * 64u;
    util::u32_t const pair = threadIdx.x >> 3, quad = threadIdx.x & 7u;

    std::size_t const upper_row = row_start + 2u * pair, column = column_start + quad * 8u;
    uint4 const zero = make_uint4(0u, 0u, 0u, 0u);
    uint4 const upper = upper_row < rows
                            ? transpose_load_(source.data() + upper_row * source_stride, column, columns, alignment)
                            : zero;
    uint4 const lower = upper_row + 1u < rows ? transpose_load_(source.data() + (upper_row + 1u) * source_stride,
                                                                column, columns, alignment)
                                              : zero;
    util::u32_t const first[4] = {upper.x, upper.y, upper.z, upper.w};
    util::u32_t const second[4] = {lower.x, lower.y, lower.z, lower.w};
#pragma unroll 4u
    for (util::u32_t word = 0; word != 4u; ++word) {
        util::u32_t const tile_row = quad * 8u + 2u * word; // the two transposed rows this word's columns become
        tile[tile_row][pair] = __byte_perm(first[word], second[word], 0x5410);
        tile[tile_row + 1u][pair] = __byte_perm(first[word], second[word], 0x7632);
    }
    __syncthreads();

    for (util::u32_t chunk = threadIdx.x; chunk < 512u; chunk += 256u) {
        std::size_t const target_row = column_start + (chunk >> 3), target_column = row_start + (chunk & 7u) * 8u;
        if (target_row >= columns || target_column >= rows) continue;
        util::u32_t const* words = &tile[chunk >> 3][(chunk & 7u) * 4u];
        util::bf16_t* const target = destination.data() + target_row * destination_stride + target_column;
        if (alignment == transpose_alignment_t::aligned_k && target_column + 8u <= rows)
            asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :
                         : "l"(target), "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3])
                         : "memory");
        else
            for (util::u32_t lane = 0; lane != 8u && target_column + lane < rows; ++lane)
                target[lane] = __ushort_as_bfloat16(static_cast<util::u16_t>(words[lane >> 1] >> (16u * (lane & 1u))));
    }
}
