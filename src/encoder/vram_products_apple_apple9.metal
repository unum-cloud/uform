/**
 *  @file src/encoder/vram_products_apple_apple9.metal
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The Apple9 tier of @c vram_products_apple.metal , over NumKong's SIMD-group matrix
 *      mainloop, where each of four SIMD groups holds a 32 × 32 quadrant as 4 × 4 matrices.
 */

/** The Apple9 tier: NumKong's BFloat16 SIMD-group matrix tile. */
struct apple9_products_tier_t {
    using shared_t = nk_cross_shared_bf16_apple9_t;

    struct accumulators_t {
        simdgroup_matrix<float, 8, 8> sums[4][4];
    };

    static uint threads() { return nk_cross_threads_apple9_k; }

    static accumulators_t cleared() {
        accumulators_t accumulators;
        for (uint row = 0; row != 4; ++row)
            for (uint column = 0; column != 4; ++column)
                accumulators.sums[row][column] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        return accumulators;
    }

    static void mainloop(threadgroup shared_t& shared, constant nk_cross_tile_arguments_metal_t& tile,
                         thread nk_cross_piece_metal_t const& piece, thread accumulators_t& accumulators,
                         thread nk_cross_tile_position_t& position, uint thread_index, uint simdgroup, uint lane) {
        nk_cross_tile_mainloop_bf16_apple9_(shared, nk_cross_metric_dot_k, tile, piece, accumulators.sums, position,
                                            thread_index, simdgroup, lane);
    }

    static void stage(thread accumulators_t& accumulators, threadgroup float* strip, uint, uint simdgroup, uint) {
        uint const quadrant_row = simdgroup / 2 * 32, quadrant_column = simdgroup % 2 * 32;
        for (uint row_step = 0; row_step != 4; ++row_step)
            for (uint column_step = 0; column_step != 4; ++column_step)
                simdgroup_store(accumulators.sums[row_step][column_step],
                                strip + (quadrant_row + 8 * row_step) * 64 + quadrant_column + 8 * column_step, 64);
    }
};

/** The Apple9 E4M3 tier: NumKong's E4M3 SIMD-group matrix tile, which widens each code to half
 *  exactly, so its sums are the products of the codes. */
struct e4m3_apple9_products_tier_t {
    using shared_t = nk_cross_shared_e4m3_apple9_t;
    using accumulators_t = apple9_products_tier_t::accumulators_t;

    static uint threads() { return apple9_products_tier_t::threads(); }
    static accumulators_t cleared() { return apple9_products_tier_t::cleared(); }
    static int sum_exponent() { return 0; }

    static void mainloop(threadgroup shared_t& shared, constant nk_cross_tile_arguments_metal_t& tile,
                         thread nk_cross_piece_metal_t const& piece, thread accumulators_t& accumulators,
                         thread nk_cross_tile_position_t& position, uint thread_index, uint simdgroup, uint lane) {
        nk_cross_tile_mainloop_e4m3_apple9_(shared, nk_cross_metric_dot_k, tile, piece, accumulators.sums, position,
                                            thread_index, simdgroup, lane);
    }

    static void stage(thread accumulators_t& accumulators, threadgroup float* strip, uint thread_index, uint simdgroup,
                      uint lane) {
        apple9_products_tier_t::stage(accumulators, strip, thread_index, simdgroup, lane);
    }
};

using products_tier_t = apple9_products_tier_t;
using e4m3_products_tier_t = e4m3_apple9_products_tier_t;
