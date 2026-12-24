/**
 *  @file src/encoder/vram_products_apple_metal.metal
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The generic Metal tier of @c vram_products_apple.metal , over NumKong's SIMT mainloop,
 *      where each of 256 threads holds a 4 × 4 grid of sums strided by 16.
 */

/** The generic Metal tier: NumKong's BFloat16 SIMT tile. */
struct metal_products_tier_t {
    using shared_t = nk_cross_shared_bf16_metal_t;

    struct accumulators_t {
        float sums[4][4];
    };

    static uint threads() { return nk_cross_threads_metal_k; }

    static accumulators_t cleared() {
        accumulators_t accumulators;
        for (uint row = 0; row != 4; ++row)
            for (uint column = 0; column != 4; ++column) accumulators.sums[row][column] = 0.0f;
        return accumulators;
    }

    static void mainloop(threadgroup shared_t& shared, constant nk_cross_tile_arguments_metal_t& tile,
                         thread nk_cross_piece_metal_t const& piece, thread accumulators_t& accumulators,
                         thread nk_cross_tile_position_t& position, uint thread_index, uint simdgroup, uint lane) {
        nk_cross_tile_mainloop_bf16_metal_(shared, nk_cross_metric_dot_k, tile, piece, accumulators.sums, position,
                                           thread_index, simdgroup, lane);
    }

    static void stage(thread accumulators_t& accumulators, threadgroup float* strip, uint thread_index, uint, uint) {
        uint const row = thread_index >> 4, column = thread_index & 15;
        for (uint row_step = 0; row_step != 4; ++row_step)
            for (uint column_step = 0; column_step != 4; ++column_step)
                strip[(row + 16 * row_step) * 64 + column + 16 * column_step] =
                    accumulators.sums[row_step][column_step];
    }
};

/** The generic Metal E4M3 tier: NumKong's E4M3 SIMT tile, which widens each code to Float32, so
 *  its sums are the products of the codes. */
struct e4m3_metal_products_tier_t {
    using shared_t = nk_cross_shared_e4m3_metal_t;
    using accumulators_t = metal_products_tier_t::accumulators_t;

    static uint threads() { return metal_products_tier_t::threads(); }
    static accumulators_t cleared() { return metal_products_tier_t::cleared(); }
    static int sum_exponent() { return 0; }

    static void mainloop(threadgroup shared_t& shared, constant nk_cross_tile_arguments_metal_t& tile,
                         thread nk_cross_piece_metal_t const& piece, thread accumulators_t& accumulators,
                         thread nk_cross_tile_position_t& position, uint thread_index, uint simdgroup, uint lane) {
        nk_cross_tile_mainloop_e4m3_metal_(shared, nk_cross_metric_dot_k, tile, piece, accumulators.sums, position,
                                           thread_index, simdgroup, lane);
    }

    static void stage(thread accumulators_t& accumulators, threadgroup float* strip, uint thread_index, uint simdgroup,
                      uint lane) {
        metal_products_tier_t::stage(accumulators, strip, thread_index, simdgroup, lane);
    }
};

using products_tier_t = metal_products_tier_t;
using e4m3_products_tier_t = e4m3_metal_products_tier_t;
