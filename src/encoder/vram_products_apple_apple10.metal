/**
 *  @file src/encoder/vram_products_apple_apple10.metal
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The Apple10 tier of @c vram_products_apple.metal , over NumKong's Metal 4 tensor
 *      mainloop, whose cooperative tensor names the cell of each sum a thread holds.
 */

/** The multiply of an Apple10 tile, as NumKong's BFloat16 tile runs it. */
constant constexpr matmul2d_descriptor apple10_products_descriptor_k = matmul2d_descriptor(
    64, 64, static_cast<int>(dynamic_extent), /*transpose_left=*/false, /*transpose_right=*/true,
    /*relaxed_precision=*/false);
using apple10_products_matmul_t =
    matmul2d<apple10_products_descriptor_k, execution_simdgroups<nk_cross_simdgroups_apple10_k>>;
using apple10_products_operand_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;

/** The Apple10 tier: NumKong's BFloat16 Metal 4 tensor tile. */
struct apple10_products_tier_t {
    using shared_t = nk_cross_shared_bf16_apple10_t;

    static uint threads() { return nk_cross_simdgroups_apple10_k * 32; }

    /** Accumulators of the cooperative tensor type the multiply hands its destination, which
     *  only the multiply spells. */
    static auto cleared() {
        apple10_products_matmul_t multiply;
        return multiply.template get_destination_cooperative_tensor<apple10_products_operand_t,
                                                                    apple10_products_operand_t, float>();
    }

    template <typename accumulators_type_>
    static void mainloop(threadgroup shared_t& shared, constant nk_cross_tile_arguments_metal_t& tile,
                         thread nk_cross_piece_metal_t const& piece, thread accumulators_type_& accumulators,
                         thread nk_cross_tile_position_t& position, uint thread_index, uint simdgroup, uint lane) {
        nk_cross_tile_mainloop_bf16_apple10_(shared, nk_cross_metric_dot_k, tile, piece, accumulators, position,
                                             thread_index, simdgroup, lane);
    }

    template <typename accumulators_type_>
    static void stage(thread accumulators_type_& accumulators, threadgroup float* strip, uint, uint, uint) {
        for (uint16_t index = 0; index < accumulators.get_capacity(); ++index) {
            if (!accumulators.is_valid_element(index)) continue;
            auto const cell = accumulators.get_multidimensional_index(index);
            strip[uint(cell[1]) * 64 + uint(cell[0])] = accumulators[index];
        }
    }
};

/** The multiply of an Apple10 E4M3 tile, as NumKong's E4M3 tile runs it over codes widened to
 *  half. */
constant constexpr matmul2d_descriptor apple10_e4m3_products_descriptor_k = matmul2d_descriptor(
    64, 64, nk_cross_widened_step_apple10_k, /*transpose_left=*/false, /*transpose_right=*/true,
    /*relaxed_precision=*/false, matmul2d_descriptor::mode::multiply_accumulate);
using apple10_e4m3_products_matmul_t =
    matmul2d<apple10_e4m3_products_descriptor_k, execution_simdgroups<nk_cross_simdgroups_apple10_k>>;
using apple10_e4m3_products_operand_t =
    tensor<threadgroup half, extents<int32_t, nk_cross_widened_step_apple10_k, 64>, tensor_inline>;

/** The Apple10 E4M3 tier: NumKong's E4M3 Metal 4 tensor tile, whose shifted widening leaves each
 *  sum the product of the codes over 2¹⁶. */
struct e4m3_apple10_products_tier_t {
    using shared_t = nk_cross_shared_e4m3_apple10_t;

    static uint threads() { return apple10_products_tier_t::threads(); }
    static int sum_exponent() { return 16; }

    static auto cleared() {
        apple10_e4m3_products_matmul_t multiply;
        return multiply.template get_destination_cooperative_tensor<apple10_e4m3_products_operand_t,
                                                                    apple10_e4m3_products_operand_t, float>();
    }

    template <typename accumulators_type_>
    static void mainloop(threadgroup shared_t& shared, constant nk_cross_tile_arguments_metal_t& tile,
                         thread nk_cross_piece_metal_t const& piece, thread accumulators_type_& accumulators,
                         thread nk_cross_tile_position_t& position, uint thread_index, uint simdgroup, uint lane) {
        nk_cross_tile_mainloop_e4m3_apple10_(shared, nk_cross_metric_dot_k, tile, piece, accumulators, position,
                                             thread_index, simdgroup, lane);
    }

    template <typename accumulators_type_>
    static void stage(thread accumulators_type_& accumulators, threadgroup float* strip, uint thread_index,
                      uint simdgroup, uint lane) {
        apple10_products_tier_t::stage(accumulators, strip, thread_index, simdgroup, lane);
    }
};

using products_tier_t = apple10_products_tier_t;
using e4m3_products_tier_t = e4m3_apple10_products_tier_t;
