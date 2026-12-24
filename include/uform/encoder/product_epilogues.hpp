/**
 *  @file include/uform/encoder/product_epilogues.hpp
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The scale math every tier's fused products finish their sums with, over built-in types
 *      alone, so a Metal source can embed it beside the CPU and CUDA units.
 *
 *  @p scalars_type_ supplies what each language spells differently: @c fma , @c frexp and
 *  @c power_of_two , the last a bit cast of a biased exponent.
 */
#pragma once

namespace unum::uform::encoder {

/** One token's rescale of its E4M3 sums: its scale, the weight's descale and 2^ @p sum_exponent
 *  as three factors of one sign, so no partial product leaves Float32 if the result is finite. */
template <typename scalars_type_>
struct rescale {
    float first = 1, second = 1, third = 1;

    constexpr rescale(float descale, float token_scale, int sum_exponent) noexcept {
        // A non-finite scale has no exponent to split, and propagates through its own product
        if (descale - descale != 0.0f || token_scale - token_scale != 0.0f) {
            first = descale * token_scale;
            return;
        }
        int descale_exponent = 0, token_exponent = 0;
        float const mantissa = scalars_type_::frexp(descale, &descale_exponent) *
                               scalars_type_::frexp(token_scale, &token_exponent);
        int const exponent = descale_exponent + token_exponent + sum_exponent, third_exponent = exponent / 3;
        first = mantissa * scalars_type_::power_of_two(third_exponent);
        second = scalars_type_::power_of_two(third_exponent);
        third = scalars_type_::power_of_two(exponent - 2 * third_exponent);
    }

    /** @p sum rescaled plus @p addend in one rounding; @c -0 adds nothing, not even to a negative
     *  zero. */
    [[nodiscard]] constexpr float operator()(float sum, float addend = -0.0f) const noexcept {
        return scalars_type_::fma(sum * first * second, third, addend);
    }
};

} // namespace unum::uform::encoder
