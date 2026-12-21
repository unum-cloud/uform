/**
 *  @file src/train/numerics.cu
 *  @author Ash Vardanian
 *  @date October 8, 2026
 *  @brief The BFloat16 pack, product and weight-gradient helpers declared in
 *      @ref numerics.cuh .
 */
#include "uform/train/numerics.cuh" // `gpu_numerics_t`, `pack_bf16`, `multiply_bf16`, `weight_gradient_bf16`

namespace ue = unum::uform::encoder;
namespace ut = unum::uform::train;
namespace util = unum::uform::utilities;

util::expected<std::size_t> ut::pack_bytes_bf16(std::size_t columns, std::size_t depth,
                                                  ut::gpu_numerics_t const& numerics) noexcept {
    nk_size_t bytes = 0;
    if (nk_status_t const status = numerics.of<ue::bf16_block_precision_t>().pack_size(columns, depth, &bytes);
        status != nk_success_k)
        return util::expected<std::size_t>::fail(util::status_code_t::device_k, "pack sizing [{}x{}] failed: {}",
                                                 columns, depth, nk_status_name(status));
    return util::expected<std::size_t> {static_cast<std::size_t>(bytes)};
}

util::expected<util::b8r1_tensor_arena_t> ut::allocate_pack_bf16(std::size_t columns, std::size_t depth,
                                                                   ut::gpu_numerics_t const& numerics,
                                                                   util::gpu_arena_t& arena) noexcept {
    using result_t = util::expected<util::b8r1_tensor_arena_t>;
    auto [bytes, status] = ut::pack_bytes_bf16(columns, depth, numerics);
    if (!status) return result_t::fail(std::move(status));
    util::b8r1_tensor_arena_t packed;
    if (!util::allocate_uninitialized(packed, {bytes}, util::gpu_arena_alloc<util::b8_t> {arena}))
        return result_t::fail(util::status_code_t::out_of_memory_k,
                              "[{}x{}] pack allocation failed ({} bytes, arena_used={})", columns, depth, bytes,
                              arena.used());
    return result_t {std::move(packed)};
}

util::expected_t ut::pack_bf16(util::bf16r2_view_t b, util::b8r1_span_t packed, ut::gpu_numerics_t const& numerics,
                                 util::executor_stream_t& stream) noexcept {
    std::size_t const columns = b.extent(0);
    return util::numkong_result(numerics.of<ue::bf16_block_precision_t>().pack(
                                    nk::as_values<nk_bf16_t>(nk::as_bytes(b)).data(), columns, b.extent(1),
                                    b.stride_bytes(0), packed.data(), 0, columns, util::numkong_stream(stream)),
                                "packing");
}

util::expected_t ut::pack_transposed_bf16(util::bf16r2_view_t b_transposed, util::b8r1_span_t packed,
                                            ut::gpu_numerics_t const& numerics,
                                            util::executor_stream_t& stream) noexcept {
    std::size_t const columns = b_transposed.extent(1);
    return util::numkong_result(
        numerics.of<ue::bf16_block_precision_t>().pack_transposed(
            nk::as_values<nk_bf16_t>(nk::as_bytes(b_transposed)).data(), columns, b_transposed.extent(0),
            b_transposed.stride_bytes(0), packed.data(), 0, columns, util::numkong_stream(stream)),
        "transposed packing");
}

util::expected_t ut::multiply_bf16(util::bf16r2_view_t a, util::b8r1_view_t packed_b, util::f32r2_span_t c,
                                     util::b8r1_span_t workspace, ut::gpu_numerics_t const& numerics,
                                     util::executor_stream_t& stream) noexcept {
    if (c.extent(0) != a.extent(0))
        return util::expected_t::fail(util::status_code_t::unsupported_k, "[{}x{}]·Bᵀ cannot fill [{}x{}]", a.extent(0),
                                      a.extent(1), c.extent(0), c.extent(1));
    return util::numkong_result(numerics.of<ue::bf16_block_precision_t>().multiply(
                                    nk::as_values<nk_bf16_t>(nk::as_bytes(a)).data(), packed_b.data(), c.data(),
                                    a.extent(0), c.extent(1), a.extent(1), a.stride_bytes(0), c.stride_bytes(0),
                                    workspace.data(), workspace.extent(0), util::numkong_stream(stream)),
                                "product");
}

util::expected_t ut::pack_weight_bf16(util::bf16r2_view_t weight, util::b8r1_span_t packed,
                                        util::b8r1_span_t packed_transposed, ut::gpu_numerics_t const& numerics,
                                        util::executor_stream_t& stream) noexcept {
    util::expected_t staged = ut::pack_bf16(weight, packed, numerics, stream);
    if (staged) staged = ut::pack_transposed_bf16(weight, packed_transposed, numerics, stream);
    return staged;
}

util::expected<std::size_t> ut::multiply_workspace_bytes_bf16(std::size_t rows, std::size_t columns,
                                                                std::size_t depth, ut::gpu_numerics_t const& numerics,
                                                                util::executor_stream_t const& stream) noexcept {
    nk_workspace_t workspace {};
    if (util::expected_t sized = util::numkong_result(
            numerics.of<ue::bf16_block_precision_t>().multiply_workspace(rows, columns, depth, &workspace,
                                                                           util::numkong_stream(stream)),
            "product workspace sizing");
        !sized)
        return util::expected<std::size_t>::fail(std::move(sized));
    return util::expected<std::size_t> {static_cast<std::size_t>(workspace.fastest_bytes)};
}

util::expected_t ut::weight_gradient_bf16(util::bf16r2_view_t output_grad, util::bf16r2_view_t input,
                                            util::bf16r2_span_t weight_grad, util::bf16r1_span_t transposed_grad,
                                            util::b8r1_span_t packed_input, util::f32r1_span_t product,
                                            util::b8r1_span_t workspace, ut::gpu_numerics_t const& numerics,
                                            util::executor_stream_t& stream) noexcept {
    std::size_t const tokens = output_grad.extent(0), outputs = output_grad.extent(1), inputs = input.extent(1);
    std::size_t const padded_tokens = util::round_up_to_multiple(tokens, std::size_t {8});
    util::bf16r2_span_t const output_grad_padded {transposed_grad.data(), outputs, padded_tokens};
    util::bf16r2_span_t const output_grad_transposed = output_grad_padded[nk::all, nk::range(0, tokens), nk::slice];
    util::expected_t staged = util::transpose_bf16(output_grad, output_grad_transposed, stream);
    if (staged) staged = ut::pack_transposed_bf16(input, packed_input, numerics, stream);
    if (staged)
        staged = util::numkong_result(
            numerics.of<ue::bf16_block_precision_t>().multiply(
                nk::as_values<nk_bf16_t>(nk::as_bytes(output_grad_transposed)).data(), packed_input.data(),
                product.data(), outputs, inputs, tokens, output_grad_transposed.stride_bytes(0),
                inputs * sizeof(util::f32_t), workspace.data(), workspace.extent(0), util::numkong_stream(stream)),
            "weight gradient product");
    if (staged)
        staged = util::numkong_result(numerics.cast(product.data(), nk_f32_k, weight_grad.data(), nk_bf16_k,
                                                    outputs * inputs, util::numkong_stream(stream)),
                                      "weight gradient narrowing");
    return staged;
}
