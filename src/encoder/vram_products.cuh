/**
 *  @file src/encoder/vram_products.cuh
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The fused products of every GPU tier: NumKong's tile mainloop over a packed weight, with
 *      an epilogue of UForm's own in place of NumKong's store, compiled by NVCC and HIP-Clang.
 *
 *  A tier names what differs between GPUs, so each product body below is written once:
 *
 *  - @c shared_t , @c accumulators_t , and @c tile_k , @c threads_k and @c step_bytes_k ;
 *  - @c mainloop , which runs a piece through NumKong's mainloop into the accumulators;
 *  - @c for_each_sum , which calls its visitor with the tile row, tile column and value of each
 *    sum this thread holds;
 *  - @c scalars_t , the vendor's conversions and the math the epilogues call.
 *
 *  A tier whose sums live in tensor memory, datacenter Blackwell's, also names @c record_t , the
 *  launch record the host builds with the operands' tensor maps, which its kernels take in place
 *  of the pack. Its accumulators hold the block's tensor memory and ring, so the @c shared_t of
 *  such a tier is an empty placeholder.
 *
 *  Device packs interleave each gate with its up as columns @c 2j and @c 2j+1 , and each 128-wide
 *  Q|K|V head's channels @c k and @c k+64 . Every epilogue stages its Float32 sums through the idle
 *  ring in strips of 64 columns, so a pair meets in one thread whatever the tier's fragment layout,
 *  and each thread then takes 16 consecutive sums of a row and stores its outputs as 16-byte runs.
 *  Each product needs whole tiles of columns and never splits its depth, so its sums are the ones
 *  NumKong's own packed product makes.
 */
#pragma once
#include <cstring> // `std::memcpy`

#include <concepts>    // `std::same_as`, `std::convertible_to`
#include <memory>      // `std::assume_aligned`
#include <type_traits> // `std::is_same_v` — whether a product stashes

#include "uform/encoder/entries.hpp"           // `bf16r2_view_t`, `rope_grids_t`
#include "uform/encoder/product_epilogues.hpp" // `rescale`
#include "uform/encoder/tower_kernels.cuh"     // `rope_angle`, `swiglu_gradients`

namespace ue = unum::uform::encoder;
using namespace ue;

/** Every cell of a product, the band NumKong's packed products take. */
static __device__ constexpr nk_diagonal_band_t whole_band_k = {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX};

/** The stash an inference product keeps none of: training's twins take a Float32 span, and the
 *  stores to this one compile away. */
struct no_stash_t {};

/** What a product takes as its stash: training's Float32 span, or none. */
template <typename stash_type_>
concept a_stash = std::same_as<stash_type_, no_stash_t> || std::same_as<stash_type_, f32r2_span_t>;

/** One vendor's conversions and math, named rather than called, as they run on the device alone. */
template <typename scalars_type_>
concept a_vendor_scalars = requires {
    scalars_type_::narrow;
    scalars_type_::widen;
    scalars_type_::narrow_e4m3;
    scalars_type_::swiglu;
    scalars_type_::sincos;
    scalars_type_::fma;
    scalars_type_::frexp;
    scalars_type_::power_of_two;
};

/** One GPU generation's tile: the mainloop, its shared record and accumulators, its shape. */
template <typename tier_type_>
concept a_product_tier = requires {
    typename tier_type_::shared_t;
    typename tier_type_::accumulators_t;
    typename tier_type_::scalars_t;
    { tier_type_::tile_k } -> std::convertible_to<unsigned>;
    { tier_type_::threads_k } -> std::convertible_to<unsigned>;
    { tier_type_::step_bytes_k } -> std::convertible_to<unsigned>;
    tier_type_::mainloop;
} && a_vendor_scalars<typename tier_type_::scalars_t>;

/** What a product passes its sums through, built once per row by its @c for_row . */
template <typename prepare_type_>
concept a_row_prepare = requires { &prepare_type_::for_row; };

/** Whether @p stash_type_ is a real stash a product writes. */
template <a_stash stash_type_>
inline constexpr bool stashes = !std::is_same_v<stash_type_, no_stash_t>;

/** Columns of one attention head, every tier's tile width, so each tile of a Q|K|V product is one
 *  head. */
inline constexpr unsigned head_width_k = 128;

/** Float32 columns of one staged strip, whose 128 rows take 32 KiB of the ring. */
inline constexpr unsigned strip_columns_k = 64;

/** Bytes of one staged strip, after which the QK-norm keeps its row statistics. */
inline constexpr unsigned strip_bytes_k = head_width_k * strip_columns_k * sizeof(f32_t);

/** Consecutive sums of a row one thread drains at once: four 16-byte chunks of the strip, whose
 *  eight pairs give 16 bytes of BFloat16 outputs. */
inline constexpr unsigned unit_sums_k = 16;

/** The gate and up, or low and high, pairs of one thread's sums. */
inline constexpr unsigned unit_pairs_k = unit_sums_k / 2;

/** The 16-byte chunks of one thread's sums in the ring. */
inline constexpr unsigned unit_chunks_k = unit_sums_k / 4;

/** The role of a Q|K|V head: a Q or K head, normalized and turned, or a V head as it is. */
enum class head_role_t : bool {
    value_k,
    query_key_k,
};

/** @p address , which the caller places on @p alignment_ bytes, so a copy through it moves whole
 *  vectors; it passes as bytes, as the PTX targets' NVVM rejects other pointer types there. */
template <std::size_t alignment_>
[[nodiscard]] static __device__ __forceinline__ void* aligned(void* address) noexcept {
    return std::assume_aligned<alignment_>(static_cast<unsigned char*>(address));
}

template <std::size_t alignment_>
[[nodiscard]] static __device__ __forceinline__ void const* aligned(void const* address) noexcept {
    return std::assume_aligned<alignment_>(static_cast<unsigned char const*>(address));
}

/** The launch of @c a · Bᵀ over all of its depth in @p tier_type_ 's tiles, B the @p columns rows
 *  NumKong packed into @p packed , whose header gives their padded stride. */
template <a_product_tier tier_type_, a_product_scalar scalar_type_>
[[nodiscard]] static __device__ nk_cross_tile_arguments_t product_arguments(nk::tensor_view<scalar_type_, 2> a,
                                                                            b8r1_view_t packed,
                                                                            std::size_t columns) noexcept {
    nk_cross_packed_buffer_header_t const* const header = reinterpret_cast<nk_cross_packed_buffer_header_t const*>(
        packed.data());
    nk_cross_tile_arguments_t arguments {};
    arguments.a = reinterpret_cast<unsigned char const*>(a.data());
    arguments.b = reinterpret_cast<unsigned char const*>(header + 1);
    arguments.rows_end = a.extent(0), arguments.column_count = columns;
    arguments.depth = a.extent(1), arguments.depth_bytes = a.extent(1) * sizeof(scalar_type_);
    arguments.a_stride = a.stride_bytes(0), arguments.b_stride = header->depth_padded_values * sizeof(scalar_type_);
    arguments.depth_slabs = nk_size_divide_round_up_(arguments.depth_bytes, tier_type_::step_bytes_k);
    arguments.column_tiles = nk_size_divide_round_up_(columns, tier_type_::tile_k);
    arguments.tiles = nk_size_divide_round_up_(arguments.rows_end, tier_type_::tile_k) * arguments.column_tiles;
    arguments.tile_rows = tier_type_::tile_k, arguments.tile_columns = tier_type_::tile_k;
    arguments.group_rows = 1, arguments.whole_tiles = arguments.tiles, arguments.spread_blocks = 0;
    return arguments;
}

/** A tier whose sums live in tensor memory, its kernels taking a host-built @c record_t . */
template <typename tier_type_>
concept a_tensor_memory_tier = a_product_tier<tier_type_> && requires { typename tier_type_::record_t; };

/** The packed B operand a product of @p tier_type_ takes: the pack, or the record that maps it. */
template <a_product_tier tier_type_>
struct packed_operand {
    using type = b8r1_view_t;
};

template <a_tensor_memory_tier tier_type_>
struct packed_operand<tier_type_> {
    using type = typename tier_type_::record_t const*;
};

template <a_product_tier tier_type_>
using packed_operand_t = typename packed_operand<tier_type_>::type;

/** The tile arguments of a product over @p columns rows of @p packed : a tensor-memory tier's
 *  record carries them as the host built it. */
template <a_product_tier tier_type_, a_product_scalar scalar_type_>
[[nodiscard]] static __device__ nk_cross_tile_arguments_t tile_arguments(nk::tensor_view<scalar_type_, 2> a,
                                                                         packed_operand_t<tier_type_> packed,
                                                                         std::size_t columns) noexcept {
    if constexpr (a_tensor_memory_tier<tier_type_>) return packed->tile;
    else return product_arguments<tier_type_>(a, packed, columns);
}

/** A thread's accumulators, which for a tensor-memory tier keep @p packed 's record. */
template <a_product_tier tier_type_>
[[nodiscard]] static __device__ typename tier_type_::accumulators_t opened_accumulators(
    packed_operand_t<tier_type_> packed) noexcept {
    if constexpr (a_tensor_memory_tier<tier_type_>) return typename tier_type_::accumulators_t {packed};
    else return {};
}

/** The bytes the epilogues stage their sums through: the shared record, or a tensor-memory tier's
 *  ring of stages, idle once a tile's sums are in tensor memory. */
template <a_product_tier tier_type_>
[[nodiscard]] static __device__ __forceinline__ unsigned char* staging_ring(
    typename tier_type_::shared_t* shared, typename tier_type_::accumulators_t const& accumulators) noexcept {
    if constexpr (a_tensor_memory_tier<tier_type_>) return accumulators.ring();
    else return reinterpret_cast<unsigned char*>(shared);
}

/** Walks every whole tile this block takes of @p arguments through @p tier_type_ 's mainloop into
 *  @p accumulators , calling @p tile with the position of each. */
template <a_product_tier tier_type_, typename tile_type_>
static __device__ __forceinline__ void for_each_tile(typename tier_type_::shared_t* shared,
                                                     nk_cross_tile_arguments_t const& arguments,
                                                     typename tier_type_::accumulators_t& accumulators,
                                                     tile_type_ const& tile) noexcept {
    nk_cross_tile_position_t position {};
    nk_cross_piece_t piece {};
    for (nk_size_t step = 0; nk_cross_piece_simt_(whole_band_k, &arguments, blockIdx.x, gridDim.x, step, &piece);
         ++step) {
        __syncthreads(); // the previous tile's last ring reads retire before this tile's prologue refills it
        if (!tier_type_::mainloop(shared, &arguments, piece, accumulators, &position) || !piece.closes) continue;
        tile(position);
    }
}

/** The byte offset in the ring of column @p column of tile row @p row of a strip, its 16-byte
 *  chunk swizzled by the row, so the rows one wavefront writes spread over the banks. */
[[nodiscard]] static __device__ __forceinline__ unsigned staged_offset(unsigned row, unsigned column) noexcept {
    constexpr unsigned chunk_values_k = 16 / sizeof(f32_t);
    unsigned const chunk = (column / chunk_values_k) ^ (row & 7);
    return row * strip_columns_k * sizeof(f32_t) + chunk * 16 + column % chunk_values_k * sizeof(f32_t);
}

/** Drains the Float32 sums of the tile at @p position through the ring, one strip of
 *  @ref strip_columns_k columns at a time, calling @p drain with each @ref unit_sums_k
 *  consecutive sums this thread takes of a row below @p rows : the token, the tile row, the tile
 *  column of the first sum, and the sums. */
template <a_product_tier tier_type_, typename drain_type_>
static __device__ __forceinline__ void drain_sums(typename tier_type_::shared_t* shared,
                                                  typename tier_type_::accumulators_t const& accumulators,
                                                  nk_cross_tile_position_t const& position, std::size_t rows,
                                                  drain_type_ const& drain) noexcept {

    constexpr unsigned units_per_row_k = strip_columns_k / unit_sums_k, units_k = tier_type_::tile_k * units_per_row_k;
    constexpr unsigned strips_k = tier_type_::tile_k / strip_columns_k;
    unsigned char* const ring = staging_ring<tier_type_>(shared, accumulators);
    std::size_t const live_rows = rows - position.first_row;
#pragma unroll strips_k
    for (unsigned strip = 0; strip != strips_k; ++strip) {
        __syncthreads(); // the ring's last reads retire before it stages the strip
        tier_type_::for_each_sum(accumulators, [&](unsigned row, unsigned column, f32_t sum) {
            if (column / strip_columns_k == strip)
                std::memcpy(ring + staged_offset(row, column % strip_columns_k), &sum, sizeof(sum));
        });
        __syncthreads();
        for (unsigned unit = threadIdx.x; unit < units_k; unit += tier_type_::threads_k) {
            unsigned const row = unit / units_per_row_k, column = unit % units_per_row_k * unit_sums_k;
            if (row >= live_rows) break; // units ascend by row
            f32_t sums[unit_sums_k];
#pragma unroll unit_chunks_k
            for (unsigned chunk = 0; chunk != unit_chunks_k; ++chunk)
                std::memcpy(sums + chunk * 4, aligned<16>(ring + staged_offset(row, column + chunk * 4)), 16);
            drain(position.first_row + row, row, strip * strip_columns_k + column, sums);
        }
    }
}

/** The partial sums of squares one head row gathers, one from each thread draining its sums. */
inline constexpr unsigned row_partials_k = head_width_k / unit_sums_k;

/** The statistics the QK-norm keeps of each row of a head after the ring's strip: the partial sums
 *  of its squares, the power of two rebasing a row whose squares would leave Float32's range, and
 *  the inverse RMS of the rebased row. Each row adds its partials in one order, so its sum is the
 *  same on every run. */
struct head_rows_t {
    f32r2_span_t partials;
    f32_t* scales;
    f32_t* factors;
};

/** Bytes the ring holds after its strip for the QK-norm's row statistics. */
inline constexpr unsigned head_rows_bytes_k = (row_partials_k + 2) * head_width_k * sizeof(f32_t);

/** Rebases row @p row of @p head where its squares left Float32's range and it was not rebased
 *  yet, and sets its inverse RMS factor. */
static __device__ __forceinline__ void rebase_row(head_rows_t const& head, unsigned row, f32_t epsilon) noexcept {
    f32_t sum = 0;
#pragma unroll row_partials_k
    for (unsigned partial = 0; partial != row_partials_k; ++partial) sum += head.partials[row, partial];
    f32_t const scale = head.scales[row];
    f32_t const rebase = scale == 1.0f ? nk_each_rms_scale_f32_simt_(sum, epsilon) : scale;
    head.scales[row] = rebase;
    head.factors[row] = rsqrt(sum / static_cast<f32_t>(head_width_k) + epsilon * scale * scale);
}

/** Whether any of the first @p live_rows rows of @p head rebased, which every thread reads for
 *  itself, as HIP's @c __syncthreads_or takes shared memory of its own past CDNA3's 64 KiB. */
[[nodiscard]] static __device__ __forceinline__ bool rebased_any(head_rows_t const& head,
                                                                 std::size_t live_rows) noexcept {
    for (unsigned row = 0; row < live_rows && row < head_width_k; ++row)
        if (head.scales[row] != 1.0f) return true;
    return false;
}

/** The row statistics of the head tile at @p position , each sum first passed through @p prepare
 *  with its token, so a row's normalized values are its sums times its scale times its factor. A
 *  row rebases on the first pass alone, as its rebased squares stay inside Float32's range, so a
 *  second pass runs only where one did. */
template <a_product_tier tier_type_, a_row_prepare prepare_type_>
[[nodiscard]] static __device__ __forceinline__ head_rows_t head_inverse_rms(
    typename tier_type_::shared_t* shared, typename tier_type_::accumulators_t const& accumulators,
    nk_cross_tile_position_t const& position, std::size_t rows, f32_t epsilon, prepare_type_ const& prepare) noexcept {
    f32_t* const statistics = reinterpret_cast<f32_t*>(staging_ring<tier_type_>(shared, accumulators) + strip_bytes_k);
    f32_t* const scales = statistics + row_partials_k * head_width_k;
    head_rows_t const head {{statistics, head_width_k, row_partials_k}, scales, scales + head_width_k};
    std::size_t const live_rows = rows - position.first_row;
    __syncthreads(); // the mainloop's last ring reads retire before the scales overwrite them
    for (unsigned row = threadIdx.x; row < head_width_k; row += tier_type_::threads_k) head.scales[row] = 1.0f;
    for (unsigned pass = 0; pass != 2; ++pass) {
        drain_sums<tier_type_>(shared, accumulators, position, rows,
                               [&](std::size_t token, unsigned row, unsigned column, f32_t const* sums) {
                                   f32_t const scale = head.scales[row];
                                   auto const row_prepare = prepare.for_row(token);
                                   f32_t sum = 0;
#pragma unroll unit_sums_k
                                   for (unsigned index = 0; index != unit_sums_k; ++index) {
                                       f32_t const value = row_prepare(sums[index]) * scale;
                                       sum += value * value;
                                   }
                                   head.partials[row, column / unit_sums_k] = sum;
                               });
        __syncthreads();
        for (unsigned row = threadIdx.x; row < live_rows && row < head_width_k; row += tier_type_::threads_k)
            rebase_row(head, row, epsilon);
        __syncthreads();
        if (pass == 0 && !rebased_any(head, live_rows)) break;
    }
    return head;
}

/** The identity of a BFloat16 product's sums, which need no rescale. */
struct unscaled_t {
    [[nodiscard]] __device__ unscaled_t for_row(std::size_t) const noexcept { return {}; }
    [[nodiscard]] __device__ f32_t operator()(f32_t sum) const noexcept { return sum; }
};

/** The rescale of an E4M3 product's sums: each token's scale, the weight's descale and the power
 *  of two the tier's multiply leaves. */
template <a_vendor_scalars scalars_type_>
struct token_rescale {
    f32r1_view_t token_scales;
    f32_t descale;
    int exponent;

    /** The rescale of @p token 's sums, built once per row. */
    [[nodiscard]] __device__ rescale<scalars_type_> for_row(std::size_t token) const noexcept {
        return {descale, token_scales[token], exponent};
    }
};

/** SwiGLU over @c a · Bᵀ , B the gate and up rows interleaved: @p silu_up @b [tokens,ffn] takes
 *  SiLU of each gate times its up, each first passed through @p prepare , rounded once to BFloat16;
 *  where training stashes them, @p gate_up takes the Float32 gate then up products. */
template <a_product_tier tier_type_, a_product_scalar scalar_type_, a_row_prepare prepare_type_, a_stash stash_type_>
static __device__ __forceinline__ void swiglu_product(nk::tensor_view<scalar_type_, 2> a,
                                                      packed_operand_t<tier_type_> packed, prepare_type_ const& prepare,
                                                      bf16r2_span_t silu_up, stash_type_ gate_up) noexcept {
    using scalars_t = typename tier_type_::scalars_t;
    __shared__ __attribute__((aligned(128))) typename tier_type_::shared_t shared;
    typename tier_type_::accumulators_t accumulators = opened_accumulators<tier_type_>(packed);
    std::size_t const features = silu_up.extent(1);
    nk_cross_tile_arguments_t const arguments = tile_arguments<tier_type_>(a, packed, 2 * features);
    for_each_tile<tier_type_>(&shared, arguments, accumulators, [&](nk_cross_tile_position_t const& position) {
        drain_sums<tier_type_>(&shared, accumulators, position, arguments.rows_end,
                               [&](std::size_t token, unsigned, unsigned column, f32_t const* sums) {
                                   std::size_t const feature = (position.first_column + column) / 2;
                                   auto const row_prepare = prepare.for_row(token);
                                   f32r2_view_t const pairs {sums, unit_pairs_k, 2};
                                   f32_t gates[unit_pairs_k], ups[unit_pairs_k];
                                   nk_bf16_t outputs[unit_pairs_k];
#pragma unroll unit_pairs_k
                                   for (unsigned pair = 0; pair != unit_pairs_k; ++pair) {
                                       gates[pair] = row_prepare(pairs[pair, 0]);
                                       ups[pair] = row_prepare(pairs[pair, 1]);
                                       outputs[pair] = scalars_t::narrow(scalars_t::swiglu(gates[pair], ups[pair]));
                                   }
                                   std::memcpy(aligned<16>(&silu_up[token, feature]), outputs, sizeof(outputs));
                                   if constexpr (stashes<stash_type_>) {
                                       std::memcpy(aligned<16>(&gate_up[token, feature]), gates, sizeof(gates));
                                       std::memcpy(aligned<16>(&gate_up[token, features + feature]), ups, sizeof(ups));
                                   }
                               });
    });
}

/** The Float32 @p output @b [tokens,columns] of the BFloat16 @c a · Bᵀ plus @p residual of the
 *  same shape, added once to each sum. */
template <a_product_tier tier_type_>
static __device__ __forceinline__ void residual_product(bf16r2_view_t a, packed_operand_t<tier_type_> packed,
                                                        f32r2_view_t residual, f32r2_span_t output) noexcept {
    __shared__ __attribute__((aligned(128))) typename tier_type_::shared_t shared;
    typename tier_type_::accumulators_t accumulators = opened_accumulators<tier_type_>(packed);
    nk_cross_tile_arguments_t const arguments = tile_arguments<tier_type_>(a, packed, output.extent(1));
    for_each_tile<tier_type_>(&shared, arguments, accumulators, [&](nk_cross_tile_position_t const& position) {
        drain_sums<tier_type_>(&shared, accumulators, position, arguments.rows_end,
                               [&](std::size_t token, unsigned, unsigned column, f32_t const* sums) {
                                   std::size_t const first = position.first_column + column;
                                   f32_t values[unit_sums_k];
                                   std::memcpy(values, aligned<16>(&residual[token, first]), sizeof(values));
#pragma unroll unit_sums_k
                                   for (unsigned index = 0; index != unit_sums_k; ++index) values[index] += sums[index];
                                   std::memcpy(aligned<16>(&output[token, first]), values, sizeof(values));
                               });
    });
}

/** The E4M3 @c a · Bᵀ rescaled by @p rescaled , plus the BFloat16 @p residual , into the BFloat16
 *  @p output of the same shape, rounded once. */
template <a_product_tier tier_type_>
static __device__ __forceinline__ void residual_product_e4m3(e4m3r2_view_t a, packed_operand_t<tier_type_> packed,
                                                             token_rescale<typename tier_type_::scalars_t> rescaled,
                                                             bf16r2_view_t residual, bf16r2_span_t output) noexcept {
    using scalars_t = typename tier_type_::scalars_t;
    __shared__ __attribute__((aligned(128))) typename tier_type_::shared_t shared;
    typename tier_type_::accumulators_t accumulators = opened_accumulators<tier_type_>(packed);
    nk_cross_tile_arguments_t const arguments = tile_arguments<tier_type_>(a, packed, output.extent(1));
    for_each_tile<tier_type_>(&shared, arguments, accumulators, [&](nk_cross_tile_position_t const& position) {
        drain_sums<tier_type_>(
            &shared, accumulators, position, arguments.rows_end,
            [&](std::size_t token, unsigned, unsigned column, f32_t const* sums) {
                std::size_t const first = position.first_column + column;
                rescale<scalars_t> const row_rescale = rescaled.for_row(token);
                nk_bf16_t values[unit_sums_k];
                std::memcpy(values, aligned<16>(&residual[token, first]), sizeof(values));
#pragma unroll unit_sums_k
                for (unsigned index = 0; index != unit_sums_k; ++index)
                    values[index] = scalars_t::narrow(row_rescale(sums[index], scalars_t::widen(values[index])));
                std::memcpy(aligned<16>(&output[token, first]), values, sizeof(values));
            });
    });
}

/**
 *  @brief The Q|K|V product @b [tokens,3·hidden] of @c a · Bᵀ , B each head's channels @c k and
 *      @c k+64 interleaved, each sum first passed through @p prepare .
 *
 *  Each Q and K head is unit-RMS-normalized and rotated by its M-RoPE angles, V left as it is, and
 *  @p store takes the token, the column of the first low channel, and the eight low and eight high
 *  channels a thread holds. Each Q and K head's Float32 inverse RMS lands in @p inverse_rms
 *  @b [tokens,2·heads] where training stashes it, which the backward reads.
 */
template <a_product_tier tier_type_, a_product_scalar scalar_type_, a_row_prepare prepare_type_, a_stash stash_type_,
          typename store_type_>
static __device__ __forceinline__ void qk_norm_rope_product(nk::tensor_view<scalar_type_, 2> a,
                                                            packed_operand_t<tier_type_> packed,
                                                            prepare_type_ const& prepare, rope_grids_t angles,
                                                            i16r2_view_t coords, f32_t epsilon, std::size_t columns,
                                                            stash_type_ inverse_rms,
                                                            store_type_ const& store) noexcept {
    using scalars_t = typename tier_type_::scalars_t;
    static_assert(tier_type_::tile_k == head_width_k, "Each tile of a Q|K|V product is one head");
    static_assert(
        a_tensor_memory_tier<tier_type_> || sizeof(typename tier_type_::shared_t) >= strip_bytes_k + head_rows_bytes_k,
        "The ring holds a strip and the QK-norm's row statistics and flag");
    __shared__ __attribute__((aligned(128))) typename tier_type_::shared_t shared;
    typename tier_type_::accumulators_t accumulators = opened_accumulators<tier_type_>(packed);
    nk_cross_tile_arguments_t const arguments = tile_arguments<tier_type_>(a, packed, columns);
    std::size_t const rows = arguments.rows_end, normalized_heads = 2 * columns / (3 * head_width_k);
    for_each_tile<tier_type_>(&shared, arguments, accumulators, [&](nk_cross_tile_position_t const& position) {
        std::size_t const head = position.first_column / head_width_k;
        head_role_t const role = head < normalized_heads ? head_role_t::query_key_k : head_role_t::value_k;
        head_rows_t statistics {};
        if (role == head_role_t::query_key_k) {
            statistics = head_inverse_rms<tier_type_>(&shared, accumulators, position, rows, epsilon, prepare);
            if constexpr (stashes<stash_type_>)
                for (unsigned row = threadIdx.x; row < head_width_k && position.first_row + row < rows;
                     row += tier_type_::threads_k)
                    inverse_rms[position.first_row + row, head] = statistics.scales[row] * statistics.factors[row];
        }
        drain_sums<tier_type_>(&shared, accumulators, position, rows,
                               [&](std::size_t token, unsigned row, unsigned column, f32_t const* sums) {
                                   u32_t const first_pair = column / 2;
                                   auto const row_prepare = prepare.for_row(token);
                                   f32r2_view_t const pairs {sums, unit_pairs_k, 2};
                                   f32_t lows[unit_pairs_k], highs[unit_pairs_k];
#pragma unroll unit_pairs_k
                                   for (unsigned pair = 0; pair != unit_pairs_k; ++pair) {
                                       f32_t low = row_prepare(pairs[pair, 0]);
                                       f32_t high = row_prepare(pairs[pair, 1]);
                                       if (role == head_role_t::query_key_k) {
                                           f32_t const scale = statistics.scales[row];
                                           f32_t const factor = statistics.factors[row];
                                           low = low * scale * factor, high = high * scale * factor;
                                           f32_t sine = 0, cosine = 0;
                                           scalars_t::sincos(ue::rope_angle(first_pair + pair, coords, token, angles),
                                                             &sine, &cosine);
                                           f32_t const rotated = low * cosine - high * sine;
                                           high = low * sine + high * cosine, low = rotated;
                                       }
                                       lows[pair] = low, highs[pair] = high;
                                   }
                                   store(token, position.first_column + first_pair, lows, highs);
                               });
    });
}

/** The SwiGLU backward over @c a · Bᵀ , the gradient of @c SiLU(gate) · up , against the Float32
 *  @p gate_up the forward stashed: the gate then the up gradients into @p gate_up_grad
 *  @b [tokens,2·ffn] , each rounded once. */
template <a_product_tier tier_type_>
static __device__ __forceinline__ void swiglu_backward_product(bf16r2_view_t a, packed_operand_t<tier_type_> packed,
                                                               f32r2_view_t gate_up,
                                                               bf16r2_span_t gate_up_grad) noexcept {
    using scalars_t = typename tier_type_::scalars_t;
    __shared__ __attribute__((aligned(128))) typename tier_type_::shared_t shared;
    typename tier_type_::accumulators_t accumulators = opened_accumulators<tier_type_>(packed);
    std::size_t const features = gate_up.extent(1) / 2;
    nk_cross_tile_arguments_t const arguments = tile_arguments<tier_type_>(a, packed, features);
    for_each_tile<tier_type_>(&shared, arguments, accumulators, [&](nk_cross_tile_position_t const& position) {
        drain_sums<tier_type_>(
            &shared, accumulators, position, arguments.rows_end,
            [&](std::size_t token, unsigned, unsigned column, f32_t const* sums) {
                std::size_t const feature = position.first_column + column;
                f32_t gates[unit_sums_k], ups[unit_sums_k];
                std::memcpy(gates, aligned<16>(&gate_up[token, feature]), sizeof(gates));
                std::memcpy(ups, aligned<16>(&gate_up[token, features + feature]), sizeof(ups));
                nk_bf16_t gate_grads[unit_sums_k], up_grads[unit_sums_k];
#pragma unroll unit_sums_k
                for (unsigned index = 0; index != unit_sums_k; ++index) {
                    f32_t gate_grad = 0, up_grad = 0;
                    ue::swiglu_gradients(sums[index], gates[index], ups[index], gate_grad, up_grad);
                    gate_grads[index] = scalars_t::narrow(gate_grad);
                    up_grads[index] = scalars_t::narrow(up_grad);
                }
                std::memcpy(aligned<16>(&gate_up_grad[token, feature]), gate_grads, sizeof(gate_grads));
                std::memcpy(aligned<16>(&gate_up_grad[token, features + feature]), up_grads, sizeof(up_grads));
            });
    });
}

/** Stores the BFloat16 channels a QK-norm product's thread takes into @p qkv , each rounded once:
 *  the eight low ones from @p column and the eight high ones half a head after. */
template <a_vendor_scalars scalars_type_>
struct bf16_heads_store {
    bf16r2_span_t qkv;

    __device__ void operator()(std::size_t token, std::size_t column, f32_t const* lows,
                               f32_t const* highs) const noexcept {
        nk_bf16_t narrow_lows[unit_pairs_k], narrow_highs[unit_pairs_k];
#pragma unroll unit_pairs_k
        for (unsigned pair = 0; pair != unit_pairs_k; ++pair)
            narrow_lows[pair] = scalars_type_::narrow(lows[pair]),
            narrow_highs[pair] = scalars_type_::narrow(highs[pair]);
        std::memcpy(aligned<16>(&qkv[token, column]), narrow_lows, sizeof(narrow_lows));
        std::memcpy(aligned<16>(&qkv[token, column + head_width_k / 2]), narrow_highs, sizeof(narrow_highs));
    }
};

/** Stores the E4M3 channels a QK-norm product's thread takes into @p qkv , each rounded once. */
template <a_vendor_scalars scalars_type_>
struct e4m3_heads_store {
    e4m3r2_span_t qkv;

    __device__ void operator()(std::size_t token, std::size_t column, f32_t const* lows,
                               f32_t const* highs) const noexcept {
        nk_e4m3_t narrow_lows[unit_pairs_k], narrow_highs[unit_pairs_k];
#pragma unroll unit_pairs_k
        for (unsigned pair = 0; pair != unit_pairs_k; ++pair)
            narrow_lows[pair] = scalars_type_::narrow_e4m3(lows[pair]),
            narrow_highs[pair] = scalars_type_::narrow_e4m3(highs[pair]);
        std::memcpy(aligned<8>(&qkv[token, column]), narrow_lows, sizeof(narrow_lows));
        std::memcpy(aligned<8>(&qkv[token, column + head_width_k / 2]), narrow_highs, sizeof(narrow_highs));
    }
};
