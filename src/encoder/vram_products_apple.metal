/**
 *  @file src/encoder/vram_products_apple.metal
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The fused products of every Apple family, in MSL: NumKong's tile mainloop over a packed
 *      weight, with an epilogue of UForm's own, the twin of @c vram_products.cuh .
 *
 *  @c vram_entries_apple.cpp embeds it into each family's library after the family's tier file,
 *  which names @c products_tier_t : its shared record and accumulators, @c threads , @c cleared ,
 *  @c mainloop , and @c stage , which stores the 64 × 64 sums of a tile into a strip; and
 *  @c e4m3_products_tier_t , the same over E4M3 codes, with the @c sum_exponent its sums leave.
 *  The E4M3 rescale is @c product_epilogues.hpp 's, which the library embeds before this file.
 *
 *  Device packs interleave each gate with its up as columns @c 2j and @c 2j+1 , and each 128-wide
 *  Q|K|V head's channels @c k and @c k+64 , so every epilogue reads a pair from the strip in one
 *  thread, 16 consecutive sums of a row at a time. A QK-norm threadgroup walks both 64-wide tiles
 *  of its head, holding both in registers until the head's RMS is known.
 */

/** Rows and columns of one tile of every family, and of the strip its sums stage through. */
constant constexpr uint product_tile_k = 64;

/** Columns of one attention head: two tiles. */
constant constexpr uint product_head_k = 128;

/** Consecutive sums of a row one thread takes at once, and their pairs. */
constant constexpr uint unit_sums_k = 16, unit_pairs_k = 8;

/** The units of one tile row, and of one head row across both of its tiles. */
constant constexpr uint row_units_k = product_tile_k / unit_sums_k, head_units_k = 2 * row_units_k;

/** The binary rescale of a row whose squares would leave Float32's range, as
 *  @c nk_each_rms_scale_f32_simt_ picks it. */
inline float rms_rebase(float squares, float epsilon) {
    if (squares >= 0x1p126f) return 0x1p-96f;
    if (squares < 0x1p-96f && epsilon < 0x1p-96f) return 0x1p96f;
    return 1.0f;
}

/** The exponent of @ref rms_rebase 's power of two, as @c nk_each_rms_product_metal_ shifts by. */
inline int rebase_shift(float scale) { return scale == 1.0f ? 0 : scale < 1.0f ? -96 : 96; }

/** The rotary pair @p pair , a low and a high channel, turned by @p angle . */
inline float2 turned(float2 pair, float angle) {
    float const sine = precise::sin(angle), cosine = precise::cos(angle);
    return float2(pair.x * cosine - pair.y * sine, pair.x * sine + pair.y * cosine);
}

/** What @c product_epilogues.hpp 's @c rescale needs spelled in MSL. */
struct apple_scalars_t {
    static float fma(float a, float b, float c) { return metal::fma(a, b, c); }
    static float frexp(float value, thread int* exponent) { return metal::frexp(value, *exponent); }
    static float power_of_two(int exponent) { return as_type<float>(uint(exponent + 127) << 23); }
};

/** The rescale of one token's E4M3 sums, as every tier's fused products finish them. */
using rescale_t = unum::uform::encoder::rescale<apple_scalars_t>;

/** The sums of a BFloat16 product, which need no rescale past a QK-norm rebase. */
struct unscaled_t {
    int shift = 0;
    unscaled_t for_row(ulong, int rebase = 0) const { return {rebase}; }
    float operator()(float sum) const { return shift ? nk_each_rms_product_metal_(sum, shift, 1, 1) : sum; }
};

/** The rescale of an E4M3 product's sums: each token's scale, the weight's descale and the power of
 *  two the tier's multiply leaves. */
struct token_rescale_t {
    device uchar const* token_scales;
    constant view_t* token_scales_view;
    float descale;
    int exponent;

    /** The rescale of @p token 's sums, built once per row. */
    rescale_t for_row(ulong token, int rebase = 0) const {
        return rescale_t(descale, read_f32(token_scales, offset_of(*token_scales_view, token)), exponent + rebase);
    }
};

/** The rescale of @p arguments ' sums on @p tier_type_ , from the token scales and the descale its
 *  record's last two addresses name. */
template <typename tier_type_, typename arguments_type_>
inline token_rescale_t token_rescale_of(constant arguments_type_& arguments) {
    constexpr uint count = sizeof(arguments.addresses) / sizeof(arguments.addresses[0]);
    return {(device uchar const*)arguments.addresses[count - 2], &arguments.token_scales,
            *(device float const*)arguments.addresses[count - 1], tier_type_::sum_exponent()};
}

/** Writes a Q|K|V channel rounded once to BFloat16. */
struct bf16_writer_t {
    void operator()(device uchar* base, long offset, float value) const { write_bf16(base, offset, value); }
};

/** Writes a Q|K|V channel rounded once to E4M3. */
struct e4m3_writer_t {
    void operator()(device uchar* base, long offset, float value) const { write_e4m3(base, offset, value); }
};

/** The whole tile @p group of @p tile walks: all of its depth, at the column the band places it. */
inline nk_cross_piece_metal_t whole_piece(constant nk_cross_tile_arguments_metal_t& tile, uint group) {
    nk_cross_piece_metal_t piece;
    piece.first_slab = 0, piece.end_slab = tile.depth_slabs, piece.turn_slab = 0;
    nk_cross_band_tile_metal_(tile, group, piece);
    return piece;
}

/** The SwiGLU product's record: NumKong's tile, then the output's address and view. */
struct swiglu_product_arguments_t {
    nk_cross_tile_arguments_metal_t tile;
    ulong addresses[1];
    view_t silu_up;
};

/** The residual product's record: NumKong's tile, then the residual's and output's addresses and
 *  views. */
struct residual_product_arguments_t {
    nk_cross_tile_arguments_metal_t tile;
    ulong addresses[2];
    view_t residual, output;
};

/** The QK-norm product's record: NumKong's tile, whose tiles are whole heads, then the addresses
 *  and views of the Q|K|V output, the three angle grids and the coordinates, and the epsilon. */
struct qk_norm_rope_product_arguments_t {
    nk_cross_tile_arguments_metal_t tile;
    ulong addresses[5];
    view_t qkv, temporal, height, width, coords;
    float epsilon;
};

/** The E4M3 products' records: their BFloat16 twins' addresses and views, then the token scales'
 *  and the descale's addresses and the token scales' view, as the descale is one Float32. */
struct swiglu_product_e4m3_arguments_t {
    nk_cross_tile_arguments_metal_t tile;
    ulong addresses[3];
    view_t silu_up, token_scales;
};

struct residual_product_e4m3_arguments_t {
    nk_cross_tile_arguments_metal_t tile;
    ulong addresses[4];
    view_t residual, output, token_scales;
};

struct qk_norm_rope_product_e4m3_arguments_t {
    nk_cross_tile_arguments_metal_t tile;
    ulong addresses[7];
    view_t qkv, temporal, height, width, coords, token_scales;
    float epsilon;
};

static_assert(sizeof(swiglu_product_arguments_t) == 232 && sizeof(residual_product_arguments_t) == 288 &&
                  sizeof(qk_norm_rope_product_arguments_t) == 464 && sizeof(swiglu_product_e4m3_arguments_t) == 296 &&
                  sizeof(residual_product_e4m3_arguments_t) == 352 &&
                  sizeof(qk_norm_rope_product_e4m3_arguments_t) == 528,
              "mirrors the records of vram_entries_apple.cpp");

/** SwiGLU over @c a · Bᵀ , B the gate and up rows interleaved: each gate's SiLU times its up, both
 *  first passed through @p prepare , rounded once to BFloat16. */
template <typename tier_type_, typename arguments_type_, typename prepare_type_>
void swiglu_product(constant arguments_type_& arguments, prepare_type_ prepare,
                    threadgroup typename tier_type_::shared_t& shared, threadgroup float* strip, uint group,
                    uint thread_index, uint simdgroup, uint lane) {
    nk_cross_piece_metal_t const piece = whole_piece(arguments.tile, group);
    auto accumulators = tier_type_::cleared();
    nk_cross_tile_position_t position;
    tier_type_::mainloop(shared, arguments.tile, piece, accumulators, position, thread_index, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup); // the strip overlays the shared record the mainloop read
    tier_type_::stage(accumulators, strip, thread_index, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uchar* const silu_up = (device uchar*)arguments.addresses[0];
    for (uint unit = thread_index; unit < product_tile_k * row_units_k; unit += tier_type_::threads()) {
        uint const row = unit / row_units_k, column = unit % row_units_k * unit_sums_k;
        ulong const token = piece.first_row + row;
        if (token >= arguments.tile.rows_end) continue;
        threadgroup float const* const sums = strip + row * product_tile_k + column;
        ulong const feature = (piece.first_column + column) / 2;
        auto const row_prepare = prepare.for_row(token);
        for (uint pair = 0; pair != unit_pairs_k; ++pair)
            write_bf16(
                silu_up, offset_of(arguments.silu_up, token, feature + pair),
                nk_swiglu_scaled_metal_(row_prepare(sums[2 * pair]), 1.0f, row_prepare(sums[2 * pair + 1]), 1.0f));
    }
}

/** The Float32 @c a · Bᵀ plus the Float32 residual, added once to each sum. */
template <typename tier_type_>
void residual_product(constant residual_product_arguments_t& arguments,
                      threadgroup typename tier_type_::shared_t& shared, threadgroup float* strip, uint group,
                      uint thread_index, uint simdgroup, uint lane) {
    nk_cross_piece_metal_t const piece = whole_piece(arguments.tile, group);
    auto accumulators = tier_type_::cleared();
    nk_cross_tile_position_t position;
    tier_type_::mainloop(shared, arguments.tile, piece, accumulators, position, thread_index, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup); // the strip overlays the shared record the mainloop read
    tier_type_::stage(accumulators, strip, thread_index, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uchar const* const residual = (device uchar const*)arguments.addresses[0];
    device uchar* const output = (device uchar*)arguments.addresses[1];
    for (uint unit = thread_index; unit < product_tile_k * row_units_k; unit += tier_type_::threads()) {
        uint const row = unit / row_units_k, column = unit % row_units_k * unit_sums_k;
        ulong const token = piece.first_row + row;
        if (token >= arguments.tile.rows_end) continue;
        threadgroup float const* const sums = strip + row * product_tile_k + column;
        for (uint index = 0; index != unit_sums_k; ++index) {
            ulong const channel = piece.first_column + column + index;
            write_f32(
                output, offset_of(arguments.output, token, channel),
                nk_each_add_metal_(read_f32(residual, offset_of(arguments.residual, token, channel)), sums[index]));
        }
    }
}

/** The E4M3 @c a · Bᵀ rescaled by @p rescaled , plus the BFloat16 residual, into the BFloat16
 *  output, rounded once. */
template <typename tier_type_>
void residual_product_e4m3(constant residual_product_e4m3_arguments_t& arguments, token_rescale_t rescaled,
                           threadgroup typename tier_type_::shared_t& shared, threadgroup float* strip, uint group,
                           uint thread_index, uint simdgroup, uint lane) {
    nk_cross_piece_metal_t const piece = whole_piece(arguments.tile, group);
    auto accumulators = tier_type_::cleared();
    nk_cross_tile_position_t position;
    tier_type_::mainloop(shared, arguments.tile, piece, accumulators, position, thread_index, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup); // the strip overlays the shared record the mainloop read
    tier_type_::stage(accumulators, strip, thread_index, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uchar const* const residual = (device uchar const*)arguments.addresses[0];
    device uchar* const output = (device uchar*)arguments.addresses[1];
    for (uint unit = thread_index; unit < product_tile_k * row_units_k; unit += tier_type_::threads()) {
        uint const row = unit / row_units_k, column = unit % row_units_k * unit_sums_k;
        ulong const token = piece.first_row + row;
        if (token >= arguments.tile.rows_end) continue;
        threadgroup float const* const sums = strip + row * product_tile_k + column;
        rescale_t const row_rescale = rescaled.for_row(token);
        for (uint index = 0; index != unit_sums_k; ++index) {
            ulong const channel = piece.first_column + column + index;
            write_bf16(output, offset_of(arguments.output, token, channel),
                       row_rescale(sums[index], read_bf16(residual, offset_of(arguments.residual, token, channel))));
        }
    }
}

/** The row statistics of a Q or K head, one entry per tile row: the partial sums of its squares,
 *  the power of two rebasing a row whose squares would leave Float32's range, and the inverse
 *  RMS of the rebased row, which scales each of its channels. */
struct head_rows_t {
    threadgroup float (*partials)[head_units_k];
    threadgroup float* scales;
    threadgroup float* factors;
};

/** Adds the squares of the head's two tiles of sums, @p first and @p second , staged through
 *  @p strip , into the partials of @p head , each sum passed through @p prepare at the power of
 *  two its row rebases by. */
template <typename tier_type_, typename accumulators_type_, typename prepare_type_>
void head_squares(thread accumulators_type_& first, thread accumulators_type_& second, prepare_type_ prepare,
                  head_rows_t head, threadgroup float* strip, uint first_row, ulong rows_end, uint thread_index,
                  uint simdgroup, uint lane) {
    for (uint tile_half = 0; tile_half != 2; ++tile_half) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tier_type_::stage(tile_half ? second : first, strip, thread_index, simdgroup, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint unit = thread_index; unit < product_tile_k * row_units_k; unit += tier_type_::threads()) {
            uint const row = unit / row_units_k, column = unit % row_units_k * unit_sums_k;
            if (first_row + row >= rows_end) continue;
            threadgroup float const* const sums = strip + row * product_tile_k + column;
            auto const row_prepare = prepare.for_row(first_row + row, rebase_shift(head.scales[row]));
            float sum = 0;
            for (uint index = 0; index != unit_sums_k; ++index) {
                float const value = row_prepare(sums[index]);
                sum += value * value;
            }
            head.partials[row][tile_half * row_units_k + unit % row_units_k] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** The Q|K|V product of @c a · Bᵀ , B each head's channels @c k and @c k+64 interleaved, each sum
 *  first passed through @p prepare : each Q and K head unit-RMS-normalized and rotated by its
 *  M-RoPE angles before one rounding through @p writer_type_ , V rounded as it is. A row rebases on
 *  the first pass alone, as its rebased squares stay inside Float32's range, so a second pass runs
 *  only where one did. */
template <typename tier_type_, typename writer_type_, typename arguments_type_, typename prepare_type_>
void qk_norm_rope_product(constant arguments_type_& arguments, prepare_type_ prepare,
                          threadgroup typename tier_type_::shared_t& shared, threadgroup float* strip,
                          threadgroup float (*partials)[head_units_k], threadgroup float* statistics, uint group,
                          uint thread_index, uint simdgroup, uint lane) {
    nk_cross_piece_metal_t const piece = whole_piece(arguments.tile, group);
    ulong const rows_end = arguments.tile.rows_end;
    // Two locals, not an array, as Apple10's cooperative tensors make no array elements
    auto first = tier_type_::cleared(), second = tier_type_::cleared();
    nk_cross_tile_position_t position;
    for (uint tile_half = 0; tile_half != 2; ++tile_half) {
        nk_cross_piece_metal_t tile_piece = piece;
        tile_piece.first_column += tile_half * product_tile_k;
        if (tile_half) threadgroup_barrier(mem_flags::mem_threadgroup);
        tier_type_::mainloop(shared, arguments.tile, tile_piece, tile_half ? second : first, position, thread_index,
                             simdgroup, lane);
    }
    uint const head = piece.first_column / product_head_k;
    uint const normalized_heads = uint(2 * arguments.qkv.extents[1] / (3 * product_head_k));
    bool const query_key = head < normalized_heads;
    head_rows_t const rows {partials, statistics, statistics + product_tile_k};
    for (uint row = thread_index; row < product_tile_k; row += tier_type_::threads())
        rows.scales[row] = 1.0f, rows.factors[row] = 1.0f;
    uint const live_rows = uint(min(rows_end - piece.first_row, ulong(product_tile_k)));
    for (uint pass = 0; query_key && pass != 2; ++pass) {
        head_squares<tier_type_>(first, second, prepare, rows, strip, piece.first_row, rows_end, thread_index,
                                 simdgroup, lane);
        for (uint row = thread_index; row < live_rows; row += tier_type_::threads()) {
            float sum = 0;
            for (uint unit = 0; unit != head_units_k; ++unit) sum += rows.partials[row][unit];
            float const scale = rows.scales[row];
            float const rebase = scale == 1.0f ? rms_rebase(sum, arguments.epsilon) : scale;
            rows.scales[row] = rebase;
            rows.factors[row] = precise::rsqrt(
                precise::divide(sum, float(product_head_k)) +
                nk_each_rms_product_metal_(arguments.epsilon, 2 * rebase_shift(scale), 1, 1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool any_rebased = false;
        for (uint row = 0; row != live_rows; ++row) any_rebased = any_rebased || rows.scales[row] != 1.0f;
        if (pass == 0 && !any_rebased) break;
    }
    device uchar* const qkv = (device uchar*)arguments.addresses[0];
    device uchar const* const temporal = (device uchar const*)arguments.addresses[1];
    device uchar const* const height = (device uchar const*)arguments.addresses[2];
    device uchar const* const width = (device uchar const*)arguments.addresses[3];
    device uchar const* const coords = (device uchar const*)arguments.addresses[4];
    for (uint tile_half = 0; tile_half != 2; ++tile_half) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tier_type_::stage(tile_half ? second : first, strip, thread_index, simdgroup, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint unit = thread_index; unit < product_tile_k * row_units_k; unit += tier_type_::threads()) {
            uint const row = unit / row_units_k, column = unit % row_units_k * unit_sums_k;
            ulong const token = piece.first_row + row;
            if (token >= rows_end) continue;
            threadgroup float const* const sums = strip + row * product_tile_k + column;
            uint const first_pair = (tile_half * product_tile_k + column) / 2;
            float const factor = rows.factors[row];
            auto const row_prepare = prepare.for_row(token, rebase_shift(rows.scales[row]));
            writer_type_ const write {};
            for (uint pair = 0; pair != unit_pairs_k; ++pair) {
                float2 const sum = float2(row_prepare(sums[2 * pair]), row_prepare(sums[2 * pair + 1]));
                float2 const normalized = float2(nk_each_rms_product_metal_(sum.x, 0, factor, 1),
                                                 nk_each_rms_product_metal_(sum.y, 0, factor, 1));
                float2 const channels = query_key
                                            ? turned(normalized, rope_angle(first_pair + pair, coords, arguments.coords,
                                                                            token, temporal, arguments.temporal, height,
                                                                            arguments.height, width, arguments.width))
                                            : sum;
                ulong const channel = piece.first_column + first_pair + pair;
                write(qkv, offset_of(arguments.qkv, token, channel), channels.x);
                write(qkv, offset_of(arguments.qkv, token, channel + product_head_k / 2), channels.y);
            }
        }
    }
}

/** A product's threadgroup memory on @p tier_type_ : the mainloop's shared record, then the strip
 *  its sums stage through once it is done, so a threadgroup holds only the larger of the two. */
template <typename tier_type_>
union product_scratch {
    typename tier_type_::shared_t shared;
    float strip[product_tile_k * product_tile_k];
};

/** __grid_size__ one threadgroup of the tier's threads per 64 × 64 tile. */
kernel void uform_swiglu_product_bf16_kernel(constant swiglu_product_arguments_t& arguments [[buffer(0)]],
                                             uint group [[threadgroup_position_in_grid]],
                                             uint thread_index [[thread_index_in_threadgroup]],
                                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup product_scratch<products_tier_t> scratch;
    swiglu_product<products_tier_t>(arguments, unscaled_t {}, scratch.shared, scratch.strip, group, thread_index,
                                    simdgroup, lane);
}

/** __grid_size__ one threadgroup of the tier's threads per 64 × 64 tile. */
kernel void uform_residual_product_bf16_kernel(constant residual_product_arguments_t& arguments [[buffer(0)]],
                                               uint group [[threadgroup_position_in_grid]],
                                               uint thread_index [[thread_index_in_threadgroup]],
                                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup product_scratch<products_tier_t> scratch;
    residual_product<products_tier_t>(arguments, scratch.shared, scratch.strip, group, thread_index, simdgroup, lane);
}

/** __grid_size__ one threadgroup of the tier's threads per 64-row tile of one 128-wide head. */
kernel void uform_qk_norm_rope_product_bf16_kernel(constant qk_norm_rope_product_arguments_t& arguments [[buffer(0)]],
                                                   uint group [[threadgroup_position_in_grid]],
                                                   uint thread_index [[thread_index_in_threadgroup]],
                                                   uint simdgroup [[simdgroup_index_in_threadgroup]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup product_scratch<products_tier_t> scratch;
    threadgroup float partials[product_tile_k][head_units_k];
    threadgroup float statistics[2 * product_tile_k];
    qk_norm_rope_product<products_tier_t, bf16_writer_t>(arguments, unscaled_t {}, scratch.shared, scratch.strip,
                                                         partials, statistics, group, thread_index, simdgroup, lane);
}

/** __grid_size__ one threadgroup of the E4M3 tier's threads per 64 × 64 tile. */
kernel void uform_swiglu_product_e4m3_kernel(constant swiglu_product_e4m3_arguments_t& arguments [[buffer(0)]],
                                             uint group [[threadgroup_position_in_grid]],
                                             uint thread_index [[thread_index_in_threadgroup]],
                                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup product_scratch<e4m3_products_tier_t> scratch;
    swiglu_product<e4m3_products_tier_t>(arguments, token_rescale_of<e4m3_products_tier_t>(arguments), scratch.shared,
                                         scratch.strip, group, thread_index, simdgroup, lane);
}

/** __grid_size__ one threadgroup of the E4M3 tier's threads per 64 × 64 tile. */
kernel void uform_residual_product_e4m3_kernel(constant residual_product_e4m3_arguments_t& arguments [[buffer(0)]],
                                               uint group [[threadgroup_position_in_grid]],
                                               uint thread_index [[thread_index_in_threadgroup]],
                                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup product_scratch<e4m3_products_tier_t> scratch;
    residual_product_e4m3<e4m3_products_tier_t>(arguments, token_rescale_of<e4m3_products_tier_t>(arguments),
                                                scratch.shared, scratch.strip, group, thread_index, simdgroup, lane);
}

/** __grid_size__ one threadgroup of the E4M3 tier's threads per 64-row tile of a 128-wide head. */
kernel void uform_qk_norm_rope_product_e4m3_kernel(constant qk_norm_rope_product_e4m3_arguments_t& arguments
                                                   [[buffer(0)]],
                                                   uint group [[threadgroup_position_in_grid]],
                                                   uint thread_index [[thread_index_in_threadgroup]],
                                                   uint simdgroup [[simdgroup_index_in_threadgroup]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup product_scratch<e4m3_products_tier_t> scratch;
    threadgroup float partials[product_tile_k][head_units_k];
    threadgroup float statistics[2 * product_tile_k];
    qk_norm_rope_product<e4m3_products_tier_t, e4m3_writer_t>(
        arguments, token_rescale_of<e4m3_products_tier_t>(arguments), scratch.shared, scratch.strip, partials,
        statistics, group, thread_index, simdgroup, lane);
}
