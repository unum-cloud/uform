/**
 *  @file src/loaders/paired_loader.cu
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The Parquet paired loader's bodies and its pairing kernel — see the header
 *      for the contract.
 *
 *  A fill reads the caption, positive and negative columns of the picked shards into one reservoir,
 *  lands their offsets on the host, and draws every pair there. Each batch then decodes or packs
 *  its positives over the leading rows and its negatives over the next, packs its captions over the
 *  trailing rows, and one kernel lays the role and caption tables into the batch's, tagging each
 *  pair's segments with its clique.
 */
#include <cmath> // `std::floor`

#include <algorithm>    // `std::upper_bound`, `std::lower_bound`, `std::clamp`
#include <charconv>     // `std::from_chars`, the element a caption column's name picks
#include <numeric>      // `std::accumulate`
#include <span>         // `std::as_bytes`, `std::as_writable_bytes`
#include <string_view>  // `std::string_view`, a caption column's name
#include <system_error> // `std::errc`

#include <cuda.h> // `cuStreamSynchronize`

#include <cub/thread/thread_search.cuh> // `cub::UpperBound`, a segment's pair among the clique starts

#include <stringzilla/hash.hpp> // `sz::hash`

#include "uform/loaders/paired_loader.cuh"
#include "uform/media/planning.hpp" // `image_native_grid`, `video_tube_grid`, a stored size's cells

namespace ue = unum::uform::encoder;
namespace ul = unum::uform::loaders;
namespace um = unum::uform::media;
using namespace ue;
using namespace unum::uform::utilities;
using namespace ul;

/** The salts of a list positive's element draw and of a negative's; the captions' is unsalted. */
inline constexpr u64_t positive_draw_salt_k = 0x94D049BB133111EBull;
inline constexpr u64_t negative_draw_salt_k = 0xBF58476D1CE4E5B9ull;

/** The columns naming a row by UUID: the entry it is, and what that entry was cut from. */
inline constexpr sz::string_view_t uuid_columns_k[2] = {{"item", 4}, {"source", 6}};

/** A segment shape table, @b [segments,2] for images and @b [segments,3] for videos. */
using segment_shapes_span_t = nk::tensor_span<u16_t, 2>;

/** The batch's per-segment tags the pairing kernel writes beside the geometry. */
struct pair_tags_span_t_ {
    modality_span_t modality {};
    u32r1_span_t clique {};
    nk::tensor_span<segment_role_t, 1> role {};
    u32r1_span_t prefix_length {};
    nk::tensor_span<segment_identity_t, 1> identity {};
    nk::tensor_span<late_interaction_side_t, 1> side {};
};

/** One role's segments of a batch, as its decode or its packing laid them out. */
struct segment_table_span_t_ {
    u32r1_span_t offsets {}, lengths {};
    modality_span_t modalities {};
    segment_shapes_span_t shapes {};
};

/** One batch's pairs as the pairing kernel reads them: each pair's first segment, caption and
 *  negative, @b [pairs+1] prefixes, its first wrong caption, and what every positive and
 *  every admitted caption and negative is. */
struct pair_cliques_view_t_ {
    u32r1_view_t segment_starts {}, caption_starts {}, negative_anchor_starts {}, negative_target_starts {};
    nk::tensor_view<segment_identity_t, 1> positive_identities {}, caption_identities {}, negative_identities {};
};

/**
 *  @brief Lay the role and caption tables into the batch's segment table, tagging each segment's
 *      clique and role.
 *
 *  Pair @c i takes its positive target, then its positive and its negative anchors shifted by
 *  @p anchor_begin , then its negative targets shifted by @p negative_begin , all in clique @c i ,
 *  so the mixer routes a clique whole and the relations read its positive anchors as attracting the
 *  positive target and each other. The positive target and each anchor hold their own identity, a
 *  media negative target that of the row whose positive it is, and a text one its clique's source
 *  alone. A clique whose positive target decoded to nothing PADs whole. A text segment's prefix
 *  length is the bytes its role's prefix kept, and the segments past the last pair PAD at @p end
 *  with clique @p pairs . Sides stay @c none_k unless a mixture says.
 *
 *  @b grid_size grid-stride over the batch's segments; no dynamic shared memory.
 */
static __global__ void pair_segments_kernel_(segment_table_span_t_ positives, segment_table_span_t_ captions,
                                             segment_table_span_t_ negatives, pair_cliques_view_t_ cliques,
                                             u32_t anchor_begin, u32_t negative_begin, u32_t anchor_prefix_bytes,
                                             u32_t target_prefix_bytes, role_sides_t sides,
                                             u32r1_span_t segment_offsets, u32r1_span_t segment_lengths,
                                             pair_tags_span_t_ tags, segment_shapes_span_t shapes, u32_t end) {
    u32_t const segments = static_cast<u32_t>(segment_lengths.extent(0));
    u32_t const pairs = static_cast<u32_t>(cliques.segment_starts.extent(0) - 1u);
    u32_t const stride = gridDim.x * blockDim.x;
    for (u32_t segment = blockIdx.x * blockDim.x + threadIdx.x; segment < segments; segment += stride) {
        tags.identity[segment] = segment_identity_t {};
        tags.side[segment] = late_interaction_side_t::none_k;
        if (segment == 0u) segment_offsets[segments] = end;
        if (segment >= cliques.segment_starts[pairs]) {
            segment_offsets[segment] = end;
            segment_lengths[segment] = 0u;
            tags.modality[segment] = modality_t::text_k;
            tags.clique[segment] = pairs;
            tags.role[segment] = segment_role_t::positive_anchor_k;
            tags.prefix_length[segment] = 0u;
            continue;
        }
        u32_t const pair = static_cast<u32_t>(cub::UpperBound(cliques.segment_starts.data(), pairs + 1u, segment) - 1u);
        u32_t const clique_position = segment - cliques.segment_starts[pair];
        u32_t const first_caption = cliques.caption_starts[pair];
        u32_t const pair_captions = cliques.caption_starts[pair + 1u] - first_caption;
        u32_t const positive_anchors = cliques.negative_anchor_starts[pair] - first_caption;
        segment_role_t const role = clique_position == 0u                 ? segment_role_t::positive_target_k
                                    : clique_position <= positive_anchors ? segment_role_t::positive_anchor_k
                                    : clique_position <= pair_captions    ? segment_role_t::negative_anchor_k
                                                                          : segment_role_t::negative_target_k;
        u32_t offset = 0, length = 0, prefix_bytes = target_prefix_bytes;
        modality_t modality = modality_t::text_k;
        if (role == segment_role_t::positive_anchor_k || role == segment_role_t::negative_anchor_k) {
            u32_t const caption = first_caption + clique_position - 1u;
            offset = anchor_begin + captions.offsets[caption], length = captions.lengths[caption];
            prefix_bytes = anchor_prefix_bytes;
            tags.identity[segment] = cliques.caption_identities[caption];
            tags.side[segment] = sides.anchor;
        }
        else {
            bool const positive = role == segment_role_t::positive_target_k;
            segment_table_span_t_ const& table = positive ? positives : negatives;
            u32_t const row = positive ? pair
                                       : cliques.negative_target_starts[pair] + clique_position - 1u - pair_captions;
            offset = (positive ? 0u : negative_begin) + table.offsets[row];
            length = table.lengths[row], modality = table.modalities[row];
            tags.identity[segment] = positive ? cliques.positive_identities[pair] : cliques.negative_identities[row];
            tags.side[segment] = positive ? sides.positive_target : sides.negative_target;
            for (std::size_t axis = 0; axis != shapes.extent(1); ++axis)
                shapes[segment, axis] = table.shapes[row, axis];
        }
        // Without their positive, the clique's captions would attract each other alone.
        if (positives.lengths[pair] == 0u) length = 0u;
        segment_offsets[segment] = offset;
        segment_lengths[segment] = length;
        tags.modality[segment] = modality;
        tags.clique[segment] = pair;
        tags.role[segment] = role;
        tags.prefix_length[segment] = modality == modality_t::text_k ? fu::min_of(prefix_bytes, length) : 0u;
    }
}

/** Land the device offsets @p offsets on the host into @p landed . */
[[nodiscard]] static expected_t land_offsets_(u64r1_view_t offsets, st::basic_vector<u64_t>& landed,
                                              executor_stream_t& stream) noexcept {
    if (st::failed(landed.resize(st::assume_uninitialized, offsets.extent(0))))
        return expected_t::fail(status_code_t::out_of_memory_k, "offset landing failed ({} entries)",
                                offsets.extent(0));
    return copy_device_to_host(offsets, std::span<u64_t> {landed}, stream);
}

/** Land the @p rows UUIDs of the column @p column on the host into @p uuids . cuDF decodes
 *  @c fixed_size_binary[16] as a list of bytes, which a null row leaves short, and a short column
 *  is refused by its @p name . */
[[nodiscard]] static expected_t land_uuids_(column_view_t column, sz::string_view_t name, std::size_t rows,
                                            st::basic_vector<uuid128_t>& uuids, executor_stream_t& stream) noexcept {
    if (column.payload.extent(0) != rows * sizeof(uuid128_t))
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "the {} column holds {} bytes for {} rows, not 16 for each", name,
                                column.payload.extent(0), rows);
    if (st::failed(uuids.resize(st::assume_uninitialized, rows)))
        return expected_t::fail(status_code_t::out_of_memory_k, "UUID landing failed ({} rows)", rows);
    return copy_device_to_host<b8_t>(column.payload, std::as_writable_bytes(std::span<uuid128_t> {uuids}), stream);
}

/** Name the row @p local_row of the shard whose path hashes to @p shard by its typed columns, or by
 *  where it lies when the shard has none, as a caller's own file. */
[[nodiscard]] static segment_identity_t identify_row_(uuid128_t shard, u64_t local_row, uuid128_t item,
                                                      uuid128_t source) noexcept {
    segment_identity_t identity {.item = item, .source = source};
    if (identity.item.is_nil())
        identity.item = identity.source = uuid128_t {{shard.words[0], shard.words[1] + local_row}};
    return identity;
}

/** Land the device values of a number column, @p payload , on the host into @p landed . */
template <a_trivially_copyable number_type_>
[[nodiscard]] static expected_t land_numbers_(b8r1_view_t payload, st::basic_vector<number_type_>& landed,
                                              executor_stream_t& stream) noexcept {
    std::size_t const values = payload.extent(0) / sizeof(number_type_);
    if (st::failed(landed.resize(st::assume_uninitialized, values)))
        return expected_t::fail(status_code_t::out_of_memory_k, "number landing failed ({} values)", values);
    return copy_device_to_host<b8_t>(payload, std::as_writable_bytes(std::span<number_type_> {landed}), stream);
}

/** The elements of a row's @p listed ones that a clique can take from @p column . */
[[nodiscard]] static elements_t takeable_(caption_column_t const& column, elements_t listed) noexcept {
    if (column.element == caption_column_t::every_element_k) return listed;
    return {listed.first + column.element, column.element < listed.count ? 1u : 0u};
}

/** Land column @p index of @p file on the host: its elements' @p offsets , and the @p groups that
 *  tell each row's, empty for a flat column. */
[[nodiscard]] static expected_t land_column_(parquet_file_t const& file, std::size_t index,
                                             st::basic_vector<u64_t>& offsets, st::basic_vector<u64_t>& groups,
                                             executor_stream_t& stream) noexcept {
    groups.clear();
    if (file.column(index).offsets.empty())
        return expected_t::fail(status_code_t::invalid_argument_k, "column {} holds numbers, not texts or media",
                                index);
    expected_t landed = land_offsets_(file.column(index).offsets, offsets, stream);
    if (landed && !file.groups(index).empty()) landed = land_offsets_(file.groups(index), groups, stream);
    return landed;
}

/** Land the @p columns caption columns of @p file from @p first on into @p captions , and wait for
 *  @p stream . Their strings lie back to back on one tape, each column's offsets whole, so an empty
 *  element no row names joins two columns. */
[[nodiscard]] static expected_t land_captions_(parquet_file_t const& file, std::size_t first, std::size_t columns,
                                               caption_table_t_& captions, executor_stream_t& stream) noexcept {
    std::size_t tape_entries = 0, tape_bytes = 0;
    for (std::size_t column = 0; column != columns; ++column) {
        column_view_t const texts = file.column(first + column);
        if (texts.offsets.empty())
            return expected_t::fail(status_code_t::invalid_argument_k, "caption column {} holds numbers, not texts",
                                    column);
        tape_entries += texts.offsets.extent(0), tape_bytes += texts.payload.extent(0);
    }
    captions.rows = file.rows();
    if (st::failed(captions.offsets.resize(st::assume_uninitialized, tape_entries)) ||
        st::failed(captions.first_elements.resize(st::assume_uninitialized, columns * (captions.rows + 1))) ||
        st::failed(captions.bytes.resize(st::assume_uninitialized, tape_bytes)))
        return expected_t::fail(status_code_t::out_of_memory_k, "caption tape allocation failed ({} bytes)",
                                tape_bytes);
    u64r2_span_t const first_elements {captions.first_elements.data(), columns, captions.rows + 1};
    for (std::size_t column = 0, entry = 0, byte = 0; column != columns; ++column) {
        column_view_t const texts = file.column(first + column);
        u64r1_view_t const groups = file.groups(first + column);
        std::size_t const entries = texts.offsets.extent(0), bytes = texts.payload.extent(0);
        expected_t landed = copy_device_to_host<u64_t>(
            texts.offsets, std::span<u64_t> {captions.offsets}.subspan(entry, entries), stream);
        if (landed)
            landed = copy_device_to_host<b8_t>(
                texts.payload, std::as_writable_bytes(std::span<char> {captions.bytes}.subspan(byte, bytes)), stream);
        if (landed && !groups.empty())
            landed = copy_device_to_host<u64_t>(groups, first_elements[column, nk::slice], stream);
        if (!landed) return landed;
        entry += entries, byte += bytes;
    }
    if (CUresult result = cuStreamSynchronize(native_stream(stream)); result != CUDA_SUCCESS)
        return cuda_failure(result, "reservoir offsets readback failed");
    for (std::size_t column = 0, entry = 0, byte = 0; column != columns; ++column) {
        column_view_t const texts = file.column(first + column);
        bool const flat = file.groups(first + column).empty();
        for (std::size_t row = 0; row != captions.rows + 1; ++row)
            first_elements[column, row] = entry + (flat ? row : first_elements[column, row]);
        for (std::size_t local = 0; local != texts.offsets.extent(0); ++local) captions.offsets[entry + local] += byte;
        entry += texts.offsets.extent(0), byte += texts.payload.extent(0);
    }
    return {};
}

/** Whether element @p element of a column with @p offsets holds nothing. */
[[nodiscard]] static bool is_empty_(std::span<u64_t const> offsets, u64_t element) noexcept {
    return offsets[element + 1] == offsets[element];
}

/** The rows one role takes of a batch, filled as the mixer will fill its own. */
struct role_rows_t_ {
    std::span<u32_t> room {};
    u32_t columns = 0, opened = 0;

    /** Take @p cells cells of the first row with room, and tell the first one's position. */
    u32_t place(u32_t cells) noexcept {
        u32_t const row = first_row_with_room(room.data(), opened, cells);
        if (row == opened) room[opened++] = columns;
        u32_t const position = (row + 1) * columns - room[row];
        room[row] -= cells;
        return position;
    }
};

/** Split @p text , a column name that may end in @c [k] , into @p column . */
[[nodiscard]] static expected_t read_caption_column_(std::string_view text, caption_column_t& column) noexcept {
    std::string_view name = text;
    if (text.ends_with(']')) {
        name = text.substr(0, text.rfind('['));
        char const* const end = text.data() + text.size() - 1;
        char const* const digits = text.data() + fu::min_of(name.size() + 1, text.size() - 1);
        auto const [parsed, error] = std::from_chars(digits, end, column.element);
        if (error != std::errc {} || parsed != end)
            return expected_t::fail(status_code_t::invalid_argument_k, "{} picks no list element", text);
    }
    if (name.empty())
        return expected_t::fail(status_code_t::invalid_argument_k, "\"{}\" names no caption column", text);
    if (sz::failed(column.name.assign(sz::string_view_t {name})))
        return expected_t::fail(status_code_t::out_of_memory_k, "Caption column name staging failed");
    return {};
}

/** Append the caption columns @p texts name to @p columns , or fail on one the dataset at @p path
 *  names twice. */
[[nodiscard]] static expected_t append_caption_columns_(std::span<sz::string_t const> texts, sz::string_view_t path,
                                                        st::basic_vector<caption_column_t>& columns) noexcept {
    for (sz::string_t const& text : texts) {
        caption_column_t column;
        if (expected_t read = read_caption_column_(text.view(), column); !read) return read;
        for (caption_column_t const& earlier : columns)
            if (earlier.name.view() == column.name.view())
                return expected_t::fail(status_code_t::invalid_argument_k, "{} names caption column {} twice", path,
                                        column.name.view());
        if (st::failed(columns.push_back(std::move(column))))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the caption columns");
    }
    return {};
}

/** A column's footer totals over the drawable shards: its values, the rows holding any, its bytes,
 *  the shards lacking it, one that holds it, and the share of its cells a batch row keeps. */
struct column_totals_t_ {
    std::size_t values = 0, rows = 0, bytes = 0, lacking = 0;
    f64_t kept_share = 1.0;
    sz::string_view_t holder {};
};

/** Find the reservoir row of row @p local of the shard at @p path , whose row groups start at
 *  @p starts : the fill read @p groups of it, each from its row of @p bases on. The count is zero
 *  when the row's group was not drawn. */
[[nodiscard]] static expected<elements_t> resident_row_(i32_t local, sz::string_view_t path,
                                                        std::span<std::size_t const> starts,
                                                        std::span<u32_t const> groups,
                                                        std::span<std::size_t const> bases) noexcept {
    if (local < 0 || static_cast<std::size_t>(local) >= starts.back())
        return expected<elements_t>::fail(status_code_t::invalid_argument_k,
                                          "{} names negative row {} of a {}-row shard", path, local, starts.back());
    std::size_t const row = static_cast<std::size_t>(local);
    u32_t const group = static_cast<u32_t>(std::upper_bound(starts.begin(), starts.end(), row) - starts.begin() - 1);
    auto const resident = std::lower_bound(groups.begin(), groups.end(), group);
    if (resident == groups.end() || *resident != group) return expected<elements_t> {elements_t {}};
    std::size_t const read = static_cast<std::size_t>(resident - groups.begin());
    return expected<elements_t> {elements_t {bases[read] + (row - starts[group]), 1u}};
}

/** The totals of the texts between @p offsets over @p rows sampled rows, each cut with its
 *  @p prefix_bytes at a batch row of @p columns . */
[[nodiscard]] static column_totals_t_ total_sample_(std::span<u64_t const> offsets, std::span<u64_t const> groups,
                                                    std::size_t rows, std::size_t prefix_bytes,
                                                    std::size_t columns) noexcept {
    column_totals_t_ totals;
    std::size_t whole = 0, kept = 0;
    for (std::size_t row = 0; row != rows; ++row) {
        elements_t const held = elements_of_(groups, row);
        std::size_t const values_before = totals.values;
        for (u64_t element = held.first; element != held.first + held.count; ++element) {
            if (is_empty_(offsets, element)) continue;
            std::size_t const bytes = offsets[element + 1] - offsets[element];
            ++totals.values, totals.bytes += bytes;
            whole += prefix_bytes + bytes, kept += fu::min_of(prefix_bytes + bytes, columns);
        }
        totals.rows += totals.values != values_before;
    }
    if (whole != 0) totals.kept_share = static_cast<f64_t>(kept) / static_cast<f64_t>(whole);
    return totals;
}

expected_t paired_loader_parquet_t::land_sample_(sz::string_view_t positive, pair_pool_t_& sample,
                                                 executor_stream_t& stream) const noexcept {
    bool const text = modality_ == modality_t::text_k, negatives = text && !negative_.empty();
    st::basic_vector<sz::string_view_t> names;
    bool named = (!text || !st::failed(names.push_back(sz::string_view_t {positive}))) &&
                 (!negatives || !st::failed(names.push_back(negative_.view())));
    std::size_t const size_column = names.size();
    for (sz::string_view_t const column : size_columns_)
        named = named && !st::failed(names.push_back(sz::string_view_t {column}));
    for (caption_column_t const& column : caption_columns_)
        named = named && !st::failed(names.push_back(column.name.view()));
    if (!named) return expected_t::fail(status_code_t::out_of_memory_k, "No room for the sampled columns");
    std::size_t const first_caption_column = names.size() - caption_columns_.size();
    auto [file, status] = parquet_file_t::make(*storage_, std::span<sz::string_view_t const> {pick_.paths},
                                               std::span<sz::string_view_t const> {names}, pick_.shard_groups(), stream,
                                               first_caption_column);
    if (!status) return expected_t::fail(std::move(status));
    sample.rows = file.rows();
    expected_t landed;
    if (text) landed = land_column_(file, 0, sample.positive_offsets, sample.positive_groups, stream);
    if (landed && negatives) landed = land_column_(file, 1, sample.negative_offsets, sample.negative_groups, stream);
    pair_sizes_t_ sizes;
    if (landed) landed = land_sizes_(file, size_column, sample.rows, sizes, stream);
    if (landed) landed = land_captions_(file, first_caption_column, caption_columns_.size(), sample.captions, stream);
    if (landed) landed = size_cells_(sizes, shape_.max_columns_per_row, sample);
    return landed;
}

expected_t paired_loader_parquet_t::land_sizes_(parquet_file_t const& file, std::size_t first, std::size_t rows,
                                                pair_sizes_t_& sizes, executor_stream_t& stream) const noexcept {
    bool const audio = modality_ == modality_t::audio_k;
    for (std::size_t column = 0; column != size_columns_.size(); ++column) {
        b8r1_view_t const payload = file.column(first + column).payload;
        if (payload.extent(0) != rows * (audio ? sizeof(f64_t) : sizeof(i32_t)))
            return expected_t::fail(status_code_t::invalid_argument_k,
                                    "the {} column holds {} bytes for {} rows, not one {} a row", size_columns_[column],
                                    payload.extent(0), rows, audio ? "float64" : "int32");
        expected_t landed = audio ? land_numbers_(payload, sizes.seconds, stream)
                                  : land_numbers_(payload, sizes.counts[column], stream);
        if (!landed) return landed;
    }
    return {};
}

expected_t paired_loader_parquet_t::size_cells_(pair_sizes_t_ const& sizes, u32_t columns,
                                                pair_pool_t_& pool) const noexcept {
    pool.positive_cells.clear();
    if (size_columns_.empty()) return {};
    if (st::failed(pool.positive_cells.resize(pool.rows)))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for the cells of {} rows", pool.rows);
    // A zero in a size its modality needs is a row not measured, which takes its modality's cells.
    for (std::size_t row = 0; row != pool.rows; ++row) {
        u32_t native_cells = 0;
        if (modality_ == modality_t::audio_k) {
            f64_t const frames = std::ceil(sizes.seconds[row] * shape_.audio.sample_rate / shape_.audio.chunk_samples);
            // A recording past a row is cut there; a duration that is no number is not measured.
            native_cells = frames > 0.0 ? static_cast<u32_t>(fu::min_of(frames, static_cast<f64_t>(columns))) : 0u;
        }
        else if (sizes.counts[0][row] > 0 && sizes.counts[1][row] > 0) {
            um::image_extent_t const native {static_cast<u32_t>(sizes.counts[0][row]),
                                             static_cast<u32_t>(sizes.counts[1][row])};
            if (modality_ == modality_t::image_k) {
                um::patch_grid_t const grid = um::image_native_grid(native, shape_.image.patch_side, columns);
                native_cells = u32_t {grid.rows} * grid.columns;
            }
            else if (sizes.counts[2][row] > 0) {
                um::video_grid_t const grid = um::video_native_grid(static_cast<u32_t>(sizes.counts[2][row]), native,
                                                                    shape_.video, columns);
                native_cells = u32_t {grid.temporal_groups} * grid.patch_rows * grid.patch_columns;
            }
        }
        pool.positive_cells[row] = native_cells ? native_cells : media_cells(modality_, columns);
    }
    return {};
}

/** Of the @ref size_columns_k , a picture has the first two, a clip the first three and a recording
 *  the last. */
[[nodiscard]] static std::span<sz::string_view_t const> size_columns_of_(modality_t modality) noexcept {
    std::span<sz::string_view_t const> const every {size_columns_k};
    switch (modality) {
    case modality_t::image_k: return every.first(2);
    case modality_t::video_k: return every.first(3);
    case modality_t::audio_k: return every.last(1);
    case modality_t::text_k: break;
    }
    return {};
}

expected<paired_loader_parquet_t> paired_loader_parquet_t::make(gpu_direct_storage_session_t& session,
                                                                sz::string_view_t path_or_glob, u64_t seed,
                                                                fu_pool_t pool, paired_loader_parquet_config_t config,
                                                                modality_t modality,
                                                                multimodal_batch_shape_t const& shape,
                                                                executor_stream_t& stream) noexcept {
    using result_t = expected<paired_loader_parquet_t>;
    if (modality != modality_t::text_k && !shape.contains(modality))
        return result_t::fail(status_code_t::invalid_argument_k, "the run has no slice for the media of {}",
                              path_or_glob);
    auto [paths, status] = expand_glob(path_or_glob);
    if (!status) return result_t::fail(std::move(status));

    paired_loader_parquet_t loader;
    loader.storage_ = &session;
    loader.pool_ = pool;
    loader.modality_ = modality;
    loader.shape_ = shape;
    loader.sides_ = config.sides;
    if (sz::failed(loader.negative_.assign(config.negative_target)) ||
        sz::failed(loader.anchor_prefix_.assign(config.anchor_prefix)) ||
        sz::failed(loader.target_prefix_.assign(config.target_prefix)))
        return result_t::fail(status_code_t::out_of_memory_k, "Role column name staging failed");
    if (config.positive_anchor.empty())
        return result_t::fail(status_code_t::invalid_argument_k, "{} names no caption column", path_or_glob);
    loader.positive_anchor_columns_ = config.positive_anchor.size();
    for (std::span<sz::string_t const> const texts : {config.positive_anchor, config.negative_anchor})
        if (expected_t read = append_caption_columns_(texts, path_or_glob, loader.caption_columns_); !read)
            return result_t::fail(std::move(read));
    for (sz::string_t const& text : config.shared) {
        caption_column_t label;
        if (expected_t read = read_caption_column_(text.view(), label); !read) return result_t::fail(std::move(read));
        auto const column = std::find_if(
            loader.caption_columns_.begin(), loader.caption_columns_.end(),
            [&](caption_column_t const& caption) noexcept { return caption.name.view() == label.name.view(); });
        if (column == loader.caption_columns_.end())
            return result_t::fail(status_code_t::invalid_argument_k, "{} shares {}, which is no caption column of it",
                                  path_or_glob, text.view());
        column->texts = caption_texts_t::shared_k;
    }

    // A media positive lives in the sibling tar, so a row needs the text roles and any one caption.
    st::basic_vector<sz::string_view_t> names;
    st::basic_vector<column_totals_t_> totals;
    bool named = !st::failed(names.push_back(modality == modality_t::text_k ? sz::string_view_t {config.positive_target}
                                                                            : sz::string_view_t {}));
    for (caption_column_t const& column : loader.caption_columns_)
        named = named && !st::failed(names.push_back(column.name.view()));
    named = named && !st::failed(names.push_back(sz::string_view_t {config.negative_target}));
    std::size_t const first_size_column = names.size();
    for (sz::string_view_t const column : size_columns_of_(modality))
        named = named && !st::failed(names.push_back(sz::string_view_t {column}));
    if (!named || st::failed(totals.resize(names.size())))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the column tables");
    if (st::failed(loader.shard_starts_.push_back(0)))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the shard table");
    std::size_t const negative_column = first_size_column - 1;
    // Over a network mount every footer waits for an answer, so the pool asks for many at once.
    st::basic_vector<shard_footer_t> footers;
    st::basic_vector<expected_t> footer_statuses;
    if (st::failed(footers.resize(paths.size())) || st::failed(footer_statuses.resize(paths.size())))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the footers of {} shards", paths.size());
    fu::status_t const dispatched = for_n(pool, paths.size(), [&](std::size_t shard, std::size_t) noexcept {
        auto [footer, read_status] = parquet_file_t::read_footer(
            session, paths[shard], std::span<sz::string_view_t const> {names}, 1, loader.positive_anchor_columns_,
            std::span<sz::string_view_t const> {uuid_columns_k});
        if (read_status) footers[shard] = std::move(footer);
        footer_statuses[shard] = std::move(read_status);
    });
    if (fu::failed(dispatched))
        return result_t::fail(status_from_(dispatched), "the pool refused {} footer reads", paths.size());
    for (std::size_t shard = 0; shard != paths.size(); ++shard) {
        if (!footer_statuses[shard]) return result_t::fail(std::move(footer_statuses[shard]));
        shard_footer_t const& footer = footers[shard];
        sz::string_view_t const path = paths[shard];
        // One read takes the same columns of every shard, so all of them name their rows alike.
        if (shard == 0) loader.row_naming_ = footer.row_naming;
        if (footer.row_naming != loader.row_naming_) {
            bool const named = footer.row_naming == row_naming_t::by_columns_k;
            return result_t::fail(status_code_t::invalid_argument_k,
                                  "shard {} holds the columns item and source, and shard {} holds neither: " //
                                  "every shard needs both or neither",
                                  named ? path : paths[0].view(), named ? paths[0].view() : path);
        }
        if (footer.rows == 0) return result_t::fail(status_code_t::invalid_argument_k, "shard {} is empty", path);
        // A row may lack negatives, but its shard may not lack their column.
        if (!config.negative_target.empty() && footer.columns[negative_column].values == 0) continue;
        std::size_t const rows_before = loader.rows();
        if (expected_t appended = loader.table_.append_shard(path, footer); !appended)
            return result_t::fail(std::move(appended));
        if (expected_t charged = loader.reservoir_.charge(footer); !charged) return result_t::fail(std::move(charged));
        if (loader.rows() == rows_before) continue; // the draw leaves the shard out, and so do its tables
        for (std::size_t column = 0; column != names.size(); ++column) {
            auto const& [values, nulls, bytes] = footer.columns[column];
            totals[column].values += values - fu::min_of(nulls, values);
            totals[column].rows += values == 0 ? 0 : footer.rows - fu::min_of(nulls, footer.rows);
            totals[column].bytes += bytes;
            if (values == 0) ++totals[column].lacking;
            else totals[column].holder = path;
        }
        std::size_t first_row = 0;
        for (row_group_footer_t const& group : footer.row_groups) {
            if (st::failed(loader.group_starts_.push_back(std::size_t {first_row})))
                return result_t::fail(status_code_t::out_of_memory_k, "No room for the row-group table");
            first_row += group.rows;
        }
        if (st::failed(loader.group_starts_.push_back(std::size_t {first_row})) ||
            st::failed(loader.shard_starts_.push_back(loader.group_starts_.size())) ||
            st::failed(loader.shard_uuids_.push_back(uuid128_t {{sz::hash(path, 0u), sz::hash(path, 1u)}})))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the shard table");
    }
    if (loader.rows() == 0)
        return result_t::fail(status_code_t::invalid_argument_k, "{} holds no row to draw: anchor {}, negative {}",
                              path_or_glob, config.positive_anchor[0].view(),
                              config.negative_target.empty() ? sz::string_view_t {"none"} : config.negative_target);
    // One read takes the same columns of every shard, so all store their rows' sizes or none does.
    std::size_t holding = 0, complete = 0;
    for (std::size_t column = first_size_column; column != names.size(); ++column)
        holding += !totals[column].holder.empty(), complete += totals[column].lacking == 0;
    if (first_size_column != names.size() && complete == names.size() - first_size_column)
        loader.size_columns_ = size_columns_of_(modality);
    if (holding != 0 && loader.size_columns_.empty())
        for (std::size_t column = first_size_column; column != names.size(); ++column)
            if (totals[column].lacking != 0)
                return result_t::fail(status_code_t::invalid_argument_k,
                                      "{} shards of {} lack the size column {}: " //
                                      "every shard needs all of its size columns or none",
                                      totals[column].lacking, path_or_glob, names[column]);
    for (std::size_t column = 0; column != first_size_column; ++column)
        if (!names[column].empty() && (totals[column].rows == 0 || totals[column].values == 0))
            return result_t::fail(status_code_t::invalid_argument_k, "no drawable shard of {} holds a {}", path_or_glob,
                                  names[column]);
    // A shard lacking a column reads as empty lists, which join no flat strings; a list's own path
    // names its leaf.
    for (std::size_t column = 1; column != negative_column; ++column) {
        if (totals[column].lacking == 0) continue;
        auto [flat, probe_status] = parquet_file_t::holds_column(session, totals[column].holder, names[column]);
        if (!probe_status) return result_t::fail(std::move(probe_status));
        if (flat)
            return result_t::fail(status_code_t::invalid_argument_k,
                                  "{} shards of {} lack {}, which is no list of captions", totals[column].lacking,
                                  path_or_glob, names[column]);
    }
    if (expected_t reserved = loader.table_.reserve(loader.pick_); !reserved)
        return result_t::fail(std::move(reserved));
    // The footers count whole texts, so one keyed row group tells the share a batch row keeps.
    bool const media = modality != modality_t::text_k;
    if (expected_t drawn = loader.table_.pick({.seed = seed}, 1, 1, {}, loader.pick_); !drawn)
        return result_t::fail(std::move(drawn));
    std::size_t const columns = shape.max_columns_per_row;
    pair_pool_t_ sample;
    if (expected_t landed = loader.land_sample_(config.positive_target, sample, stream); !landed)
        return result_t::fail(std::move(landed));
    auto const prefix_bytes_of = [&](std::size_t column) noexcept {
        return column == 0 || column == negative_column ? config.target_prefix.size() : config.anchor_prefix.size();
    };
    st::basic_vector<column_totals_t_> sampled;
    if (st::failed(sampled.resize(names.size())))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the sampled totals");
    auto const total_column = [&](std::size_t column, std::span<u64_t const> offsets,
                                  std::span<u64_t const> held) noexcept {
        sampled[column] = total_sample_(offsets, held, sample.rows, prefix_bytes_of(column), columns);
        totals[column].kept_share = sampled[column].kept_share;
    };
    if (!media) total_column(0, sample.positive_offsets, sample.positive_groups);
    if (!media && !config.negative_target.empty())
        total_column(negative_column, sample.negative_offsets, sample.negative_groups);
    for (std::size_t caption = 0; caption != loader.caption_columns_.size(); ++caption)
        total_column(1 + caption, sample.captions.offsets, sample.captions.groups(caption));
    // A clique has room for the captions its row's lists hold on average; a byte of text is a cell.
    auto const list_length = [&](std::size_t column) noexcept {
        return fu::max_of<std::size_t>((totals[column].values + totals[column].rows / 2) / totals[column].rows, 1u);
    };
    for (std::size_t caption = 0; caption != loader.caption_columns_.size(); ++caption)
        (caption < loader.positive_anchor_columns_ ? loader.captions_per_clique_
                                                   : loader.negative_anchors_per_clique_) +=
            loader.caption_columns_[caption].element == caption_column_t::every_element_k ? list_length(1 + caption)
                                                                                          : 1u;
    f64_t const row_cells = static_cast<f64_t>(columns);
    f64_t const media_clique_cells = media_cells(modality, shape.max_columns_per_row);
    f64_t const caption_budget = static_cast<f64_t>(caption_cells(modality, columns));
    auto const text_cells = [&](std::size_t column, column_totals_t_ const& texts) noexcept {
        f64_t const bytes = static_cast<f64_t>(texts.bytes) / static_cast<f64_t>(texts.values);
        return std::clamp((static_cast<f64_t>(prefix_bytes_of(column)) + bytes) * texts.kept_share, 1.0, row_cells);
    };
    struct mean_clique_t_ {
        f64_t cells = 0.0, shown_share = 1.0;
    };
    // The mean clique over `rows` rows whose columns `totals_of` tells the totals of.
    auto const mean_clique = [&](auto&& totals_of, std::size_t rows) noexcept {
        f64_t positive_anchor_cells = 0.0, positive_anchor_texts = 0.0, negative_anchor_cells = 0.0,
              cells = media ? media_clique_cells : 0.0;
        for (std::size_t caption = 0; caption != loader.caption_columns_.size(); ++caption) {
            column_totals_t_ const& texts = totals_of(1 + caption);
            if (texts.values == 0) continue;
            bool const whole = loader.caption_columns_[caption].element == caption_column_t::every_element_k;
            f64_t const held = static_cast<f64_t>(whole ? texts.values : texts.rows) / static_cast<f64_t>(rows);
            (caption < loader.positive_anchor_columns_ ? positive_anchor_cells : negative_anchor_cells) +=
                held * text_cells(1 + caption, texts);
            if (caption < loader.positive_anchor_columns_) positive_anchor_texts += held;
        }
        if (!media && totals_of(0).values != 0) cells = text_cells(0, totals_of(0));
        // A mean caption longer than the budget is its clique's only one.
        f64_t const laid_cells = fu::min_of(
            positive_anchor_cells,
            fu::max_of(caption_budget, positive_anchor_cells / fu::max_of(positive_anchor_texts, 1.0)));
        f64_t const shown_share = positive_anchor_cells > 0.0 ? laid_cells / positive_anchor_cells : 1.0;
        cells += laid_cells + negative_anchor_cells;
        column_totals_t_ const& negatives = totals_of(negative_column);
        if (loader.negative_targets_per_clique_ == 0 || negatives.values == 0)
            return mean_clique_t_ {cells, shown_share};
        f64_t const holding = fu::min_of(static_cast<f64_t>(negatives.rows) / static_cast<f64_t>(rows), 1.0);
        cells += holding * static_cast<f64_t>(loader.negative_targets_per_clique_) *
                 (media ? media_clique_cells : text_cells(negative_column, negatives));
        return mean_clique_t_ {cells, shown_share};
    };
    auto const whole_column = [&](std::size_t column) noexcept -> column_totals_t_ const& { return totals[column]; };
    mean_clique_t_ const mean = mean_clique(whole_column, loader.rows());
    loader.clique_cells_ = mean.cells;
    loader.shown_share_ = mean.shown_share;
    // As many negatives as fit one batch row beside the rest of a mean clique, which is
    // one for media.
    if (!config.negative_target.empty()) {
        f64_t const fitting = media ? 1.0
                                    : std::floor(fu::max_of(row_cells - loader.clique_cells_, 0.0) /
                                                 text_cells(negative_column, totals[negative_column]));
        loader.negative_targets_per_clique_ = std::clamp(static_cast<std::size_t>(fitting), std::size_t {1},
                                                         list_length(negative_column));
        loader.clique_cells_ = mean_clique(whole_column, loader.rows()).cells;
    }
    // One row group's texts may be longer than most, so it tells only how its cliques pack against
    // their own mean.
    auto [packed_cells, pack_status] = loader.pack_sample_(sample, columns, seed);
    if (!pack_status) return result_t::fail(std::move(pack_status));
    f64_t const sampled_cells =
        mean_clique([&](std::size_t column) noexcept -> column_totals_t_ const& { return sampled[column]; },
                    sample.rows)
            .cells;
    if (packed_cells != 0.0) loader.clique_cells_ *= packed_cells / sampled_cells;
    if (modality == modality_t::text_k) {
        if (sz::failed(loader.positive_.assign(config.positive_target)))
            return result_t::fail(status_code_t::out_of_memory_k, "Positive column name staging failed");
        return result_t {std::move(loader)};
    }

    // A media struct, the `{bytes,path}` pair the Hugging Face writers emit, reads
    // its `bytes` leaf.
    sz::string_t leaf;
    if (!format_into(leaf, "{}.bytes", config.positive_target))
        return result_t::fail(status_code_t::out_of_memory_k, "Positive leaf name formatting failed");
    auto [nested, leaf_status] = parquet_file_t::holds_column(session, paths[0], leaf.view());
    if (!leaf_status) return result_t::fail(std::move(leaf_status));
    if (sz::failed(loader.positive_.assign(nested ? leaf.view() : config.positive_target)))
        return result_t::fail(status_code_t::out_of_memory_k, "Media positive column name staging failed");
    return result_t {std::move(loader)};
}

caption_counts_t_ paired_loader_parquet_t::take_captions_(caption_table_t_ const& captions, u64_t row, u64_t key,
                                                          std::size_t columns,
                                                          std::span<taken_caption_t_> taken) const noexcept {
    auto const elements_in = [&](std::size_t column) noexcept {
        return takeable_(caption_columns_[column], elements_of_(captions.groups(column), row));
    };
    auto const is_empty = [&](u64_t element, std::size_t) noexcept { return captions.text(element).empty(); };
    caption_counts_t_ counts;
    caption_room_t caption_room {.budget = caption_cells(modality_, columns)};
    // A true caption that does not fit beside the ones before it is passed over.
    visit_texts(0, positive_anchor_columns_, key, elements_in, is_empty,
                [&](u64_t element, std::size_t column) noexcept {
                    std::size_t const cells = fu::min_of<std::size_t>(
                        anchor_prefix_.size() + captions.text(element).size(), columns);
                    if (counts.all == captions_per_clique_ || !caption_room.take(cells)) return;
                    taken[counts.all++] = {element, column};
                });
    counts.accurate = counts.all;
    if (counts.accurate == 0) return counts;
    visit_texts(positive_anchor_columns_, caption_columns_.size(), key, elements_in, is_empty,
                [&](u64_t element, std::size_t column) noexcept {
                    // A true caption passed over for room still counts.
                    bool repeated = false;
                    visit_texts(0, positive_anchor_columns_, key, elements_in, is_empty,
                                [&](u64_t other, std::size_t) noexcept {
                                    repeated |= captions.text(other) == captions.text(element);
                                });
                    if (repeated || counts.all == counts.accurate + negative_anchors_per_clique_) return;
                    taken[counts.all++] = {element, column};
                });
    return counts;
}

expected<f64_t> paired_loader_parquet_t::pack_sample_(pair_pool_t_ const& sample, std::size_t columns,
                                                      u64_t seed) const noexcept {
    using result_t = expected<f64_t>;
    constexpr splitmix64_hash_t hash {};
    bool const media = modality_ != modality_t::text_k;
    std::size_t const rows = sample.rows;
    st::basic_vector<u32_t> room;
    st::basic_vector<taken_caption_t_> taken;
    if (st::failed(room.resize(st::assume_uninitialized, rows * clique_segments())) ||
        st::failed(taken.resize(captions_per_clique_ + negative_anchors_per_clique_)))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the sampled cliques");
    role_rows_t_ texts {std::span<u32_t> {room}, static_cast<u32_t>(columns)};
    std::size_t cliques = 0, cells = 0, wide_texts = 0;
    auto const place = [&](std::span<u64_t const> offsets, u64_t element, std::size_t prefix_bytes) noexcept {
        std::size_t const kept = fu::min_of<std::size_t>(prefix_bytes + offsets[element + 1] - offsets[element],
                                                         columns);
        texts.place(static_cast<u32_t>(kept));
        cells += kept;
        wide_texts += kept > columns / 2;
    };
    for (std::size_t draw = 0; draw != rows; ++draw) {
        std::size_t const row = epoch_permutation(hash(seed, row_draw_salt_k), data_step_t {0}, draw, rows);
        u64_t const key = hash(seed, draw);
        elements_t const positive = media ? elements_t {0, 1} : elements_of_(sample.positive_groups, row);
        if (positive.count == 0) continue;
        if (!media && is_empty_(sample.positive_offsets, positive.first + key % positive.count)) continue;
        caption_counts_t_ const counts = take_captions_(sample.captions, row, key, columns, taken);
        if (counts.accurate == 0) continue;
        if (!media) place(sample.positive_offsets, positive.first + key % positive.count, target_prefix_.size());
        for (taken_caption_t_ const& caption : std::span {taken}.first(counts.all))
            place(sample.captions.offsets, caption.element, anchor_prefix_.size());
        std::size_t unlike = 0;
        if (!media && negative_targets_per_clique_ != 0)
            visit_texts(
                0, 1, key, [&](std::size_t) noexcept { return elements_of_(sample.negative_groups, row); },
                [&](u64_t element, std::size_t) noexcept { return is_empty_(sample.negative_offsets, element); },
                [&](u64_t element, std::size_t) noexcept {
                    if (unlike == negative_targets_per_clique_) return;
                    place(sample.negative_offsets, element, target_prefix_.size()), ++unlike;
                });
        ++cliques;
    }
    if (cliques == 0) return result_t {0.0};
    // Later texts would still fill the last row opened, so only the rows before it tell the waste.
    std::size_t const closed = texts.opened == 0 ? 0 : texts.opened - 1;
    std::size_t const left = std::accumulate(room.begin(), room.begin() + closed, std::size_t {0});
    f64_t const filled = closed == 0 ? 1.0 : 1.0 - static_cast<f64_t>(left) / static_cast<f64_t>(closed * columns);
    f64_t const media_cells = !media ? 0.0
                              : sample.positive_cells.empty()
                                  ? static_cast<f64_t>(ue::media_cells(modality_, static_cast<u32_t>(columns)))
                                  : std::accumulate(sample.positive_cells.begin(), sample.positive_cells.end(), 0.0) /
                                        static_cast<f64_t>(sample.positive_cells.size());
    // Two texts over half a row never share one, which a group of a few rows would not tell.
    f64_t const text_cells = fu::max_of(static_cast<f64_t>(cells) / filled, static_cast<f64_t>(wide_texts * columns));
    return result_t {text_cells / static_cast<f64_t>(cliques) + media_cells};
}

/** The extents a media shape has: two for an image, three for a video and none otherwise. */
[[nodiscard]] static std::size_t media_shape_width_(modality_t modality) noexcept {
    return modality == modality_t::image_k ? 2u : modality == modality_t::video_k ? 3u : 0u;
}

/** An empty device vector whose memory is taken and freed in the order of @p stream . */
template <a_trivially_copyable value_type_>
[[nodiscard]] static st::basic_vector<value_type_, cuda_device_allocator<value_type_>> empty_on_gpu_(
    executor_stream_t& stream) noexcept {
    return st::basic_vector<value_type_, cuda_device_allocator<value_type_>> {
        cuda_device_allocator<value_type_> {&stream.handle}};
}

/** The columns a fill read on the device, the captions gathered onto one tape as the host's are. */
struct ul::pair_columns_on_gpu_t_ {
    parquet_file_t file {};
    st::basic_vector<b8_t, cuda_device_allocator<b8_t>> caption_bytes {};
    st::basic_vector<u64_t, cuda_device_allocator<u64_t>> caption_offsets {};
};

/** A fill's drawn and admitted tables on the device, and the text prefixes. */
struct ul::pair_tables_on_gpu_t_ {
    st::basic_vector<u64_t, cuda_device_allocator<u64_t>> positives {}, negatives {}, captions {};
    st::basic_vector<segment_identity_t, cuda_device_allocator<segment_identity_t>> positive_identities {},
        caption_identities {}, negative_identities {};
    st::basic_vector<u32_t, cuda_device_allocator<u32_t>> starts {}, placements {};
    st::basic_vector<b8_t, cuda_device_allocator<b8_t>> prefixes {};

    /** One batch table's modalities and, for images and videos, media shapes; every batch reuses
     *  them, one after another in stream order, and texts leave them at zero. */
    st::basic_vector<modality_t, cuda_device_allocator<modality_t>> modalities {};
    st::basic_vector<u16_t, cuda_device_allocator<u16_t>> media_shapes {};
};

expected<pair_columns_on_gpu_t_> paired_loader_parquet_t::read_pool_(pair_request_t_ const& request,
                                                                     subset_weights_t const& weights,
                                                                     pair_pool_t_& pool,
                                                                     executor_stream_t& stream) noexcept {
    using result_t = expected<pair_columns_on_gpu_t_>;
    bool const negatives = !negative_.empty(), media = modality_ != modality_t::text_k;
    // GPUs of one pool read the same groups and stride one row permutation, so no row lands on two.
    if (expected_t picked = table_.pick(request.key, request.batches * request.pairs * request.key.stripes,
                                        floor_shards_k, weights, pick_);
        !picked)
        return result_t::fail(std::move(picked));
    std::span<u32_t const> const picked_shards = pick_.shards;
    tape_view<u32_t const> const picked_groups = pick_.shard_groups();

    // Each read group's first reservoir row: the reservoir holds the picks in order and each pick's
    // groups ascending, so the reads index the picked tape's elements.
    if (st::failed(pool.read_bases.resize(st::assume_uninitialized, picked_groups.elements.size() + 1)) ||
        st::failed(pool.drawn_bases.resize(st::assume_uninitialized, picked_groups.elements.size() + 1)))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the read table");
    std::size_t reservoir_rows = 0, drawn_rows = 0;
    for (std::size_t pick = 0; pick != picked_groups.size(); ++pick) {
        std::span<std::size_t const> const starts = starts_of_(picked_shards[pick]);
        for (std::size_t read = picked_groups.offsets[pick]; read != picked_groups.offsets[pick + 1]; ++read) {
            u32_t const group = picked_groups.elements[read];
            pool.read_bases[read] = reservoir_rows;
            pool.drawn_bases[read] = drawn_rows;
            reservoir_rows += starts[group + 1] - starts[group];
            drawn_rows += pick_.drawn[read].rows;
        }
    }
    pool.read_bases[picked_groups.elements.size()] = reservoir_rows;
    pool.drawn_bases[picked_groups.elements.size()] = drawn_rows;

    // The captions come last, as a shard may lack some of them.
    bool const stored_uuids = row_naming_ == row_naming_t::by_columns_k;
    std::size_t const uuid_column = negatives ? 2u : 1u;
    std::size_t const size_column = uuid_column + (stored_uuids ? std::size(uuid_columns_k) : 0u);
    std::size_t const first_caption_column = size_column + size_columns_.size();
    std::size_t const caption_columns = caption_columns_.size();
    st::basic_vector<sz::string_view_t> names;
    bool named = !st::failed(names.push_back(positive_.view())) &&
                 (!negatives || !st::failed(names.push_back(negative_.view())));
    if (stored_uuids)
        for (sz::string_view_t const column : uuid_columns_k)
            named = named && !st::failed(names.push_back(sz::string_view_t {column}));
    for (sz::string_view_t const column : size_columns_)
        named = named && !st::failed(names.push_back(sz::string_view_t {column}));
    for (caption_column_t const& column : caption_columns_)
        named = named && !st::failed(names.push_back(column.name.view()));
    if (!named) return result_t::fail(status_code_t::out_of_memory_k, "No room for the column names");
    auto [file, status] = parquet_file_t::make(
        *storage_, std::span<sz::string_view_t const> {pick_.paths}, std::span<sz::string_view_t const> {names},
        picked_groups, stream, first_caption_column, media ? table_.media_place() : media_place_t::column_k);
    if (!status) return result_t::fail(std::move(status));
    pool.rows = file.rows();
    if (pool.rows != reservoir_rows)
        return result_t::fail(status_code_t::invalid_argument_k, "the read decoded {} rows of {} footer rows",
                              pool.rows, reservoir_rows);

    [[maybe_unused]] status_t const gpu_scope = stream.bind();
    if (gpu_scope.failed())
        return result_t::fail(status_code_t::device_k, "Context entry failed for the loader stream");
    expected_t landed = land_column_(file, 0, pool.positive_offsets, pool.positive_groups, stream);
    // Text negatives are strings grouped per row; media negatives are rows grouped by list offsets.
    if (landed && negatives && media) {
        landed = land_offsets_(file.column(1).offsets, pool.negative_groups, stream);
        if (landed) landed = land_numbers_(file.column(1).payload, pool.negative_rows, stream);
    }
    if (landed && negatives && !media)
        landed = land_column_(file, 1, pool.negative_offsets, pool.negative_groups, stream);
    if (landed && stored_uuids)
        landed = land_uuids_(file.column(uuid_column), names[uuid_column], pool.rows, pool.items, stream);
    if (landed && stored_uuids)
        landed = land_uuids_(file.column(uuid_column + 1), names[uuid_column + 1], pool.rows, pool.sources, stream);
    pair_sizes_t_ sizes;
    if (landed) landed = land_sizes_(file, size_column, pool.rows, sizes, stream);
    // The captions land last, as their landing waits for every copy queued before it.
    if (landed) landed = land_captions_(file, first_caption_column, caption_columns, pool.captions, stream);
    if (landed) landed = size_cells_(sizes, static_cast<u32_t>(request.columns), pool);
    if (!landed) return result_t::fail(std::move(landed));

    pair_columns_on_gpu_t_ read;
    read.caption_bytes = empty_on_gpu_<b8_t>(stream);
    read.caption_offsets = empty_on_gpu_<u64_t>(stream);
    if (st::failed(read.caption_offsets.resize(st::assume_uninitialized, pool.captions.offsets.size())) ||
        st::failed(read.caption_bytes.resize(st::assume_uninitialized,
                                             fu::max_of<std::size_t>(pool.captions.bytes.size(), 1u))))
        return result_t::fail(status_code_t::out_of_memory_k, "caption tape allocation failed ({} bytes)",
                              pool.captions.bytes.size());
    for (std::size_t column = 0, byte = 0; landed && column != caption_columns; ++column) {
        b8r1_view_t const payload = file.column(first_caption_column + column).payload;
        landed = copy_device_to_device<b8_t>(payload, b8r1_span_t {read.caption_bytes.data() + byte, payload.extent(0)},
                                             stream);
        byte += payload.extent(0);
    }
    if (landed)
        landed = copy_host_to_device<u64_t>(std::span<u64_t const> {pool.captions.offsets},
                                            std::span<u64_t> {read.caption_offsets}, stream);
    if (!landed) return result_t::fail(std::move(landed));
    read.file = std::move(file);
    return result_t {std::move(read)};
}

expected_t paired_loader_parquet_t::draw_pairs_(pair_request_t_ const& request, pair_pool_t_ const& pool,
                                                drawn_pairs_t_& drawn) const noexcept {
    constexpr splitmix64_hash_t hash {};
    bool const media = modality_ != modality_t::text_k;
    std::size_t const total_pairs = request.batches * request.pairs;
    std::size_t const captions_per_clique = captions_per_clique_ + negative_anchors_per_clique_;
    if (st::failed(drawn.positives.resize(st::assume_uninitialized, total_pairs)) ||
        st::failed(drawn.negatives.resize(st::assume_uninitialized, total_pairs * negative_targets_per_clique_)) ||
        st::failed(drawn.captions.resize(st::assume_uninitialized, total_pairs * captions_per_clique)) ||
        st::failed(drawn.caption_counts.resize(total_pairs)) ||
        st::failed(drawn.negative_counts.resize(st::assume_uninitialized, total_pairs)) ||
        st::failed(drawn.positive_identities.resize(st::assume_uninitialized, total_pairs)) ||
        st::failed(drawn.caption_identities.resize(st::assume_uninitialized, total_pairs * captions_per_clique)) ||
        st::failed(
            drawn.negative_identities.resize(st::assume_uninitialized, total_pairs * negative_targets_per_clique_)) ||
        st::failed(drawn.taken.resize(captions_per_clique)))
        return expected_t::fail(status_code_t::out_of_memory_k, "pair draw allocation failed ({} pairs)", total_pairs);
    u64r2_span_t const negative_rows {drawn.negatives.data(), total_pairs, negative_targets_per_clique_};
    u64r2_span_t const caption_rows {drawn.captions.data(), total_pairs, captions_per_clique};
    nk::tensor_span<segment_identity_t, 2> const caption_identity_rows {drawn.caption_identities.data(), total_pairs,
                                                                        captions_per_clique};
    nk::tensor_span<segment_identity_t, 2> const negative_identity_rows {drawn.negative_identities.data(), total_pairs,
                                                                         negative_targets_per_clique_};
    fill_key_t const& key = request.key;
    sz::strings_view_t const picked_paths = std::span<sz::string_view_t const> {pick_.paths};
    std::span<u32_t const> const picked_shards = pick_.shards;
    tape_view<u32_t const> const picked_groups = pick_.shard_groups();

    // A keyed bijection over the pool picks the rows, and a key per draw the element of a list. A
    // row without a positive or a caption is passed over. A pool smaller than the fill's pairs
    // repeats in fresh keyed passes, and a pass that adds no pair ends the draw.
    std::size_t const drawn_rows = pool.drawn_bases.back();
    u64_t const row_key = hash(key.seed, key.pool, row_draw_salt_k);
    bool const stored_uuids = row_naming_ == row_naming_t::by_columns_k;
    std::size_t found = 0, found_before_pass = 0, previous_pass = 0;
    for (std::size_t draw = 0; drawn_rows != 0 && found != total_pairs; ++draw) {
        std::size_t const pooled_draw = draw * key.stripes + key.stripe;
        std::size_t const pass = pooled_draw / drawn_rows, position = pooled_draw % drawn_rows;
        if (pass != previous_pass) {
            if (found == found_before_pass) break;
            found_before_pass = found, previous_pass = pass;
        }
        u64_t const pass_key = pass == 0 ? row_key : hash(row_key, pass);
        u64_t const drawn_row = epoch_permutation(pass_key, key.step, position, drawn_rows);
        std::size_t const read = static_cast<std::size_t>(
            std::upper_bound(pool.drawn_bases.begin(), pool.drawn_bases.end(), drawn_row) - pool.drawn_bases.begin() -
            1);
        // A group that gives a part of its rows gives any of them.
        std::size_t const read_rows = pool.read_bases[read + 1] - pool.read_bases[read];
        u64_t const row = pool.read_bases[read] + epoch_permutation(hash(pass_key, read), key.step,
                                                                    drawn_row - pool.drawn_bases[read], read_rows);
        elements_t const positive_elements = elements_of_(pool.positive_groups, row);
        if (positive_elements.count == 0) continue;
        u64_t const positive = positive_elements.first +
                               hash(row_key, key.step.ordinal, draw, positive_draw_salt_k) % positive_elements.count;
        if (is_empty_(pool.positive_offsets, positive)) continue;
        std::size_t const pick = static_cast<std::size_t>(
            std::upper_bound(picked_groups.offsets.begin(), picked_groups.offsets.end(), read) -
            picked_groups.offsets.begin() - 1);
        std::size_t const shard = picked_shards[pick];
        std::span<std::size_t const> const starts = starts_of_(shard);
        u64_t const local_row = starts[picked_groups.elements[read]] + (row - pool.read_bases[read]);
        segment_identity_t const row_identity = identify_row_(shard_uuids_[shard], local_row,
                                                              stored_uuids ? pool.items[row] : uuid128_t {},
                                                              stored_uuids ? pool.sources[row] : uuid128_t {});
        // The clique's negatives run from a keyed first one through the row's list,
        // past the unusable.
        std::size_t kept_negatives = 0;
        elements_t const negative_elements = negative_.empty() ? elements_t {}
                                                               : elements_of_(pool.negative_groups, row);
        u64_t const negative_key = hash(row_key, key.step.ordinal, draw, negative_draw_salt_k);
        for (std::size_t step = 0; step != negative_elements.count && kept_negatives != negative_targets_per_clique_;
             ++step) {
            u64_t const listed = negative_elements.first +
                                 (negative_key % negative_elements.count + step) % negative_elements.count;
            // A media negative is a shard-local row of the positive column, rebased here when its
            // group was drawn.
            auto [resident, resident_status] =
                media
                    ? resident_row_(pool.negative_rows[listed], picked_paths[pick], starts, picked_groups[pick],
                                    std::span<std::size_t const> {pool.read_bases}.subspan(picked_groups.offsets[pick]))
                    : expected<elements_t> {elements_t {listed, 1u}};
            if (!resident_status) return expected_t::fail(std::move(resident_status));
            u64_t const negative = resident.first;
            if (resident.count == 0 || is_empty_(media ? pool.positive_offsets : pool.negative_offsets, negative))
                continue;
            // In another clique, a picture repelled here still belongs with its own row's captions.
            negative_identity_rows[found, kept_negatives] =
                media ? identify_row_(shard_uuids_[shard], static_cast<u64_t>(pool.negative_rows[listed]),
                                      stored_uuids ? pool.items[negative] : uuid128_t {},
                                      stored_uuids ? pool.sources[negative] : uuid128_t {})
                      : segment_identity_t {.source = row_identity.source};
            negative_rows[found, kept_negatives++] = negative;
        }
        caption_counts_t_ const counts = take_captions_(pool.captions, row, hash(row_key, key.step.ordinal, draw),
                                                        request.columns, drawn.taken);
        if (counts.accurate == 0) continue;
        drawn.positives[found] = positive, drawn.negative_counts[found] = kept_negatives;
        drawn.caption_counts[found] = counts;
        // The positive's bytes stay on the device, and its first true caption stands for them.
        segment_identity_t& positive_identity = drawn.positive_identities[found];
        positive_identity = row_identity;
        for (std::size_t caption = 0; caption != counts.all; ++caption) {
            taken_caption_t_ const& taken = drawn.taken[caption];
            // With its row's item, a wrong caption would attract the positive from another clique.
            segment_identity_t identity = caption < counts.accurate
                                              ? row_identity
                                              : segment_identity_t {.source = row_identity.source};
            // A label that many items share names no entry.
            if (caption_columns_[taken.column].texts == caption_texts_t::shared_k) identity = {};
            identity.content = sz::hash(pool.captions.text(taken.element));
            if (caption < counts.accurate && identity.names_an_entry() && positive_identity.content == 0u)
                positive_identity.content = identity.content;
            caption_rows[found, caption] = taken.element;
            caption_identity_rows[found, caption] = identity;
        }
        ++found;
    }
    if (found != total_pairs)
        return expected_t::fail(status_code_t::unsupported_k,
                                "{} pooled rows across {} files hold {} complete pairs, fewer than the {} needed",
                                pool.rows, picked_paths.size(), found, total_pairs);
    return {};
}

expected_t paired_loader_parquet_t::admit_pairs_(pair_request_t_ const& request, pair_pool_t_ const& pool,
                                                 drawn_pairs_t_ const& drawn,
                                                 admitted_pairs_t_& admitted) const noexcept {
    bool const media = modality_ != modality_t::text_k;
    std::size_t const batches = request.batches, pairs = request.pairs, columns = request.columns;
    std::size_t const total_pairs = batches * pairs,
                      captions_per_clique = captions_per_clique_ + negative_anchors_per_clique_;
    // A pair no batch admits leaves its cells of the tables at zero.
    admitted.starts.clear(), admitted.placements.clear();
    if (st::failed(admitted.captions.resize(st::assume_uninitialized, batches * request.captions)) ||
        st::failed(admitted.caption_identities.resize(st::assume_uninitialized, batches * request.captions)) ||
        st::failed(admitted.negatives.resize(st::assume_uninitialized, batches * request.negatives)) ||
        st::failed(admitted.negative_identities.resize(st::assume_uninitialized, batches * request.negatives)) ||
        st::failed(admitted.starts.resize(batches * 4 * (pairs + 1))) ||
        st::failed(admitted.placements.resize(batches * 2 * request.table_rows())) ||
        st::failed(admitted.room.resize(st::assume_uninitialized, 3 * (request.rows + clique_segments()))) ||
        st::failed(admitted.pairs.resize(st::assume_uninitialized, batches)) ||
        st::failed(admitted.text_rows.resize(st::assume_uninitialized, batches)) ||
        st::failed(admitted.positive_rows.resize(st::assume_uninitialized, batches)))
        return expected_t::fail(status_code_t::out_of_memory_k, "caption list allocation failed ({} pairs)",
                                total_pairs);
    u64r2_view_t const drawn_negatives {drawn.negatives.data(), total_pairs, negative_targets_per_clique_};
    u64r2_view_t const drawn_captions {drawn.captions.data(), total_pairs, captions_per_clique};
    nk::tensor_view<segment_identity_t, 2> const drawn_identities {drawn.caption_identities.data(), total_pairs,
                                                                   captions_per_clique};
    nk::tensor_view<segment_identity_t, 2> const drawn_negative_identities {drawn.negative_identities.data(),
                                                                            total_pairs, negative_targets_per_clique_};
    u64r2_span_t const captions {admitted.captions.data(), batches, request.captions};
    u64r2_span_t const negatives {admitted.negatives.data(), batches, request.negatives};
    nk::tensor_span<segment_identity_t, 2> const identities {admitted.caption_identities.data(), batches,
                                                             request.captions};
    nk::tensor_span<segment_identity_t, 2> const negative_identities {admitted.negative_identities.data(), batches,
                                                                      request.negatives};
    nk::tensor_span<u32_t, 3> const pair_starts {admitted.starts.data(), {batches, std::size_t {4}, pairs + 1}};
    nk::tensor_span<u32_t, 3> const placed {admitted.placements.data(),
                                            {batches, std::size_t {2}, request.table_rows()}};
    u32_t const row_cells = static_cast<u32_t>(columns);
    std::size_t const most_rows = request.rows + clique_segments();
    for (std::size_t batch = 0; batch != batches; ++batch) {
        // Places a text, cut at the row width, as the mixer will place it again.
        role_rows_t_ texts {std::span<u32_t> {admitted.room}.first(most_rows), row_cells};
        // Media positives and negatives fill rows of their own, each item at the size of its own.
        role_rows_t_ positives {std::span<u32_t> {admitted.room}.subspan(most_rows, most_rows), row_cells};
        role_rows_t_ negative_media {std::span<u32_t> {admitted.room}.last(most_rows), row_cells};
        auto const place_media = [&](role_rows_t_& rows, std::size_t table_row, u64_t row) noexcept {
            u32_t const cells = pool.positive_cells.empty() ? media_cells(modality_, row_cells)
                                                            : pool.positive_cells[row];
            placed[batch, 0, table_row] = rows.place(cells);
            placed[batch, 1, table_row] = cells;
        };
        auto const place = [&](std::size_t table_row, u64_t element, std::span<u64_t const> offsets,
                               std::size_t prefix_bytes) noexcept {
            u32_t const kept = static_cast<u32_t>(
                fu::min_of<std::size_t>(prefix_bytes + offsets[element + 1] - offsets[element], columns));
            placed[batch, 0, table_row] = texts.place(kept);
            placed[batch, 1, table_row] = kept;
        };
        std::size_t kept = 0, kept_captions = 0, kept_negatives = 0, used_segments = 0, text_rows = 0;
        std::size_t positive_rows = 0;
        for (; kept != pairs; ++kept) {
            std::size_t const pair = batch * pairs + kept, pair_negatives = drawn.negative_counts[pair];
            caption_counts_t_ const counts = drawn.caption_counts[pair];
            if (!media) place(kept, drawn.positives[pair], pool.positive_offsets, target_prefix_.size());
            for (std::size_t caption = 0; caption != counts.all; ++caption)
                place(request.captions_begin() + kept_captions + caption, drawn_captions[pair, caption],
                      pool.captions.offsets, anchor_prefix_.size());
            for (std::size_t index = 0; !media && index != pair_negatives; ++index)
                place(request.negatives_begin() + kept_negatives + index, drawn_negatives[pair, index],
                      pool.negative_offsets, target_prefix_.size());
            if (media) place_media(positives, kept, drawn.positives[pair]);
            for (std::size_t index = 0; media && index != pair_negatives; ++index)
                place_media(negative_media, request.negatives_begin() + kept_negatives + index,
                            drawn_negatives[pair, index]);
            std::size_t const needed = texts.opened + positives.opened + negative_media.opened;
            std::size_t const clique = 1 + counts.all + pair_negatives;
            if (needed > request.rows || used_segments + clique > request.segments) break;
            positive_rows = positives.opened;
            for (std::size_t caption = 0; caption != counts.all; ++caption) {
                captions[batch, kept_captions + caption] = drawn_captions[pair, caption];
                identities[batch, kept_captions + caption] = drawn_identities[pair, caption];
            }
            for (std::size_t index = 0; index != pair_negatives; ++index) {
                negatives[batch, kept_negatives + index] = drawn_negatives[pair, index];
                negative_identities[batch, kept_negatives + index] = drawn_negative_identities[pair, index];
            }
            pair_starts[batch, 2, kept] = static_cast<u32_t>(kept_captions + counts.accurate);
            kept_captions += counts.all, kept_negatives += pair_negatives, used_segments += clique;
            pair_starts[batch, 0, kept + 1] = static_cast<u32_t>(used_segments);
            pair_starts[batch, 1, kept + 1] = static_cast<u32_t>(kept_captions);
            pair_starts[batch, 3, kept + 1] = static_cast<u32_t>(kept_negatives);
            text_rows = texts.opened;
        }
        if (kept == 0)
            return expected_t::fail(status_code_t::unsupported_k, "batch {} of {} rows fits no whole pair", batch,
                                    request.rows);
        admitted.pairs[batch] = kept, admitted.text_rows[batch] = text_rows;
        admitted.positive_rows[batch] = positive_rows;
    }
    return {};
}

/** Copy the host table @p table into @p landed , sized to it. */
template <a_trivially_copyable value_type_>
[[nodiscard]] static expected_t upload_table_(st::basic_vector<value_type_> const& table,
                                              st::basic_vector<value_type_, cuda_device_allocator<value_type_>>& landed,
                                              executor_stream_t& stream) noexcept {
    landed = empty_on_gpu_<value_type_>(stream);
    if (st::failed(landed.resize(st::assume_uninitialized, table.size())))
        return expected_t::fail(status_code_t::out_of_memory_k, "pair index allocation failed ({} entries)",
                                table.size());
    return copy_host_to_device<value_type_>(std::span<value_type_ const> {table}, std::span<value_type_> {landed},
                                            stream);
}

expected<pair_tables_on_gpu_t_> paired_loader_parquet_t::upload_tables_(pair_request_t_ const& request,
                                                                        drawn_pairs_t_ const& drawn,
                                                                        admitted_pairs_t_ const& admitted,
                                                                        executor_stream_t& stream) const noexcept {
    using result_t = expected<pair_tables_on_gpu_t_>;
    std::size_t const anchor_prefix_bytes = anchor_prefix_.size(), target_prefix_bytes = target_prefix_.size();
    pair_tables_on_gpu_t_ tables;
    tables.prefixes = empty_on_gpu_<b8_t>(stream), tables.modalities = empty_on_gpu_<modality_t>(stream);
    tables.media_shapes = empty_on_gpu_<u16_t>(stream);
    if (st::failed(tables.prefixes.resize(st::assume_uninitialized,
                                          fu::max_of<std::size_t>(anchor_prefix_bytes + target_prefix_bytes, 1u))) ||
        st::failed(tables.modalities.resize(st::assume_uninitialized, request.table_rows())) ||
        st::failed(tables.media_shapes.resize(
            st::assume_uninitialized,
            fu::max_of<std::size_t>(request.captions_begin() * media_shape_width_(modality_), 1u))))
        return result_t::fail(status_code_t::out_of_memory_k, "pair table allocation failed ({} pairs)", request.pairs);
    expected_t uploaded = upload_table_(drawn.positives, tables.positives, stream);
    if (uploaded) uploaded = upload_table_(admitted.negatives, tables.negatives, stream);
    if (uploaded) uploaded = upload_table_(admitted.captions, tables.captions, stream);
    if (uploaded) uploaded = upload_table_(drawn.positive_identities, tables.positive_identities, stream);
    if (uploaded) uploaded = upload_table_(admitted.caption_identities, tables.caption_identities, stream);
    if (uploaded) uploaded = upload_table_(admitted.negative_identities, tables.negative_identities, stream);
    if (uploaded) uploaded = upload_table_(admitted.starts, tables.starts, stream);
    if (uploaded) uploaded = upload_table_(admitted.placements, tables.placements, stream);
    if (uploaded)
        uploaded = copy_host_to_device<b8_t>(std::as_bytes(std::span {anchor_prefix_.data(), anchor_prefix_bytes}),
                                             b8r1_span_t {tables.prefixes.data(), anchor_prefix_bytes}, stream);
    if (uploaded)
        uploaded = copy_host_to_device<b8_t>(
            std::as_bytes(std::span {target_prefix_.data(), target_prefix_bytes}),
            b8r1_span_t {tables.prefixes.data() + anchor_prefix_bytes, target_prefix_bytes}, stream);
    if (uploaded) uploaded = zero_async(modality_span_t {tables.modalities.data(), request.table_rows()}, stream);
    if (!uploaded) return result_t::fail(std::move(uploaded));
    return result_t {std::move(tables)};
}

template <a_media_decoder decode_type_>
expected_t paired_loader_parquet_t::pack_batch_(std::size_t batch, pair_request_t_ const& request,
                                                pair_pool_t_ const& pool, pair_columns_on_gpu_t_ const& read,
                                                drawn_pairs_t_ const& drawn, admitted_pairs_t_ const& admitted,
                                                pair_tables_on_gpu_t_& tables, multimodal_batch_on_gpu_t& loaded,
                                                decode_type_&& decode, executor_stream_t& stream) const noexcept {
    bool const media = modality_ != modality_t::text_k;
    std::size_t const batches = request.batches, pairs = request.pairs, columns = request.columns;
    if (loaded.tokens.extent(0) != request.rows || loaded.segment_lengths.extent(0) != request.segments)
        return expected_t::fail(status_code_t::unsupported_k, "batch {} differs from the first", batch);
    nk::tensor_view<u32_t, 3> const pair_starts {admitted.starts.data(), {batches, std::size_t {4}, pairs + 1}};
    std::size_t const kept = admitted.pairs[batch], text_rows = admitted.text_rows[batch];
    std::size_t const kept_captions = pair_starts[batch, 1, kept], kept_negatives = pair_starts[batch, 3, kept];
    // Media positives lead, then media negatives, and the texts take the last rows, or without
    // media the first ones.
    std::size_t const media_rows = media ? request.rows - text_rows : 0, texts_end = media_rows + text_rows;
    std::size_t const positive_rows = media && kept_negatives != 0 ? admitted.positive_rows[batch] : media_rows;

    nk::tensor_span<u32_t, 3> const placed {tables.placements.data(), {batches, std::size_t {2}, request.table_rows()}};
    std::size_t const shape_width = media_shape_width_(modality_);
    auto const table_of = [&](std::size_t begin, std::size_t count) noexcept {
        segment_table_span_t_ table;
        table.offsets = placed[batch, 0, nk::range(begin, begin + count + 1), nk::slice];
        table.lengths = placed[batch, 1, nk::range(begin, begin + count), nk::slice];
        table.modalities = modality_span_t {tables.modalities.data() + begin, count};
        return table;
    };
    auto const media_table_of = [&](std::size_t begin, std::size_t count) noexcept {
        segment_table_span_t_ table = table_of(begin, count);
        table.shapes = segment_shapes_span_t {tables.media_shapes.data() + begin * shape_width, count, shape_width};
        return table;
    };
    segment_table_span_t_ const positive_table = media_table_of(0, kept);
    segment_table_span_t_ const negative_table = media_table_of(request.negatives_begin(), kept_negatives);
    segment_table_span_t_ const caption_table = table_of(request.captions_begin(), kept_captions);

    // A media role decodes through the host-landed offsets; a text role gathers on the device.
    column_view_t const positives = read.file.column(0);
    column_view_t const positive_tape =
        media ? column_view_t {positives.payload, std::span<u64_t const> {pool.positive_offsets}} : positives;
    column_view_t const negative_tape = media || negative_.empty() ? positive_tape : read.file.column(1);
    column_view_t const caption_tape {b8r1_view_t {read.caption_bytes.data(), pool.captions.bytes.size()},
                                      std::span<u64_t const> {read.caption_offsets}};
    b8r1_view_t const anchor_prefix {tables.prefixes.data(), anchor_prefix_.size()};
    b8r1_view_t const target_prefix {tables.prefixes.data() + anchor_prefix_.size(), target_prefix_.size()};
    auto const text_cells = loaded.tokens[nk::range(media_rows, texts_end), nk::slice];
    nk::tensor_view<u32_t, 3> const admitted_places {admitted.placements.data(),
                                                     {batches, std::size_t {2}, request.table_rows()}};
    auto const fill_role = [&](segment_table_span_t_ const& table, std::size_t row_begin, std::size_t row_end,
                               column_view_t tape, u64r1_view_t host_rows, u64r1_view_t gpu_rows,
                               std::size_t table_begin) noexcept -> expected_t {
        if (!media)
            return gather_tokens(tape, gpu_rows, target_prefix, table.offsets, table.lengths, text_cells, stream);
        // The decode lays each item where admission placed it, and fills the cells it was given.
        std::size_t const table_end = table_begin + host_rows.extent(0);
        return decode(loaded, row_begin, row_end, tape, host_rows,
                      admitted_places[batch, 0, nk::range(table_begin, table_end), nk::slice],
                      admitted_places[batch, 1, nk::range(table_begin, table_end), nk::slice], table.shapes,
                      table.offsets, table.lengths, table.modalities);
    };
    u64r2_view_t const drawn_rows {drawn.positives.data(), batches, pairs};
    u64r2_view_t const drawn_rows_on_gpu {tables.positives.data(), batches, pairs};
    expected_t filled = fill_role(positive_table, 0, positive_rows, positive_tape,
                                  drawn_rows[batch, nk::range(0, kept), nk::slice],
                                  drawn_rows_on_gpu[batch, nk::range(0, kept), nk::slice], 0);
    u64r2_view_t const negative_rows {admitted.negatives.data(), batches, request.negatives};
    u64r2_view_t const negative_rows_on_gpu {tables.negatives.data(), batches, request.negatives};
    if (filled && kept_negatives != 0)
        filled = fill_role(negative_table, positive_rows, media_rows, negative_tape,
                           negative_rows[batch, nk::range(0, kept_negatives), nk::slice],
                           negative_rows_on_gpu[batch, nk::range(0, kept_negatives), nk::slice],
                           request.negatives_begin());
    u64r2_view_t const caption_rows_on_gpu {tables.captions.data(), batches, request.captions};
    if (filled)
        filled = gather_tokens(caption_tape, caption_rows_on_gpu[batch, nk::range(0, kept_captions), nk::slice],
                               anchor_prefix, caption_table.offsets, caption_table.lengths, text_cells, stream);
    if (!filled) return filled;

    segment_shapes_span_t const shapes = modality_ == modality_t::image_k   ? loaded.image_shapes.span()
                                         : modality_ == modality_t::video_k ? loaded.video_shapes.span()
                                                                            : segment_shapes_span_t {};
    pair_tags_span_t_ tags;
    tags.modality = loaded.segment_modality.span();
    tags.clique = loaded.segment_clique.span();
    tags.role = loaded.segment_role.span();
    tags.prefix_length = loaded.segment_prefix_length.span();
    tags.identity = loaded.segment_identity.span();
    tags.side = loaded.segment_side.span();
    nk::tensor_view<u32_t, 3> const starts {tables.starts.data(), {batches, std::size_t {4}, pairs + 1}};
    nk::tensor_view<segment_identity_t, 2> const positive_identities {tables.positive_identities.data(), batches,
                                                                      pairs};
    nk::tensor_view<segment_identity_t, 2> const caption_identities {tables.caption_identities.data(), batches,
                                                                     request.captions};
    nk::tensor_view<segment_identity_t, 2> const negative_identities {tables.negative_identities.data(), batches,
                                                                      request.negatives};
    pair_cliques_view_t_ cliques;
    cliques.segment_starts = starts[batch, 0, nk::range(0, kept + 1), nk::slice];
    cliques.caption_starts = starts[batch, 1, nk::range(0, kept + 1), nk::slice];
    cliques.negative_anchor_starts = starts[batch, 2, nk::range(0, kept), nk::slice];
    cliques.negative_target_starts = starts[batch, 3, nk::range(0, kept + 1), nk::slice];
    cliques.positive_identities = positive_identities[batch, nk::range(0, kept), nk::slice];
    cliques.caption_identities = caption_identities[batch, nk::range(0, kept_captions), nk::slice];
    cliques.negative_identities = negative_identities[batch, nk::range(0, kept_negatives), nk::slice];
    return launch_kernel(&pair_segments_kernel_, dim3 {grid_size_for(request.segments), 1u, 1u},
                         dim3 {kernel_block_size_default_k, 1u, 1u}, stream, positive_table, caption_table,
                         negative_table, cliques, static_cast<u32_t>(media_rows * columns),
                         static_cast<u32_t>(positive_rows * columns), static_cast<u32_t>(anchor_prefix_.size()),
                         static_cast<u32_t>(target_prefix_.size()), sides_, loaded.segment_offsets.span(),
                         loaded.segment_lengths.span(), tags, shapes, static_cast<u32_t>(texts_end * columns));
}

template <a_media_decoder decode_type_>
expected_t paired_loader_parquet_t::fill_(executor_stream_t& gpu_stream, fill_key_t const& key,
                                          subset_weights_t const& weights, std::span<multimodal_batch_on_gpu_t> batches,
                                          decode_type_&& decode) noexcept {
    if (batches.empty()) return {};
    pair_request_t_ request {.batches = batches.size(), .key = key};
    request.rows = batches[0].tokens.extent(0), request.columns = batches[0].tokens.extent(1);
    request.segments = batches[0].segment_lengths.extent(0);
    request.pairs = batch_pairs(request.rows, request.segments, request.columns);
    request.captions = request.pairs * (captions_per_clique_ + negative_anchors_per_clique_);
    request.negatives = request.pairs * negative_targets_per_clique_;
    if (request.pairs == 0)
        return expected_t::fail(status_code_t::unsupported_k, "{} segments hold no pair", request.segments);
    // The columns read and the device tables free after every read this stream queued.
    auto [read, read_status] = read_pool_(request, weights, read_, gpu_stream);
    if (!read_status) return expected_t::fail(std::move(read_status));
    if (expected_t drawn = draw_pairs_(request, read_, drawn_); !drawn) return drawn;
    if (expected_t admitted = admit_pairs_(request, read_, drawn_, admitted_); !admitted) return admitted;
    auto [tables, upload_status] = upload_tables_(request, drawn_, admitted_, gpu_stream);
    if (!upload_status) return expected_t::fail(std::move(upload_status));
    for (std::size_t batch = 0; batch != batches.size(); ++batch)
        if (expected_t packed = pack_batch_(batch, request, read_, read, drawn_, admitted_, tables, batches[batch],
                                            decode, gpu_stream);
            !packed)
            return packed;
    return {};
}

expected_t paired_loader_parquet_t::fill(executor_stream_t& gpu_stream, nvjpeg_session_t& decoder,
                                         fill_key_t const& key, subset_weights_t const& weights,
                                         std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::image_k)
        return expected_t::fail(status_code_t::invalid_argument_k, "the {} column holds no images", positive_.view());
    return fill_(
        gpu_stream, key, weights, batches,
        [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
            u64r1_view_t drawn, u32r1_view_t placed_offsets, u32r1_view_t placed_cells, segment_shapes_span_t shapes,
            u32r1_span_t offsets, u32r1_span_t lengths, modality_span_t modalities) noexcept {
            pixel_patches_span_t const pixels = loaded.images[nk::range(row_begin, row_end), nk::slice];
            return decode_images(decoder, pool_, tape, drawn, {&shape_.image, 1}, pixels, shapes, offsets, lengths,
                                 modalities, loaded.dropped.span(), gpu_stream, placed_offsets, placed_cells);
        });
}

expected_t paired_loader_parquet_t::fill(executor_stream_t& gpu_stream, nvdec_session_t& decoder, fill_key_t const& key,
                                         subset_weights_t const& weights,
                                         std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::video_k)
        return expected_t::fail(status_code_t::invalid_argument_k, "the {} column holds no videos", positive_.view());
    return fill_(
        gpu_stream, key, weights, batches,
        [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
            u64r1_view_t drawn, u32r1_view_t placed_offsets, u32r1_view_t placed_cells, segment_shapes_span_t shapes,
            u32r1_span_t offsets, u32r1_span_t lengths, modality_span_t modalities) noexcept {
            pixel_tubes_span_t const tubes = loaded.videos[nk::range(row_begin, row_end), nk::slice];
            return decode_videos(decoder, pool_, tape, drawn, {&shape_.video, 1}, tubes, shapes, offsets, lengths,
                                 modalities, gpu_stream, placed_offsets, placed_cells);
        });
}

expected_t paired_loader_parquet_t::fill(executor_stream_t& gpu_stream, fill_key_t const& key,
                                         subset_weights_t const& weights,
                                         std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::audio_k && modality_ != modality_t::text_k)
        return expected_t::fail(status_code_t::invalid_argument_k, "the {} column holds no recordings or texts",
                                positive_.view());
    // A text pair packs its positives in the fill itself and never calls the decode.
    return fill_(
        gpu_stream, key, weights, batches,
        [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
            u64r1_view_t drawn, u32r1_view_t placed_offsets, u32r1_view_t placed_cells, segment_shapes_span_t,
            u32r1_span_t offsets, u32r1_span_t lengths, modality_span_t modalities) noexcept {
            audio_samples_span_t const samples = loaded.audio_samples[nk::range(row_begin, row_end), nk::slice];
            return decode_audios(pool_, tape, drawn, {&shape_.audio, 1}, samples, offsets, lengths, modalities,
                                 loaded.dropped.span(), gpu_stream, placed_offsets, placed_cells);
        });
}
