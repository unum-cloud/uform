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
#include <cmath> // `std::ceil`, the pairs a fill's rows hold, `std::floor`

#include <algorithm>    // `std::upper_bound`, `std::lower_bound`, `std::clamp`
#include <charconv>     // `std::from_chars`, the element a caption column's name picks
#include <span>         // `std::as_bytes`, `std::as_writable_bytes`
#include <string_view>  // `std::string_view`, a caption column's name
#include <system_error> // `std::errc`

#include <cuda.h> // `cuStreamSynchronize`

#include <cub/thread/thread_search.cuh> // `cub::UpperBound`, a segment's pair among the clique starts

#include <stringzilla/hash.hpp> // `sz::hash`

#include "uform/loaders/paired_loader.cuh"

namespace ue = unum::uform::encoder;
namespace ul = unum::uform::loaders;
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
 *  every admitted caption is. */
struct pair_cliques_view_t_ {
    u32r1_view_t segment_starts {}, caption_starts {}, negative_anchor_starts {}, negative_target_starts {};
    nk::tensor_view<segment_identity_t, 1> positive_identities {}, caption_identities {};
};

/**
 *  @brief Lay the role and caption tables into the batch's segment table, tagging each segment's
 *      clique and role.
 *
 *  Pair @c i takes its positive target, then its positive and its negative anchors shifted by
 *  @p anchor_begin , then its negative targets shifted by @p negative_begin , all in clique @c i ,
 *  so the mixer routes a clique whole and the relations read its positive anchors as attracting
 *  the positive target and each other. The positive target and each anchor hold their own
 *  identity, and a negative target its row's source alone. A clique whose positive target decoded
 *  to nothing PADs whole. A text segment's prefix length is the bytes its role's prefix kept, and
 *  the segments past the last pair PAD at @p end with clique @p pairs . Sides stay @c none_k until
 *  a mixture names them.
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
            segment_identity_t const& clique_identity = cliques.positive_identities[pair];
            if (positive) tags.identity[segment] = clique_identity;
            else tags.identity[segment].source = clique_identity.source;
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

/** Land the device bytes @p payload on the host into @p landed . */
[[nodiscard]] static expected_t land_bytes_(b8r1_view_t payload, st::basic_vector<char>& landed,
                                            executor_stream_t& stream) noexcept {
    if (st::failed(landed.resize(st::assume_uninitialized, payload.extent(0))))
        return expected_t::fail(status_code_t::out_of_memory_k, "byte landing failed ({} bytes)", payload.extent(0));
    return copy_device_to_host<b8_t>(payload, std::as_writable_bytes(std::span<char> {landed}), stream);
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

/** Land the device values of a @c list<int32> column, @p payload , on the host into @p landed . */
[[nodiscard]] static expected_t land_rows_(b8r1_view_t payload, st::basic_vector<i32_t>& landed,
                                           executor_stream_t& stream) noexcept {
    std::size_t const values = payload.extent(0) / sizeof(i32_t);
    if (st::failed(landed.resize(st::assume_uninitialized, values)))
        return expected_t::fail(status_code_t::out_of_memory_k, "row landing failed ({} rows)", values);
    return copy_device_to_host<b8_t>(payload, std::as_writable_bytes(std::span<i32_t> {landed}), stream);
}

/** A row's run of elements in a column: the first one and their count. */
struct elements_t {
    u64_t first = 0, count = 0;
};

/** Row @p row 's elements of a list column with @p groups , or the row itself of a flat one. */
[[nodiscard]] static elements_t elements_of_(st::basic_vector<u64_t> const& groups, u64_t row) noexcept {
    if (groups.empty()) return {row, 1u};
    return {groups[row], groups[row + 1] - groups[row]};
}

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
 *  the shards lacking it, and one that holds it. */
struct column_totals_t_ {
    std::size_t values = 0, rows = 0, bytes = 0, lacking = 0;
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

expected<paired_loader_parquet_t> paired_loader_parquet_t::make(gpu_direct_storage_session_t& session,
                                                                sz::string_view_t path_or_glob, u64_t seed,
                                                                fu_pool_t pool, paired_loader_parquet_config_t config,
                                                                modality_t modality,
                                                                multimodal_batch_shape_t const& shape) noexcept {
    using result_t = expected<paired_loader_parquet_t>;
    if (modality != modality_t::text_k && !shape.contains(modality))
        return result_t::fail(status_code_t::invalid_argument_k, "the run has no slice for the media of {}",
                              path_or_glob);
    auto [paths, status] = expand_glob(path_or_glob);
    if (!status) return result_t::fail(std::move(status));

    paired_loader_parquet_t loader;
    loader.storage_ = &session;
    loader.pool_ = pool;
    loader.seed_ = seed;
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
    if (!named || st::failed(totals.resize(names.size())))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the column tables");
    if (st::failed(loader.shard_starts_.push_back(0)))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the shard table");
    std::size_t groups = 0;
    std::size_t const negative_column = names.size() - 1;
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
        if (expected_t appended = loader.groups_.append_shard(path, footer); !appended)
            return result_t::fail(std::move(appended));
        groups += footer.row_groups.size();
        loader.reservoir_.charge(footer);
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
    for (std::size_t column = 0; column != names.size(); ++column)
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
    if (expected_t reserved = loader.groups_.reserve(groups); !reserved) return result_t::fail(std::move(reserved));
    // A clique has room for the captions its row's lists hold on average; a byte of text is a cell.
    f64_t const columns = static_cast<f64_t>(shape.max_columns_per_row);
    auto const list_length = [&](std::size_t column) noexcept {
        return fu::max_of<std::size_t>((totals[column].values + totals[column].rows / 2) / totals[column].rows, 1u);
    };
    auto const text_cells = [&](std::size_t column, std::size_t prefix_bytes) noexcept {
        f64_t const bytes = static_cast<f64_t>(totals[column].bytes);
        return std::clamp(static_cast<f64_t>(prefix_bytes) + bytes / static_cast<f64_t>(totals[column].values), 1.0,
                          columns);
    };
    // No text crosses rows, so a row ends about half a mean text short.
    auto const row_space = [&](f64_t cells, f64_t texts) noexcept {
        return fu::min_of(texts * columns, cells / (1.0 - cells / (2.0 * texts * columns)));
    };
    f64_t positive_anchor_cells = 0.0, negative_anchor_cells = 0.0, captions = 0.0;
    for (std::size_t caption = 0; caption != loader.caption_columns_.size(); ++caption) {
        std::size_t const column = 1 + caption;
        bool const whole = loader.caption_columns_[caption].element == caption_column_t::every_element_k;
        std::size_t const taken = whole ? list_length(column) : 1u;
        f64_t const texts = static_cast<f64_t>(whole ? totals[column].values : totals[column].rows) /
                            static_cast<f64_t>(loader.rows());
        f64_t const cells = texts * text_cells(column, config.anchor_prefix.size());
        captions += texts;
        if (caption < loader.positive_anchor_columns_)
            loader.captions_per_clique_ += taken, positive_anchor_cells += cells;
        else loader.negative_anchors_per_clique_ += taken, negative_anchor_cells += cells;
    }
    f64_t const media_clique_cells = media_cells(modality, shape.max_columns_per_row);
    bool const media = media_clique_cells != 0.0;
    loader.clique_cells_ = row_space(fu::min_of(columns, positive_anchor_cells) + negative_anchor_cells, captions) +
                           (media ? media_clique_cells : row_space(text_cells(0, config.target_prefix.size()), 1.0));
    // As many negatives as fit one batch row beside the rest of a mean clique, which is
    // one for media.
    if (!config.negative_target.empty()) {
        f64_t const negative_cells = media ? media_clique_cells
                                           : row_space(text_cells(negative_column, config.target_prefix.size()), 1.0);
        f64_t const fitting = media ? 1.0
                                    : std::floor(fu::max_of(columns - loader.clique_cells_, 0.0) / negative_cells);
        loader.negative_targets_per_clique_ = std::clamp(static_cast<std::size_t>(fitting), std::size_t {1},
                                                         list_length(negative_column));
        f64_t const holding = fu::min_of(
            static_cast<f64_t>(totals[negative_column].rows) / static_cast<f64_t>(loader.rows()), 1.0);
        loader.clique_cells_ += holding * static_cast<f64_t>(loader.negative_targets_per_clique_) * negative_cells;
    }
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

template <a_media_decoder decode_type_>
expected_t paired_loader_parquet_t::fill_(executor_stream_t& gpu_stream, u32_t gpu_rank, u32_t ranks,
                                          u32_t training_step, std::span<multimodal_batch_on_gpu_t> batches,
                                          decode_type_&& decode) noexcept {
    if (batches.empty()) return {};
    std::size_t const unroll = batches.size();
    std::size_t const rows = batches[0].tokens.extent(0), columns = batches[0].tokens.extent(1);
    std::size_t const segments = batches[0].segment_lengths.extent(0);
    bool const negatives = !negative_.empty(), media = modality_ != modality_t::text_k;
    std::size_t const negatives_per_clique = negative_targets_per_clique_;
    std::size_t const captions_per_clique = captions_per_clique_ + negative_anchors_per_clique_;
    std::size_t const anchor_prefix_bytes = anchor_prefix_.size(), target_prefix_bytes = target_prefix_.size();
    // Draw as many pairs as the segments and this loader's rows hold, never more than the reservoir
    // was charged for; each batch admits the keyed prefix whose rows and segments fit.
    std::size_t const row_pairs = static_cast<std::size_t>(
        std::ceil(static_cast<f64_t>(rows) * pairs_per_row(columns)));
    std::size_t const pairs = fu::min_of(segments / clique_segments(), row_pairs), total_pairs = unroll * pairs;
    if (pairs == 0) return expected_t::fail(status_code_t::unsupported_k, "{} segments hold no pair", segments);

    // Ranks splitting one pool read the same groups and stride one row permutation, so no row lands
    // on two of them.
    u32_t const pool_rank = ranks > 1u ? 0u : gpu_rank;
    if (expected_t picked = groups_.draw(seed_, training_step, pool_rank, file_draw_salt_k, total_pairs * ranks, 2);
        !picked)
        return picked;
    constexpr splitmix64_hash_t hash {};
    sz::strings_view_t const picked_paths = groups_.picked_paths();
    std::span<u32_t const> const picked_shards = groups_.picked_shards();
    tape_view<u32_t const> const picked_groups = groups_.picked_groups();
    // A drawable shard's group starts, its row count at the back.
    auto const starts_of = [&](std::size_t shard) noexcept {
        return std::span<std::size_t const> {group_starts_}.subspan(shard_starts_[shard],
                                                                    shard_starts_[shard + 1] - shard_starts_[shard]);
    };

    // Each read group's first reservoir row: the reservoir holds the picks in order and each pick's
    // groups ascending, so the reads index the picked tape's elements.
    st::basic_vector<std::size_t> read_bases;
    if (st::failed(read_bases.resize(st::assume_uninitialized, picked_groups.elements.size() + 1)))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for the read table");
    std::size_t reservoir_rows = 0;
    for (std::size_t pick = 0; pick != picked_groups.size(); ++pick) {
        std::span<std::size_t const> const starts = starts_of(picked_shards[pick]);
        for (std::size_t read = picked_groups.offsets[pick]; read != picked_groups.offsets[pick + 1]; ++read) {
            u32_t const group = picked_groups.elements[read];
            read_bases[read] = reservoir_rows;
            reservoir_rows += starts[group + 1] - starts[group];
        }
    }
    read_bases[picked_groups.elements.size()] = reservoir_rows;

    // The captions come last, as a shard may lack some of them.
    bool const stored_uuids = row_naming_ == row_naming_t::by_columns_k;
    std::size_t const uuid_column = negatives ? 2u : 1u;
    std::size_t const first_caption_column = uuid_column + (stored_uuids ? std::size(uuid_columns_k) : 0u);
    std::size_t const caption_columns = caption_columns_.size();
    st::basic_vector<sz::string_view_t> names;
    bool named = !st::failed(names.push_back(positive_.view())) &&
                 (!negatives || !st::failed(names.push_back(negative_.view())));
    if (stored_uuids)
        for (sz::string_view_t const column : uuid_columns_k)
            named = named && !st::failed(names.push_back(sz::string_view_t {column}));
    for (caption_column_t const& column : caption_columns_)
        named = named && !st::failed(names.push_back(column.name.view()));
    if (!named) return expected_t::fail(status_code_t::out_of_memory_k, "No room for the column names");
    auto [reservoir, status] = parquet_file_t::make(*storage_, picked_paths, std::span<sz::string_view_t const> {names},
                                                    picked_groups, gpu_stream, first_caption_column,
                                                    media ? groups_.media_place() : media_place_t::column_k);
    if (!status) return expected_t::fail(std::move(status));
    std::size_t const pooled_rows = reservoir.rows();
    if (pooled_rows != reservoir_rows)
        return expected_t::fail(status_code_t::invalid_argument_k, "the read decoded {} rows of {} footer rows",
                                pooled_rows, reservoir_rows);
    column_view_t const positives = reservoir.column(0);
    column_view_t const listed_negatives = negatives ? reservoir.column(1) : column_view_t {};

    [[maybe_unused]] status_t const gpu_scope = (gpu_stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "Context entry failed for the loader stream");
    // Text negatives are strings grouped per row; media negatives are rows grouped by list offsets.
    st::basic_vector<u64_t> caption_offsets, caption_groups, positive_offsets, positive_groups, negative_offsets,
        negative_groups;
    st::basic_vector<i32_t> negative_rows;
    st::basic_vector<uuid128_t> items, sources;
    st::basic_vector<char> caption_bytes;
    // The caption columns' strings lie back to back on one tape, each column's offsets whole, so an
    // empty element no row names joins two columns.
    std::size_t tape_entries = 0, tape_bytes = 0;
    for (std::size_t column = 0; column != caption_columns; ++column) {
        column_view_t const texts = reservoir.column(first_caption_column + column);
        tape_entries += texts.offsets.extent(0), tape_bytes += texts.payload.extent(0);
    }
    st::basic_vector<b8_t, gpu_alloc<b8_t>> caption_payload {gpu_alloc<b8_t> {native_stream(gpu_stream)}};
    st::basic_vector<u64_t, gpu_alloc<u64_t>> caption_offsets_on_gpu {gpu_alloc<u64_t> {native_stream(gpu_stream)}};
    if (st::failed(caption_offsets.resize(st::assume_uninitialized, tape_entries)) ||
        st::failed(caption_groups.resize(st::assume_uninitialized, caption_columns * (pooled_rows + 1))) ||
        st::failed(caption_offsets_on_gpu.resize(st::assume_uninitialized, tape_entries)) ||
        st::failed(caption_payload.resize(st::assume_uninitialized, fu::max_of<std::size_t>(tape_bytes, 1u))))
        return expected_t::fail(status_code_t::out_of_memory_k, "caption tape allocation failed ({} bytes)",
                                tape_bytes);
    u64r2_span_t const group_rows {caption_groups.data(), caption_columns, pooled_rows + 1};
    expected_t landed = land_offsets_(positives.offsets, positive_offsets, gpu_stream);
    for (std::size_t column = 0, entry = 0, byte = 0; landed && column != caption_columns; ++column) {
        column_view_t const texts = reservoir.column(first_caption_column + column);
        u64r1_view_t const groups = reservoir.groups(first_caption_column + column);
        std::size_t const entries = texts.offsets.extent(0), bytes = texts.payload.extent(0);
        landed = copy_device_to_host<u64_t>(texts.offsets, std::span<u64_t> {caption_offsets}.subspan(entry, entries),
                                            gpu_stream);
        if (landed)
            landed = copy_device_to_device<b8_t>(texts.payload, b8r1_span_t {caption_payload.data() + byte, bytes},
                                                 gpu_stream);
        if (landed && !groups.empty())
            landed = copy_device_to_host<u64_t>(groups, group_rows[column, nk::slice], gpu_stream);
        entry += entries, byte += bytes;
    }
    if (landed) landed = land_bytes_(b8r1_view_t {caption_payload.data(), tape_bytes}, caption_bytes, gpu_stream);
    if (landed && !reservoir.groups(0).empty())
        landed = land_offsets_(reservoir.groups(0), positive_groups, gpu_stream);
    if (landed && negatives && media) {
        landed = land_offsets_(listed_negatives.offsets, negative_groups, gpu_stream);
        if (landed) landed = land_rows_(listed_negatives.payload, negative_rows, gpu_stream);
    }
    if (landed && negatives && !media) {
        landed = land_offsets_(listed_negatives.offsets, negative_offsets, gpu_stream);
        if (landed && !reservoir.groups(1).empty())
            landed = land_offsets_(reservoir.groups(1), negative_groups, gpu_stream);
    }
    if (landed && stored_uuids) {
        landed = land_uuids_(reservoir.column(uuid_column), names[uuid_column], pooled_rows, items, gpu_stream);
        if (landed)
            landed = land_uuids_(reservoir.column(uuid_column + 1), names[uuid_column + 1], pooled_rows, sources,
                                 gpu_stream);
    }
    if (!landed) return landed;
    if (CUresult result = cuStreamSynchronize(native_stream(gpu_stream)); result != CUDA_SUCCESS)
        return cuda_failure(result, "reservoir offsets readback failed");
    for (std::size_t column = 0, entry = 0, byte = 0; column != caption_columns; ++column) {
        column_view_t const texts = reservoir.column(first_caption_column + column);
        bool const flat = reservoir.groups(first_caption_column + column).empty();
        for (std::size_t row = 0; row != pooled_rows + 1; ++row)
            group_rows[column, row] = entry + (flat ? row : group_rows[column, row]);
        for (std::size_t local = 0; local != texts.offsets.extent(0); ++local) caption_offsets[entry + local] += byte;
        entry += texts.offsets.extent(0), byte += texts.payload.extent(0);
    }
    if (expected_t uploaded = copy_host_to_device<u64_t>(std::span<u64_t const> {caption_offsets},
                                                         std::span<u64_t> {caption_offsets_on_gpu}, gpu_stream);
        !uploaded)
        return uploaded;
    column_view_t const caption_tape {b8r1_view_t {caption_payload.data(), tape_bytes},
                                      u64r1_view_t {caption_offsets_on_gpu.data(), tape_entries}};

    // Every pair on the host: a keyed bijection over the pool picks the rows, and a key per draw
    // picks the element of a list. A row without a positive or a caption is passed over.
    auto const is_empty = [](st::basic_vector<u64_t> const& offsets, u64_t element) noexcept {
        return offsets[element + 1] == offsets[element];
    };
    u64_t const row_key = hash(seed_, pool_rank, row_draw_salt_k);
    // Each pair's captions sit in a row of `captions_per_clique` elements, the true ones first, and
    // its negatives in a row of their own, with the counts beside.
    st::basic_vector<u64_t> drawn, drawn_negatives, captions;
    st::basic_vector<segment_identity_t> positive_identities, caption_identities;
    st::basic_vector<std::size_t> caption_counts, positive_anchor_counts, negative_counts;
    if (st::failed(drawn.resize(st::assume_uninitialized, total_pairs)) ||
        st::failed(drawn_negatives.resize(st::assume_uninitialized, total_pairs * negatives_per_clique)) ||
        st::failed(positive_anchor_counts.resize(st::assume_uninitialized, total_pairs)) ||
        st::failed(negative_counts.resize(st::assume_uninitialized, total_pairs)) ||
        st::failed(captions.resize(st::assume_uninitialized, total_pairs * captions_per_clique)) ||
        st::failed(positive_identities.resize(st::assume_uninitialized, total_pairs)) ||
        st::failed(caption_identities.resize(st::assume_uninitialized, total_pairs * captions_per_clique)) ||
        st::failed(caption_counts.resize(st::assume_uninitialized, total_pairs)))
        return expected_t::fail(status_code_t::out_of_memory_k, "pair draw allocation failed ({} pairs)", total_pairs);
    u64r2_span_t const negative_rows_of {drawn_negatives.data(), total_pairs, negatives_per_clique};
    u64r2_span_t const caption_rows {captions.data(), total_pairs, captions_per_clique};
    nk::tensor_span<segment_identity_t, 2> const caption_identity_rows {caption_identities.data(), total_pairs,
                                                                        captions_per_clique};
    auto const text_of = [&](u64_t element) noexcept {
        return sz::string_view_t {caption_bytes.data() + caption_offsets[element],
                                  caption_offsets[element + 1] - caption_offsets[element]};
    };
    auto const captions_of = [&](std::size_t column, u64_t row) noexcept -> elements_t {
        u64_t const first = group_rows[column, row], count = group_rows[column, row + 1] - first;
        std::size_t const element = caption_columns_[column].element;
        if (element == caption_column_t::every_element_k) return {first, count};
        return {first + element, element < count ? 1u : 0u};
    };
    // Visits a row's nonempty texts of the columns [begin,end) as one list, from a keyed one on.
    auto const visit_captions = [&](std::size_t begin, std::size_t end, u64_t row, u64_t key, auto&& visit) noexcept {
        std::size_t count = 0;
        for (std::size_t column = begin; column != end; ++column) count += captions_of(column, row).count;
        for (std::size_t step = 0; step != count; ++step) {
            std::size_t position = (key % count + step) % count, column = begin;
            elements_t held = captions_of(column, row);
            for (; position >= held.count; held = captions_of(++column, row)) position -= held.count;
            if (!is_empty(caption_offsets, held.first + position)) visit(held.first + position, column);
        }
    };
    // A pool smaller than the fill's pairs repeats in fresh keyed passes, and a pass that adds no
    // pair ends the draw.
    std::size_t found = 0, found_before_pass = 0, previous_pass = 0;
    for (std::size_t draw = 0; pooled_rows != 0 && found != total_pairs; ++draw) {
        std::size_t const pooled_draw = draw * ranks + gpu_rank % ranks;
        std::size_t const pass = pooled_draw / pooled_rows, position = pooled_draw % pooled_rows;
        if (pass != previous_pass) {
            if (found == found_before_pass) break;
            found_before_pass = found, previous_pass = pass;
        }
        u64_t const pass_key = pass == 0 ? row_key : hash(row_key, pass);
        u64_t const row = epoch_permutation(pass_key, data_epoch_t {training_step}, position, pooled_rows);
        elements_t const positive_elements = elements_of_(positive_groups, row);
        if (positive_elements.count == 0) continue;
        u64_t const positive = positive_elements.first +
                               hash(row_key, training_step, draw, positive_draw_salt_k) % positive_elements.count;
        if (is_empty(positive_offsets, positive)) continue;
        std::size_t const read = static_cast<std::size_t>(std::upper_bound(read_bases.begin(), read_bases.end(), row) -
                                                          read_bases.begin() - 1);
        std::size_t const pick = static_cast<std::size_t>(
            std::upper_bound(picked_groups.offsets.begin(), picked_groups.offsets.end(), read) -
            picked_groups.offsets.begin() - 1);
        std::size_t const shard = picked_shards[pick];
        std::span<std::size_t const> const starts = starts_of(shard);
        u64_t const local_row = starts[picked_groups.elements[read]] + (row - read_bases[read]);
        // The clique's negatives run from a keyed first one through the row's list,
        // past the unusable.
        std::size_t kept_negatives = 0;
        elements_t const negative_elements = negatives ? elements_of_(negative_groups, row) : elements_t {};
        u64_t const negative_key = hash(row_key, training_step, draw, negative_draw_salt_k);
        for (std::size_t step = 0; step != negative_elements.count && kept_negatives != negatives_per_clique; ++step) {
            u64_t const listed_negative = negative_elements.first +
                                          (negative_key % negative_elements.count + step) % negative_elements.count;
            // A media negative is a shard-local row of the positive column, rebased here when its
            // group was drawn.
            auto [resident, resident_status] =
                media ? resident_row_(negative_rows[listed_negative], picked_paths[pick], starts, picked_groups[pick],
                                      std::span<std::size_t const> {read_bases}.subspan(picked_groups.offsets[pick]))
                      : expected<elements_t> {elements_t {listed_negative, 1u}};
            if (!resident_status) return expected_t::fail(std::move(resident_status));
            u64_t const negative = resident.first;
            if (resident.count == 0 || is_empty(media ? positive_offsets : negative_offsets, negative)) continue;
            negative_rows_of[found, kept_negatives++] = negative;
        }
        drawn[found] = positive, negative_counts[found] = kept_negatives;
        segment_identity_t const row_identity = identify_row_(shard_uuids_[shard], local_row,
                                                              stored_uuids ? items[row] : uuid128_t {},
                                                              stored_uuids ? sources[row] : uuid128_t {});
        // The positive's bytes stay on the device, and its first true caption stands for them.
        positive_identities[found] = row_identity;
        // A label that many items share names no entry.
        auto const identify_caption = [&](segment_identity_t identity, u64_t element, std::size_t column) noexcept {
            if (caption_columns_[column].texts == caption_texts_t::shared_k) identity = {};
            identity.content = sz::hash(text_of(element));
            return identity;
        };
        std::size_t kept = 0, kept_cells = 0;
        u64_t const caption_key = hash(row_key, training_step, draw);
        // The true captions share one batch row, and one that does not fit is passed over.
        visit_captions(0, positive_anchor_columns_, row, caption_key, [&](u64_t element, std::size_t column) noexcept {
            std::size_t const cells = fu::min_of<std::size_t>(anchor_prefix_bytes + text_of(element).size(), columns);
            if (kept == captions_per_clique_ || kept_cells + cells > columns) return;
            segment_identity_t const identity = identify_caption(row_identity, element, column);
            if (identity.names_an_entry() && positive_identities[found].content == 0u)
                positive_identities[found].content = identity.content;
            caption_rows[found, kept] = element;
            caption_identity_rows[found, kept] = identity;
            kept_cells += cells, ++kept;
        });
        if (kept == 0) continue;
        std::size_t const positive_anchors = kept;
        // With its row's item, a wrong caption would attract the row's positive
        // from another clique.
        segment_identity_t const negative_anchor_identity {.source = row_identity.source};
        visit_captions(
            positive_anchor_columns_, caption_columns, row, caption_key,
            [&](u64_t element, std::size_t column) noexcept {
                segment_identity_t const identity = identify_caption(negative_anchor_identity, element, column);
                // A true caption passed over for room still counts.
                bool repeated = false;
                visit_captions(0, positive_anchor_columns_, row, caption_key, [&](u64_t other, std::size_t) noexcept {
                    repeated |= sz::hash(text_of(other)) == identity.content;
                });
                if (repeated || kept == positive_anchors + negative_anchors_per_clique_) return;
                caption_rows[found, kept] = element;
                caption_identity_rows[found, kept] = identity;
                ++kept;
            });
        caption_counts[found] = kept, positive_anchor_counts[found] = positive_anchors;
        ++found;
    }
    if (found != total_pairs)
        return expected_t::fail(status_code_t::unsupported_k,
                                "{} pooled rows across {} files hold {} complete pairs, fewer than the {} needed",
                                pooled_rows, picked_paths.size(), found, total_pairs);
    // Each batch admits its keyed prefix of pairs that fits: media take whole rows, captions pack.
    std::size_t const caption_capacity = pairs * captions_per_clique, negative_capacity = pairs * negatives_per_clique;
    st::basic_vector<u64_t> listed, listed_negative_rows;
    st::basic_vector<segment_identity_t> listed_identities;
    st::basic_vector<u32_t> starts;
    st::basic_vector<std::size_t> admissions;
    if (st::failed(listed.resize(st::assume_uninitialized, unroll * caption_capacity)) ||
        st::failed(listed_identities.resize(st::assume_uninitialized, unroll * caption_capacity)) ||
        st::failed(listed_negative_rows.resize(st::assume_uninitialized, unroll * negative_capacity)) ||
        st::failed(starts.resize(unroll * 4 * (pairs + 1))) ||
        st::failed(admissions.resize(st::assume_uninitialized, unroll * 4)))
        return expected_t::fail(status_code_t::out_of_memory_k, "caption list allocation failed ({} pairs)",
                                total_pairs);
    u64r2_span_t const listed_rows {listed.data(), unroll, caption_capacity};
    nk::tensor_span<segment_identity_t, 2> const listed_identity_rows {listed_identities.data(), unroll,
                                                                       caption_capacity};
    u64r2_span_t const listed_negative_table {listed_negative_rows.data(), unroll, negative_capacity};
    // Per batch and pair: its first segment, first caption, first wrong caption and first negative.
    nk::tensor_span<u32_t, 3> const pair_starts {starts.data(), {unroll, std::size_t {4}, pairs + 1}};
    // Per batch: the admitted pairs, and the cells its captions, positives and negatives take.
    nk::tensor_span<std::size_t, 2> const admitted_of {admissions.data(), unroll, std::size_t {4}};
    std::size_t const media_per_row = media ? columns / media_cells(modality_, static_cast<u32_t>(columns)) : 0;
    for (std::size_t batch = 0; batch != unroll; ++batch) {
        // One text past a cursor, packed as the kernel packs it: cut at the row width, never
        // crossing a row.
        auto const advance = [&](std::size_t cursor, u64_t element, st::basic_vector<u64_t> const& offsets,
                                 std::size_t prefix_bytes) noexcept {
            std::size_t const kept = fu::min_of<std::size_t>(prefix_bytes + offsets[element + 1] - offsets[element],
                                                             columns);
            if (kept > columns - cursor % columns) cursor = round_up_to_multiple(cursor, columns);
            return cursor + kept;
        };
        std::size_t admitted = 0, listed_captions = 0, listed_negative_count = 0, used_segments = 0, anchor_cells = 0,
                    positive_cells = 0, negative_cells = 0;
        for (; admitted != pairs; ++admitted) {
            std::size_t const pair = batch * pairs + admitted, count = caption_counts[pair];
            std::size_t const pair_negatives = negative_counts[pair];
            std::size_t anchor = anchor_cells, positive = 0, negative = negative_cells;
            for (std::size_t caption = 0; caption != count; ++caption)
                anchor = advance(anchor, caption_rows[pair, caption], caption_offsets, anchor_prefix_bytes);
            std::size_t needed = divide_round_up(anchor, columns);
            if (!media) positive = advance(positive_cells, drawn[pair], positive_offsets, target_prefix_bytes);
            for (std::size_t index = 0; !media && index != pair_negatives; ++index)
                negative = advance(negative, negative_rows_of[pair, index], negative_offsets, target_prefix_bytes);
            needed += media ? divide_round_up(admitted + 1, media_per_row) +
                                  divide_round_up(listed_negative_count + pair_negatives, media_per_row)
                            : divide_round_up(positive, columns) + divide_round_up(negative, columns);
            std::size_t const clique = 1 + count + pair_negatives;
            if (needed > rows || used_segments + clique > segments) break;
            for (std::size_t caption = 0; caption != count; ++caption) {
                listed_rows[batch, listed_captions + caption] = caption_rows[pair, caption];
                listed_identity_rows[batch, listed_captions + caption] = caption_identity_rows[pair, caption];
            }
            for (std::size_t index = 0; index != pair_negatives; ++index)
                listed_negative_table[batch, listed_negative_count + index] = negative_rows_of[pair, index];
            pair_starts[batch, 2, admitted] = static_cast<u32_t>(listed_captions + positive_anchor_counts[pair]);
            listed_captions += count, listed_negative_count += pair_negatives, used_segments += clique;
            pair_starts[batch, 0, admitted + 1] = static_cast<u32_t>(used_segments);
            pair_starts[batch, 1, admitted + 1] = static_cast<u32_t>(listed_captions);
            pair_starts[batch, 3, admitted + 1] = static_cast<u32_t>(listed_negative_count);
            anchor_cells = anchor, positive_cells = positive, negative_cells = negative;
        }
        if (admitted == 0)
            return expected_t::fail(status_code_t::unsupported_k, "batch {} of {} rows fits no whole pair", batch,
                                    rows);
        admitted_of[batch, 0] = admitted, admitted_of[batch, 1] = anchor_cells;
        admitted_of[batch, 2] = positive_cells, admitted_of[batch, 3] = negative_cells;
    }

    st::basic_vector<u64_t, gpu_alloc<u64_t>> drawn_on_gpu {gpu_alloc<u64_t> {native_stream(gpu_stream)}},
        negatives_on_gpu {gpu_alloc<u64_t> {native_stream(gpu_stream)}},
        listed_on_gpu {gpu_alloc<u64_t> {native_stream(gpu_stream)}};
    st::basic_vector<segment_identity_t, gpu_alloc<segment_identity_t>> positive_identities_on_gpu {
        gpu_alloc<segment_identity_t> {native_stream(gpu_stream)}},
        listed_identities_on_gpu {gpu_alloc<segment_identity_t> {native_stream(gpu_stream)}};
    st::basic_vector<u32_t, gpu_alloc<u32_t>> starts_on_gpu {gpu_alloc<u32_t> {native_stream(gpu_stream)}};
    st::basic_vector<b8_t, gpu_alloc<b8_t>> prefixes {gpu_alloc<b8_t> {native_stream(gpu_stream)}};
    if (st::failed(drawn_on_gpu.resize(st::assume_uninitialized, drawn.size())) ||
        st::failed(negatives_on_gpu.resize(st::assume_uninitialized, listed_negative_rows.size())) ||
        st::failed(listed_on_gpu.resize(st::assume_uninitialized, listed.size())) ||
        st::failed(positive_identities_on_gpu.resize(st::assume_uninitialized, positive_identities.size())) ||
        st::failed(listed_identities_on_gpu.resize(st::assume_uninitialized, listed_identities.size())) ||
        st::failed(starts_on_gpu.resize(st::assume_uninitialized, starts.size())) ||
        st::failed(prefixes.resize(st::assume_uninitialized,
                                   fu::max_of<std::size_t>(anchor_prefix_bytes + target_prefix_bytes, 1u))))
        return expected_t::fail(status_code_t::out_of_memory_k, "pair index allocation failed ({} pairs)", total_pairs);
    b8r1_span_t const anchor_prefix {prefixes.data(), anchor_prefix_bytes};
    b8r1_span_t const target_prefix {prefixes.data() + anchor_prefix_bytes, target_prefix_bytes};
    expected_t uploaded = copy_host_to_device<u64_t>(std::span<u64_t const> {drawn}, std::span<u64_t> {drawn_on_gpu},
                                                     gpu_stream);
    if (uploaded)
        uploaded = copy_host_to_device<u64_t>(std::span<u64_t const> {listed_negative_rows},
                                              std::span<u64_t> {negatives_on_gpu}, gpu_stream);
    if (uploaded)
        uploaded = copy_host_to_device<u64_t>(std::span<u64_t const> {listed}, std::span<u64_t> {listed_on_gpu},
                                              gpu_stream);
    if (uploaded)
        uploaded = copy_host_to_device<segment_identity_t>(std::span<segment_identity_t const> {positive_identities},
                                                           std::span<segment_identity_t> {positive_identities_on_gpu},
                                                           gpu_stream);
    if (uploaded)
        uploaded = copy_host_to_device<segment_identity_t>(std::span<segment_identity_t const> {listed_identities},
                                                           std::span<segment_identity_t> {listed_identities_on_gpu},
                                                           gpu_stream);
    if (uploaded)
        uploaded = copy_host_to_device<u32_t>(std::span<u32_t const> {starts}, std::span<u32_t> {starts_on_gpu},
                                              gpu_stream);
    if (uploaded)
        uploaded = copy_host_to_device<b8_t>(std::as_bytes(std::span {anchor_prefix_.data(), anchor_prefix_bytes}),
                                             anchor_prefix, gpu_stream);
    if (uploaded)
        uploaded = copy_host_to_device<b8_t>(std::as_bytes(std::span {target_prefix_.data(), target_prefix_bytes}),
                                             target_prefix, gpu_stream);
    if (!uploaded) return uploaded;

    // A media role decodes through the host-landed offsets; a text role packs on the device.
    column_view_t const positive_tape =
        media ? column_view_t {positives.payload, std::span<u64_t const> {positive_offsets}} : positives;
    column_view_t const negative_tape = media ? positive_tape : listed_negatives;
    u32_t const shape_width = modality_ == modality_t::image_k ? 2u : modality_ == modality_t::video_k ? 3u : 0u;
    // One scratch table over the positives, then the negatives, then the captions: offsets,
    // lengths, modalities and, for images and videos, the media shapes; every batch reuses them,
    // one after another in stream order.
    st::basic_vector<u32_t, gpu_alloc<u32_t>> offsets {gpu_alloc<u32_t> {native_stream(gpu_stream)}};
    st::basic_vector<u32_t, gpu_alloc<u32_t>> lengths {gpu_alloc<u32_t> {native_stream(gpu_stream)}};
    st::basic_vector<modality_t, gpu_alloc<modality_t>> modalities {gpu_alloc<modality_t> {native_stream(gpu_stream)}};
    st::basic_vector<u16_t, gpu_alloc<u16_t>> media_shapes {gpu_alloc<u16_t> {native_stream(gpu_stream)}};
    std::size_t const negatives_begin = pairs + 1, captions_begin = negatives_begin + negative_capacity + 1;
    std::size_t const table_rows = captions_begin + caption_capacity + 1;
    if (st::failed(offsets.resize(st::assume_uninitialized, table_rows)) ||
        st::failed(lengths.resize(st::assume_uninitialized, table_rows)) ||
        st::failed(modalities.resize(st::assume_uninitialized, table_rows)) ||
        st::failed(
            media_shapes.resize(st::assume_uninitialized, fu::max_of<std::size_t>(captions_begin * shape_width, 1u))))
        return expected_t::fail(status_code_t::out_of_memory_k, "pair table allocation failed ({} pairs)", pairs);
    auto const table_of = [&](std::size_t begin, std::size_t count) noexcept {
        segment_table_span_t_ table;
        table.offsets = u32r1_span_t {offsets.data() + begin, count + 1};
        table.lengths = u32r1_span_t {lengths.data() + begin, count};
        table.modalities = modality_span_t {modalities.data() + begin, count};
        return table;
    };
    auto const media_table_of = [&](std::size_t begin, std::size_t count) noexcept {
        segment_table_span_t_ table = table_of(begin, count);
        table.shapes = segment_shapes_span_t {media_shapes.data() + begin * shape_width, count,
                                              std::size_t {shape_width}};
        return table;
    };
    for (std::size_t batch = 0; batch != unroll; ++batch) {
        multimodal_batch_on_gpu_t& loaded = batches[batch];
        if (loaded.tokens.extent(0) != rows || loaded.segment_lengths.extent(0) != segments)
            return expected_t::fail(status_code_t::unsupported_k, "batch {} differs from the first", batch);
        std::size_t const admitted = admitted_of[batch, 0], anchor_cells = admitted_of[batch, 1];
        std::size_t const positive_cells = admitted_of[batch, 2], negative_cells = admitted_of[batch, 3];
        std::size_t const admitted_captions = pair_starts[batch, 1, admitted];
        std::size_t const admitted_negatives = pair_starts[batch, 3, admitted];
        std::size_t const anchor_rows = divide_round_up(anchor_cells, columns);
        std::size_t positive_rows = rows - anchor_rows, negative_rows_count = 0;
        if (media && admitted_negatives != 0) {
            positive_rows = divide_round_up(admitted, media_per_row);
            negative_rows_count = rows - anchor_rows - positive_rows;
        }
        if (!media) {
            positive_rows = divide_round_up(positive_cells, columns);
            negative_rows_count = divide_round_up(negative_cells, columns);
        }
        segment_table_span_t_ const positive_table = media_table_of(0, admitted);
        segment_table_span_t_ const negative_table = media_table_of(negatives_begin, admitted_negatives);
        segment_table_span_t_ const caption_table = table_of(captions_begin, admitted_captions);

        // Positives over the leading rows, negatives over the next, captions over the last ones.
        auto const fill_role = [&](segment_table_span_t_ const& table, std::size_t row_begin, std::size_t row_end,
                                   column_view_t tape, u64_t const* host_rows,
                                   u64_t const* gpu_rows) noexcept -> expected_t {
            std::size_t const count = table.lengths.extent(0);
            if (!media)
                return pack_tokens(tape, u64r1_view_t {gpu_rows, count}, target_prefix,
                                   loaded.tokens[nk::range(row_begin, row_end), nk::slice], table.offsets,
                                   table.lengths, table.modalities, loaded.dropped.span(), gpu_stream);
            return decode(loaded, row_begin, row_end, tape, u64r1_view_t {host_rows, count}, table.shapes,
                          table.offsets, table.lengths, table.modalities);
        };
        expected_t filled = fill_role(positive_table, 0, positive_rows, positive_tape, drawn.data() + batch * pairs,
                                      drawn_on_gpu.data() + batch * pairs);
        if (filled && admitted_negatives != 0)
            filled = fill_role(negative_table, positive_rows, positive_rows + negative_rows_count, negative_tape,
                               listed_negative_rows.data() + batch * negative_capacity,
                               negatives_on_gpu.data() + batch * negative_capacity);
        if (filled)
            filled = pack_tokens(
                caption_tape, u64r1_view_t {listed_on_gpu.data() + batch * caption_capacity, admitted_captions},
                anchor_prefix, loaded.tokens[nk::range(rows - anchor_rows, rows), nk::slice], caption_table.offsets,
                caption_table.lengths, caption_table.modalities, loaded.dropped.span(), gpu_stream);
        if (!filled) return filled;

        segment_shapes_span_t const shapes = modality_ == modality_t::image_k   ? loaded.image_shapes.span()
                                             : modality_ == modality_t::video_k ? loaded.video_shapes.span()
                                                                                : segment_shapes_span_t {};
        u32_t const anchor_begin = static_cast<u32_t>((rows - anchor_rows) * columns);
        u32_t const negative_begin = static_cast<u32_t>(positive_rows * columns);
        pair_tags_span_t_ tags;
        tags.modality = loaded.segment_modality.span();
        tags.clique = loaded.segment_clique.span();
        tags.role = loaded.segment_role.span();
        tags.prefix_length = loaded.segment_prefix_length.span();
        tags.identity = loaded.segment_identity.span();
        tags.side = loaded.segment_side.span();
        u32_t const* const batch_starts = starts_on_gpu.data() + batch * 4 * (pairs + 1);
        pair_cliques_view_t_ cliques;
        cliques.segment_starts = u32r1_view_t {batch_starts, admitted + 1};
        cliques.caption_starts = u32r1_view_t {batch_starts + pairs + 1, admitted + 1};
        cliques.negative_anchor_starts = u32r1_view_t {batch_starts + 2 * (pairs + 1), admitted};
        cliques.negative_target_starts = u32r1_view_t {batch_starts + 3 * (pairs + 1), admitted + 1};
        cliques.positive_identities = nk::tensor_view<segment_identity_t, 1> {
            positive_identities_on_gpu.data() + batch * pairs, admitted};
        cliques.caption_identities = nk::tensor_view<segment_identity_t, 1> {
            listed_identities_on_gpu.data() + batch * caption_capacity, admitted_captions};
        if (expected_t paired = launch_kernel(
                &pair_segments_kernel_, dim3 {grid_size_for(segments), 1u, 1u},
                dim3 {kernel_block_size_default_k, 1u, 1u}, gpu_stream, positive_table, caption_table, negative_table,
                cliques, anchor_begin, negative_begin, static_cast<u32_t>(anchor_prefix_bytes),
                static_cast<u32_t>(target_prefix_bytes), sides_, loaded.segment_offsets.span(),
                loaded.segment_lengths.span(), tags, shapes, static_cast<u32_t>(anchor_begin + anchor_cells));
            !paired)
            return paired;
    }
    // The reservoir and scratch tables free stream-ordered, after every read this stream queued.
    return {};
}

expected_t paired_loader_parquet_t::fill(executor_stream_t& gpu_stream, nvjpeg_session_t& decoder, u32_t gpu_rank,
                                         u32_t ranks, u32_t training_step,
                                         std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::image_k)
        return expected_t::fail(status_code_t::invalid_argument_k, "the {} column holds no images", positive_.view());
    return fill_(gpu_stream, gpu_rank, ranks, training_step, batches,
                 [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
                     u64r1_view_t drawn, segment_shapes_span_t shapes, u32r1_span_t offsets, u32r1_span_t lengths,
                     modality_span_t modalities) noexcept {
                     pixel_patches_span_t const pixels = loaded.images[nk::range(row_begin, row_end), nk::slice];
                     return decode_images(decoder, pool_, tape, drawn, {&shape_.image, 1}, pixels, shapes, offsets,
                                          lengths, modalities, loaded.dropped.span(), gpu_stream);
                 });
}

expected_t paired_loader_parquet_t::fill(executor_stream_t& gpu_stream, nvdec_session_t& decoder, u32_t gpu_rank,
                                         u32_t ranks, u32_t training_step,
                                         std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::video_k)
        return expected_t::fail(status_code_t::invalid_argument_k, "the {} column holds no videos", positive_.view());
    return fill_(gpu_stream, gpu_rank, ranks, training_step, batches,
                 [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
                     u64r1_view_t drawn, segment_shapes_span_t shapes, u32r1_span_t offsets, u32r1_span_t lengths,
                     modality_span_t modalities) noexcept {
                     pixel_tubes_span_t const tubes = loaded.videos[nk::range(row_begin, row_end), nk::slice];
                     return decode_videos(decoder, pool_, tape, drawn, {&shape_.video, 1}, tubes, shapes, offsets,
                                          lengths, modalities, gpu_stream);
                 });
}

expected_t paired_loader_parquet_t::fill(executor_stream_t& gpu_stream, u32_t gpu_rank, u32_t ranks,
                                         u32_t training_step, std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::audio_k && modality_ != modality_t::text_k)
        return expected_t::fail(status_code_t::invalid_argument_k, "the {} column holds no recordings or texts",
                                positive_.view());
    // A text pair packs its positives in the fill itself and never calls the decode.
    return fill_(
        gpu_stream, gpu_rank, ranks, training_step, batches,
        [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
            u64r1_view_t drawn, segment_shapes_span_t, u32r1_span_t offsets, u32r1_span_t lengths,
            modality_span_t modalities) noexcept {
            audio_samples_span_t const samples = loaded.audio_samples[nk::range(row_begin, row_end), nk::slice];
            return decode_audios(pool_, tape, drawn, {&shape_.audio, 1}, samples, offsets, lengths, modalities,
                                 loaded.dropped.span(), gpu_stream);
        });
}
