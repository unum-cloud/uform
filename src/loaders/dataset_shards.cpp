/**
 *  @file src/loaders/dataset_shards.cpp
 *  @author Ash Vardanian
 *  @date July 3, 2026
 *  @brief The dataset-shard readers' one firewalled body: @ref parquet_file_t and @ref jsonl_file_t .
 *      cuDF and RMM throw and allocate freely, so every call to them lives inside this translation unit's
 *      @c try blocks and their types stay behind the readers' pimpls. See the header for the contract.
 */

#include <cmath>   // `std::sqrt` — a subset's weight
#include <cstring> // `std::memcpy` — a footer statistic's bytes, `std::strlen`

#include <dirent.h>   // vendor-boundary: POSIX `opendir` / `readdir` — the raw directory scan, no glob to link
#include <fcntl.h>    // vendor-boundary: POSIX `open` — the reads ahead of a fill
#include <sys/stat.h> // vendor-boundary: POSIX `stat` — the footerless formats' byte-size file weight
#include <unistd.h>   // vendor-boundary: POSIX `pread`, `close`

#include <algorithm> // `std::sort`, `std::upper_bound` — the shard order and the row-group draw, `std::find_if`, `std::all_of`
#include <limits> // `std::numeric_limits` — a statistic-less group's unbounded span
#include <span>   // `std::span` — the payload / offsets views into cuDF columns
#include <string>
#include <system_error> // `std::system_error` — a shard that does not open
#include <vector>

#include <fnmatch.h> // vendor-boundary: POSIX `fnmatch` — the shard filename pattern match
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp> // `cudf::make_lists_column`, `make_column_from_scalar`
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>         // `cudf::concatenate` — merge decoded shards into one table
#include <cudf/io/csv.hpp>              // `cudf::io::read_csv`, `csv_reader_options`
#include <cudf/io/json.hpp>             // `cudf::io::read_json`, `json_reader_options`
#include <cudf/io/parquet.hpp>          // `cudf::io::read_parquet`, `parquet_reader_options`
#include <cudf/io/parquet_metadata.hpp> // `read_parquet_metadata`, `read_parquet_footers`
#include <cudf/io/types.hpp>            // `cudf::io::source_info`
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/replace.hpp>       // `cudf::replace_nulls` — a number column's nulls as zero
#include <cudf/scalar/scalar.hpp> // `cudf::numeric_scalar`, the zero of an absent column's offsets
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>         // `cudf::cast` — the one offset widening
#include <cudf/io/datasource.hpp> // `cudf::io::datasource` — a sidecar's tar, read to the device whole
#include <kvikio/error.hpp>       // `kvikio::CUfileException` — a read that failed or ended early
#include <cuda/stream_ref>        // `cuda::stream_ref` — the stream every cuDF and RMM call takes
#include <rmm/device_buffer.hpp>  // `rmm::device_buffer` — the gathered tar members

#include <forkunion/atomics.hpp>   // `fu::standard_atomic_ref` — the range the readers claim next
#include <stringzilla/compare.hpp> // `sz::starts_with`, `sz::remove_suffix`
#include <stringzilla/find.hpp>    // `sz::split_byteset`, `sz::find_byteset`, `sz::contains`

#include "uform/utilities/vram_nvidia_memory.hpp" // `device_address` — the tar gather's copy endpoints
#include "uform/utilities/types.hpp"              // `st::basic_vector` — the owned per-column table
#include "uform/loaders/dataset_shards.hpp"

namespace ul = unum::uform::loaders;
using namespace unum::uform::utilities;
using namespace ul;

/** One decoded column's device-resident spans and the cuDF columns that back them — everything
 *  RAII, nothing hand-freed. A shared @b representation (not a shared type) behind both the Parquet
 *  and JSONL readers: the payload and offsets are @c std::span views into an owned cuDF buffer,
 *  valid while the buffer lives. */
struct column_span_t {

    /** cuDF's widened leaf-offset column, owned; the leaf offsets are always cast to @c u64 . */
    std::unique_ptr<cudf::column> widened_offsets;

    /** cuDF's widened group-offset column, owned; non-null only for a nested @c list<string> . */
    std::unique_ptr<cudf::column> widened_groups;

    /** A number column's values with zero in place of every null, owned; null for any other. */
    std::unique_ptr<cudf::column> filled_numbers;

    /** The column's leaf bytes, back to back, a view into the owning table / column, valid while it
     *  lives. */
    bytes_view_t payload;

    /** @b [elements+1] leaf offsets — owned by @ref widened_offsets . */
    std::span<u64_t const> offsets;

    /** @b [rows+1] row → element offsets for a nested column — owned by @ref widened_groups ;
     *  empty for a flat column. */
    std::span<u64_t const> groups;
};

/** The @ref column_view_t over @p column 's leaf payload and its @b [elements+1] offsets. */
[[nodiscard]] static column_view_t view_of_(column_span_t const& column) noexcept {
    return {column.payload, column.offsets};
}

/** What a decoded Parquet file owns and exposes as views: the cuDF table (every column's payload +
 *  native offsets) and one @ref column_span_t per requested column, in request order. */
struct parquet_file_t::state_t {
    std::unique_ptr<cudf::table> table;
    st::basic_vector<column_span_t> columns;
    rmm::device_buffer tar_payload; // the members a tar-backed column gathers, back to back
};

parquet_file_t::parquet_file_t() noexcept = default;
parquet_file_t::parquet_file_t(parquet_file_t&&) noexcept = default;
parquet_file_t& parquet_file_t::operator=(parquet_file_t&&) noexcept = default;
parquet_file_t::~parquet_file_t() = default;
parquet_file_t::parquet_file_t(std::unique_ptr<state_t> state) noexcept : state_(std::move(state)) {}

std::size_t parquet_file_t::rows() const noexcept {
    return state_ ? static_cast<std::size_t>(state_->table->num_rows()) : 0;
}
std::size_t parquet_file_t::columns() const noexcept { return state_ ? state_->columns.size() : 0; }
column_view_t parquet_file_t::column(std::size_t index) const noexcept { return view_of_(state_->columns[index]); }
std::span<u64_t const> parquet_file_t::groups(std::size_t index) const noexcept {
    return state_ ? state_->columns[index].groups : std::span<u64_t const> {};
}

/** A decoded column flattened to its leaf payload, the leaf offsets child, and — for a nested
 *  @c list<string> column — the outer row → element offsets child. A @c string and a
 *  @c list<uint8> column differ only in which child holds the payload and have no groups; a
 *  @c list<string> column holds both offset levels. */
struct flat_column_t {

    /** The column's leaf bytes, back to back. */
    bytes_view_t payload;

    /** The leaf offsets child — @c elements+1 entries, 32- or 64-bit. */
    cudf::column_view offsets;

    /** The outer row → element offsets child for a nested column; a default (empty-type)
     *  column_view for a flat one. */
    cudf::column_view groups;

    /** A column of one @c int32 or @c float64 a row, which has neither payload nor offsets until
     *  its nulls are filled; a default (empty-type) column_view for any other. */
    cudf::column_view numbers;
};

/** The character bytes of the cuDF strings column @p strings — where cuDF's @c char
 *  tape becomes bytes. */
[[nodiscard]] static bytes_view_t chars_of_(cudf::strings_column_view const& strings,
                                            cuda::stream_ref stream) noexcept {
    return std::as_bytes(
        std::span<char const> {strings.chars_begin(stream), static_cast<std::size_t>(strings.chars_size(stream))});
}

/** Flatten the @p name column @p decoded to its payload and offset levels, or a
 *  @c unsupported_k failure naming it when it is not one of @c string , @c list<uint8> ,
 *  @c list<int32> , @c list<string> , or one of the @ref size_columns_k as a number. */
[[nodiscard]] static expected<flat_column_t> flatten_column_(cudf::column_view const& decoded, sz::string_view_t name,
                                                             cuda::stream_ref stream) noexcept {
    using result_t = expected<flat_column_t>;
    if (decoded.type().id() == cudf::type_id::STRING) {
        cudf::strings_column_view const strings {decoded};
        return result_t {flat_column_t {chars_of_(strings, stream), strings.offsets(), {}}};
    }
    bool const number = decoded.type().id() == cudf::type_id::INT32 || decoded.type().id() == cudf::type_id::FLOAT64;
    if (number && std::find(std::begin(size_columns_k), std::end(size_columns_k), name) != std::end(size_columns_k))
        return result_t {flat_column_t {{}, {}, {}, decoded}};
    if (decoded.type().id() == cudf::type_id::LIST) {
        cudf::lists_column_view const list {decoded};
        cudf::column_view const child = list.child();
        // list<uint8> — a flat media blob: the child bytes are the payload, the list
        // offsets the leaf.
        if (child.type().id() == cudf::type_id::UINT8 || child.type().id() == cudf::type_id::INT8) {
            auto const* payload = static_cast<b8_t const*>(child.head());
            return result_t {flat_column_t {{payload, static_cast<std::size_t>(child.size())}, list.offsets(), {}}};
        }
        // list<int32> — row indices, the mined hard negatives: the child values are the payload,
        // and the list offsets count values, not bytes.
        if (child.type().id() == cudf::type_id::INT32) {
            auto const* payload = static_cast<b8_t const*>(child.head());
            return result_t {
                flat_column_t {{payload, static_cast<std::size_t>(child.size()) * sizeof(i32_t)}, list.offsets(), {}}};
        }
        // list<string> — a nested column (K captions / negatives per row): the string child's chars
        // are the leaf payload, its offsets the element → bytes level, and the list offsets the row
        // → element groups.
        if (child.type().id() == cudf::type_id::STRING) {
            // Without one string, the child has no offsets, and the lists' first one is their zero.
            if (child.size() == 0)
                return result_t {
                    flat_column_t {{},
                                   cudf::column_view {list.offsets().type(), 1, list.offsets().head(), nullptr, 0},
                                   list.offsets()}};
            cudf::strings_column_view const strings {child};
            return result_t {flat_column_t {chars_of_(strings, stream), strings.offsets(), list.offsets()}};
        }
    }
    // A dotted nested selection ("audio.bytes") arrives as its parent struct pruned to the one
    // requested child — unwrap and flatten the child itself.
    if (decoded.type().id() == cudf::type_id::STRUCT && decoded.num_children() == 1)
        return flatten_column_(decoded.child(0), name, stream);
    return result_t::fail(status_code_t::unsupported_k,
                          "column {} is not string, list<uint8>, list<int32>, list<string> or a stored size", name);
}

/** The failure @p error stands for over the shards at @p paths : a missing file or a refused
 *  permission is @c invalid_argument_k , any other open or read that failed is @c io_k , which a
 *  caller may ask again, and the rest is a bug. */
[[nodiscard]] static expected_t raised_(std::exception const& error, sz::strings_view_t paths) noexcept {
    auto const* const system = dynamic_cast<std::system_error const*>(&error);
    status_code_t status = status_code_t::internal_k;
    if (system &&
        (system->code() == std::errc::no_such_file_or_directory || system->code() == std::errc::permission_denied))
        status = status_code_t::invalid_argument_k;
    else if (system || dynamic_cast<kvikio::CUfileException const*>(&error)) status = status_code_t::io_k;
    return expected_t::fail(status, "Reading {} shards from {} failed: {}", paths.size(), paths[0], error.what());
}

/** Make @p rows empty lists of strings, what a shard without an optional column holds of it. */
[[nodiscard]] static std::unique_ptr<cudf::column> empty_text_lists_(
    std::size_t rows, cuda::stream_ref stream) { // vendor-boundary: cuDF throws into the caller's try
    cudf::numeric_scalar<cudf::size_type> const zero {0, true, stream};
    return cudf::make_lists_column(static_cast<cudf::size_type>(rows),
                                   cudf::make_column_from_scalar(zero, static_cast<cudf::size_type>(rows + 1), stream),
                                   cudf::make_empty_column(cudf::type_id::STRING), 0, rmm::device_buffer {});
}

/** Take the page index out of @p footer , with which cuDF writes through a null pointer when it
 *  reads a fixed-width binary column of a shard that also holds a text one. */
static void drop_page_index_(cudf::io::parquet::FileMetaData& footer) noexcept {
    for (cudf::io::parquet::RowGroup& row_group : footer.row_groups)
        for (cudf::io::parquet::ColumnChunk& chunk : row_group.columns) {
            chunk.offset_index.reset();
            chunk.column_index.reset();
            chunk.offset_index_offset = chunk.column_index_offset = 0;
            chunk.offset_index_length = chunk.column_index_length = 0;
        }
}

/** Append the view of @p loaded , the shard at @p path , to @p views with one column per name of
 *  @p names . cuDF passes over a column the shard lacks, so the optional ones, the names from
 *  @p required up to @p optional_end , are laid as empty lists that @p absent owns. */
[[nodiscard]] static expected_t append_shard_view_(
    cudf::io::table_with_metadata const& loaded, sz::string_view_t path,
    std::vector<std::string> const& names, // vendor-boundary
    std::size_t required, std::size_t optional_end, cuda::stream_ref stream,
    std::vector<std::unique_ptr<cudf::column>>& absent, // vendor-boundary
    std::vector<cudf::table_view>& views) {             // vendor-boundary: cuDF throws into the caller's try
    auto const& fields = loaded.metadata.schema_info;
    std::vector<cudf::column_view> columns; // vendor-boundary
    std::size_t found = 0;
    for (std::size_t column = 0; column != names.size(); ++column) {
        std::string_view const name {names[column]};
        if (found != fields.size() && fields[found].name == name.substr(0, name.find('.'))) {
            columns.push_back(loaded.tbl->view().column(static_cast<cudf::size_type>(found++)));
            continue;
        }
        if (column < required || column >= optional_end)
            return expected_t::fail(status_code_t::invalid_argument_k, "read of {} returned no column {}", path,
                                    names[column]);
        absent.push_back(empty_text_lists_(static_cast<std::size_t>(loaded.tbl->num_rows()), stream));
        columns.push_back(absent.back()->view());
    }
    if (found != fields.size())
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "read of {} returned columns out of the requested order", path);
    views.push_back(cudf::table_view {columns});
    return {};
}

/** Own a @c u64_t copy of @p offsets — cuDF decodes 32- or 64-bit @b signed offsets, and byte
 *  positions are unsigned sizes, so the one @c cudf::cast to @c UINT64 both widens and unsigns.
 *  Writes the view into @p span and the owning column into @p owner . */
static void widen_offsets_(cudf::column_view const& offsets, cuda::stream_ref stream, std::span<u64_t const>& span,
                           std::unique_ptr<cudf::column>& owner) { // vendor-boundary: cuDF throws into the caller's try
    owner = cudf::cast(offsets, cudf::data_type {cudf::type_id::UINT64}, stream);
    span = {owner->view().data<u64_t>(), static_cast<std::size_t>(offsets.size())};
}

/** Widen a flattened column's offsets into an owned @ref column_span_t — the decode tail every
 *  reader shares once cuDF hands back a @ref flat_column_t . */
[[nodiscard]] static expected<column_span_t> adopt_flat_(
    expected<flat_column_t> flat, cuda::stream_ref stream) { // vendor-boundary: cuDF throws into the caller's try
    if (!flat) return expected<column_span_t>::fail(std::move(flat));
    column_span_t column;
    if (flat->numbers.type().id() != cudf::type_id::EMPTY) {
        // A null holds no defined value, and a reader takes zero as a row that was not measured.
        bool const whole = flat->numbers.type().id() == cudf::type_id::INT32;
        cudf::numeric_scalar<i32_t> const whole_zero {0, true, stream};
        cudf::numeric_scalar<f64_t> const real_zero {0.0, true, stream};
        cudf::scalar const& zero = whole ? static_cast<cudf::scalar const&>(whole_zero) : real_zero;
        column.filled_numbers = cudf::replace_nulls(flat->numbers, zero, stream);
        cudf::column_view const filled = column.filled_numbers->view();
        column.payload = {static_cast<b8_t const*>(filled.head()),
                          static_cast<std::size_t>(filled.size()) * (whole ? sizeof(i32_t) : sizeof(f64_t))};
        return expected<column_span_t> {std::move(column)};
    }
    column.payload = flat->payload;
    widen_offsets_(flat->offsets, stream, column.offsets, column.widened_offsets);
    if (flat->groups.type().id() != cudf::type_id::EMPTY)
        widen_offsets_(flat->groups, stream, column.groups, column.widened_groups);
    return expected<column_span_t> {std::move(column)};
}

/** The sidecar's byte index of each row's member in the sibling tar: its offset and its length. */
inline constexpr char tar_offset_column_k[] = "tar_byte_offset";
inline constexpr char tar_length_column_k[] = "tar_byte_length";

/** Decode a footer statistic's little-endian 64-bit integer into @p value ; false when the
 *  writer kept none. */
[[nodiscard]] static bool statistic_(auto const& bytes, i64_t& value) noexcept {
    if (!bytes || bytes->size() != sizeof(i64_t)) return false;
    std::memcpy(&value, bytes->data(), sizeof(i64_t));
    return true;
}

/** The tar beside the Parquet sidecar at @p path : the same stem with a @c .tar suffix. */
[[nodiscard]] static bool tar_path_of_(sz::string_view_t path, sz::string_t& tar) noexcept {
    sz::string_view_t const sidecar_suffix {".parquet"};
    path = sz::remove_suffix(path, sidecar_suffix);
    return format_into(tar, "{}.tar", path);
}

/** Gather every row's @p extension member into @p payload back to back, one shard at a
 *  time: its sibling tar is read to the device whole, and one batch copies out the members
 *  its rows index. Rows follow the shards in @p paths order, @p rows_per_shard of each, as
 *  cuDF concatenates them. */
[[nodiscard]] static expected<column_span_t> read_tar_members_(
    cudf::column_view byte_offsets, cudf::column_view byte_lengths, sz::string_view_t extension,
    sz::strings_view_t paths, std::span<std::size_t const> rows_per_shard, cuda::stream_ref stream,
    rmm::device_buffer& payload) { // vendor-boundary: cuDF throws into the caller's try
    using result_t = expected<column_span_t>;
    std::size_t const rows = static_cast<std::size_t>(byte_offsets.size());
    st::basic_vector<i64_t> offsets, lengths;
    st::basic_vector<u64_t> bounds;
    st::basic_vector<CUdeviceptr> sources, destinations;
    st::basic_vector<std::size_t> sizes, row_runs, run_starts, run_ends, run_members, run_bases;
    if (st::failed(offsets.resize(rows)) || st::failed(lengths.resize(rows)) || st::failed(bounds.resize(rows + 1)) ||
        st::failed(sources.resize(rows)) || st::failed(destinations.resize(rows)) || st::failed(sizes.resize(rows)) ||
        st::failed(row_runs.resize(rows)))
        return result_t::fail(status_code_t::out_of_memory_k, "tar index allocation failed ({} rows)", rows);
    if (cuMemcpyDtoHAsync(offsets.data(), device_address(byte_offsets.data<i64_t>()), rows * sizeof(i64_t),
                          stream.get()) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(lengths.data(), device_address(byte_lengths.data<i64_t>()), rows * sizeof(i64_t),
                          stream.get()) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream.get()) != CUDA_SUCCESS)
        return result_t::fail(status_code_t::device_k, "tar index landing failed ({} rows)", rows);

    // The members land back to back in row order, so each one starts at the running sum of lengths.
    bounds[0] = 0;
    for (std::size_t row = 0; row != rows; ++row) bounds[row + 1] = bounds[row] + static_cast<u64_t>(lengths[row]);
    payload = rmm::device_buffer {bounds[rows], stream};

    CUmemcpyAttributes attributes {};
    attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    std::size_t attribute_index = 0;
    std::size_t row_begin = 0;
    for (std::size_t shard = 0; shard != paths.size(); ++shard) {
        std::size_t const row_end = row_begin + rows_per_shard[shard];
        sz::string_t tar;
        if (!tar_path_of_(paths[shard], tar))
            return result_t::fail(status_code_t::out_of_memory_k, "tar path allocation failed for {}", paths[shard]);
        auto source = cudf::io::datasource::create(std::string {tar.c_str()}); // vendor-boundary
        if (!source->supports_device_read())
            return result_t::fail(status_code_t::unsupported_k, "the tar beside {} cannot be read to the device",
                                  paths[shard]);
        // Members are named `<key>.<column>`, as in WebDataset; a tar of other members means the
        // shard simply lacks the column, which must fail rather than read image bytes as text.
        std::uint8_t member_name[100] = {}; // the USTAR header's name field
        source->host_read(0, sizeof(member_name), member_name);
        std::uint8_t const* const name_end = std::find(member_name, member_name + sizeof(member_name), 0);
        std::size_t const name_bytes = static_cast<std::size_t>(name_end - member_name);
        if (name_bytes <= extension.size() || member_name[name_bytes - extension.size() - 1] != '.' ||
            !std::equal(extension.begin(), extension.end(), name_end - extension.size()))
            return result_t::fail(status_code_t::invalid_argument_k,
                                  "{} has no column {}, nor tar members named for it", paths[shard], extension);
        // Members stage in runs of the tar, and a run ends where the gap to the next member exceeds
        // the member bytes it holds, so staging stays under twice the members gathered.
        run_starts.clear();
        run_ends.clear();
        run_members.clear();
        run_bases.clear();
        for (std::size_t row = row_begin; row != row_end; ++row) {
            if (offsets[row] < 0 || lengths[row] <= 0 ||
                static_cast<std::size_t>(offsets[row] + lengths[row]) > source->size())
                return result_t::fail(status_code_t::invalid_argument_k,
                                      "row {} of {} names no member of its {}-byte tar", row - row_begin, paths[shard],
                                      source->size());
            std::size_t const member_begin = static_cast<std::size_t>(offsets[row]);
            std::size_t const member_end = member_begin + static_cast<std::size_t>(lengths[row]);
            std::size_t const run = run_ends.size() - 1;
            bool const extends = !run_ends.empty() && member_begin >= run_ends[run] &&
                                 member_begin - run_ends[run] <= run_members[run];
            if (extends) {
                run_ends[run] = member_end;
                run_members[run] += member_end - member_begin;
            }
            else if (st::failed(run_starts.push_back(std::size_t {member_begin})) ||
                     st::failed(run_ends.push_back(std::size_t {member_end})) ||
                     st::failed(run_members.push_back(member_end - member_begin)))
                return result_t::fail(status_code_t::out_of_memory_k, "tar run allocation failed for {}", paths[shard]);
            row_runs[row] = run_ends.size() - 1;
        }
        std::size_t staged_bytes = 0;
        for (std::size_t run = 0; run != run_ends.size(); ++run) {
            if (st::failed(run_bases.push_back(std::size_t {staged_bytes})))
                return result_t::fail(status_code_t::out_of_memory_k, "tar run allocation failed for {}", paths[shard]);
            staged_bytes += run_ends[run] - run_starts[run];
        }
        rmm::device_buffer staging {staged_bytes, stream};
        std::uint8_t* const staged = static_cast<std::uint8_t*>(staging.data());
        for (std::size_t run = 0; run != run_ends.size(); ++run)
            source->device_read(run_starts[run], run_ends[run] - run_starts[run], staged + run_bases[run], stream);
        for (std::size_t row = row_begin; row != row_end; ++row) {
            std::size_t const run = row_runs[row];
            sources[row] = device_address(staged + run_bases[run] + (offsets[row] - run_starts[run]));
            destinations[row] = device_address(static_cast<b8_t const*>(payload.data()) + bounds[row]);
            sizes[row] = static_cast<std::size_t>(lengths[row]);
        }
        // KvikIO writes the next tar from the host, out of stream order, so these copies finish
        // before the staging they read is freed for it.
        if ((row_end != row_begin &&
             cuMemcpyBatchAsync(destinations.data() + row_begin, sources.data() + row_begin, sizes.data() + row_begin,
                                row_end - row_begin, &attributes, &attribute_index, 1, stream.get()) != CUDA_SUCCESS) ||
            cuStreamSynchronize(stream.get()) != CUDA_SUCCESS)
            return result_t::fail(status_code_t::device_k, "tar member gather failed for {}", paths[shard]);
        row_begin = row_end;
    }

    column_span_t column;
    column.widened_offsets = std::make_unique<cudf::column>(
        cudf::data_type {cudf::type_id::UINT64}, static_cast<cudf::size_type>(rows + 1),
        rmm::device_buffer {bounds.data(), (rows + 1) * sizeof(u64_t), stream}, rmm::device_buffer {}, 0);
    column.offsets = {column.widened_offsets->view().data<u64_t>(), rows + 1};
    column.payload = {static_cast<b8_t const*>(payload.data()), payload.size()};
    return result_t {std::move(column)};
}

expected_t reservoir_bound_t::charge(shard_footer_t const& shard) noexcept {
    std::size_t const charged = groups_.size();
    for (row_group_footer_t const& group : shard.row_groups) {
        if (group.complete_rows == 0) continue;
        charge_read(group.bytes);
        if (st::failed(groups_.push_back(group_t {group.complete_rows, group.bytes})))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the reservoir's groups");
    }
    auto const denser = [](group_t const& left, group_t const& right) noexcept {
        return static_cast<f64_t>(left.bytes) / static_cast<f64_t>(left.rows) >
               static_cast<f64_t>(right.bytes) / static_cast<f64_t>(right.rows);
    };
    std::sort(groups_.begin() + charged, groups_.end(), denser);
    std::inplace_merge(groups_.begin(), groups_.begin() + charged, groups_.end(), denser);
    return {};
}

std::size_t reservoir_bound_t::bytes(std::size_t rows) const noexcept {
    std::size_t drawn = 2 * largest_bytes_;
    for (group_t const& group : groups_) {
        if (rows <= group.rows) return copies_k * (drawn + divide_round_up(group.bytes * rows, group.rows));
        drawn += group.bytes, rows -= group.rows;
    }
    return copies_k * drawn;
}

shard_format_t ul::shard_format_of(sz::string_view_t path_or_glob) noexcept {
    if (sz::ends_with(path_or_glob, ".parquet")) return shard_format_t::parquet_k;
    if (sz::ends_with(path_or_glob, ".jsonl")) return shard_format_t::jsonl_k;
    if (sz::ends_with(path_or_glob, ".csv")) return shard_format_t::csv_k;
    if (sz::ends_with(path_or_glob, ".txt")) return shard_format_t::lines_k;
    return shard_format_t::unknown_k;
}

struct file_reader_ahead_t::state_t {
    fu_pool_t pool = nullptr;

    /** What the threads read. */
    st::basic_vector<file_range_t> reading {};

    /** The first range of @c reading that no thread has claimed. */
    std::size_t next = 0;

    /** The dispatch in flight, zero for none. */
    fu_generation_t generation = 0;

    ~state_t() noexcept {
        if (generation == 0) return;
        fu::standard_atomic_ref<std::size_t>(next).store(reading.size(), std::memory_order_relaxed);
        fu_pool_unsafe_join(pool, generation);
    }
};

file_reader_ahead_t::file_reader_ahead_t() noexcept = default;
file_reader_ahead_t::file_reader_ahead_t(file_reader_ahead_t&&) noexcept = default;
file_reader_ahead_t& file_reader_ahead_t::operator=(file_reader_ahead_t&&) noexcept = default;
file_reader_ahead_t::~file_reader_ahead_t() = default;

expected<file_reader_ahead_t> file_reader_ahead_t::make(fu_pool_t pool) noexcept {
    using result_t = expected<file_reader_ahead_t>;
    file_reader_ahead_t reader;
    if (!pool) return result_t {std::move(reader)};
    reader.state_ = allocate_unique<state_t>(st::default_allocator_t {});
    if (!reader.state_) return result_t::fail(status_code_t::out_of_memory_k, "No room for the reads ahead");
    reader.state_->pool = pool;
    fu_pool_sleep(pool, 0); // until the first ranges
    return result_t {std::move(reader)};
}

/** Read @p range of the file at @p path into @p passing , which each read overwrites. */
static void read_through_(char const* path, byte_range_t range, bytes_span_t passing) noexcept {
    int const file = ::open(path, O_RDONLY | O_CLOEXEC);
    if (file < 0) return;
    while (range.begin < range.end) {
        std::size_t const wanted = fu::min_of(passing.size(), range.end - range.begin);
        ssize_t const read = ::pread(file, passing.data(), wanted, static_cast<off_t>(range.begin));
        if (read <= 0) break;
        range.begin += static_cast<std::size_t>(read);
    }
    ::close(file);
}

bool file_reader_ahead_t::finished() noexcept {
    if (!state_ || state_->generation == 0) return true;
    fu_bool_t complete = 0;
    if (fu_pool_is_complete(state_->pool, state_->generation, &complete) != fu_success_k || !complete) return false;
    fu_pool_unsafe_join(state_->pool, state_->generation);
    state_->generation = 0;
    fu_pool_sleep(state_->pool, 0);
    return true;
}

expected_t file_reader_ahead_t::read(st::basic_vector<file_range_t> ranges) noexcept {
    if (!state_ || ranges.empty()) return {};
    state_->reading = std::move(ranges);
    state_->next = 0;
    auto const read_ranges = [](fu_lambda_context_t context, std::size_t, std::size_t) noexcept {
        state_t& state = *static_cast<state_t*>(context);
        st::basic_vector<b8_t> passing;
        if (st::failed(passing.resize(st::assume_uninitialized, std::size_t {1u << 20}))) return;
        fu::standard_atomic_ref<std::size_t> const next(state.next);
        for (std::size_t index; (index = next.fetch_add(1, std::memory_order_relaxed)) < state.reading.size();)
            read_through_(state.reading[index].path.c_str(), state.reading[index].range, passing);
    };
    if (fu_pool_unsafe_for_threads(state_->pool, read_ranges, state_.get(), &state_->generation) != fu_success_k)
        return expected_t::fail(status_code_t::internal_k, "The reader threads did not start");
    return {};
}

/** Append @p range of the file at @p path in pieces small enough for several threads to share. */
[[nodiscard]] static status_code_t append_pieces_(sz::string_view_t path, byte_range_t range,
                                                  st::basic_vector<file_range_t>& ranges) noexcept {
    constexpr std::size_t piece_bytes_k = 8u << 20;
    for (; range.begin < range.end; range.begin += piece_bytes_k) {
        file_range_t piece {.range = {range.begin, fu::min_of(range.begin + piece_bytes_k, range.end)}};
        if (sz::failed(piece.path.assign(path)) || st::failed(ranges.push_back(std::move(piece))))
            return status_code_t::out_of_memory_k;
    }
    return status_code_t::success_k;
}

status_code_t row_group_table_t::append_ranges(row_group_pick_t const& pick, media_place_t media_place,
                                               st::basic_vector<file_range_t>& ranges) const noexcept {
    for (drawn_group_t const& drawn : pick.drawn) {
        u32_t const group = drawn.group;
        std::size_t const shard = static_cast<std::size_t>(
            std::upper_bound(shard_offsets_.begin(), shard_offsets_.end(), group) - shard_offsets_.begin() - 1);
        status_code_t status = append_pieces_(paths_[shard].view(), columns_[group], ranges);
        sz::string_t tar;
        if (status == status_code_t::success_k && media_place == media_place_t::tar_k &&
            tar_path_of_(paths_[shard], tar))
            status = append_pieces_(tar.view(), members_[group], ranges);
        if (status != status_code_t::success_k) return status;
    }
    return status_code_t::success_k;
}

expected_t row_group_table_t::append_shard(sz::string_view_t path, shard_footer_t const& footer) noexcept {
    if ((shard_offsets_.empty() && st::failed(shard_offsets_.push_back(0))) ||
        (group_prefix_.empty() && st::failed(group_prefix_.push_back(0))))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for the row-group table");
    if (std::all_of(footer.row_groups.begin(), footer.row_groups.end(),
                    [](row_group_footer_t const& group) noexcept { return group.complete_rows == 0; }))
        return {};
    if (paths_.empty()) media_place_ = footer.media_place;
    else if (footer.media_place != media_place_)
        return expected_t::fail(status_code_t::invalid_argument_k, "{} keeps its media apart from the shards before it",
                                path);
    for (std::size_t group = 0; group != footer.row_groups.size(); ++group) {
        std::size_t const complete_rows = footer.row_groups[group].complete_rows;
        if (complete_rows == 0) continue;
        if (st::failed(drawable_groups_.push_back(static_cast<u32_t>(group))) ||
            st::failed(columns_.push_back(byte_range_t {footer.row_groups[group].columns})) ||
            st::failed(members_.push_back(byte_range_t {footer.row_groups[group].members})) ||
            st::failed(group_prefix_.push_back(group_prefix_.back() + complete_rows)))
            return expected_t::fail(status_code_t::out_of_memory_k, "row-group table append failed for {}", path);
    }
    sz::string_t owned;
    if (sz::failed(owned.assign(path)) || st::failed(paths_.push_back(std::move(owned))) ||
        st::failed(shard_offsets_.push_back(drawable_groups_.size())))
        return expected_t::fail(status_code_t::out_of_memory_k, "shard table append failed for {}", path);
    return {};
}

expected_t row_group_table_t::reserve(row_group_pick_t& pick) const noexcept {
    std::size_t const groups = drawable_groups_.size(), shards = paths_.size();
    if (st::failed(pick.drawn.reserve(groups)) || st::failed(pick.groups.reserve(groups)) ||
        st::failed(pick.shards.reserve(shards)) || st::failed(pick.paths.reserve(shards)) ||
        st::failed(pick.offsets.reserve(shards + 1)) || st::failed(pick.prefix.reserve(shards + 1)))
        return expected_t::fail(status_code_t::out_of_memory_k, "pick storage allocation failed ({} groups)", groups);
    return {};
}

expected_t row_group_table_t::pick(fill_key_t const& key, std::size_t rows, std::size_t floor_shards,
                                   subset_weights_t const& weights, row_group_pick_t& pick) const noexcept {
    std::size_t const total_rows = this->rows();
    if (total_rows == 0) return expected_t::fail(status_code_t::invalid_argument_k, "No shard holds a complete row");
    bool const balanced = weights.draw_ == subset_draw_t::by_square_root_k;
    std::size_t const floor = fu::min_of(floor_shards, paths_.size());
    // Picks that take as many rows each give a subset the pairs of its picks, however long its
    // groups are, and one of shorter groups is picked more often by as much as it gives less.
    std::size_t const reach = balanced ? divide_round_up(rows, floor) : total_rows;
    std::size_t const wanted = fu::min_of(rows, balanced ? weights.live_rows_ : total_rows);
    pick.prefix.clear();
    if (balanced && st::failed(pick.prefix.resize(weights.size() + 1)))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for {} subsets", weights.size());
    for (std::size_t subset = 0; balanced && subset != weights.size(); ++subset) {
        std::size_t const groups = weights.first_group_(*this, subset + 1) - weights.first_group_(*this, subset);
        f64_t const group_rows = static_cast<f64_t>(weights.rows_[subset]) / static_cast<f64_t>(groups);
        pick.prefix[subset + 1] = pick.prefix[subset] +
                                  weights.pairs_[subset] / fu::min_of(group_rows, static_cast<f64_t>(reach));
    }
    auto const shard_of = [&](u32_t group) noexcept {
        return static_cast<std::size_t>(std::upper_bound(shard_offsets_.begin(), shard_offsets_.end(), group) -
                                        shard_offsets_.begin() - 1);
    };
    pick.drawn.clear(), pick.shards.clear(), pick.paths.clear(), pick.offsets.clear(), pick.groups.clear();

    // Distinct groups accumulate until they hold the rows, then only a fresh shard's group
    // meets the floor.
    constexpr splitmix64_hash_t hash {};
    std::size_t pooled = 0, touched = 0;
    for (std::size_t attempt = 0; pooled < wanted || (!balanced && touched < floor); ++attempt) {
        u64_t const drawn = hash(key.seed, key.step.ordinal, key.pool, file_draw_salt_k, attempt);
        std::size_t position = drawn % total_rows;
        if (balanced) {
            f64_t const point = static_cast<f64_t>(drawn >> 11) * 0x1.0p-53 * pick.prefix.back();
            std::size_t const subset = fu::min_of<std::size_t>(
                std::upper_bound(pick.prefix.begin(), pick.prefix.end(), point) - pick.prefix.begin() - 1,
                weights.size() - 1);
            position = group_prefix_[weights.first_group_(*this, subset)] + hash(drawn) % weights.rows_[subset];
        }
        u32_t const group = static_cast<u32_t>(std::upper_bound(group_prefix_.begin(), group_prefix_.end(), position) -
                                               group_prefix_.begin() - 1);
        std::size_t const shard = shard_of(group);
        drawn_group_t* entry = nullptr;
        bool fresh = true;
        for (drawn_group_t& earlier : pick.drawn) {
            if (earlier.group == group) entry = &earlier;
            fresh &= earlier.group < shard_offsets_[shard] || earlier.group >= shard_offsets_[shard + 1];
        }
        std::size_t const left = group_prefix_[group + 1] - group_prefix_[group] - (entry ? entry->rows : 0);
        std::size_t const taken = fu::min_of(left, reach);
        if (taken == 0 || (!fresh && pooled >= wanted)) continue;
        if (entry == nullptr) {
            if (st::failed(pick.drawn.push_back(drawn_group_t {group, 0})))
                return expected_t::fail(status_code_t::out_of_memory_k, "No room for {} row groups", pick.drawn.size());
            entry = &pick.drawn.back();
        }
        entry->rows += taken;
        pooled += taken;
        touched += fresh;
    }

    // Drawable groups number shard-major, so sorted IDs list the shards and each
    // shard's groups ascending.
    std::sort(
        pick.drawn.begin(), pick.drawn.end(),
        [](drawn_group_t const& first, drawn_group_t const& second) noexcept { return first.group < second.group; });
    for (drawn_group_t const& drawn : pick.drawn) {
        u32_t const group = drawn.group;
        std::size_t const shard = shard_of(group);
        if (pick.shards.empty() || pick.shards.back() != shard) {
            [[maybe_unused]] st::status_t const pushed_shard = pick.shards.push_back(st::assume_reserved,
                                                                                     static_cast<u32_t>(shard));
            [[maybe_unused]] st::status_t const pushed_path = pick.paths.push_back(st::assume_reserved,
                                                                                   paths_[shard].view());
            [[maybe_unused]] st::status_t const pushed_offset = pick.offsets.push_back(st::assume_reserved,
                                                                                       pick.groups.size());
        }
        [[maybe_unused]] st::status_t const pushed_group = pick.groups.push_back(st::assume_reserved,
                                                                                 u32_t {drawable_groups_[group]});
    }
    [[maybe_unused]] st::status_t const pushed_end = pick.offsets.push_back(st::assume_reserved, pick.groups.size());
    return {};
}

/** @p path without its extension and final @c -<digits> , the number of a shard in its subset. */
[[nodiscard]] static sz::string_view_t subset_of_(sz::string_view_t path) noexcept {
    std::size_t end = path.size();
    if (sz::ends_with(path, ".parquet")) end -= std::strlen(".parquet");
    std::size_t digits = end;
    while (digits != 0 && path[digits - 1] >= '0' && path[digits - 1] <= '9') --digits;
    return digits != end && digits != 0 && path[digits - 1] == '-' ? path.substr(0, digits - 1) : path.substr(0, end);
}

expected<subset_weights_t> subset_weights_t::make(row_group_table_t const& table, subset_draw_t draw) noexcept {
    using result_t = expected<subset_weights_t>;
    subset_weights_t subsets;
    subsets.draw_ = draw;
    bool grown = true;
    switch (draw) {
    case subset_draw_t::by_rows_k: grown = !st::failed(subsets.first_shards_.push_back(std::size_t {0})); break;
    case subset_draw_t::by_square_root_k:
        for (std::size_t shard = 0; shard != table.paths_.size(); ++shard)
            if (shard == 0 || subset_of_(table.paths_[shard].view()) != subset_of_(table.paths_[shard - 1].view()))
                grown = grown && !st::failed(subsets.first_shards_.push_back(std::size_t {shard}));
        break;
    }
    std::size_t const count = subsets.first_shards_.size();
    st::basic_vector<f64_t> roots;
    if (!grown || st::failed(subsets.first_shards_.push_back(table.paths_.size())) ||
        st::failed(subsets.rows_.resize(count)) || st::failed(subsets.pairs_.resize(count)) ||
        st::failed(roots.resize(count)))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the subset table");
    for (std::size_t subset = 0; subset != count; ++subset) {
        subsets.rows_[subset] = table.group_prefix_[subsets.first_group_(table, subset + 1)] -
                                table.group_prefix_[subsets.first_group_(table, subset)];
        roots[subset] = std::sqrt(static_cast<f64_t>(subsets.rows_[subset]));
    }
    subsets.weigh(roots);
    return result_t {std::move(subsets)};
}

sz::string_view_t subset_weights_t::name(row_group_table_t const& table, std::size_t subset) const noexcept {
    if (draw_ == subset_draw_t::by_rows_k) return {};
    sz::string_view_t const path = subset_of_(table.paths_[first_shards_[subset]].view());
    std::size_t begin = path.size();
    while (begin != 0 && path[begin - 1] != '/') --begin;
    return path.substr(begin);
}

void subset_weights_t::weigh(std::span<f64_t const> pairs) noexcept {
    std::copy(pairs.begin(), pairs.end(), pairs_.begin());
    live_rows_ = 0;
    for (std::size_t subset = 0; subset != rows_.size(); ++subset)
        if (pairs[subset] > 0.0) live_rows_ += rows_[subset];
}

expected<parquet_file_t> parquet_file_t::make(gpu_direct_storage_session_t const& storage, sz::string_view_t path,
                                              sz::strings_view_t columns, executor_stream_t& stream) noexcept {
    // The single-shard convenience over the concatenating read.
    return make(storage, std::span<sz::string_view_t const> {&path, 1}, columns, {}, stream);
}

expected<parquet_file_t> parquet_file_t::make(gpu_direct_storage_session_t const&, sz::strings_view_t paths,
                                              sz::strings_view_t columns, tape_view<u32_t const> row_groups,
                                              executor_stream_t& stream, std::size_t required,
                                              media_place_t media_place) noexcept {
    using result_t = expected<parquet_file_t>;
    if (paths.empty() || columns.empty())
        return result_t::fail(status_code_t::invalid_argument_k, "A read needs a shard path and column");
    if (!row_groups.empty() && row_groups.size() != paths.size())
        return result_t::fail(status_code_t::invalid_argument_k, "{} row-group lists for {} shards", row_groups.size(),
                              paths.size());
    for (sz::string_view_t path : paths)
        if (sz::contains(path, '\0'))
            return result_t::fail(status_code_t::invalid_argument_k, "A shard path holds a NUL byte");
    try {
        std::vector<std::string> path_texts; // vendor-boundary: cuDF's source_info takes std::strings
        std::vector<std::string> names;      // vendor-boundary: cuDF's column selector takes std::strings
        path_texts.reserve(paths.size());
        names.reserve(columns.size());
        for (sz::string_view_t path : paths) path_texts.emplace_back(path.data(), path.size());
        for (sz::string_view_t column : columns) names.emplace_back(column.data(), column.size());
        [[maybe_unused]] status_t const gpu_scope =
            (stream).bind(); // cuDF allocates and launches in the current context
        if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "Context entry failed for the read");
        // GPU Direct reads land out of stream order, in pool memory a queued kernel may still read.
        if (cuStreamSynchronize(native_stream(stream)) != CUDA_SUCCESS)
            return result_t::fail(status_code_t::device_k, "Stream drain before the read failed");
        cuda::stream_ref const cudf_stream {native_stream(stream)};

        // The tar's byte index takes the media column's place and the end of the read.
        if (media_place == media_place_t::tar_k) {
            names.front() = tar_offset_column_k;
            names.emplace_back(tar_length_column_k);
        }

        // KvikIO / GDS reads only the named columns' chunks straight to device, and decode is on
        // the GPU. Each shard reads alone, since cuDF reads several only when every column matches,
        // and the shards' tables concatenate.
        std::vector<std::unique_ptr<cudf::table>> parts;   // vendor-boundary
        std::vector<cudf::table_view> part_views;          // vendor-boundary
        std::vector<std::unique_ptr<cudf::column>> absent; // vendor-boundary
        std::vector<std::size_t> rows_per_shard;           // vendor-boundary
        for (std::size_t path = 0; path != path_texts.size(); ++path) {
            auto options = cudf::io::parquet_reader_options::builder(cudf::io::source_info {path_texts[path]})
                               .column_names(names)
                               .build();
            if (!row_groups.empty()) {
                std::vector<cudf::size_type> groups; // vendor-boundary
                groups.assign(row_groups[path].begin(), row_groups[path].end());
                options.set_row_groups({std::move(groups)});
            }
            auto sources = cudf::io::make_datasources(options.get_source());
            auto footers = cudf::io::read_parquet_footers(sources);
            drop_page_index_(footers.front());
            auto loaded = cudf::io::read_parquet(std::move(sources), std::move(footers), options, cudf_stream);
            if (loaded.tbl == nullptr)
                return result_t::fail(status_code_t::invalid_argument_k, "read of {} returned no table", paths[path]);
            if (expected_t viewed = append_shard_view_(loaded, paths[path], names, required, columns.size(),
                                                       cudf_stream, absent, part_views);
                !viewed)
                return result_t::fail(std::move(viewed));
            rows_per_shard.push_back(static_cast<std::size_t>(loaded.tbl->num_rows()));
            parts.push_back(std::move(loaded.tbl));
        }
        std::unique_ptr<cudf::table> whole = parts.size() == 1 && absent.empty()
                                                 ? std::move(parts.front())
                                                 : cudf::concatenate(part_views, cudf_stream);
        parts.clear();

        auto state = std::make_unique<state_t>();
        if (st::failed(state->columns.resize(columns.size())))
            return result_t::fail(status_code_t::out_of_memory_k, "column table allocation failed ({} columns)",
                                  columns.size());
        cudf::table_view const table = whole->view();
        for (std::size_t index = 0; index != columns.size(); ++index) {
            cudf::column_view const read = table.column(static_cast<cudf::size_type>(index));
            auto [column, read_status] =
                media_place == media_place_t::tar_k && index == 0
                    ? read_tar_members_(read, table.column(static_cast<cudf::size_type>(columns.size())),
                                        columns[index], paths, rows_per_shard, cudf_stream, state->tar_payload)
                    : adopt_flat_(flatten_column_(read, columns[index], cudf_stream), cudf_stream);
            if (!read_status) return result_t::fail(std::move(read_status));
            state->columns[index] = std::move(column);
        }
        // Adopt the table: the payload / native-offset views stay valid, their storage now owned by
        // the file, and free stream-ordered on destruction.
        state->table = std::move(whole);
        return result_t {parquet_file_t {std::move(state)}};
    }
    catch (std::exception const& error) {
        return result_t::fail(raised_(error, paths));
    }
    catch (...) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised a non-standard exception at the firewall");
    }
}

/** The top-level field of the preorder @p schema that @p name names, or null when none does; the
 *  element of a list is often called @c item , so nested names must not match. */
[[nodiscard]] static cudf::io::parquet::SchemaElement const* top_level_field_(
    std::span<cudf::io::parquet::SchemaElement const> schema, sz::string_view_t name) noexcept {
    for (std::size_t field = 1; field < schema.size();) {
        if (std::string_view {name} == schema[field].name) return &schema[field];
        for (std::size_t unread = 1; unread != 0 && field < schema.size(); ++field)
            unread += static_cast<std::size_t>(schema[field].num_children), --unread;
    }
    return nullptr;
}

/** The range that holds the @p columns of @p row_group , or all of them when none is named, and the
 *  index of its members when their media lie in a tar. */
[[nodiscard]] static byte_range_t range_of_(cudf::io::parquet::RowGroup const& row_group,
                                            sz::strings_view_t columns) noexcept {
    byte_range_t range {(std::numeric_limits<std::size_t>::max)(), 0};
    for (cudf::io::parquet::ColumnChunk const& chunk : row_group.columns) {
        cudf::io::parquet::ColumnChunkMetaData const& pages = chunk.meta_data;
        if (pages.path_in_schema.empty()) continue;
        std::string_view const name {pages.path_in_schema.front()};
        bool read = columns.empty() || name == tar_offset_column_k || name == tar_length_column_k;
        for (std::size_t column = 0; column != columns.size(); ++column)
            read |= std::string_view {columns[column]} == name;
        if (!read) continue;
        // A dictionary, where the writer kept one, comes before the data.
        bool const dictionary = pages.dictionary_page_offset > 0;
        std::size_t const begin = static_cast<std::size_t>(
            dictionary ? fu::min_of(pages.dictionary_page_offset, pages.data_page_offset) : pages.data_page_offset);
        range.begin = fu::min_of(range.begin, begin);
        range.end = fu::max_of(range.end, begin + static_cast<std::size_t>(pages.total_compressed_size));
    }
    return range;
}

expected<shard_footer_t> parquet_file_t::read_footer(gpu_direct_storage_session_t const&, sz::string_view_t path,
                                                     sz::strings_view_t columns, std::size_t required,
                                                     std::size_t alternatives,
                                                     sz::strings_view_t uuid_columns) noexcept {
    using result_t = expected<shard_footer_t>;
    required = fu::min_of(required, columns.size());
    try {
        // Footer only — no page decode: every row group's rows and uncompressed bytes.
        std::unique_ptr<cudf::io::datasource> const sources[1] = {
            cudf::io::datasource::create(std::string {std::string_view {path}})}; // vendor-boundary
        std::vector<cudf::io::parquet::FileMetaData> footers;                     // vendor-boundary
        footers = cudf::io::read_parquet_footers(sources);
        cudf::io::parquet::FileMetaData const& footer = footers.front();
        std::size_t const groups = footer.row_groups.size();
        shard_footer_t shard;
        shard.rows = static_cast<std::size_t>(footer.num_rows);
        sz::string_view_t held, lacking;
        for (sz::string_view_t const column : uuid_columns) {
            cudf::io::parquet::SchemaElement const* const field = top_level_field_(footer.schema, column);
            if (field == nullptr) {
                lacking = column;
                continue;
            }
            held = column;
            if (field->type != cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY ||
                field->type_length != static_cast<i32_t>(sizeof(uuid128_t)))
                return result_t::fail(status_code_t::invalid_argument_k,
                                      "the {} column of {} is not fixed_size_binary[16]", column, path);
        }
        if (!held.empty() && !lacking.empty())
            return result_t::fail(status_code_t::invalid_argument_k,
                                  "shard {} holds the column {} without {}: every shard needs both or neither", path,
                                  held, lacking);
        if (!held.empty()) shard.row_naming = row_naming_t::by_columns_k;
        st::basic_vector<std::size_t> spans;
        if (st::failed(shard.row_groups.resize(groups)) || st::failed(spans.resize(groups)) ||
            st::failed(shard.columns.resize(columns.size())))
            return result_t::fail(status_code_t::out_of_memory_k, "row-group table allocation failed for {}", path);
        // A required column the shard lacks leaves every row incomplete.
        bool complete = true;
        for (std::size_t column = 0; column != required; ++column)
            complete = complete && (columns[column].empty() ||
                                    std::any_of(footer.schema.begin(), footer.schema.end(), [&](auto const& element) {
                                        return std::string_view {columns[column]} == element.name;
                                    }));
        // A dictionary stores a repeated text once, so only the writer's own count tells the bytes
        // its values read.
        auto const text_bytes = [](cudf::io::parquet::ColumnChunkMetaData const& chunk) {
            bool const counted = chunk.size_statistics && chunk.size_statistics->unencoded_byte_array_data_bytes;
            return static_cast<std::size_t>(counted ? *chunk.size_statistics->unencoded_byte_array_data_bytes
                                                    : chunk.total_uncompressed_size);
        };
        // Adds a chunk to every column it names, answering whether one of them is required.
        auto const count_named = [&](std::string_view name, cudf::io::parquet::ColumnChunkMetaData const& chunk,
                                     std::size_t nulls, std::size_t& alternative_nulls) {
            bool needed = false;
            for (std::size_t column = 0; column != columns.size(); ++column) {
                if (std::string_view {columns[column]} != name) continue;
                shard.columns[column].values += static_cast<std::size_t>(chunk.num_values);
                shard.columns[column].nulls += nulls;
                shard.columns[column].bytes += text_bytes(chunk);
                needed = needed || column < required;
                if (column >= required && column < required + alternatives)
                    alternative_nulls = fu::min_of(alternative_nulls, nulls);
            }
            return needed;
        };
        for (std::size_t group = 0; group != groups; ++group) {
            cudf::io::parquet::RowGroup const& row_group = footer.row_groups[group];
            row_group_footer_t& facts = shard.row_groups[group];
            facts.rows = static_cast<std::size_t>(row_group.num_rows);
            facts.columns = range_of_(row_group, columns);
            // Every alternative is missing from at most as many rows as the fullest one is.
            std::size_t incomplete_rows = 0, alternative_nulls = alternatives == 0 ? 0 : facts.rows;
            // A sidecar group's members span from its least offset to its greatest plus its longest
            // member, or the whole tar when the writer kept no statistics.
            i64_t first_member = 0, last_member = 0, longest_member = 0;
            std::size_t statistics = 0;
            for (cudf::io::parquet::ColumnChunk const& chunk : row_group.columns) {
                cudf::io::parquet::ColumnChunkMetaData const& chunk_metadata = chunk.meta_data;
                facts.bytes += static_cast<std::size_t>(chunk_metadata.total_uncompressed_size);
                if (chunk_metadata.path_in_schema.empty()) continue;
                std::string const& name = chunk_metadata.path_in_schema.front(); // vendor-boundary
                std::size_t const nulls = chunk_metadata.statistics.null_count
                                              ? static_cast<std::size_t>(*chunk_metadata.statistics.null_count)
                                              : 0;
                // Writers null a row's required columns together, so the emptiest counts them.
                incomplete_rows = fu::max_of(incomplete_rows,
                                             count_named(name, chunk_metadata, nulls, alternative_nulls) ? nulls : 0);
                if (chunk_metadata.path_in_schema.size() != 1) continue;
                if (name == tar_length_column_k)
                    statistics += statistic_(chunk_metadata.statistics.max_value, longest_member);
                if (name != tar_offset_column_k) continue;
                shard.media_place = media_place_t::tar_k;
                statistics += statistic_(chunk_metadata.statistics.min_value, first_member);
                statistics += statistic_(chunk_metadata.statistics.max_value, last_member);
            }
            facts.complete_rows = complete ? facts.rows - fu::min_of(incomplete_rows + alternative_nulls, facts.rows)
                                           : 0;
            if (statistics == 3)
                facts.members = {static_cast<std::size_t>(first_member),
                                 static_cast<std::size_t>(last_member + longest_member)};
            spans[group] = statistics == 3 ? static_cast<std::size_t>(last_member + longest_member - first_member)
                                           : (std::numeric_limits<std::size_t>::max)();
        }
        if (shard.media_place == media_place_t::column_k) return result_t {std::move(shard)};

        // A group's read stages at most its span of the tar.
        sz::string_t tar;
        if (!tar_path_of_(path, tar))
            return result_t::fail(status_code_t::out_of_memory_k, "tar path allocation failed for {}", path);
        auto [tar_bytes, measure_status] = file_size_bytes(tar.view());
        if (!measure_status) return result_t::fail(std::move(measure_status));
        for (std::size_t group = 0; group != groups; ++group)
            shard.row_groups[group].bytes += fu::min_of(spans[group], tar_bytes);
        return result_t {std::move(shard)};
    }
    catch (std::exception const& error) {
        return result_t::fail(raised_(error, std::span<sz::string_view_t const> {&path, 1}));
    }
    catch (...) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised a non-standard exception at the firewall");
    }
}

expected<bool> parquet_file_t::holds_column(gpu_direct_storage_session_t const&, sz::string_view_t path,
                                            sz::string_view_t column) noexcept {
    using result_t = expected<bool>;
    try {
        cudf::io::parquet_metadata const meta = cudf::io::read_parquet_metadata(
            cudf::io::source_info {std::string {path}});                              // vendor-boundary
        return result_t {meta.columnchunk_metadata().contains(std::string {column})}; // vendor-boundary
    }
    catch (std::exception const& error) {
        return result_t::fail(raised_(error, std::span<sz::string_view_t const> {&path, 1}));
    }
    catch (...) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised a non-standard exception at the firewall");
    }
}

/** A decoded JSONL field: the owned cuDF column — extracted from a shard's table, or the
 *  concatenation of several — and its flattened device spans. */
struct jsonl_file_t::state_t {
    std::unique_ptr<cudf::column> field;
    column_span_t span;
};

jsonl_file_t::jsonl_file_t() noexcept = default;
jsonl_file_t::jsonl_file_t(jsonl_file_t&&) noexcept = default;
jsonl_file_t& jsonl_file_t::operator=(jsonl_file_t&&) noexcept = default;
jsonl_file_t::~jsonl_file_t() = default;
jsonl_file_t::jsonl_file_t(std::unique_ptr<state_t> state) noexcept : state_(std::move(state)) {}

std::size_t jsonl_file_t::rows() const noexcept {
    if (!state_) return 0;
    if (!state_->span.groups.empty()) return state_->span.groups.size() - 1;   // list<string>: rows+1 groups
    return state_->span.offsets.empty() ? 0 : state_->span.offsets.size() - 1; // flat string: rows+1 offsets
}
column_view_t jsonl_file_t::column() const noexcept { return view_of_(state_->span); }
std::span<u64_t const> jsonl_file_t::groups() const noexcept {
    return state_ ? state_->span.groups : std::span<u64_t const> {};
}

expected<jsonl_file_t> jsonl_file_t::make(gpu_direct_storage_session_t const&, sz::string_view_t path,
                                          sz::string_view_t field, executor_stream_t& stream) noexcept {
    using result_t = expected<jsonl_file_t>;
    try {
        [[maybe_unused]] status_t const gpu_scope =
            (stream).bind(); // cuDF allocates and launches in the current context
        if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "Context entry failed for the read");
        // GPU Direct reads land out of stream order, in pool memory a queued kernel may still read.
        if (cuStreamSynchronize(native_stream(stream)) != CUDA_SUCCESS)
            return result_t::fail(status_code_t::device_k, "Stream drain before the read failed");
        cuda::stream_ref const cudf_stream {native_stream(stream)};
        // One JSON object per line; KvikIO / GDS streams the bytes, cuDF decodes on the GPU.
        auto options = cudf::io::json_reader_options::builder(
                           cudf::io::source_info {std::string {path}}) // vendor-boundary
                           .lines(true)
                           .build();
        cudf::io::table_with_metadata loaded = cudf::io::read_json(options, cudf_stream);
        if (loaded.tbl == nullptr)
            return result_t::fail(status_code_t::invalid_argument_k, "empty JSONL read of {}", path);

        // Select `field` among the decoded top-level columns by name.
        std::string const wanted {field}; // vendor-boundary
        std::size_t const column_count = loaded.metadata.schema_info.size();
        std::size_t field_index = column_count;
        for (std::size_t index = 0; index != column_count; ++index) // vendor-boundary
            if (loaded.metadata.schema_info[index].name == wanted) {
                field_index = index;
                break;
            }
        if (field_index == column_count)
            return result_t::fail(status_code_t::invalid_argument_k, "no field {} in JSONL {}", field, path);

        // Own just that field's column and drop the rest of the decoded table.
        std::vector<std::unique_ptr<cudf::column>> released = loaded.tbl->release(); // vendor-boundary
        auto state = std::make_unique<state_t>();
        state->field = std::move(released[field_index]);
        auto [span, adopt_status] = adopt_flat_(flatten_column_(state->field->view(), field, cudf_stream), cudf_stream);
        if (!adopt_status) return result_t::fail(std::move(adopt_status));
        state->span = std::move(span);
        return result_t {jsonl_file_t {std::move(state)}};
    }
    catch (std::exception const& error) {
        return result_t::fail(raised_(error, std::span<sz::string_view_t const> {&path, 1}));
    }
    catch (...) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised a non-standard exception at the firewall");
    }
}

expected<jsonl_file_t> jsonl_file_t::concat(std::span<jsonl_file_t const> parts, executor_stream_t& stream) noexcept {
    using result_t = expected<jsonl_file_t>;
    if (parts.empty())
        return result_t::fail(status_code_t::invalid_argument_k, "JSONL concat needs at least one shard");
    try {
        [[maybe_unused]] status_t const gpu_scope =
            (stream).bind(); // cuDF allocates and launches in the current context
        if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "Context entry failed for the read");
        cuda::stream_ref const cudf_stream {native_stream(stream)};
        std::vector<cudf::column_view> fields; // vendor-boundary: cudf::concatenate takes a column-view list
        fields.reserve(parts.size());
        for (jsonl_file_t const& part : parts) fields.push_back(part.state_->field->view());
        auto state = std::make_unique<state_t>();
        state->field = cudf::concatenate(fields, cudf_stream); // one copy into a single owned field column
        auto [span, adopt_status] = adopt_flat_(
            flatten_column_(state->field->view(), sz::string_view_t {"jsonl", 5}, cudf_stream), cudf_stream);
        if (!adopt_status) return result_t::fail(std::move(adopt_status));
        state->span = std::move(span);
        return result_t {jsonl_file_t {std::move(state)}};
    }
    catch (std::exception const& error) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised at the firewall: {}", error.what());
    }
    catch (...) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised a non-standard exception at the firewall");
    }
}

struct csv_file_t::state_t {
    std::unique_ptr<cudf::column> field;
    column_span_t span;
};

csv_file_t::csv_file_t() noexcept = default;
csv_file_t::csv_file_t(csv_file_t&&) noexcept = default;
csv_file_t& csv_file_t::operator=(csv_file_t&&) noexcept = default;
csv_file_t::~csv_file_t() = default;
csv_file_t::csv_file_t(std::unique_ptr<state_t> state) noexcept : state_(std::move(state)) {}

std::size_t csv_file_t::rows() const noexcept {
    if (!state_) return 0;
    return state_->span.offsets.empty() ? 0 : state_->span.offsets.size() - 1; // flat string: rows+1 offsets
}
column_view_t csv_file_t::column() const noexcept { return view_of_(state_->span); }
std::span<u64_t const> csv_file_t::groups() const noexcept {
    return state_ ? state_->span.groups : std::span<u64_t const> {};
}

expected<csv_file_t> csv_file_t::make(gpu_direct_storage_session_t const&, sz::string_view_t path,
                                      sz::string_view_t column, char delimiter, csv_header_t header,
                                      executor_stream_t& stream) noexcept {
    using result_t = expected<csv_file_t>;
    try {
        [[maybe_unused]] status_t const gpu_scope =
            (stream).bind(); // cuDF allocates and launches in the current context
        if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "Context entry failed for the read");
        // GPU Direct reads land out of stream order, in pool memory a queued kernel may still read.
        if (cuStreamSynchronize(native_stream(stream)) != CUDA_SUCCESS)
            return result_t::fail(status_code_t::device_k, "Stream drain before the read failed");
        cuda::stream_ref const cudf_stream {native_stream(stream)};
        std::string const name {column}; // vendor-boundary
        // Read only the wanted column, forced to string so type inference cannot surprise us;
        // KvikIO / GDS streams the bytes, cuDF decodes on the GPU.
        auto options =
            cudf::io::csv_reader_options::builder(cudf::io::source_info {std::string {path}}) // vendor-boundary
                .delimiter(delimiter)
                .header(header == csv_header_t::named_k ? 0 : -1)
                .use_cols_names({name})                                                         // vendor-boundary
                .dtypes(std::vector<cudf::data_type> {cudf::data_type {cudf::type_id::STRING}}) // vendor-boundary
                .build();
        cudf::io::table_with_metadata loaded = cudf::io::read_csv(options, cudf_stream);
        if (loaded.tbl == nullptr || loaded.tbl->num_columns() == 0)
            return result_t::fail(status_code_t::invalid_argument_k, "no column {} in CSV {}", column, path);

        // Own the one decoded column and drop the rest of the table.
        std::vector<std::unique_ptr<cudf::column>> released = loaded.tbl->release(); // vendor-boundary
        auto state = std::make_unique<state_t>();
        state->field = std::move(released[0]);
        auto [span, adopt_status] = adopt_flat_(flatten_column_(state->field->view(), column, cudf_stream),
                                                cudf_stream);
        if (!adopt_status) return result_t::fail(std::move(adopt_status));
        state->span = std::move(span);
        return result_t {csv_file_t {std::move(state)}};
    }
    catch (std::exception const& error) {
        return result_t::fail(raised_(error, std::span<sz::string_view_t const> {&path, 1}));
    }
    catch (...) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised a non-standard exception at the firewall");
    }
}

expected<csv_file_t> csv_file_t::concat(std::span<csv_file_t const> parts, executor_stream_t& stream) noexcept {
    using result_t = expected<csv_file_t>;
    if (parts.empty()) return result_t::fail(status_code_t::invalid_argument_k, "CSV concat needs at least one shard");
    try {
        [[maybe_unused]] status_t const gpu_scope =
            (stream).bind(); // cuDF allocates and launches in the current context
        if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "Context entry failed for the read");
        cuda::stream_ref const cudf_stream {native_stream(stream)};
        std::vector<cudf::column_view> columns; // vendor-boundary: cudf::concatenate takes a column-view list
        columns.reserve(parts.size());
        for (csv_file_t const& part : parts) columns.push_back(part.state_->field->view());
        auto state = std::make_unique<state_t>();
        state->field = cudf::concatenate(columns, cudf_stream); // one copy into a single owned column
        auto [span, adopt_status] = adopt_flat_(
            flatten_column_(state->field->view(), sz::string_view_t {"csv", 3}, cudf_stream), cudf_stream);
        if (!adopt_status) return result_t::fail(std::move(adopt_status));
        state->span = std::move(span);
        return result_t {csv_file_t {std::move(state)}};
    }
    catch (std::exception const& error) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised at the firewall: {}", error.what());
    }
    catch (...) {
        return result_t::fail(status_code_t::internal_k, "cuDF raised a non-standard exception at the firewall");
    }
}

expected<std::size_t> ul::file_size_bytes(sz::string_view_t path) noexcept {
    using result_t = expected<std::size_t>;
    sz::string_t text; // null-terminated for the C stat call
    if (sz::failed(text.assign(path))) return result_t::fail(status_code_t::out_of_memory_k, "No room for the path");
    struct ::stat info {}; // vendor-boundary: POSIX stat
    if (::stat(text.c_str(), &info) != 0) return result_t::fail(status_code_t::io_k, "stat failed for {}", path);
    return result_t {static_cast<std::size_t>(info.st_size)};
}

/** Whether @p path names a directory once every symlink resolves. */
[[nodiscard]] static bool is_directory_(sz::string_t const& path) noexcept {
    struct ::stat info {}; // vendor-boundary: POSIX stat
    return ::stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

/** Descend every prefix of @p prefixes into the literal directory @p component . */
[[nodiscard]] static expected_t descend_prefixes_(std::span<sz::string_t> prefixes,
                                                  sz::string_view_t component) noexcept {
    for (sz::string_t& prefix : prefixes)
        if (sz::failed(prefix.append(sz::string_view_t {"/", 1})) || sz::failed(prefix.append(component)))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room to grow the glob prefix");
    return {};
}

/** What a glob level keeps from a directory: the files the last pattern names, the directories an
 *  earlier pattern names, or every real directory below a <tt>**</tt>, which follows no symlink. */
enum class glob_match_t { files_k, directories_k, real_directories_k };

/** Append to @p matches every entry of @p directory that @p pattern names and @p match keeps. */
[[nodiscard]] static expected_t match_directory_(sz::string_t const& directory, sz::string_t const& pattern,
                                                 glob_match_t match, st::basic_vector<sz::string_t>& matches) noexcept {
    ::DIR* const handle = ::opendir(directory.c_str());
    // A forked branch without this component matches nothing.
    if (handle == nullptr) return {};
    // A `**` walks the prefixes it grows, so `directory` may move once `matches` grows.
    sz::string_t base;
    if (sz::failed(base.assign(directory.view())) || sz::failed(base.append(sz::string_view_t {"/", 1}))) {
        ::closedir(handle);
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for the directory prefix");
    }
    for (::dirent const* entry = ::readdir(handle); entry != nullptr; entry = ::readdir(handle)) {
        if (std::strcmp(entry->d_name, ".") == 0 || std::strcmp(entry->d_name, "..") == 0) continue;
        if (match != glob_match_t::real_directories_k && ::fnmatch(pattern.c_str(), entry->d_name, 0) != 0) continue;
        sz::string_t full;
        if (sz::failed(full.assign(base.view())) || sz::failed(full.append(sz::string_view_t {entry->d_name}))) {
            ::closedir(handle);
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the entry path");
        }
        // Shared filesystems report DT_UNKNOWN, and dataset folders are often symlinks.
        bool const resolves = entry->d_type == DT_LNK || entry->d_type == DT_UNKNOWN;
        bool const is_directory = entry->d_type == DT_DIR ||
                                  (match != glob_match_t::real_directories_k && resolves && is_directory_(full));
        // Files close the walk; directories continue it.
        if (is_directory == (match == glob_match_t::files_k)) continue;
        if (st::failed(matches.push_back(std::move(full)))) {
            ::closedir(handle);
            return expected_t::fail(status_code_t::out_of_memory_k, "No room to grow the match table");
        }
    }
    ::closedir(handle);
    return {};
}

expected<st::basic_vector<sz::string_t>> ul::expand_glob(sz::string_view_t path_or_glob) noexcept {
    using result_t = expected<st::basic_vector<sz::string_t>>;

    // Wildcards may sit in ANY component — the mixture manifests spell mid-path patterns like
    // `data/*/train/*.parquet` — so the expansion walks the path left to right, forking the
    // running directory prefixes at every patterned component and matching files at the last one.
    // A forked branch that lacks a later component simply contributes nothing; only a wholly
    // empty match fails.
    st::basic_vector<sz::string_view_t> components;
    for (sz::string_view_t component : sz::split_byteset(path_or_glob, sz::byteset_t {"/", 1}))
        if (!component.empty() && st::failed(components.push_back(std::move(component))))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the glob component table");
    if (components.size() == 0)
        return result_t::fail(status_code_t::invalid_argument_k, "no files match {}", path_or_glob);

    bool const absolute = sz::starts_with(path_or_glob, '/');
    st::basic_vector<sz::string_t> prefixes;
    {
        sz::string_t seed_prefix;
        if (sz::failed(seed_prefix.assign(absolute ? sz::string_view_t {"/", 1} : sz::string_view_t {".", 1})) ||
            st::failed(prefixes.push_back(std::move(seed_prefix))))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the glob prefix");
    }

    st::basic_vector<sz::string_t> paths;
    sz::byteset_t const wildcards {"*?[", 3};
    for (std::size_t level = 0; level != components.size(); ++level) {
        sz::string_view_t const component = components[level];
        bool const last = level + 1 == components.size();
        bool const patterned = sz::find_byteset(component, wildcards) != sz::string_view_t::npos;
        bool const recursive = component == sz::string_view_t {"**", 2};
        if (recursive && last)
            return result_t::fail(status_code_t::invalid_argument_k, "{} ends in **, not in a file pattern",
                                  path_or_glob);

        // A literal directory component descends every prefix without touching the filesystem — the
        // next level's opendir discovers a missing branch and drops it.
        if (!patterned && !last) {
            expected_t descended = descend_prefixes_(prefixes, component);
            if (!descended) return result_t::fail(std::move(descended));
            continue;
        }

        sz::string_t pattern_text; // null-terminated for fnmatch
        if (sz::failed(pattern_text.assign(component)))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the glob pattern");
        // `**` keeps each prefix and adds every real directory below, as a symlink could loop.
        st::basic_vector<sz::string_t> next_prefixes;
        if (recursive) next_prefixes = std::move(prefixes);
        st::basic_vector<sz::string_t> const& walked = recursive ? next_prefixes : prefixes;
        st::basic_vector<sz::string_t>& matches = last ? paths : next_prefixes;
        glob_match_t match = recursive ? glob_match_t::real_directories_k : glob_match_t::directories_k;
        if (last) match = glob_match_t::files_k;
        for (std::size_t index = 0; index != walked.size(); ++index) {
            expected_t matched = match_directory_(walked[index], pattern_text, match, matches);
            if (!matched) return result_t::fail(std::move(matched));
        }
        if (!last) prefixes = std::move(next_prefixes);
    }
    if (paths.empty()) return result_t::fail(status_code_t::invalid_argument_k, "no files match {}", path_or_glob);

    // readdir order is filesystem-dependent; sort so the shard order is deterministic
    // across every rank.
    std::sort(paths.begin(), paths.end());
    return result_t {std::move(paths)};
}
