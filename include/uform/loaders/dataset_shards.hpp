/**
 *  @file include/uform/loaders/dataset_shards.hpp
 *  @author Ash Vardanian
 *  @date July 3, 2026
 *  @brief The dataset-shard reader cell: the loader tier's GPU-native readers.
 *
 *  @ref unum::uform::loaders::parquet_file_t and @ref unum::uform::loaders::jsonl_file_t decode one
 *  shard — Parquet columns or a newline-delimited JSON field — straight into device memory over
 *  KvikIO / GPU Direct Storage, own the decoded columns for their lifetime, and hand out
 *  @b zero-copy @ref unum::uform::loaders::column_view_t views. No host bounce, no Apache Arrow, no
 *  bespoke tape — cuDF is a required dependency, and its owned columns are the tape.
 *
 *  A file's payload — the concatenated bytes of every row of a column — is viewed in place in the
 *  owned cuDF table, never copied out. cuDF emits 32- or 64-bit @b signed offsets; the reader casts
 *  them once to unsigned @c u64_t and keeps that column alive alongside the table, so every
 *  @c column view holds 64-bit unsigned offsets and nothing downstream meets a 32-bit or a
 *  signedness boundary. @c string and @c list<uint8> columns both flatten to the same @c (bytes,
 *  offsets) shape, so text documents and media blobs come back through one interface.
 *
 *  cuDF and RMM throw and allocate freely; that is confined to @c dataset_shards.cpp behind an
 *  exception firewall, and the cuDF types never cross this header — they live behind a
 *  @c std::unique_ptr pimpl, so ownership is RAII end to end with no hand-rolled @c new /
 *  @c delete .
 */
#pragma once

#include <cstddef> // `std::size_t`

#include <limits> // `std::numeric_limits` — every column required
#include <memory> // `std::unique_ptr` — the pimpl owning the cuDF table
#include <span>   // `std::span`
#include <type_traits> // `std::is_nothrow_invocable_v`

#include <stringzilla/strings.hpp> // `sz::strings_view_t`

#include "uform/utilities/vram_nvidia_schedule.cuh" // `executor_stream_t`
#include "uform/utilities/types.hpp"        // `expected`, `status_t`, the scalar aliases, `b8r1_view_t`, `sz::string_t`
#include "uform/utilities/ram_device.hpp"   // `fu_pool_t` — the reader ahead's threads
#include "uform/loaders/direct_storage.hpp" // `gpu_direct_storage_session_t` — the reader's GDS precondition

namespace unum::uform::loaders {

using namespace unum::uform::utilities;

/** A column of byte strings: every element's bytes back to back with @c elements+1 terminator-free
 *  @c u64_t offsets — element @c i is the full @c [offsets[i],offsets[i+1]) span. Both text (
 *  @c string ) and media ( @c list<uint8> ) columns arrive as this, the payload device-resident;
 *  the loaders re-view it with host offsets to slice it on the host. */
struct column_view_t {

    /** Every element's bytes, back to back. */
    b8r1_view_t payload;

    /** @b [elements+1] byte offsets into @ref payload . */
    u64r1_view_t offsets;

    /** The element count, one less than the offsets. */
    [[nodiscard]] std::size_t size() const noexcept { return offsets.empty() ? 0 : offsets.extent(0) - 1; }

    /** Element @p index 's bytes, sliced on the host, so @ref offsets must be host-resident. */
    [[nodiscard]] bytes_view_t operator[](std::size_t index) const noexcept {
        u64_t const* const bounds = offsets.data();
        return {payload.data() + bounds[index], static_cast<std::size_t>(bounds[index + 1] - bounds[index])};
    }
};

/** Where a shard keeps its media: in a column of its own, or as members of the tar beside it. */
enum class media_place_t : u8_t { column_k, tar_k };

/** A range of a file. */
struct byte_range_t {
    std::size_t begin = 0, end = 0;
};

/** A range of the file at @c path . */
struct file_range_t {
    sz::string_t path {};
    byte_range_t range {};
};

/**
 *  @brief Reads ranges of files on a ForkUnion pool and keeps nothing, so that the caches below
 *      hold the bytes once a fill asks for them.
 *
 *  The pool excludes its caller, who trains on while its threads wait for storage, and serves no
 *  other dispatch. It must outlive the reader, whose destructor joins the ranges already begun.
 */
struct file_reader_ahead_t {

    /** A reader of nothing. */
    file_reader_ahead_t() noexcept;
    file_reader_ahead_t(file_reader_ahead_t&&) noexcept;
    file_reader_ahead_t& operator=(file_reader_ahead_t&&) noexcept;
    ~file_reader_ahead_t();

    /** Read on @p pool , or nothing on a null one. */
    [[nodiscard]] static expected<file_reader_ahead_t> make(fu_pool_t pool) noexcept;

    /** Whether the ranges last begun are read, and then put the threads to sleep. */
    [[nodiscard]] bool finished() noexcept;

    /** Begin @p ranges and return without waiting, only once the reader has @ref finished . A range
     *  that cannot be read is left for the fill to meet. */
    [[nodiscard]] expected_t read(st::basic_vector<file_range_t> ranges) noexcept;

  private:
    /** What the threads share. */
    struct state_t;
    allocated_pointer<state_t, st::default_allocator_t> state_;
};

/** One row group as its shard's footer describes it. */
struct row_group_footer_t {
    std::size_t rows = 0;

    /** The rows that no null leaf of the required columns leaves incomplete, at least; every row
     *  when no column is named. */
    std::size_t complete_rows = 0;

    /** The uncompressed bytes a read of the group stages, its members of a sibling tar included. */
    std::size_t bytes = 0;

    /** Where the named columns lie in the shard, or all of them when none is named, and the group's
     *  members in its sibling tar. */
    byte_range_t columns {}, members {};
};

/** How a shard names its rows. */
enum class row_naming_t : bool {
    by_place_k,   // no item and source: a row is its shard and its position
    by_columns_k, // both columns, 16 bytes each
};

/** One column asked about, as its shard's footer counts it across the groups. */
struct column_footer_t {

    /** The leaf values, such as the captions of a list column, the @c nulls among them. */
    std::size_t values = 0;

    /** The leaves holding no value, for a null or an empty list. */
    std::size_t nulls = 0;

    /** The texts' bytes, or the summed uncompressed bytes where the writer kept no count. */
    std::size_t bytes = 0;
};

/** What a shard's footer tells a loader before any page is read. */
struct shard_footer_t {
    std::size_t rows = 0;
    media_place_t media_place = media_place_t::column_k;
    st::basic_vector<row_group_footer_t> row_groups {};

    /** @b [named columns] each named column's counts. */
    st::basic_vector<column_footer_t> columns {};

    row_naming_t row_naming = row_naming_t::by_place_k;
};

/** The count that makes every named column a required one. */
inline constexpr std::size_t every_column_k = (std::numeric_limits<std::size_t>::max)();

/** The device bytes a fill's reservoir can take outside the arena. A fill draws distinct row groups
 *  while their complete rows fall short, then at most one more for a second shard, so all but two
 *  hold fewer rows than it needs. Every byte counts thrice, as cuDF holds the compressed chunks,
 *  the decompressed pages and the decoded columns at once. */
struct reservoir_bound_t {
    static constexpr std::size_t copies_k = 3;

    /** Widen the bound to cover reads of @p shard 's drawable row groups. */
    [[nodiscard]] expected_t charge(shard_footer_t const& shard) noexcept;

    /** Widen the bound to cover reads of @p bytes each: a row group, or a file without a footer. */
    void charge_read(std::size_t bytes) noexcept { largest_bytes_ = fu::max_of(largest_bytes_, bytes); }

    /** The bytes of the largest read a fill of @p rows rows can draw: the densest groups holding
     *  them, the last one in part, and twice the largest group. */
    [[nodiscard]] std::size_t bytes(std::size_t rows) const noexcept;

    /** The densest group's bytes per complete row, zero without groups. */
    [[nodiscard]] std::size_t row_bytes() const noexcept {
        return groups_.empty() ? 0 : divide_round_up(groups_[0].bytes, groups_[0].rows);
    }

  private:
    struct group_t {
        std::size_t rows = 0, bytes = 0;
    };

    /** Every drawable group's complete rows and bytes, the densest first. */
    st::basic_vector<group_t> groups_ {};
    std::size_t largest_bytes_ = 0;
};

/** Purpose salts folded through @ref splitmix64_hash_t so a loader's file draw and its row draw
 *  stay decorrelated under one @b (seed,step,rank) ; every loader shares them. */
inline constexpr u64_t file_draw_salt_k = 0x9E3779B97F4A7C15ull;
inline constexpr u64_t row_draw_salt_k = 0xD1B54A32D192ED03ull;

/** The fewest shards a pair loader's fill draws from. */
inline constexpr std::size_t floor_shards_k = 2;

/** What a shard's file holds, told by its extension. */
enum class shard_format_t : u8_t {
    unknown_k,
    parquet_k,
    jsonl_k,
    csv_k,
    lines_k, // `.txt`: one document per line
};

/** The format of the shards that @p path_or_glob names. */
[[nodiscard]] shard_format_t shard_format_of(sz::string_view_t path_or_glob) noexcept;

/** How a draw picks among the subsets of a dataset, a subset being a run of shards whose paths
 *  agree up to the final @c -<digits> , as @c lao-00000.parquet and @c lao-00001.parquet do. */
enum class subset_draw_t : bool {
    by_rows_k,        // every row alike, whichever subset holds it
    by_square_root_k, // a subset by the square root of its rows, so large ones leave room for small, then a row of it
};

/** What one fill draws with: its key, and its share of the rows that key draws. */
struct fill_key_t {

    /** The seed of the dataset's loader. */
    u64_t seed = 0;

    /** The step the fill is drawn at. */
    data_step_t step {};

    /** The stream of draws; the GPUs of one pool read the same row groups. */
    u32_t pool = 0;

    /** This GPU's place among the @c stripes GPUs that split the pool's rows. */
    u32_t stripe = 0, stripes = 1;
};

/** The row groups one draw picked, in the storage @ref row_group_table_t::reserve made. */
struct row_group_pick_t {

    /** The drawable groups' IDs, ascending. */
    st::basic_vector<u32_t> drawn {};

    /** The shards they lie in, ascending, by their order among the drawable ones, and the paths. */
    st::basic_vector<u32_t> shards {};
    st::basic_vector<sz::string_view_t> paths {};

    /** Each shard's drawn groups by their index within it, and @b [shards+1] where they start. */
    st::basic_vector<u32_t> groups {};
    st::basic_vector<std::size_t> offsets {};

    /** Per picked shard, the local indices of its drawn groups, ascending. */
    [[nodiscard]] tape_view<u32_t const> shard_groups() const noexcept { return {groups, offsets}; }
};

struct subset_epochs_t;

/** Every row group a dataset can draw, weighted by its complete rows and fixed once the footers are
 *  read. */
struct row_group_table_t {

    /** Append @p path 's @p footer : its row groups with a complete row become drawable, and a
     *  shard without one is left out. Every other shard keeps its media where the first does. */
    [[nodiscard]] expected_t append_shard(sz::string_view_t path, shard_footer_t const& footer) noexcept;

    /** Reserve @p pick for the largest draw of this table, so that no draw allocates. */
    [[nodiscard]] expected_t reserve(row_group_pick_t& pick) const noexcept;

    /** Draw distinct groups keyed by @p key into @p pick until they hold @p rows complete rows from
     *  at least @p floor_shards shards, or every group is drawn. A draw by the square root passes
     *  over the subsets that @p epochs retired. */
    [[nodiscard]] expected_t pick(fill_key_t const& key, std::size_t rows, std::size_t floor_shards,
                                  subset_epochs_t const& epochs, row_group_pick_t& pick) const noexcept;

    /** Append to @p ranges what a fill of the groups in @p pick reads, their members of the tars
     *  included when it takes its media from there. */
    [[nodiscard]] status_code_t append_ranges(row_group_pick_t const& pick, media_place_t media_place,
                                              st::basic_vector<file_range_t>& ranges) const noexcept;

    /** Where every drawable shard keeps its media. */
    [[nodiscard]] media_place_t media_place() const noexcept { return media_place_; }

    /** Complete rows across every drawable group, the draw's position range. */
    [[nodiscard]] std::size_t rows() const noexcept { return group_prefix_.empty() ? 0 : group_prefix_.back(); }

  private:
    friend struct subset_epochs_t;

    /** Every drawable shard's path, in glob order. */
    st::basic_vector<sz::string_t> paths_ {};
    media_place_t media_place_ = media_place_t::column_k;

    /** @b [shards+1] offsets into @c drawable_groups_ , one entry per shard. */
    st::basic_vector<std::size_t> shard_offsets_ {};

    /** Each shard's drawable row groups by their index within the shard, shard by shard. */
    st::basic_vector<u32_t> drawable_groups_ {};

    /** @b [groups] the bytes a read of each drawable group takes of its shard, and of its tar. */
    st::basic_vector<byte_range_t> columns_ {}, members_ {};

    /** @b [groups+1] cumulative complete rows over @c drawable_groups_ , the
     *  weighted search table. */
    st::basic_vector<std::size_t> group_prefix_ {};
};

/** A callback told the first shard's path of every subset that ends. */
template <typename callback_type_>
concept a_subset_end_callback = std::is_nothrow_invocable_v<callback_type_&, sz::string_view_t>;

/** The epochs each subset of one dataset has used, and the subsets a draw may still take. A default
 *  one draws by rows and never ends. */
struct subset_epochs_t {

    /** Count the subsets of @p table that @p draw picks among, one of every shard by rows, each
     *  ending after @p epochs passes over its rows; zero caps none. */
    [[nodiscard]] static expected<subset_epochs_t> make(row_group_table_t const& table, subset_draw_t draw,
                                                        std::size_t epochs) noexcept;

    /** How a draw picks among the subsets. */
    [[nodiscard]] subset_draw_t draw() const noexcept { return draw_; }

    /** Whether a draw may go on: always with no cap, as in a default draw by rows, and otherwise
     *  while a subset has epochs left. */
    [[nodiscard]] bool live() const noexcept {
        if (epochs_ == 0) return true;
        for (std::size_t subset = 0; subset != rows_.size(); ++subset)
            if (live_(subset)) return true;
        return false;
    }

    /** Leave the ended subsets of @p table out of every later draw, unless all ended. */
    void retire(row_group_table_t const& table) noexcept;

    /** Count @p pairs drawn from the groups of @p pick , each subset's by the rows it holds there,
     *  and call @p ended for every subset that this ends. By rows, the one subset takes them all,
     *  so @p pick goes unread and its end is the dataset's. */
    template <a_subset_end_callback ended_type_>
    void charge(row_group_table_t const& table, row_group_pick_t const& pick, std::size_t pairs,
                ended_type_&& ended) noexcept {
        switch (draw_) {
        case subset_draw_t::by_rows_k: pairs_[0] += pairs; break;
        case subset_draw_t::by_square_root_k: {
            auto const rows_of = [&](u32_t group) noexcept {
                return table.group_prefix_[group + 1] - table.group_prefix_[group];
            };
            std::size_t pooled = 0, position = 0;
            for (u32_t const group : pick.drawn) pooled += rows_of(group);
            for (std::size_t subset = 0; subset != rows_.size(); ++subset) {
                std::size_t held = 0;
                for (; position != pick.drawn.size() && pick.drawn[position] < first_group_(table, subset + 1);
                     ++position)
                    held += rows_of(pick.drawn[position]);
                if (held == 0) continue;
                bool const was_live = live_(subset);
                pairs_[subset] += divide_round_up(pairs * held, pooled);
                if (was_live && !live_(subset)) ended(table.paths_[first_shards_[subset]].view());
            }
            break;
        }
        }
    }

  private:
    friend struct row_group_table_t;

    /** The first drawable group of @p subset , or for the subset past the last the group count. */
    [[nodiscard]] std::size_t first_group_(row_group_table_t const& table, std::size_t subset) const noexcept {
        return table.shard_offsets_[first_shards_[subset]];
    }

    /** Whether @p subset is uncapped or has passes left. */
    [[nodiscard]] bool live_(std::size_t subset) const noexcept {
        return epochs_ == 0 || pairs_[subset] < epochs_ * rows_[subset];
    }

    /** How a draw picks among the subsets, and the passes that end one. */
    subset_draw_t draw_ = subset_draw_t::by_rows_k;
    std::size_t epochs_ = 0;

    /** @b [subsets+1] first shards, @b [subsets] complete rows and @b [subsets] pairs drawn. */
    st::basic_vector<std::size_t> first_shards_ {}, rows_ {}, pairs_ {};

    /** @b [subsets+1] cumulative square roots of the live subsets' rows. */
    st::basic_vector<f64_t> prefix_ {};

    /** The groups and shards of the live subsets. */
    std::size_t live_groups_ = 0, live_shards_ = 0;
};

/** One Parquet shard's requested columns, decoded and owned on device. Move-only; the cuDF table
 *  (and any widened-offset columns) it owns free through RAII when the file is destroyed, so a file
 *  outlives the @ref make call that produced it for as long as its @c column views are read. A
 *  default-constructed / moved-from file is empty ( @c columns()==0 ). */
struct parquet_file_t {

    parquet_file_t() noexcept;
    parquet_file_t(parquet_file_t const&) = delete;
    parquet_file_t& operator=(parquet_file_t const&) = delete;
    parquet_file_t(parquet_file_t&&) noexcept;
    parquet_file_t& operator=(parquet_file_t&&) noexcept;
    ~parquet_file_t();

    /**
     *  @brief Decode @p columns of the Parquet shard at @p path into device memory on @p stream —
     *      cuDF reads only those columns' chunks over KvikIO / GDS and decodes on the GPU.
     *      @p storage is the configured storage session, proof the GDS path is set up.
     *
     *  @param[in] storage The configured storage session.
     *  @param[in] path The Parquet shard to read.
     *  @param[in] columns Column names to decode, in the order @c column indexes them.
     *  @param[in,out] stream The stream the decode is enqueued on.
     */
    [[nodiscard]] static expected<parquet_file_t> make(gpu_direct_storage_session_t const& storage,
                                                       sz::string_view_t path, sz::strings_view_t columns,
                                                       executor_stream_t& stream) noexcept;

    /** Decode @p columns of @b several shards at once into @b one concatenated file, the row draw's
     *  reservoir, whose rows follow the paths, then their groups, back to back. @p row_groups holds
     *  one ascending entry of row-group indices per path, and an empty tape reads every group. A
     *  shard may lack a column past the first @p required , a @c list<string> one, whose rows then
     *  hold no element of it. With @p media_place in the tar, the first column is each row's member
     *  of the tar beside its shard. */
    [[nodiscard]] static expected<parquet_file_t> make(gpu_direct_storage_session_t const& storage,
                                                       sz::strings_view_t paths, sz::strings_view_t columns,
                                                       tape_view<u32_t const> row_groups, executor_stream_t& stream,
                                                       std::size_t required = every_column_k,
                                                       media_place_t media_place = media_place_t::column_k) noexcept;

    /** Read only the shard's Parquet footer at @p path — its rows, and each row group's rows, bytes
     *  and complete rows — never touching the row groups' pages or the GPU. The first @p required
     *  of @p columns and any one of the next @p alternatives fill a complete row, and the rest are
     *  only counted. A shard holds all of @p uuid_columns or none: one that lacks some is refused,
     *  as is a column that is there as anything but @c fixed_size_binary[16] , both by name. */
    [[nodiscard]] static expected<shard_footer_t> read_footer(
        gpu_direct_storage_session_t const& storage, sz::string_view_t path,
        sz::strings_view_t columns = std::span<sz::string_view_t const> {}, std::size_t required = every_column_k,
        std::size_t alternatives = 0, sz::strings_view_t uuid_columns = std::span<sz::string_view_t const> {}) noexcept;

    /** Whether the shard at @p path holds @p column , a dotted path to a leaf; fails when its
     *  footer cannot be read. */
    [[nodiscard]] static expected<bool> holds_column(gpu_direct_storage_session_t const& storage,
                                                     sz::string_view_t path, sz::string_view_t column) noexcept;

    /** Rows decoded — the same across every column. */
    [[nodiscard]] std::size_t rows() const noexcept;

    /** How many columns were decoded. */
    [[nodiscard]] std::size_t columns() const noexcept;

    /** Column @p index 's leaf bytes: element → bytes. A flat @c string / @c list<uint8> column
     *  has one element per row (element @c i is row @c i ); a nested @c list<string> column lays
     *  every row's strings back to back, so it has more elements than rows — @ref groups maps
     *  rows to them. */
    [[nodiscard]] column_view_t column(std::size_t index) const noexcept;

    /** Column @p index 's row → element grouping: row @c r owns the leaf elements in
     *  @c [groups()[r], groups()[r+1]) . @b Empty for a flat column (row @c r @b is element @c r );
     *  @b [rows+1] for a nested @c list<string> column (multiple captions / negatives per row). All
     *  a consumer needs to see multi-positive / multi-negative structure and lay out segments. */
    [[nodiscard]] std::span<u64_t const> groups(std::size_t index) const noexcept;

  private:
    struct state_t; // The owned cuDF table plus its column views — defined in `dataset_shards.cpp`.
    explicit parquet_file_t(std::unique_ptr<state_t> state) noexcept;
    std::unique_ptr<state_t> state_;
};

/** One newline-delimited JSON shard's chosen field, decoded and owned on device — the JSONL
 *  sibling of @ref unum::uform::loaders::parquet_file_t , a @b separate type (no format punning).
 *  cuDF's line-JSON reader decodes each line's @p field into the same device
 *  @ref unum::uform::loaders::column_view_t shape, so a consumer reads it exactly like a Parquet
 *  column; only the decode entry and the @b absent footer differ. Holds a single field, not a
 *  column set. Move-only, RAII; a default / moved-from file is empty. */
struct jsonl_file_t {

    jsonl_file_t() noexcept;
    jsonl_file_t(jsonl_file_t const&) = delete;
    jsonl_file_t& operator=(jsonl_file_t const&) = delete;
    jsonl_file_t(jsonl_file_t&&) noexcept;
    jsonl_file_t& operator=(jsonl_file_t&&) noexcept;
    ~jsonl_file_t();

    /** Decode @p field of the JSONL shard at @p path — one JSON object per line — into device
     *  memory on @p stream over KvikIO / GDS. JSONL has no footer, so a shard is always
     *  decoded to learn its rows; @ref file_size_bytes is the cheap size the loader draws
     *  files by instead. */
    [[nodiscard]] static expected<jsonl_file_t> make(gpu_direct_storage_session_t const& storage,
                                                     sz::string_view_t path, sz::string_view_t field,
                                                     executor_stream_t& stream) noexcept;

    /** Concatenate several decoded shards' fields into one reservoir — the footerless coverage
     *  loop decodes one file at a time, then merges them here (a cuDF concatenate, one copy). */
    [[nodiscard]] static expected<jsonl_file_t> concat(std::span<jsonl_file_t const> parts,
                                                       executor_stream_t& stream) noexcept;

    /** Rows decoded — one per JSON line. */
    [[nodiscard]] std::size_t rows() const noexcept;

    /** The chosen field's leaf bytes and offsets — the same shape
     *  @ref unum::uform::loaders::parquet_file_t::column hands out, so the pack
     *  kernels are identical. */
    [[nodiscard]] column_view_t column() const noexcept;

    /** Row → element grouping when @p field is a JSON array of strings; empty for a scalar
     *  string field (row @c r @b is element @c r ). */
    [[nodiscard]] std::span<u64_t const> groups() const noexcept;

  private:
    struct state_t; // The owned cuDF column plus its flattened view — defined in `dataset_shards.cpp`.
    explicit jsonl_file_t(std::unique_ptr<state_t> state) noexcept;
    std::unique_ptr<state_t> state_;
};

/** Whether a CSV shard's row 0 names its columns, or every row is data and
 *  columns are positional. */
enum class csv_header_t : bool { positional_k, named_k };

/** One CSV shard's chosen column, decoded and owned on device — the CSV sibling of
 *  @ref unum::uform::loaders::parquet_file_t and @ref unum::uform::loaders::jsonl_file_t , a
 *  @b separate type (no format punning). cuDF's CSV reader decodes @p column into the same device
 *  @ref unum::uform::loaders::column_view_t shape, so a consumer reads it exactly like a Parquet
 *  column; only the decode entry (delimiter, header) and the @b absent footer differ. Holds a
 *  single column. Move-only, RAII; a default / moved-from file is empty. */
struct csv_file_t {

    csv_file_t() noexcept;
    csv_file_t(csv_file_t const&) = delete;
    csv_file_t& operator=(csv_file_t const&) = delete;
    csv_file_t(csv_file_t&&) noexcept;
    csv_file_t& operator=(csv_file_t&&) noexcept;
    ~csv_file_t();

    /** Decode @p column of the CSV shard at @p path into device memory on @p stream over KvikIO /
     *  GDS. @p delimiter is the field separator; @p header says whether row 0 names the columns,
     *  and when positional, @p column is a 0-based index string. CSV has no footer, so a shard is
     *  always decoded to learn its rows; @ref file_size_bytes is the loader's cheap weight. */
    [[nodiscard]] static expected<csv_file_t> make(gpu_direct_storage_session_t const& storage, sz::string_view_t path,
                                                   sz::string_view_t column, char delimiter, csv_header_t header,
                                                   executor_stream_t& stream) noexcept;

    /** Concatenate several decoded shards' columns into one reservoir — the footerless coverage
     *  loop decodes one file at a time, then merges them here (a cuDF concatenate, one copy). */
    [[nodiscard]] static expected<csv_file_t> concat(std::span<csv_file_t const> parts,
                                                     executor_stream_t& stream) noexcept;

    /** Rows decoded — one per CSV record. */
    [[nodiscard]] std::size_t rows() const noexcept;

    /** The chosen column's leaf bytes and offsets — the same shape
     *  @ref unum::uform::loaders::parquet_file_t::column hands out, so the pack
     *  kernels are identical. */
    [[nodiscard]] column_view_t column() const noexcept;

    /** Empty — a CSV column is a flat string, so row @c r @b is element @c r . */
    [[nodiscard]] std::span<u64_t const> groups() const noexcept;

  private:
    struct state_t; // The owned cuDF column plus its flattened view — defined in `dataset_shards.cpp`.
    explicit csv_file_t(std::unique_ptr<state_t> state) noexcept;
    std::unique_ptr<state_t> state_;
};

/** The byte size of @p path via POSIX @c stat — the cheap file-draw weight for the footerless
 *  formats (JSONL, CSV), which cannot know a row count without decoding. */
[[nodiscard]] expected<std::size_t> file_size_bytes(sz::string_view_t path) noexcept;

/** Expand a @c directory/pattern (or a plain path) into the sorted paths it matches, via POSIX
 *  @c opendir / @c readdir + @c fnmatch — no glob library to link — sorted so the shard order is
 *  deterministic across every rank. An empty match is a failure, not an empty list. */
[[nodiscard]] expected<st::basic_vector<sz::string_t>> expand_glob(sz::string_view_t path_or_glob) noexcept;

} // namespace unum::uform::loaders
