/**
 *  @file include/uform/loaders/paired_loader.cuh
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The Parquet paired loader: anchor texts and their positive, an image, clip, recording
 *      or another text read from the same rows, each pair one clique, so a single fill holds both
 *      halves and the relation between them, and optionally wrong captions and hard negatives.
 *
 *  Tied to a @b dataset like the single-modality loaders:
 *  @ref unum::uform::loaders::paired_loader_parquet_t::make reads the shard footers and the texts
 *  of one row group, and every @ref unum::uform::loaders::paired_loader_parquet_t::fill takes the
 *  caller's stream, rank and step. A fill opens at least two shards unless the dataset is one file,
 *  decodes the caption, positive and negative columns of the same rows into one reservoir, and
 *  draws rows by a keyed bijection over the pool. A row whose text positive is a list contributes
 *  one of its elements, drawn by a key of its own. A row's caption columns read as one list, which
 *  contributes as many captions as the columns hold per row on average, in a keyed random order
 *  while they fit their @ref unum::uform::loaders::caption_cells together, so every element of a
 *  row recurs across steps; its wrong captions follow the same way, except one that repeats a true
 *  caption. A row's negatives are a list too: strings for a text positive, and shard-local row
 *  indices into the positive column for media, whose row passes over when the fill drew no row
 *  group holding any of them.
 *
 *  Two columns of @c fixed_size_binary[16] name a row to every other clique: @c item is the entry
 *  it holds, and @c source the video or article that entry was cut from. Every shard of a dataset
 *  holds both or neither, and a row without them is named by its shard and position.
 *
 *  @section paired_layout One clique per pair or triplet
 *
 *  A batch of @c segments segments draws as many pairs as its cliques fit, each clique spending its
 *  positive, its captions and any negatives, and admits them whole in keyed order while their rows
 *  and segments fit: a text takes the first row with room, and a media positive or negative at most
 *  one row of its own band. Pair @c i 's segments are its positive, its true captions, its wrong
 *  ones and any negatives, all tagged clique @c i , the contiguous run the mixer routes whole,
 *  whose true captions attract the positive and each other, as one image's captions in several
 *  languages do; the segments past the admitted pairs PAD, and so does a clique whose positive
 *  decodes to nothing. Every segment spans at most one row. Inside the loaded batch the media
 *  positives take the leading rows, the media negatives the next, and the texts of every role the
 *  trailing rows they need, each in the first with room, so their offsets may descend and only a
 *  mix may read the batch. Every modality keeps the decode it already has:
 *  @ref unum::uform::loaders::decode_images , @ref unum::uform::loaders::decode_audios or
 *  @ref unum::uform::loaders::decode_videos , and texts @ref unum::uform::loaders::gather_tokens .
 */
#pragma once

#include <cmath>   // `std::ceil`, the pairs a batch's rows hold
#include <cstddef> // `std::size_t`

#include <concepts> // `std::same_as`
#include <limits>   // `std::numeric_limits` — a caption column read whole
#include <span>     // `std::span`

#include "uform/encoder/multimodal_batch.cuh" // `multimodal_batch_on_gpu_t`, `multimodal_batch_shape_t`
#include "uform/utilities/types.hpp"          // `expected`, `status_t`, `epoch_permutation`
#include "uform/loaders/audio_loader.cuh"     // `decode_audios`
#include "uform/loaders/dataset_shards.hpp"   // `parquet_file_t`, `expand_glob`, `column_view_t`
#include "uform/loaders/direct_storage.hpp"   // `gpu_direct_storage_session_t`
#include "uform/loaders/image_loader.cuh"     // `decode_images`, `nvjpeg_session_t`
#include "uform/loaders/tokens_loader.cuh"    // `gather_tokens`
#include "uform/loaders/video_loader.cuh"     // `decode_videos`, `nvdec_session_t`

namespace unum::uform::loaders {
using namespace unum::uform::utilities;
using namespace unum::uform::encoder;

/** The late-interaction side each role of a clique plays, from the mixture entry's @c query key. */
struct role_sides_t {
    late_interaction_side_t anchor = late_interaction_side_t::none_k;
    late_interaction_side_t positive_target = late_interaction_side_t::none_k;
    late_interaction_side_t negative_target = late_interaction_side_t::none_k;
};

/** Whose a caption column's texts are: its items' own, or labels many items share. */
enum class caption_texts_t : u32_t { owned_k, shared_k };

/** One caption column: every element of a row's list, or the one element its name picks. */
struct caption_column_t {
    static constexpr std::size_t every_element_k = (std::numeric_limits<std::size_t>::max)();

    /** The column's name in the shards. */
    sz::string_t name {};

    /** The only element a clique takes, or @c every_element_k . */
    std::size_t element = every_element_k;

    /** Labels many items share act inside their own cliques alone. */
    caption_texts_t texts = caption_texts_t::owned_k;
};

/** The cells a clique's true captions share: @c 1024 beside media, so wider rows hold more media,
 *  not more captions of each, and a whole batch row of @p columns beside a text. */
[[nodiscard]] constexpr std::size_t caption_cells(modality_t positive, std::size_t columns) noexcept {
    return positive == modality_t::text_k ? columns : fu::min_of<std::size_t>(columns, 1024u);
}

/** The room of one clique's true captions, whose first one is taken whole however long it is. */
struct caption_room_t {
    std::size_t budget = 0, taken = 0;

    /** Take a caption of @p cells cells, or tell that it does not fit beside the earlier ones. */
    [[nodiscard]] constexpr bool take(std::size_t cells) noexcept {
        if (taken != 0 && taken + cells > budget) return false;
        taken += cells;
        return true;
    }
};

/** A row's run of elements in a column: the first one and their count. */
struct elements_t {
    u64_t first = 0, count = 0;
};

/** What tells a row's elements of a column. */
template <typename elements_in_type_>
concept a_row_of_texts = requires(elements_in_type_& elements_in, std::size_t column) {
    { elements_in(column) } noexcept -> std::same_as<elements_t>;
};

/** What tells whether an element of a column is empty. */
template <typename is_empty_type_>
concept an_empty_text_test = requires(is_empty_type_& is_empty, u64_t element, std::size_t column) {
    { is_empty(element, column) } noexcept -> std::same_as<bool>;
};

/** What takes a text by its element and column. */
template <typename visit_type_>
concept a_text_visitor = requires(visit_type_& visit, u64_t element, std::size_t column) {
    { visit(element, column) } noexcept -> std::same_as<void>;
};

/** Visit a row's nonempty texts of the columns [ @p begin , @p end ) as one list, in an order that
 *  @p key alone picks, so a text's chance never hangs on its neighbours. @p elements_in tells the
 *  row's elements of a column. */
template <a_row_of_texts elements_in_type_, an_empty_text_test is_empty_type_, a_text_visitor visit_type_>
void visit_texts(std::size_t begin, std::size_t end, u64_t key, elements_in_type_&& elements_in,
                 is_empty_type_&& is_empty, visit_type_&& visit) noexcept {
    std::size_t count = 0;
    for (std::size_t column = begin; column != end; ++column) count += elements_in(column).count;
    splitmix64_hash_t const hash {};
    for (std::size_t step = 0, last = 0; step != count; ++step) {
        // Hashes under one key never tie, so the least one past the last names the next text.
        std::size_t position = count, column = begin;
        for (std::size_t text = 0; text != count; ++text)
            if ((step == 0 || hash(key, text) > last) && (position == count || hash(key, text) < hash(key, position)))
                position = text;
        last = hash(key, position);
        elements_t held = elements_in(column);
        for (; position >= held.count; held = elements_in(++column)) position -= held.count;
        if (!is_empty(held.first + position, column)) visit(held.first + position, column);
    }
}

/** The columns a paired loader reads — a different config is a different loader. */
struct paired_loader_parquet_config_t {

    /** The caption columns, each a string or a list of strings, a name ending in @c [k] taking
     *  element @c k alone. A row may lack some of them, and a shard a list one. */
    std::span<sz::string_t const> positive_anchor {};

    /** The wrong-caption columns, named the same way; empty for none. */
    std::span<sz::string_t const> negative_anchor {};

    /** The ones among both whose texts are labels many items share. */
    std::span<sz::string_t const> shared {};

    /** The positive column: the encoded blob, the @c {bytes,path} struct whose @c bytes leaf holds
     *  it, or for a text pair a string or a list of strings. */
    sz::string_view_t positive_target = sz::string_view_t {"image", 5};

    /** The hard-negative column, empty for none: a list of strings for a text pair, and a list of
     *  shard-local rows of the positive column for media. A row whose list holds none that can be
     *  read makes a clique without negatives. */
    sz::string_view_t negative_target {};

    /** The bytes every anchor starts with, and every positive and negative text. */
    sz::string_view_t anchor_prefix {}, target_prefix {};

    /** The late-interaction side of each role; all @c none_k when the entry names no @c query . */
    role_sides_t sides {};
};

/** What decodes a role's drawn media into the rows @c [row_begin,row_end) of a loaded batch, with
 *  each item's shape, offset, length and modality. */
template <typename decode_type_>
concept a_media_decoder = requires(decode_type_& decode, multimodal_batch_on_gpu_t& loaded, std::size_t row,
                                   column_view_t tape, u64r1_view_t drawn, u32r1_view_t placed,
                                   nk::tensor_span<u16_t, 2> shapes, u32r1_span_t table, modality_span_t modalities) {
    {
        decode(loaded, row, row, tape, drawn, placed, placed, shapes, table, table, modalities)
    } noexcept -> std::same_as<expected_t>;
};

/** Row @p row 's elements of a list column with @p groups , or the row itself of a flat one. */
[[nodiscard]] inline elements_t elements_of_(std::span<u64_t const> groups, u64_t row) noexcept {
    if (groups.empty()) return {row, 1u};
    return {groups[row], groups[row + 1] - groups[row]};
}

/** The caption columns of the rows read, as one list of texts on the host: each text's bounds, the
 *  bytes, and @b [columns,rows+1] the first element of every row. */
struct caption_table_t_ {
    st::basic_vector<u64_t> offsets {}, first_elements {};
    st::basic_vector<char> bytes {};
    std::size_t rows = 0;

    [[nodiscard]] sz::string_view_t text(u64_t element) const noexcept {
        return {bytes.data() + offsets[element], static_cast<std::size_t>(offsets[element + 1] - offsets[element])};
    }

    [[nodiscard]] std::span<u64_t const> groups(std::size_t column) const noexcept {
        return std::span<u64_t const> {first_elements}.subspan(column * (rows + 1), rows + 1);
    }
};

/** The rows read, their texts and names on the host. Groups are empty for a column of one element
 *  a row, and a media negative is a shard-local row of the positive column. */
struct pair_pool_t_ {
    std::size_t rows = 0;

    /** @b [groups+1] each read row group's first row of the pool, and the rows drawn before it. */
    st::basic_vector<std::size_t> read_bases {}, drawn_bases {};
    caption_table_t_ captions {};
    st::basic_vector<u64_t> positive_offsets {}, positive_groups {}, negative_offsets {}, negative_groups {};
    st::basic_vector<i32_t> negative_rows {};
    st::basic_vector<uuid128_t> items {}, sources {};

    /** @b [rows] the cells each row's media may fill, which a media negative names by its row as
     *  well; empty where the shards store no sizes, and every row takes its modality's cells. */
    st::basic_vector<u32_t> positive_cells {};
};

/** The stored sizes of the rows read, on the host: widths, heights and frames, or the seconds of
 *  recordings. */
struct pair_sizes_t_ {
    st::basic_vector<i32_t> counts[3] {};
    st::basic_vector<f64_t> seconds {};
};

/** The captions a clique takes: all of them, and how many of the leading ones are true. */
struct caption_counts_t_ {
    std::size_t all = 0, accurate = 0;
};

/** A caption a clique takes, by its element and its column. */
struct taken_caption_t_ {
    u64_t element = 0;
    std::size_t column = 0;
};

/** What a fill was asked for: @c pairs drawn for each batch, and the most captions and negatives
 *  they hold. */
struct pair_request_t_ {
    std::size_t batches = 0, pairs = 0, captions = 0, negatives = 0, rows = 0, columns = 0, segments = 0;
    fill_key_t key {};

    /** A batch's segment table holds the positives, then the negatives, then the captions. */
    [[nodiscard]] std::size_t negatives_begin() const noexcept { return pairs + 1; }
    [[nodiscard]] std::size_t captions_begin() const noexcept { return negatives_begin() + negatives + 1; }
    [[nodiscard]] std::size_t table_rows() const noexcept { return captions_begin() + captions + 1; }
};

/** The pairs drawn, in keyed order. Each pair's captions sit in a row of their own, the true ones
 *  first, and so do its negatives, with the counts beside. */
struct drawn_pairs_t_ {
    st::basic_vector<u64_t> positives {}, negatives {}, captions {};
    st::basic_vector<caption_counts_t_> caption_counts {};
    st::basic_vector<std::size_t> negative_counts {};
    st::basic_vector<segment_identity_t> positive_identities {}, caption_identities {}, negative_identities {};
    st::basic_vector<taken_caption_t_> taken {};
};

/** The pairs each batch admits, and where their texts land. */
struct admitted_pairs_t_ {
    st::basic_vector<u64_t> captions {}, negatives {};
    st::basic_vector<segment_identity_t> caption_identities {}, negative_identities {};

    /** @b [batches,4,pairs+1] each pair's first segment, first caption, first wrong caption and
     *  first negative. */
    st::basic_vector<u32_t> starts {};

    /** @b [batches,2,table_rows] a text's position from the first text row, and its length. */
    st::basic_vector<u32_t> placements {};

    /** @b [batches] the admitted pairs, and the rows their texts take. */
    st::basic_vector<std::size_t> pairs {}, text_rows {};

    /** @b [batches] the rows the media positives take, ahead of the media negatives' rows. */
    st::basic_vector<std::size_t> positive_rows {};

    /** The free cells of each text row of one batch. */
    st::basic_vector<u32_t> room {};
};

/** The columns a fill read, and its drawn tables, on the device. */
struct pair_columns_on_gpu_t_;
struct pair_tables_on_gpu_t_;

/**
 *  @brief The loader object: dataset-scoped, rank-agnostic, one media modality per dataset.
 *
 *  @warning Holds one dataset's shard footers; keep one per input dataset.
 *      @ref unum::uform::loaders::paired_loader_parquet_t::fill draws into the loader's own pick
 *      storage, so one GPU rank fills at a time.
 */
struct paired_loader_parquet_t {

    /**
     *  @brief Index the shards' footers, place one row group's cliques to measure them, and resolve
     *      the media column to its blob leaf.
     *  @param[in,out] session GPU Direct Storage session for IO.
     *  @param[in] path_or_glob Dataset's Parquet paths or a GLOB pattern for all the files.
     *  @param[in] seed The training-run specific order-affecting seed.
     *  @param[in,out] pool The run's CPU-decode worker pool, used for the host decodes.
     *  @param[in] config The caption, positive and negative columns and the text prefixes.
     *  @param[in] modality The positive's modality: @c image_k , @c audio_k , @c video_k or
     *      @c text_k .
     *  @param[in] shape The run's batch shape, whose slice of @p modality is the decode's geometry.
     *  @param[in,out] stream The stream the measured row group decodes on.
     */
    [[nodiscard]] static expected<paired_loader_parquet_t> make(gpu_direct_storage_session_t& session,
                                                                sz::string_view_t path_or_glob, u64_t seed,
                                                                fu_pool_t pool, paired_loader_parquet_config_t config,
                                                                modality_t modality,
                                                                multimodal_batch_shape_t const& shape,
                                                                executor_stream_t& stream) noexcept;

    /**
     *  @brief Fill @p batches with caption-image pairs on one GPU rank.
     *  @param[in,out] gpu_stream The stream the decode, the packing and the pairing run on.
     *  @param[in,out] decoder This GPU's nvJPEG session.
     *  @param[in] key The draw, and this GPU's stripe of its rows.
     *  @param[in] weights How often the draw picks each subset of @ref table .
     *  @param[out] batches The batches whose segment table, cliques, tokens and
     *      images get populated.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k The loader's media are not images.
     */
    [[nodiscard]] expected_t fill(executor_stream_t& gpu_stream, nvjpeg_session_t& decoder, fill_key_t const& key,
                                  subset_weights_t const& weights,
                                  std::span<multimodal_batch_on_gpu_t> batches) noexcept;

    /**
     *  @brief Fill @p batches with caption-clip pairs on one GPU rank.
     *  @param[in,out] gpu_stream The stream the decode, the packing and the pairing run on.
     *  @param[in,out] decoder This GPU's NVDEC session.
     *  @param[in] key The draw, and this GPU's stripe of its rows.
     *  @param[in] weights How often the draw picks each subset of @ref table .
     *  @param[out] batches The batches whose segment table, cliques, tokens and
     *      videos get populated.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k The loader's media are not videos.
     */
    [[nodiscard]] expected_t fill(executor_stream_t& gpu_stream, nvdec_session_t& decoder, fill_key_t const& key,
                                  subset_weights_t const& weights,
                                  std::span<multimodal_batch_on_gpu_t> batches) noexcept;

    /**
     *  @brief Fill @p batches with caption-recording or text-text pairs on one GPU rank.
     *  @param[in,out] gpu_stream The stream the decode, the packing and the pairing run on.
     *  @param[in] key The draw, and this GPU's stripe of its rows.
     *  @param[in] weights How often the draw picks each subset of @ref table .
     *  @param[out] batches The batches whose segment table, cliques, tokens and audio
     *      samples get populated.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k The loader's positives are images or videos.
     */
    [[nodiscard]] expected_t fill(executor_stream_t& gpu_stream, fill_key_t const& key, subset_weights_t const& weights,
                                  std::span<multimodal_batch_on_gpu_t> batches) noexcept;

    /** The modality of the loader's positives. */
    [[nodiscard]] modality_t modality() const noexcept { return modality_; }

    /** The device bytes a fill's reservoir can take outside the arena. */
    [[nodiscard]] reservoir_bound_t const& reservoir() const noexcept { return reservoir_; }

    /** The pairs one batch row of @p columns admits, on average. */
    [[nodiscard]] f64_t pairs_per_row(std::size_t columns) const noexcept {
        return static_cast<f64_t>(columns) / clique_cells_;
    }

    /** The pairs a fill draws for a batch of @p rows rows, @p segments segments and @p columns . */
    [[nodiscard]] std::size_t batch_pairs(std::size_t rows, std::size_t segments, std::size_t columns) const noexcept {
        std::size_t const row_pairs = static_cast<std::size_t>(
            std::ceil(static_cast<f64_t>(rows) * pairs_per_row(columns)));
        return fu::min_of(segments / clique_segments(), row_pairs);
    }

    /** The share of a clique's true captions that one draw of it lays, by the mean clique. */
    [[nodiscard]] f64_t shown_share() const noexcept { return shown_share_; }

    /** The rows holding a positive and a caption across the shards, the ones a fill draws. */
    [[nodiscard]] std::size_t rows() const noexcept { return table_.rows(); }

    /** The shards' row groups, which the caps of a run count against. */
    [[nodiscard]] row_group_table_t const& table() const noexcept { return table_; }

    /** The most true captions a clique takes: its columns' mean list lengths, summed. */
    [[nodiscard]] std::size_t captions_per_clique() const noexcept { return captions_per_clique_; }

    /** The most segments one clique spends: its positive, its captions, true and wrong,
     *  and its negatives. */
    [[nodiscard]] std::size_t clique_segments() const noexcept {
        return 1u + captions_per_clique_ + negative_anchors_per_clique_ + negative_targets_per_clique_;
    }

  private:

    /** Read the texts of the row groups picked last into @p sample : the column @p positive of a
     *  text pair, its negatives and the captions. */
    [[nodiscard]] expected_t land_sample_(sz::string_view_t positive, pair_pool_t_& sample,
                                          executor_stream_t& stream) const noexcept;

    /** Queue the landing of the size columns of @p file , which start at column @p first , into
     *  @p sizes , after refusing one that holds no single number for each of the @p rows . */
    [[nodiscard]] expected_t land_sizes_(parquet_file_t const& file, std::size_t first, std::size_t rows,
                                         pair_sizes_t_& sizes, executor_stream_t& stream) const noexcept;

    /** Fill the cells every row of @p pool may take in rows of @p columns from its landed
     *  @p sizes , or leave them empty where the shards store none. */
    [[nodiscard]] expected_t size_cells_(pair_sizes_t_ const& sizes, u32_t columns, pair_pool_t_& pool) const noexcept;

    /** The cells of batch rows of @p columns that a clique of @p sample takes on average, the ones
     *  no text fits counted in: every row of it makes a clique once, keyed by @p seed , as a fill
     *  does. Zero when none can. */
    [[nodiscard]] expected<f64_t> pack_sample_(pair_pool_t_ const& sample, std::size_t columns,
                                               u64_t seed) const noexcept;

    /** The captions a clique of @p row takes in the order @p key picks, into @p taken : the true
     *  ones that share the budget, then the wrong ones that repeat none of the row's true ones. */
    [[nodiscard]] caption_counts_t_ take_captions_(caption_table_t_ const& captions, u64_t row, u64_t key,
                                                   std::size_t columns,
                                                   std::span<taken_caption_t_> taken) const noexcept;

    /** A drawable shard's row-group starts, its row count at the back. */
    [[nodiscard]] std::span<std::size_t const> starts_of_(std::size_t shard) const noexcept {
        return std::span<std::size_t const> {group_starts_}.subspan(shard_starts_[shard],
                                                                    shard_starts_[shard + 1] - shard_starts_[shard]);
    }

    /** Read the rows @p request draws from, their texts and names into @p pool . */
    [[nodiscard]] expected<pair_columns_on_gpu_t_> read_pool_(pair_request_t_ const& request,
                                                              subset_weights_t const& weights, pair_pool_t_& pool,
                                                              executor_stream_t& stream) noexcept;

    /** Draw every pair of @p request from @p pool . */
    [[nodiscard]] expected_t draw_pairs_(pair_request_t_ const& request, pair_pool_t_ const& pool,
                                         drawn_pairs_t_& drawn) const noexcept;

    /** Admit into each batch the keyed prefix of its pairs that fits, each text in the first row
     *  with room. */
    [[nodiscard]] expected_t admit_pairs_(pair_request_t_ const& request, pair_pool_t_ const& pool,
                                          drawn_pairs_t_ const& drawn, admitted_pairs_t_& admitted) const noexcept;

    /** Upload the drawn and admitted tables and the text prefixes. */
    [[nodiscard]] expected<pair_tables_on_gpu_t_> upload_tables_(pair_request_t_ const& request,
                                                                 drawn_pairs_t_ const& drawn,
                                                                 admitted_pairs_t_ const& admitted,
                                                                 executor_stream_t& stream) const noexcept;

    /** Decode the media of batch @p batch through @p decode , pack its texts, and pair its
     *  segments. */
    template <a_media_decoder decode_type_>
    [[nodiscard]] expected_t pack_batch_(std::size_t batch, pair_request_t_ const& request, pair_pool_t_ const& pool,
                                         pair_columns_on_gpu_t_ const& read, drawn_pairs_t_ const& drawn,
                                         admitted_pairs_t_ const& admitted, pair_tables_on_gpu_t_& tables,
                                         multimodal_batch_on_gpu_t& loaded, decode_type_&& decode,
                                         executor_stream_t& stream) const noexcept;

    /** Read and draw the pairs, decode the positives and negatives through @p decode , pack the
     *  texts, and pair the segments. */
    template <a_media_decoder decode_type_>
    [[nodiscard]] expected_t fill_(executor_stream_t& gpu_stream, fill_key_t const& key,
                                   subset_weights_t const& weights, std::span<multimodal_batch_on_gpu_t> batches,
                                   decode_type_&& decode) noexcept;

    /** The configured KvikIO / GDS storage session the reader needs, owned by the composition
     *  root. */
    gpu_direct_storage_session_t* storage_ = nullptr;

    /** The run's CPU-decode worker pool, owned by the composition root and never spawned here. */
    fu_pool_t pool_ = nullptr;

    /** The caption columns, the @c positive_anchor_columns_ true ones first and then
     *  the wrong ones. */
    st::basic_vector<caption_column_t> caption_columns_ {};
    std::size_t positive_anchor_columns_ = 0;

    /** The positive column resolved to its blob leaf, and the negative column, empty for none. */
    sz::string_t positive_ {}, negative_ {};

    /** The bytes every anchor starts with, and every positive and negative text. */
    sz::string_t anchor_prefix_ {}, target_prefix_ {};

    /** The late-interaction side each role's segments hold. */
    role_sides_t sides_ {};

    /** How every shard names its rows: by its @c item and @c source columns, or by place. */
    row_naming_t row_naming_ = row_naming_t::by_place_k;

    /** The columns every shard stores its rows' sizes in, none where the shards store no sizes. */
    std::span<sz::string_view_t const> size_columns_ {};

    /** The shards' row groups holding a positive and a caption, and each fill's pick of them. */
    row_group_table_t table_ {};
    row_group_pick_t pick_ {};

    /** Per drawable shard, each row group's first shard-local row and then the shard's rows, which
     *  place a drawn group's rows and a media negative's row. */
    st::basic_vector<std::size_t> group_starts_ {};

    /** @b [shards+1] each drawable shard's first entry in @c group_starts_ . */
    st::basic_vector<std::size_t> shard_starts_ {};

    /** @b [shards] the UUID each drawable shard's path hashes to, from which a row without an item
     *  counts, so every entry that reads one shard names its rows alike. */
    st::basic_vector<uuid128_t> shard_uuids_ {};

    /** The device bytes a fill's reservoir can take, from the footers. */
    reservoir_bound_t reservoir_ {};

    /** The most true captions, wrong captions and negatives a clique takes. */
    std::size_t captions_per_clique_ = 0, negative_anchors_per_clique_ = 0, negative_targets_per_clique_ = 0;

    /** The batch cells an admitted clique takes, its share of the ones left empty included. */
    f64_t clique_cells_ = 1.0;

    /** The share of a mean clique's true captions that fit their room. */
    f64_t shown_share_ = 1.0;

    /** The modality of the positive column. */
    modality_t modality_ = modality_t::image_k;

    /** The run's batch geometry, read for the slice of @c modality_ . */
    multimodal_batch_shape_t shape_ {};

    /** The last fill's host tables, refilled in place, so a fill no larger allocates none. */
    pair_pool_t_ read_ {};
    drawn_pairs_t_ drawn_ {};
    admitted_pairs_t_ admitted_ {};
};

} // namespace unum::uform::loaders
