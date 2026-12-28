/**
 *  @file include/uform/loaders/paired_loader.cuh
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The Parquet paired loader: anchor texts and their positive, an image, clip, recording
 *      or another text read from the same rows, each pair one clique, so a single fill holds both
 *      halves and the relation between them, and optionally wrong captions and hard negatives.
 *
 *  Tied to a @b dataset like the single-modality loaders:
 *  @ref unum::uform::loaders::paired_loader_parquet_t::make reads only the shard footers, and
 *  every @ref unum::uform::loaders::paired_loader_parquet_t::fill takes the caller's stream,
 *  rank and step. A fill opens at least two shards unless the dataset is one file, decodes the
 *  caption, positive and negative columns of the same rows into one reservoir, and draws rows by
 *  a keyed bijection over the pool. A row whose text positive is a list contributes one of its
 *  elements, drawn by a key of its own. A row's caption columns read as one list, which
 *  contributes as many captions as the columns hold per row on average, from a keyed first one on
 *  while they fit one batch row together, so every element of a row recurs across steps; its
 *  wrong captions follow the same way, except one that repeats a true caption. A row's negatives
 *  are a list too: strings for a text positive, and shard-local row indices into the positive
 *  column for media, whose row passes over when the fill drew no row group holding any of them.
 *
 *  Two columns of @c fixed_size_binary[16] name a row to every other clique: @c item is the entry
 *  it holds, and @c source the video or article that entry was cut from. Every shard of a dataset
 *  holds both or neither, and a row without them is named by its shard and position.
 *
 *  @section paired_layout One clique per pair or triplet
 *
 *  A batch of @c segments segments draws as many pairs as its cliques fit, each clique spending its
 *  positive, its captions and any negatives, and admits them whole in keyed order while their rows
 *  and segments fit: captions pack back to back, and a media positive or negative takes at most one
 *  row. Pair @c i 's segments are its positive, its true captions, its wrong ones and any
 *  negatives, all tagged clique @c i , the contiguous run the mixer routes whole, whose true
 *  captions attract the positive and each other, as one image's captions in several languages do;
 *  the segments past the admitted pairs PAD, and so does a clique whose positive decodes to
 *  nothing. Every segment spans at most one row. Inside the loaded batch the positives take the
 *  leading rows, the negatives the next, and the anchors the trailing rows they need, each through
 *  the decode its modality already has:
 *  @ref unum::uform::loaders::decode_images , @ref unum::uform::loaders::decode_audios or
 *  @ref unum::uform::loaders::decode_videos , and @ref unum::uform::loaders::pack_tokens for text.
 */
#pragma once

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
#include "uform/loaders/tokens_loader.cuh"    // `pack_tokens`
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
                                   column_view_t tape, u64r1_view_t drawn, nk::tensor_span<u16_t, 2> shapes,
                                   u32r1_span_t table, modality_span_t modalities) {
    { decode(loaded, row, row, tape, drawn, shapes, table, table, modalities) } noexcept -> std::same_as<expected_t>;
};

/**
 *  @brief The loader object: dataset-scoped, rank-agnostic, one media modality per dataset.
 *
 *  @warning Holds one dataset's shard footers; keep one per input dataset.
 *      @ref unum::uform::loaders::paired_loader_parquet_t::fill draws into the loader's own pick
 *      storage, so one GPU rank fills at a time.
 */
struct paired_loader_parquet_t {

    /**
     *  @brief Index the shards' footers and resolve the media column to its blob leaf.
     *  @param[in,out] session GPU Direct Storage session for IO.
     *  @param[in] path_or_glob Dataset's Parquet paths or a GLOB pattern for all the files.
     *  @param[in] seed The training-run specific order-affecting seed.
     *  @param[in,out] pool The run's CPU-decode worker pool, used for the host decodes.
     *  @param[in] config The caption, positive and negative columns and the text prefixes.
     *  @param[in] modality The positive's modality: @c image_k , @c audio_k , @c video_k or
     *      @c text_k .
     *  @param[in] shape The run's batch shape, whose slice of @p modality is the decode's geometry.
     */
    [[nodiscard]] static expected<paired_loader_parquet_t> make(gpu_direct_storage_session_t& session,
                                                                sz::string_view_t path_or_glob, u64_t seed,
                                                                fu_pool_t pool, paired_loader_parquet_config_t config,
                                                                modality_t modality,
                                                                multimodal_batch_shape_t const& shape) noexcept;

    /**
     *  @brief Fill @p batches with caption-image pairs on one GPU rank.
     *  @param[in,out] gpu_stream The stream the decode, the packing and the pairing run on.
     *  @param[in,out] decoder This GPU's nvJPEG session.
     *  @param[in] gpu_rank Ensures different GPUs draw different rows from the same dataset.
     *  @param[in] ranks The ranks sharing one pool by stride, or one for a rank's own draw.
     *  @param[in] training_step Ensures subsequent steps sample different data.
     *  @param[out] batches The batches whose segment table, cliques, tokens and
     *      images get populated.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k The loader's media are not images.
     */
    [[nodiscard]] expected_t fill(executor_stream_t& gpu_stream, nvjpeg_session_t& decoder, u32_t gpu_rank, u32_t ranks,
                                  u32_t training_step, std::span<multimodal_batch_on_gpu_t> batches) noexcept;

    /**
     *  @brief Fill @p batches with caption-clip pairs on one GPU rank.
     *  @param[in,out] gpu_stream The stream the decode, the packing and the pairing run on.
     *  @param[in,out] decoder This GPU's NVDEC session.
     *  @param[in] gpu_rank Ensures different GPUs draw different rows from the same dataset.
     *  @param[in] ranks The ranks sharing one pool by stride, or one for a rank's own draw.
     *  @param[in] training_step Ensures subsequent steps sample different data.
     *  @param[out] batches The batches whose segment table, cliques, tokens and
     *      videos get populated.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k The loader's media are not videos.
     */
    [[nodiscard]] expected_t fill(executor_stream_t& gpu_stream, nvdec_session_t& decoder, u32_t gpu_rank, u32_t ranks,
                                  u32_t training_step, std::span<multimodal_batch_on_gpu_t> batches) noexcept;

    /**
     *  @brief Fill @p batches with caption-recording or text-text pairs on one GPU rank.
     *  @param[in,out] gpu_stream The stream the decode, the packing and the pairing run on.
     *  @param[in] gpu_rank Ensures different GPUs draw different rows from the same dataset.
     *  @param[in] ranks The ranks sharing one pool by stride, or one for a rank's own draw.
     *  @param[in] training_step Ensures subsequent steps sample different data.
     *  @param[out] batches The batches whose segment table, cliques, tokens and audio
     *      samples get populated.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k The loader's positives are images or videos.
     */
    [[nodiscard]] expected_t fill(executor_stream_t& gpu_stream, u32_t gpu_rank, u32_t ranks, u32_t training_step,
                                  std::span<multimodal_batch_on_gpu_t> batches) noexcept;

    /** The modality of the loader's positives. */
    [[nodiscard]] modality_t modality() const noexcept { return modality_; }

    /** The device bytes a fill's reservoir can take outside the arena. */
    [[nodiscard]] reservoir_bound_t reservoir() const noexcept { return reservoir_; }

    /** The pairs one batch row of @p columns holds, which bounds a fill's draws and the reservoir
     *  charged for them, from the footers' mean texts at the run's row width. */
    [[nodiscard]] f64_t pairs_per_row(std::size_t columns) const noexcept {
        return static_cast<f64_t>(columns) / clique_cells_;
    }

    /** The rows holding a positive and a caption across the shards, the ones a fill draws. */
    [[nodiscard]] std::size_t rows() const noexcept { return groups_.rows(); }

    /** The most true captions a clique takes: its columns' mean list lengths, summed. */
    [[nodiscard]] std::size_t captions_per_clique() const noexcept { return captions_per_clique_; }

    /** The most segments one clique spends: its positive, its captions, true and wrong,
     *  and its negatives. */
    [[nodiscard]] std::size_t clique_segments() const noexcept {
        return 1u + captions_per_clique_ + negative_anchors_per_clique_ + negative_targets_per_clique_;
    }

  private:

    /** Read and draw the pairs, decode the positives and negatives through @p decode , pack the
     *  anchors, and pair the segments. */
    template <a_media_decoder decode_type_>
    [[nodiscard]] expected_t fill_(executor_stream_t& gpu_stream, u32_t gpu_rank, u32_t ranks, u32_t training_step,
                                   std::span<multimodal_batch_on_gpu_t> batches, decode_type_&& decode) noexcept;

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

    /** The run seed keying the file, row and caption draws. */
    u64_t seed_ = 0;

    /** The shards' row groups holding a positive and a caption, and each fill's pick of them. */
    row_group_draw_t groups_ {};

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

    /** The mean row space of a clique, in cells, from the footers. */
    f64_t clique_cells_ = 1.0;

    /** The modality of the positive column. */
    modality_t modality_ = modality_t::image_k;

    /** The run's batch geometry, read for the slice of @c modality_ . */
    multimodal_batch_shape_t shape_ {};
};

} // namespace unum::uform::loaders
