/**
 *  @file include/uform/train/datasets.hpp
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief Real data for a run: @ref unum::uform::train::mixture_t , the weighted datasets a mixture
 *      JSON in @c scripts/mixtures names, and @ref unum::uform::train::dataset_source_t , the batch
 *      source that loads them through the loaders and the mixer.
 *
 *  Linked into the @c uform_base binary alone, since the C library links neither the
 *  loaders nor cuDF.
 *
 *  @section datasets_mixture A mixture is all text or all pairs
 *
 *  A text entry names its document column in @c text ; its shards are Parquet, JSONL, CSV with a
 *  header row, or @c .txt files of one document per line, whose only column is @c 0 . A paired
 *  entry names its anchor text column in @c positive_anchor and its positive in
 *  @c positive_target : another text, or media also named in @c media , the column's name telling
 *  the modality. A paired entry may name hard negatives in @c negative_target , wrong captions in
 *  @c negative_anchor , and text prefixes in @c anchor_prefix and @c target_prefix . Both caption
 *  keys take one column or a list of them, and @c "captions[0]" takes one element of a list
 *  column; the ones @c shared repeats hold labels many items share, which act inside their own
 *  cliques alone. Each GPU draws one entry by weight per batch and packs its next @c
 *  batches_per_fill batches in one fill, refilling on its own steps of that period, so the mixer's
 *  world-wide shuffle sees datasets rotate a few GPUs at a time. A run shows every row of an entry
 *  over Parquet shards at most @c epochs times on average, by the entry's own @c epochs or the
 *  document's, 3 where neither names them; @ref unum::uform::train::mixture_sampler_t spreads a
 *  capped entry over the whole run. Pairs route as cliques, so one mixture never mixes them with
 *  plain text, whose segments route alone.
 *
 *  A text or paired entry of several languages over Parquet shards may set @c balance to
 *  @c square_root : a fill then draws a subset of its shards, @c lao for @c lao-00000.parquet , by
 *  the square root of the subset's rows, and a row group of that subset by rows. Its @c epochs then
 *  cap each subset, and what a capped one leaves goes to the entry's other subsets.
 *
 *  A choices entry names its columns in a @c choices object: the text @c state an answer
 *  follows, the legal @c choices bytes, their @c targets probabilities, and the @c group of each
 *  question, which the calibration pass reads and training does not. Its segments route alone,
 *  beside plain text.
 */
#pragma once

#include <span>    // `std::span` — the sampler's view of the entries
#include <variant> // `std::variant` — one loader per entry, of the entry's kind

#include "uform/loaders/choices_loader.cuh" // `choices_loader_parquet_t`
#include "uform/loaders/direct_storage.hpp" // `gpu_direct_storage_session_t`
#include "uform/loaders/paired_loader.cuh"  // `paired_loader_parquet_t`, `nvjpeg_session_t`, `nvdec_session_t`
#include "uform/loaders/tokens_loader.cuh"  // the Parquet, JSONL and CSV tokens loaders
#include "uform/train/trainer.hpp"          // `batch_source_t`, `trainer_t`

namespace unum::uform::train {
using encoder::modality_t;
using encoder::multimodal_batch_mixer_t;
using encoder::multimodal_batch_on_gpu_t;
using encoder::multimodal_batch_shape_t;
using encoder::segment_role_t;

/** How a source picks the entry a batch draws from. */
enum class entry_draw_t : bool {
    by_weight_k, // keyed by the mixture's weights, a pool of rows per GPU: training
    by_gpu_k,    // each GPU always takes the entry of its index, pairs split by stride: held-out scoring
};

/** The steps one fill serves, and where in them each GPU of the domain starts. */
struct fill_period_t {

    /** The batches one fill packs, one per step. */
    u32_t steps = 1;

    /** The GPUs that spread their refills over the period. */
    u32_t domain_gpus = 1;

    /** The batch of its fill that GPU @p gpu_index trains at @p step . */
    [[nodiscard]] constexpr u32_t batch(u32_t gpu_index, data_step_t step) const noexcept {
        return static_cast<u32_t>((u64_t {step.ordinal} + u64_t {gpu_index} * steps / domain_gpus) % steps);
    }

    /** The step whose key drew that fill; the first fill of a run is drawn at step 0. */
    [[nodiscard]] constexpr data_step_t drawn_at(u32_t gpu_index, data_step_t step) const noexcept {
        return {step.ordinal - fu::min_of(batch(gpu_index, step), step.ordinal)};
    }
};

/** A text entry's document column, and the format of the shards it is read from. */
struct text_columns_t {
    sz::string_t text {};
    loaders::shard_format_t format = loaders::shard_format_t::unknown_k;
};

/** A choices entry's columns. */
struct choices_columns_t {
    sz::string_t state {}, choices {}, targets {}, group {};
};

/** A pair's columns and the bytes its texts start with. */
struct paired_columns_t {

    /** The caption columns and the wrong-caption ones, a name ending in @c [k] to take element @c k
     *  alone, and the ones among both whose texts are labels many items share. */
    st::basic_vector<sz::string_t> positive_anchor {}, negative_anchor {}, shared {};

    /** The positive column, and the hard-negative one, empty for none. */
    sz::string_t positive_target {}, negative_target {};

    /** The bytes every anchor starts with, and every positive and negative text. */
    sz::string_t anchor_prefix {}, target_prefix {};

    /** The late-interaction side of each role, from the @c query key: @c "anchor" ,
     *  @c "positive_target" or @c "both" queries and the clique's other roles are documents; none
     *  without the key. */
    loaders::role_sides_t sides {};
};

/** One dataset of a mixture, as its JSON entry names it. */
struct mixture_entry_t {

    /** The dataset's name. */
    sz::string_t name {};

    /** The shard paths or glob; a relative one resolves against the working directory,
     *  the repository root. */
    sz::string_t glob {};

    /** The share of the draws this entry takes, relative to the other entries. */
    f64_t weight = 0.0;

    /** The most showings of each row over the planned steps, on average; zero, the key absent, for
     *  the mixture's own @c epochs . */
    f64_t epochs = 0.0;

    /** How a fill draws among the subsets of the shards, from the @c balance key of a text or
     *  paired entry. By the square root, the cap holds for each subset on its own. */
    loaders::subset_draw_t subset_draw = loaders::subset_draw_t::by_rows_k;

    /** The columns of the entry's kind. */
    std::variant<text_columns_t, choices_columns_t, paired_columns_t> columns {};

    /** The modality of a pair's @c media column, told by its name; @c text_k for other entries. */
    modality_t modality = modality_t::text_k;
};

/** A weighted list of datasets, one mixture JSON in @c scripts/mixtures . */
struct mixture_t {

    /** The mixture's name. */
    sz::string_t name {};

    /** The most showings of each row of a dataset that names no @c epochs of its own. */
    f64_t epochs = 3.0;

    /** The datasets in file order. */
    st::basic_vector<mixture_entry_t> datasets {};

    /**
     *  @brief Parse the mixture JSON at @p path .
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k Malformed JSON, an unknown key, a missing field, or a
     *    media column whose name tells no modality.
     */
    [[nodiscard]] static expected<mixture_t> read(sz::string_view_t path) noexcept;

    /** Whether any entry's media are of @p modality . */
    [[nodiscard]] bool names(modality_t modality) const noexcept;

    /** Whether any entry is a choices entry. */
    [[nodiscard]] bool chooses() const noexcept;

    /** Whether the entries are pairs, which a mixture never mixes with plain text. */
    [[nodiscard]] bool pairs() const noexcept;

    /** @p shape with the slice of every media modality the entries name lit at the mixture
     *  geometry: RGBA images in 16-pixel patches, RGB video in 2-frame tubes of 16 pixels spread
     *  over each clip at the @c frames @p shape names, and 256-sample audio frames at 16 kHz, and
     *  with room for every byte value as a choice when an entry chooses. */
    [[nodiscard]] multimodal_batch_shape_t shape(multimodal_batch_shape_t shape) const noexcept;
};

/** What the sampler needs of one entry's loader. */
struct entry_rows_t {

    /** The rows its cap counts, null when the files count none. */
    loaders::row_group_table_t const* table = nullptr;

    /** The pairs or documents one batch draws. */
    std::size_t batch_pairs = 1;

    /** The showings of its row that one of those pairs counts for. */
    f64_t shown_share = 1.0;
};

/**
 *  @brief The entry draw of a mixture, keyed by the run seed, the data step and the drawing GPU's
 *      world coordinate, at rates planned once from the datasets' caps.
 *
 *  An entry's weight is its share of the pairs, and its @c epochs cap the showings of each of its
 *  rows over the planned steps. The plan splits the pairs of a step over the modalities, then each
 *  modality's over its entries, then each entry's over its subsets, by weight and never past a cap,
 *  so what a capped one leaves goes to its peers at every step alike. No draw is counted: a cap
 *  holds for the mean of the draws, and a pair counts by the captions a mean clique shows.
 */
struct mixture_sampler_t {

    /**
     *  @brief Hold @p entries , whose loaders hold @p rows each, filled over @p period ; they draw
     *      once planned. The @p entries and their tables must outlive the sampler.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k An entry of shards without row counts names
     *    @c epochs or @c balance .
     */
    [[nodiscard]] static expected<mixture_sampler_t> make(std::span<mixture_entry_t const> entries,
                                                          std::span<entry_rows_t const> rows,
                                                          fill_period_t period) noexcept;

    /**
     *  @brief Plan the draws from @p first_step to @p planned_steps , each dataset capped at its
     *      own @c epochs or else at @p epochs , less the showings that @p draws holds.
     *  @param[in] batches_per_step The batches that every GPU draws at a step.
     *  @param[in,out] draws What the run has shown, and then the plan. A subset it does not name
     *      has shown nothing, and one that no entry reads any more keeps its showings.
     *
     *  Planning again from a later step to the same end, with the showings the plan expected by
     *  then, gives the same rates, so a resumed run of the same mixture goes on as it was.
     */
    [[nodiscard]] expected_t plan(draw_plan_t& draws, u32_t first_step, u32_t planned_steps, u32_t batches_per_step,
                                  f64_t epochs) noexcept;

    /** The entry batch @p batch of world GPU @p gpu_index 's fill draws at @p step . */
    [[nodiscard]] std::size_t draw(u64_t seed, data_step_t step, u32_t gpu_index, u32_t batch) const noexcept;

    /** How often a fill of @p entry picks each of its subsets. */
    [[nodiscard]] loaders::subset_weights_t const& subset_weights(std::size_t entry) const noexcept {
        return subset_weights_[entry];
    }

    /** The pairs or documents one batch draws from @p entry . */
    [[nodiscard]] std::size_t batch_pairs(std::size_t entry) const noexcept { return rows_[entry].batch_pairs; }

  private:

    /** Split into @c pairs_ the pairs that fill @p batches batches a step. */
    [[nodiscard]] expected_t fill_batches_(f64_t batches) noexcept;

    /** The entries the weights, modalities and caps come from. */
    std::span<mixture_entry_t const> entries_ {};

    /** @b [entries] what each entry's loader told of itself, and how it picks its subsets. */
    st::basic_vector<entry_rows_t> rows_ {};
    st::basic_vector<loaders::subset_weights_t> subset_weights_ {};

    /** @b [entries] the entries, one modality's after another's, and @b [modalities+1] where each
     *  modality starts. */
    st::basic_vector<std::size_t> by_modality_ {}, modality_starts_ {};

    /** @b [entries] in the order of @c by_modality_ , every entry's weight, the most pairs a step
     *  may draw from it, and the pairs a step draws. */
    st::basic_vector<f64_t> weights_ {}, caps_ {}, pairs_ {};

    /** @b [entries+1] cumulative batches a step draws from each entry, the draw's search table. */
    st::basic_vector<f64_t> batch_prefix_ {};

    /** The steps every GPU of the world fills at. */
    fill_period_t period_ {};
};

/** One GPU's fill: the batches read together, and the tables that mix them into steps. */
struct gpu_fill_t {

    /** The packed batches, one per step of the period; empty when a fill serves one step. */
    st::basic_vector<multimodal_batch_on_gpu_t> batches {};

    /** The entry each batch drew, ascending; empty before the first fill and after a failed one. */
    st::basic_vector<std::size_t> entries {};

    /** @b [segments] routes, @b [steps,cliques] clique tables and @b [3,rows+1] row
     *  scratch of the mix. */
    u32r1_tensor_arena_t routes {};
    u32r2_tensor_arena_t clique_cells {}, clique_first {}, row_scratch {};

    /** The step whose key drew the batches. */
    data_step_t drawn_at {};

    /** Whether this is the fill drawn at @p step . */
    [[nodiscard]] bool holds(data_step_t step) const noexcept {
        return !entries.empty() && drawn_at.ordinal == step.ordinal;
    }
};

/** One open loader per entry of a mixture, how its fills draw, and what a run sizes its batches
 *  by. The composition root owns the storage session and both pools, and frees them after. */
struct mixture_loaders_t {

    /** A loader of any entry's kind and format. */
    using loader_t =
        std::variant<loaders::tokens_loader_parquet_t, loaders::tokens_loader_jsonl_t, loaders::tokens_loader_csv_t,
                     loaders::paired_loader_parquet_t, loaders::choices_loader_parquet_t>;

    /** The entries the loaders and their columns come from. */
    mixture_t mixture {};

    /** One loader per entry, in entry order. */
    st::basic_vector<loader_t> loaders {};

    /** The steps every GPU fills at, and how a batch's entry is drawn. */
    fill_period_t period {};
    entry_draw_t entry_draw = entry_draw_t::by_weight_k;

    /** The decode pool, null for none. */
    fu_pool_t pool = nullptr;

    /** The pool that reads the coming fills while the steps before them train, null for none. */
    fu_pool_t readers = nullptr;

    /** Make one loader per entry of @p mixture over @p storage at the batch shape and seed of
     *  @p config , its media decoding on @p pool and its fills drawn by @p period . A held-out
     *  mixture draws @p entry_draw by the GPU, so that no GPU scores a row another one scored:
     *  pairs stride one pool of rows, and texts and choices draw a pool per GPU. The pairs' texts
     *  are measured on @p stream . */
    [[nodiscard]] static expected<mixture_loaders_t> make(loaders::gpu_direct_storage_session_t& storage,
                                                          mixture_t mixture, trainer_config_t const& config,
                                                          fu_pool_t pool, fill_period_t period, entry_draw_t entry_draw,
                                                          executor_stream_t& stream) noexcept;

    /** The most segments one clique of any entry spends, zero without pairs. */
    [[nodiscard]] std::size_t clique_segments() const noexcept;

    /** The segments a batch row of @p columns takes from the densest entry, at least one. */
    [[nodiscard]] f64_t segments_per_row(u32_t columns) const noexcept;

    /** The device bytes the largest fill of batches of @p shape can take outside the arena; a fill
     *  reads one entry at a time. */
    [[nodiscard]] std::size_t reservoir_bytes(multimodal_batch_shape_t const& shape) const noexcept;
};

/**
 *  @brief The datasets of a mixture, loaded per GPU and routed across the mesh by the mixer, with
 *      the relations of every pair under a contrastive objective.
 *
 *  Owns the open loaders, and while attached to a trainer the nvJPEG and NVDEC sessions of every
 *  GPU its media need, the loaded batches, the mixer and the host scratch in which it builds the
 *  relations of a fill.
 */
struct dataset_source_t {
    using loader_t = mixture_loaders_t::loader_t;

    /** Every clique is built from the segments of one GPU. */
    static constexpr contrastive_forces_t forces_k = contrastive_forces_t::whole_rows_k;

    /** A source of no datasets, which holds no memory and cannot fill. */
    dataset_source_t() noexcept = default;

    /** Fill from @p opened on @p loads , whose streams run a refill beside the steps queued on the
     *  trainer's own. */
    dataset_source_t(mixture_loaders_t opened, cuda_executor_t& loads) noexcept
        : opened_(std::move(opened)), load_streams_(&loads) {}

    /** @copydoc mixture_loaders_t::reservoir_bytes */
    [[nodiscard]] std::size_t reservoir_bytes(multimodal_batch_shape_t const& shape) const noexcept {
        return opened_.reservoir_bytes(shape);
    }

    /** Make the loaded batches, the decoder sessions and the mixer from @p trainer 's arenas. */
    [[nodiscard]] expected_t attach(trainer_t& trainer) noexcept;

    /** Plan the draws of @p trainer 's steps from the ones it completed to @p planned_steps . */
    [[nodiscard]] expected_t plan(trainer_t& trainer, u32_t planned_steps) noexcept {
        return sampler_.plan(trainer.draws, trainer.completed_steps, planned_steps, trainer.config.batches_per_step,
                             opened_.mixture.epochs);
    }

    /** Free everything @ref attach made and forget the fills; the loaders stay open. */
    void detach() noexcept { *this = dataset_source_t {std::move(opened_), *load_streams_}; }

    /** Mix every GPU's batch of @p step from the fill that serves it, reading each fill not held
     *  yet; the mixer then routes them into the replicas. */
    [[nodiscard]] expected<u32_t> fill(trainer_t& trainer, data_step_t step, u32_t first_segment,
                                       step_report_t& report) noexcept;

    /** Rebuild every replica's relations over the first @p segments of every GPU, which the fills
     *  since segment zero landed: those of a clique attract each other, and a segment of text alone
     *  its own copy. */
    [[nodiscard]] expected_t relate(trainer_t& trainer, u32_t segments) noexcept;

  private:

    /** The batches one fill of GPU @p member packs; a fill of one lands in the step's batch. */
    [[nodiscard]] std::span<multimodal_batch_on_gpu_t> packed_(std::size_t member) noexcept {
        if (opened_.period.steps == 1u) return {&step_batches_[member], 1};
        return fills_[member].batches;
    }

    /** GPU @p member draws an entry for each batch of the fill drawn at @p drawn_at , keyed by the
     *  run seed, that step, its world coordinate and the batch, and packs the batches of one entry
     *  from one read of it. */
    [[nodiscard]] expected_t fill_member_(trainer_t& trainer, std::size_t member, data_step_t drawn_at) noexcept;

    /** GPU @p member packs @p batches from one read of @p entry . */
    [[nodiscard]] expected_t fill_entry_(trainer_t& trainer, std::size_t member, std::size_t entry,
                                         data_step_t drawn_at, std::span<multimodal_batch_on_gpu_t> batches) noexcept;

    /** @ref fill_entry_ for each kind of entry. */
    [[nodiscard]] expected_t fill_columns_(text_columns_t const& columns, trainer_t& trainer, std::size_t member,
                                           std::size_t entry, data_step_t drawn_at,
                                           std::span<multimodal_batch_on_gpu_t> batches) noexcept;
    [[nodiscard]] expected_t fill_columns_(choices_columns_t const& columns, trainer_t& trainer, std::size_t member,
                                           std::size_t entry, data_step_t drawn_at,
                                           std::span<multimodal_batch_on_gpu_t> batches) noexcept;
    [[nodiscard]] expected_t fill_columns_(paired_columns_t const& columns, trainer_t& trainer, std::size_t member,
                                           std::size_t entry, data_step_t drawn_at,
                                           std::span<multimodal_batch_on_gpu_t> batches) noexcept;

    /** Hand the reader the fills that this process's GPUs draw in the period after @p step , each
     *  once, or none while it still reads those before. */
    [[nodiscard]] expected_t read_ahead_(trainer_t& trainer, data_step_t step) noexcept;

    /** Append to @p ranges what the fill that world GPU @p gpu_index draws at @p drawn_at reads of
     *  Parquet shards; the other formats draw whole files. */
    [[nodiscard]] expected_t append_fill_(u64_t seed, data_step_t drawn_at, u32_t gpu_index,
                                          st::basic_vector<loaders::file_range_t>& ranges) noexcept;

    /** Report the cliques that landed in the last fill of GPU @p member per paired entry: their
     *  captions, negatives and cells, and the cliques drawn that found no room or no positive to
     *  decode. Waits for the fill. */
    [[nodiscard]] expected_t report_cliques_(trainer_t& trainer, std::size_t member) noexcept;

    /** Append the mixed batches' segments to the step's from @p first_segment on, and answer the
     *  end of those any GPU fills, where the next batch's begin. */
    [[nodiscard]] expected<u32_t> land_segments_(trainer_t& trainer, u32_t first_segment) noexcept;

    /** The open loaders, which outlive every attachment. */
    mixture_loaders_t opened_ {};

    /** One stream per GPU for its fills, outliving the source. */
    cuda_executor_t* load_streams_ = nullptr;

    /** The entry draw, which a plan starts. */
    mixture_sampler_t sampler_ {};

    /** The next step the reads ahead look at, and the row groups of the fill they look at. */
    u32_t ahead_step_ = 0;
    loaders::row_group_pick_t ahead_pick_ {};

    /** The reader of those fills' shards. */
    loaders::file_reader_ahead_t ahead_reader_ {};

    /** Every GPU's decoder sessions, present when an entry's media need them. */
    per_gpu_array<loaders::nvjpeg_session_t> jpeg_ {};
    per_gpu_array<loaders::nvdec_session_t> nvdec_ {};

    /** Every GPU's fill, and its batch of this step: a share of each batch the fill packed. */
    per_gpu_array<gpu_fill_t> fills_ {};
    per_gpu_array<multimodal_batch_on_gpu_t> step_batches_ {};

    /** The shape of every filled batch, whose clique budget a fill's mix spans. */
    multimodal_batch_shape_t shape_ {};

    /** The world's shuffle of the step's batches. */
    multimodal_batch_mixer_t mixer_ {};

    /** Every GPU's @b [world_gpus,segments] identities and modalities of the step's segments. */
    per_gpu_array<nk::tensor<segment_identity_t, cuda_arena_allocator<segment_identity_t>, 2>> world_identities_ {};
    per_gpu_array<nk::tensor<modality_t, cuda_arena_allocator<modality_t>, 2>> world_modalities_ {};

    /** @b [world_gpus,segments] the length of every segment of the world's step. */
    u32r2_tensor_pinned_t lengths_ {};

    /** @b [gpus,segments] the clique, role and modality of the step's segments on the GPUs of this
     *  process, no two batches sharing a clique, and the temperature group each row takes. */
    u32r2_tensor_pinned_t cliques_ {};
    nk::tensor<segment_role_t, cuda_pinned_allocator<segment_role_t>, 2> roles_ {};
    nk::tensor<modality_t, cuda_pinned_allocator<modality_t>, 2> modalities_ {};
    nk::tensor<temperature_group_t, cuda_pinned_allocator<temperature_group_t>, 2> groups_ {};

    /** @b [segments] the temperature group of every clique tag, the relations' host scratch. */
    st::basic_vector<temperature_group_t> clique_groups_ {};

    /** One GPU's attract, repel and ignore sets. */
    contrastive_edges_pinned_t edges_ {};
};

} // namespace unum::uform::train
