/**
 *  @file include/uform/train/trainer.hpp
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief A training run: @ref unum::uform::train::mesh_t , the transport every trainer of a
 *      process uses, and @ref unum::uform::train::trainer_t , what one run owns, stepped from a
 *      @ref unum::uform::train::batch_source_t .
 *
 *  The mesh owns the bootstrapped topology and the InfiniBand domain joining the NVLink domains.
 *  The trainer owns the multimem domain, sized by the sum of its consumers'
 *  @c payload_scalars_needed() . Both are placed and never moved, since the colocated domain
 *  points at the topology.
 *
 *  Every process builds its collectives and issues its barriers in one order, since rendezvous
 *  IDs and multimem flags count them. The trainer declares its members in that order, so
 *  @c make reads top to bottom and teardown runs in reverse.
 */
#pragma once

#include <limits> // `std::numeric_limits` — a plan that no cap ends
#include <span>   // `std::span` — devices and item columns as views

#include "uform/train/contrastive_tokens.cuh"         // `distributed_contrastive_tokens_t`
#include "uform/utilities/infiniband_collectives.cuh" // `colocated_domain_t`, `infiniband_all_reduce`
#include "uform/train/introspect.cuh"                 // `telemetry_ledger_t`, `telemetry_probe_t`
#include "uform/utilities/mesh.hpp"                   // `mesh_topology_t`
#include "uform/train/optimizer.hpp"                  // `distributed_adafactor_t`
#include "uform/train/pooled_spectrum.cuh"            // `distributed_pooled_spectrum_t`
#include "uform/train/base.cuh"                       // `trainer_config_t`, `base_replica_t`
#include "uform/train/numerics.cuh"                   // `gpu_numerics_t`, the NumKong products

namespace unum::uform::train {
using encoder::late_interaction_side_t;
using encoder::modality_t;
using encoder::multimodal_batch_mixer_t;
using encoder::multimodal_batch_on_cpu_t;
using encoder::multimodal_batch_on_gpu_t;

/** Where this process sits among the processes of a run, and how they meet;
 *  every field explicit. */
struct mesh_options_t {

    /** This process's index among @ref host_domain_count . */
    u32_t host_domain_index = 0;

    /** Processes in the run. */
    u32_t host_domain_count = 1;

    /** GPUs one NVLink multicast domain spans; zero derives this process's devices. */
    u32_t gpus_per_multimem_domain = 0;

    /** The directory every host sees, required with peers. */
    sz::string_view_t directory {};

    /** The run's unique name inside @ref directory , required with peers. */
    sz::string_view_t job {};

    /** Seconds any wait for a peer lasts before failing. */
    f64_t timeout_seconds = peer_timeout_seconds_k;

    /** The NumKong capabilities this process's GPUs dispatch with, which every peer must share. */
    nk_capability_t capabilities = 0;
};

/** One process's place among the processes of a run: the topology every process agreed on at
 *  bootstrap, and the InfiniBand domain joining its NVLink domains. Placed and never moved, since
 *  @ref colocated points at @ref topology . */
struct mesh_t {

    /** The bootstrapped world. */
    mesh_topology_t topology {};

    /** The InfiniBand adapters and collective ids every trainer's handles wire through. */
    colocated_domain_t colocated {};

    /** Seconds any later wait for a peer lasts, from @ref mesh_options_t::timeout_seconds . */
    f64_t timeout_seconds;

    /**
     *  @brief Bootstrap @p placed from @p options over @p devices , this process's members.
     *
     *  A process may drive any contiguous run of its NVLink domain's members — 4 of 72 on an NVL72
     *  tray. @p devices are those members in member order: every visible ordinal, ordinal @c d
     *  being member @c index_in_multimem_domain(first_gpu_index()+d) .
     */
    [[nodiscard]] static expected_t make(mesh_t& placed, mesh_options_t const& options,
                                         std::span<i32_t const> devices) noexcept;
};

/** The rows a run's batch envelope holds per GPU, and the device measurements they were derived
 *  from or, for configured rows, checked against. */
struct envelope_t {

    /** Rows per GPU; @ref batch_capacity derives the segments from them. */
    u32_t rows = 0;

    /** The fewest bytes any of this process's devices had free before the run allocated. */
    std::size_t free_bytes = 0;

    /** The device footprint @c fixed_bytes+rows · row_bytes+rows² · pair_bytes fitted through the
     *  probe envelopes, its curvature read off the arena, whose high-water mark is exact. */
    std::size_t fixed_bytes = 0, row_bytes = 0, pair_bytes = 0;

    /** The headroom kept free: the footprint outside the arena the larger probe measured, again. */
    std::size_t margin_bytes = 0;

    /** Every arena's reservation: its measured high-water line one row past @ref rows , with the
     *  batch sources attached. */
    std::size_t reserve_bytes = 0;
};

/** What one step reports without a readback. */
struct step_report_t {

    /** The optimizer step applied. */
    optimizer_step_t optimizer_step {};

    /** The learning rate applied. */
    f32_t learning_rate = 0.0f;

    /** Items cut at a row's width. */
    std::size_t truncated = 0;
};

/** One step's losses, every member of this process summed before the fold to means. */
struct telemetry_t {

    /** The optimizer step this record belongs to. */
    optimizer_step_t optimizer_step {};

    /** The token head's mean masked cross-entropy, weighted by its λ. */
    f32_t token_ce = 0.0f;

    /** Each live media head's mean normalized reconstruction error, weighted by its λ
     *  (zero when absent). */
    f32_t image_mse = 0.0f, video_mse = 0.0f, audio_mse = 0.0f;

    /** The world's contrastive per-vertex-mean potential, every process's summands added, or zero
     *  when the objective has none. */
    f32_t contrastive = 0.0f;

    /** The world's weighted late-interaction loss over the live queries, or zero when the
     *  run has none. */
    f32_t late_interaction = 0.0f;

    /** The calibrated choices' mean soft cross-entropy plus Brier term over the live choice
     *  segments, weighted by its λ, or zero when the run makes none. */
    f32_t choices = 0.0f;

    /** The domain's barrier round after this optimizer step. */
    concurrency_round_t concurrency_round {};

    /** Segments dropped whole because the batch had no room for them, every member's since
     *  the last read, the pairs they made up, and the cells those pairs would have taken. */
    std::size_t dropped = 0, dropped_pairs = 0, dropped_cells = 0;

    /** The cells every member's batches held over the @ref steps since the last read, which the
     *  dropped cells are a share of. */
    std::size_t cells = 0, steps = 0;

    /** The composite loss — every live term. */
    [[nodiscard]] f32_t composite() const noexcept {
        return contrastive + late_interaction + choices + token_ce + image_mse + video_mse + audio_mse;
    }

    /** Print one progress line for this step. */
    void report() const noexcept;
};

/** One held-out retrieval evaluation of the pooled embeddings, every member of
 *  this process summed. */
struct retrieval_t {

    /** The optimizer steps completed before the evaluation. */
    u32_t completed_steps = 0;

    /** Rows holding a positive and a negative, which the recalls and the chance average over. */
    f64_t ranked = 0.0;

    /** Shares of ranked rows whose best positive scores first, and within the top five. */
    f64_t recall_at_1 = 0.0, recall_at_5 = 0.0;

    /** The mean share of positives among a ranked row's scored cells, what a random order
     *  hits at one. */
    f64_t chance = 0.0;

    /** The mean cosine of attract cells minus that of ambient cells. */
    f64_t cosine_gap = 0.0;

    /** Repel cells scored above their row's best positive, as a share of the @c hards scored. */
    f64_t hard_above = 0.0, hards = 0.0;

    /** The participation ratio of the vertices' double-centred cosine Gram matrix: one when they
     *  collapse onto a line, near the vertex count when they spread evenly. Exact when this process
     *  holds the whole world; otherwise over its own rows against the world. */
    f64_t effective_rank = 0.0;

    /** Print the evaluation's lines. */
    void report() const noexcept;
};

struct trainer_t;

/** How often a run shows the rows of one subset of a dataset. A draw of a clique shows its row by
 *  the share of its true captions that the batch lays. */
struct subset_draws_t {

    /** The dataset's name, and the subset's, empty where the draw is by rows. */
    sz::string_t dataset {}, subset {};

    /** The showings, summed over the rows, before the plan's first step. */
    f64_t shown = 0.0;

    /** The showings that a step adds on average. */
    f64_t rate = 0.0;
};

/** The draws of a run's datasets, spread evenly from one step on. */
struct draw_plan_t {

    /** The step the rates hold from. */
    u32_t first_step = 0;

    /** The step at which every dataset is at its cap. */
    u32_t last_step = (std::numeric_limits<u32_t>::max)();

    /** The subsets of every dataset that the run has read. */
    st::basic_vector<subset_draws_t> subsets {};

    /** Write the showings before step @p completed_steps into the metadata of @p checkpoint . */
    [[nodiscard]] expected_t save(checkpoint_to_save_t& checkpoint, u32_t completed_steps) const noexcept;

    /** The showings that @p checkpoint holds, none for one that no plan drew, to plan from. */
    [[nodiscard]] static expected<draw_plan_t> load(checkpoint_to_load_t const& checkpoint) noexcept;
};

/** The one place data enters a step: a fill of every replica's batch for one data step, the
 *  relations of the batches filled when the objective contrasts, and the state both are called
 *  with. The functions a source has no use for are null. */
struct batch_source_t {

    /** Fill every replica's batch of @p trainer for @p data_step , counting cut items into
     *  @p report . Its segments are the step's from @p first_segment on, alike on every GPU, and
     *  the answer is one past the last that any GPU fills. */
    expected<u32_t> (*fill)(void* state, trainer_t& trainer, data_step_t data_step, u32_t first_segment,
                            step_report_t& report) noexcept = nullptr;

    /** Relate the first @p segments of every replica's step, which the fills since segment zero
     *  answered. */
    expected_t (*relate)(void* state, trainer_t& trainer, u32_t segments) noexcept = nullptr;

    /** The source every function casts back to its type. */
    void* state = nullptr;

    /** Allocate the source's batches, decoders and mixer from the arenas of @p trainer , which
     *  every process attaches in one order. */
    expected_t (*attach)(void* state, trainer_t& trainer) noexcept = nullptr;

    /** Free what @ref attach allocated, before those arenas go; the source can attach again. */
    void (*detach)(void* state) noexcept = nullptr;

    /** The device bytes a fill of batches of @p shape can take outside the arena. */
    std::size_t (*reservoir_bytes)(void const* state, multimodal_batch_shape_t const& shape) noexcept = nullptr;

    /** The forces the source's relations let a GPU compute; the default serves every graph. */
    contrastive_forces_t forces = contrastive_forces_t::rows_and_columns_k;
};

/** The sources that hold memory of a trainer's arenas, detached when this goes. */
struct attached_sources_t {
    batch_source_t training {}, held_out {};

    attached_sources_t() noexcept = default;
    attached_sources_t(attached_sources_t const&) = delete;
    attached_sources_t& operator=(attached_sources_t const&) = delete;
    ~attached_sources_t() noexcept;
};

/** A source that allocates from a trainer's arenas and frees it before they go. */
template <typename source_type_>
concept an_attachable_source = requires(source_type_& source, trainer_t& trainer) {
    { source.attach(trainer) } noexcept -> std::same_as<expected_t>;
    { source.detach() } noexcept;
};

/** A source whose fills take device memory outside the arena. */
template <typename source_type_>
concept a_reserving_source = requires(source_type_ const& source, multimodal_batch_shape_t const& shape) {
    { source.reservoir_bytes(shape) } noexcept -> std::same_as<std::size_t>;
};

/** A source that names the forces its relations let a GPU compute. */
template <typename source_type_>
concept a_forces_source = requires {
    { source_type_::forces_k } -> std::convertible_to<contrastive_forces_t>;
};

/** The batch source of any type with matching @c fill and @c relate members, and with those of the
 *  other members that it has; the source must outlive the result and every trainer made with it. */
template <typename source_type_>
[[nodiscard]] batch_source_t batch_source_of(source_type_& source) noexcept {
    batch_source_t erased;
    erased.state = &source;
    erased.fill = [](void* state, trainer_t& trainer, data_step_t data_step, u32_t first_segment,
                     step_report_t& report) noexcept {
        return static_cast<source_type_*>(state)->fill(trainer, data_step, first_segment, report);
    };
    erased.relate = [](void* state, trainer_t& trainer, u32_t segments) noexcept {
        return static_cast<source_type_*>(state)->relate(trainer, segments);
    };
    if constexpr (an_attachable_source<source_type_>) {
        erased.attach = [](void* state, trainer_t& trainer) noexcept {
            return static_cast<source_type_*>(state)->attach(trainer);
        };
        erased.detach = [](void* state) noexcept { static_cast<source_type_*>(state)->detach(); };
    }
    if constexpr (a_reserving_source<source_type_>)
        erased.reservoir_bytes = [](void const* state, multimodal_batch_shape_t const& shape) noexcept {
            return static_cast<source_type_ const*>(state)->reservoir_bytes(shape);
        };
    if constexpr (a_forces_source<source_type_>) erased.forces = source_type_::forces_k;
    return erased;
}

/** The keyed synthetic draw: every world GPU draws distinct data from the run seed,
 *  with self-edge relations. */
struct synthetic_source_t {

    /** A vertex attracts its own copy alone. */
    static constexpr contrastive_forces_t forces_k = contrastive_forces_t::whole_rows_k;

    /** The most segments of a GPU that a step scores, all by default: the measuring pass scores one
     *  batch's, as the tiles of a loss share one scratch and their count moves no footprint. */
    u32_t max_scored_segments_per_gpu = (std::numeric_limits<u32_t>::max)();

    [[nodiscard]] expected<u32_t> fill(trainer_t& trainer, data_step_t data_step, u32_t first_segment,
                                       step_report_t& report) noexcept;
    [[nodiscard]] expected_t relate(trainer_t& trainer, u32_t segments) noexcept;
};

/** One edge set over a step's items as compressed sparse rows, each item's neighbours an entry of
 *  @c ids ; an empty tape names no edges, and empty weights weigh every edge one. */
struct item_edges_t {
    tape_view<u32_t const> ids {};
    std::span<f32_t const> weights {};
};

/** Each item's legal choice bytes and their targets, entries matching in length; empty tapes
 *  make no choice. */
struct item_choices_t {
    tape_view<u8_t const> bytes {};
    tape_view<f32_t const> targets {};
};

/** This process's share of one step: every item's modality and bytes, and its optional
 *  clique, temperature group, late-interaction side, choices and relations, all read only
 *  during the step. */
struct training_items_t {
    std::span<modality_t const> modalities {};

    /** The items' bytes, one entry each. */
    tape_view<b8_t const> contents {};

    /** Empty keeps every item its own clique. */
    std::span<u32_t const> cliques {};

    /** Empty puts every item in group zero. */
    std::span<u32_t const> temperature_groups {};

    item_edges_t attract {}, repel {}, ignore {};

    /** Empty makes every item @c none_k . */
    std::span<late_interaction_side_t const> sides {};

    /** A text item with choices ends where its answer goes, and the mask byte follows it. */
    item_choices_t choices {};
};

/**
 *  @brief Caller items packed per device through the host decoders, routed across the mesh by the
 *      mixer, with the relations rebased onto the vertices the items landed on.
 *
 *  Owns everything the routing needs beside the trainer: the loaded batches the mixer reads, their
 *  pinned host twins, the mixer itself, and the host scratch the relations are rebuilt in — all
 *  allocated at @ref attach .
 */
struct items_source_t {

    /** The next step's items. */
    training_items_t items {};

    /** Allocate the routing state from @p trainer 's arenas and wire the mixer through its mesh. */
    [[nodiscard]] expected_t attach(trainer_t& trainer) noexcept;

    /** Free everything @ref attach allocated and forget the items. */
    void detach() noexcept { *this = {}; }

    [[nodiscard]] expected<u32_t> fill(trainer_t& trainer, data_step_t data_step, u32_t first_segment,
                                       step_report_t& report) noexcept;
    [[nodiscard]] expected_t relate(trainer_t& trainer, u32_t segments) noexcept;

    /** The mesh-wide vertex item @p item landed on in the last step, or @c ~0u when it
     *  had no tokens. */
    [[nodiscard]] u32_t destination(std::size_t item) const noexcept { return destinations_[item]; }

    /** Download every replica's pooled vertices, @b [gpus·max_segments,hidden]
     *  by mesh-wide vertex. */
    [[nodiscard]] expected<bf16r2_view_t> pooled(trainer_t& trainer) noexcept;

  private:
    [[nodiscard]] expected_t pack_(trainer_t& trainer, step_report_t& report) noexcept;

    per_gpu_array<multimodal_batch_on_gpu_t> loaded_ {};
    per_gpu_array<multimodal_batch_on_cpu_t> staged_ {};
    multimodal_batch_mixer_t mixer_ {};

    /** Per item: its tokens, its destination vertex and its packing order. */
    st::basic_vector<u32_t> tokens_ {}, destinations_ {}, order_ {};

    /** @b [gpus,segments] per routed segment: its world source, then the item it holds. */
    u32r2_tensor_pinned_t sources_ {};

    /** @b [gpus,segments] the item packed into each device segment of the mesh, or @c ~0u . */
    u32r2_tensor_pinned_t packed_items_ {};

    /** One device's attract, repel and ignore sets rebuilt on host, and the live length of
     *  every mesh vertex. */
    contrastive_edges_pinned_t edges_ {};
    st::basic_vector<u32_t> lengths_ {};
    st::basic_vector<temperature_group_t> groups_ {};

    /** The decode window of one recording, and the @b [gpus,segments,hidden] pooled vertices
     *  downloaded for the embeddings. */
    st::basic_vector<f32_t> window_ {};
    nk::tensor<bf16_t, cuda_pinned_allocator<bf16_t>, 3> pooled_ {};
};

/** Everything one run owns on this process's devices, in wire order, placed and never moved
 *  because its consumers point at the domain. */
struct trainer_t {

    /** The run description every method reads — the single copy. */
    trainer_config_t config {};

    /** The mesh this run's collectives wire through, owned by the caller and outliving the run. */
    mesh_t* mesh = nullptr;

    /** The device ordinals this process drives. */
    st::basic_vector<i32_t> devices {};

    /** The NumKong kernels every component calls, the class the mesh agreed on. */
    gpu_numerics_t numerics {};

    /** The measured envelope @ref config 's batch was sized from. */
    envelope_t envelope {};

    /** The executor whose stream per GPU each replica's whole step queues on; the caller owns it,
     *  and it outlives the run. */
    cuda_executor_t* streams = nullptr;

    /** One owning arena per GPU, visible to every local peer — the allocation budget its
     *  replica draws from. */
    per_gpu_array<cuda_arena_t> arenas {};

    /** The run's one telemetry ledger, its rows in the lead arena. */
    telemetry_ledger_t ledger {};

    /** The ledger rows: one loss row per head, one round row per member — inert zero handles
     *  whenever their channels are dark or their head is absent, so feeding them never branches. */
    struct probes_t {
        telemetry_probe_t token {}, image {}, video {}, audio {}, contrastive {}, late_interaction {}, choices {};
        per_gpu_array<telemetry_probe_t> rounds {};
    };
    probes_t probes {};

    /** One model replica per GPU, each holding its own @c weights registration list. */
    per_gpu_array<base_replica_t> replicas {};

    /** The NVLink domain, sized by the optimizer's, the contrastive loss's and
     *  the mixer's windows. */
    multimem_domain_t domain {};

    /** The cross-domain gradient all-reduce, wired on member 0 — the gateway — and unwired in every
     *  process not holding it, which still mints its collective id. */
    infiniband_all_reduce<f32_t> world_reduce {};

    /** The gradient reduce and the Adafactor step of every replica. */
    distributed_adafactor_t optimizer {};

    /** The mesh-wide contrastive loss — wired only when the objective contrasts. */
    distributed_contrastive_segments_t contrastive {};

    /** The domain-wide late-interaction loss over the token head — wired only when
     *  the run late-interacts. */
    distributed_contrastive_tokens_t late_interaction {};

    /** The pooled-code regularizers and the gradient spike gate, wired only when the run weights a
     *  regularizer or sets a spike threshold. */
    distributed_pooled_spectrum_t spectrum {};

    /** One captured forward and backward region per GPU under @c replayed_k ; empty runs
     *  the regions eagerly. */
    per_gpu_array<gpu_replay_graph_t> forward_graphs {}, backward_graphs {};

    /** Optimizer steps taken, counted across resumes — the step a checkpoint records. */
    u32_t completed_steps = 0;

    /** Batches the steps drew, those of a step the spike gate refused among them, counted across
     *  resumes. */
    u32_t drawn_batches = 0;

    /** @b [batches_per_step+1] the first segment of every batch of a step, then their count. */
    st::basic_vector<u32_t> batch_offsets {};

    /** The completed steps at the last telemetry read, where the losses and the dropped counters
     *  restart. */
    u32_t read_steps = 0;

    /** What the training datasets have shown, and what the coming steps add. */
    draw_plan_t draws {};

    /** Declared last so it goes first: the sources free their batches before the arenas go. */
    attached_sources_t attached {};

    /**
     *  @brief Build @p placed over @p mesh in wire order.
     *
     *  Per GPU a stream, an arena and a session, then the ledger, the replicas seeded identically,
     *  the domain, the world all-reduce, the optimizer and the contrastive loss, then the replay
     *  graphs unless the config runs eagerly, and last the @p training and the @p held_out source,
     *  which stay attached until @p placed goes and must outlive it. A source that needs no
     *  attaching may be left out.
     *
     *  The envelope is measured first: trainers at three row counts attach the sources and take one
     *  synthetic step each, at the segments @ref batch_capacity gives those rows, and the footprint
     *  and arena high-water mark of every device are fitted quadratically in rows.
     *  Zero rows in @p requested take the most rows that leave the margin free on every device of
     *  every process; configured rows are honoured or refused, never shrunk. The arenas reserve the
     *  fitted high-water mark, see @ref envelope_t .
     *  Every component calls the kernels of @p numerics .
     *
     *  @par Statuses:
     *  - @c status_code_t::out_of_memory_k The envelope does not fit, with the measured numbers.
     */
    [[nodiscard]] static expected_t make(trainer_t& placed, mesh_t& mesh, cuda_executor_t& executor,
                                         trainer_config_t const& requested, std::span<i32_t const> devices,
                                         gpu_numerics_t const& numerics, batch_source_t training = {},
                                         batch_source_t held_out = {}) noexcept;

    /**
     *  @brief Load every replica from the checkpoint at @p path and continue from its saved step,
     *      with the optimizer's moments and masters and the contrastive temperatures it holds; the
     *      state it misses restarts, the masters re-seeded from the loaded weights.
     *
     *  A sigmoid loss over @c k times the batches a step of the checkpoint sees @c k times the
     *  negatives a row, so its biases move by @c −ln(k) and a line says so.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k A matrix the checkpoint misses that @ref load_weights
     *    does not seed.
     *  - @c status_code_t::unsupported_k A matrix or a state of another shape, or temperatures
     *    @ref match_temperature_groups cannot match, told before anything is restored.
     */
    [[nodiscard]] expected_t resume(sz::string_view_t path) noexcept;

    /** Capture each replica's forward and backward regions into @ref forward_graphs and
     *  @c backward_graphs . */
    [[nodiscard]] expected_t capture() noexcept;

    /** One optimizer step: @p source fills the step's batches and every replica encodes its own,
     *  then the contrastive collective and the pooled-code regularizers over all of them, per batch
     *  and replica the backward region, the spike gate, and per replica the optimizer's slice.
     *  Every batch but the last is encoded again before its backward. */
    [[nodiscard]] expected_t step(batch_source_t source, optimizer_step_t optimizer_step,
                                  step_report_t& report) noexcept;

    /** Fill every replica from @p source at @p data_step , encode it forward only, and score the
     *  pooled vertices' retrieval over the world without a loss or an update. */
    [[nodiscard]] expected<retrieval_t> evaluate(batch_source_t source, data_step_t data_step) noexcept;

    /** Re-seed every replica's weights and temperatures to the identical deterministic init. */
    [[nodiscard]] expected_t reseed() noexcept;

    /** Drain every replica and read and clear its loss window into one @ref telemetry_t , feeding
     *  the ledger's loss rows and one round probe per member; a device failing a drain or a
     *  readback answers @c device_k . */
    [[nodiscard]] expected<telemetry_t> telemetry(optimizer_step_t optimizer_step) noexcept;

    /** Write the lead replica to @p path with @ref completed_steps : the @c model. weights, the
     *  @c optimizer. state, the @c contrastive. temperatures and the showings of the datasets; only
     *  host domain 0 writes. */
    [[nodiscard]] expected_t save(sz::string_view_t path) noexcept;

    /** Wait until every replica's stream drains. */
    [[nodiscard]] expected_t synchronize() noexcept;

  private:

    /** Queue the forward region of replica @p member , captured or eager, in its bound context. */
    [[nodiscard]] expected_t forward_(std::size_t member) noexcept;

    /** Queue the backward region of replica @p member for one @p batch of the step and sum its
     *  gradients. The last batch is still encoded; any other is encoded again first. */
    [[nodiscard]] expected_t backward_(std::size_t member, u32_t batch) noexcept;
};

} // namespace unum::uform::train
