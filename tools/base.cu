/**
 *  @file tools/base.cu
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief The Base training binary — a thin @c main over the training library in
 *      @c uform/train/trainer.hpp .
 *
 *  It parses the command line into a @ref trainer_config_t , maps the launcher's environment onto
 *  the mesh options, bootstraps the mesh, makes the trainer and its batch source, and steps until
 *  @c config.steps with telemetry and checkpoints on cadence.
 *
 *  The batch source is the mixture: @c --mixture @c tokens (the default) trains the byte token head
 *  alone on the synthetic draw — span-masked byte pretraining, the "Uniform Byte Models" root the
 *  Reranker and Embedder warm-start from — and @c --mixture @c omni adds the raw-media
 *  masked-autoencoder heads (image / video patches, 1-D audio frames) over one heterogeneous batch.
 *  A @c --mixture path to a mixture JSON in @c scripts/mixtures trains on its datasets instead,
 *  lighting the media slices its entries name. @c --eager drops the model-region capture.
 *
 *  @c --choices-weight trains calibrated choices through the byte decoder over the mixture's
 *  @c choices entries, and @c --brier-weight sets the Brier term's weight beside their soft
 *  cross-entropy, 0.5 unless given.
 *
 *  Every flag reads its default from @c UFORM_<FLAG> , so @c UFORM_TIER=tiny stands for @c --tier
 *  @c tiny . Each step prints, at most once a second, the steps done of the run. On one host the
 *  first SIGINT or SIGTERM stops the run before its next step: it writes the checkpoint at the
 *  steps completed, prints the phase it stopped in, and exits with 130. Across hosts a signal ends
 *  the process at once, since one host leaving the step loop alone would leave its peers waiting
 *  in their next collective forever.
 */
#include <cmath>   // `std::isfinite`
#include <csignal> // `std::signal`, `SIGINT`, `SIGTERM`
#include <cstdlib> // `::setenv`, `std::getenv` — the launcher-contract boundary
#include <cstring> // `std::strlen`
#include <cstdio>  // `std::setvbuf`, `stdout`

#include <array>       // `std::array` - the names a flag may take
#include <limits>      // `std::numeric_limits` - the bounds of the 32-bit counts
#include <string_view> // `std::string_view`
#include <type_traits> // `std::extent_v` - the modality table's length

#include <cuda.h>       // `cuInit`, `cuDeviceGetCount`
#include <fmt/format.h> // `fmt::println`

#include <forkunion/forkunion.hpp> // `fu::pool_t`, `fu::topology_t` - the decode threads

#include "uform/train.h"            // `uform_objective_t`, `uform_pair_loss_form_t`, `uform_contrastive_defaults`
#include "uform/train/datasets.hpp" // `mixture_t`, `dataset_source_t`, and the trainer
#include "uform/utilities/vram_device.hpp" // `kernel_tables` - the executor's kernels

#include "train/numerics.hpp" // `gpu_numerics_of`

#include "arguments.hpp" // `flag_t`, `parse_or_exit`, `stop_requested`, `verb_phase_t`

/** Prints a StringZilla view as the text it spans. */
template <>
struct fmt::formatter<ashvardanian::stringzilla::string_view_t> : fmt::formatter<std::string_view> {
    auto format(std::string_view text, fmt::format_context& context) const {
        return fmt::formatter<std::string_view>::format(text, context);
    }
};

namespace ue = unum::uform::encoder;
using namespace unum::uform::utilities;
namespace ul = unum::uform::loaders;
namespace tools = unum::uform::tools;
using namespace unum::uform::train;

/** Tag @p message with the binary name, write it to standard error, and hand back
 *  main's failure code. */
[[nodiscard]] static int fail_out_(sz::string_view_t message) noexcept {
    fmt::println(stderr, "uform_base: {}", message);
    return 1;
}

/** The run the flags describe, and what this tool alone reads. */
struct base_options_t {
    trainer_config_t config {};

    /** Steps between telemetry lines; zero prints none. */
    u32_t report_every = 10;

    /** The step the datasets' caps are spread up to, no earlier than the run's last. */
    u32_t planned_steps = 0;
};

/** Step @p trainer from its completed steps to the last one of @p options over @p source , with
 *  telemetry, checkpoints and held-out evaluations over @p held_out on cadence, and a checkpoint
 *  at the end, or at the step a signal stopped the run before. A step that is due both writes its
 *  checkpoint first; an evaluation alone writes none. */
[[nodiscard]] static int step_(trainer_t& trainer, base_options_t const& options, batch_source_t source,
                               batch_source_t held_out) noexcept {
    trainer_config_t const& config = options.config;
    u32_t written_at = (std::numeric_limits<u32_t>::max)(); // the steps of the checkpoint this run last wrote
    auto checkpoint = [&]() noexcept {
        if (config.checkpoint.empty() || written_at == trainer.completed_steps) return expected_t {};
        expected_t saved = trainer.save(config.checkpoint);
        if (!saved) return saved;
        written_at = trainer.completed_steps;
        fmt::println("uform_base: checkpoint written to {} at step {}", config.checkpoint, written_at);
        return saved;
    };
    // A step or an evaluation whose rows could not be read changed nothing, so the run is saved.
    auto fail_saved = [&](expected_t const& failed) noexcept {
        bool const unread = failed.status_ == status_code_t::io_k ||
                            failed.status_ == status_code_t::invalid_argument_k; // a missing shard, say
        if (unread)
            if (expected_t saved = checkpoint(); !saved) fmt::println(stderr, "uform_base: {}", saved.description_);
        return fail_out_(failed.description_.view());
    };
    step_report_t report;
    tools::verb_phase_t phase {.name = "train", .unit = "steps"};
    u32_t const last_step = fu::min_of(config.steps, trainer.draws.last_step);
    if (last_step != config.steps)
        fmt::println("uform_base: the datasets reach their caps at step {}, where the run ends", last_step);
    for (u32_t ordinal = trainer.completed_steps; ordinal < last_step; ++ordinal) {
        if (tools::stop_requested) break;
        if (expected_t stepped = trainer.step(source, optimizer_step_t {ordinal}, report); !stepped) {
            fmt::println(stderr, "uform_base: step {} failed", ordinal);
            return fail_saved(stepped);
        }
        u32_t const completed = ordinal + 1u;
        // The loop polls the flag itself, so the answer the handler gives the library goes unread.
        [[maybe_unused]] uform_continuation_t const reported = tools::verb_progress(completed, last_step, &phase);
        if (options.report_every && completed % options.report_every == 0u)
            trainer.telemetry(optimizer_step_t {ordinal}).report();
        if (completed == last_step || (config.checkpoint_every && completed % config.checkpoint_every == 0u))
            if (expected_t saved = checkpoint(); !saved) return fail_out_(saved.description_.view());
        if (config.eval_every && completed % config.eval_every == 0u) {
            // One key for every evaluation, so all of them score the same rows.
            auto [evaluation, status] = trainer.evaluate(held_out, data_step_t {config.steps});
            if (!status) return fail_saved(status);
            evaluation.report();
        }
    }
    if (tools::stop_requested) tools::verb_stopped(phase);
    if (expected_t saved = checkpoint(); !saved) return fail_out_(saved.description_.view());
    if (expected_t drained = trainer.synchronize(); !drained) return fail_out_(drained.description_.view());
    executor_stream_t& lead = trainer.streams->stream(0);
    if (lead.bind().failed()) return fail_out_("Context entry failed for the telemetry report");
    if (expected_t reported = trainer.ledger.report(lead); !reported)
        fmt::println(stderr, "uform_base: {}", reported.description_);
    if (tools::stop_requested) return tools::exit_stopped_k;
    fmt::println("uform_base: done");
    return 0;
}

/** The GPU runtime the library hides, which this tool stands in for as it links the training stack
 *  alone: the CUDA driver table and the kernels its executor launches. */
struct base_gpu_t {
    cuda_api_t cuda = cuda_api_t::load();
    kernel_tables<cuda_module_t> cuda_kernels;

    /** The ceiling the executor's scratch grows to, zero for none. */
    std::size_t scratch_limit = 0;
};

/** Bootstrap the mesh over every visible device, make the trainer and the source @p mixture
 *  names, and step. */
[[nodiscard]] static int train_(base_options_t run, mesh_options_t options, mixture_t mixture) noexcept {
    trainer_config_t& config = run.config;
    if (cuInit(0) != CUDA_SUCCESS) return fail_out_("cuInit failed");
    int device_count = 0;
    if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count <= 0) return fail_out_("no CUDA devices");
    st::basic_vector<i32_t> devices;
    for (int device = 0; device != device_count; ++device)
        if (st::failed(devices.push_back(static_cast<i32_t>(device))))
            return fail_out_("device table allocation failed");
    if (nk_capabilities_enabled_cuda(0, &options.capabilities) != nk_success_k)
        return fail_out_("NumKong cannot query device 0");

    // The executor outlives the mesh and the trainer, which queue on its streams
    base_gpu_t gpu;
    auto [executor, spawn_status] = cuda_executor_t::spawn(gpu.cuda, devices, {}, gpu, gpu.scratch_limit);
    if (!spawn_status) return fail_out_(spawn_status.description_.view());
    // Refills queue on streams of their own, beside the steps.
    base_gpu_t load_gpu;
    auto [loads, loads_status] = cuda_executor_t::spawn(load_gpu.cuda, devices, {}, load_gpu, load_gpu.scratch_limit);
    if (!loads_status) return fail_out_(loads_status.description_.view());
    mesh_t mesh;
    if (expected_t joined = mesh_t::make(mesh, options, devices); !joined) return fail_out_(joined.description_.view());
    fmt::println("uform_base: tokens{}{}{} mixture, {} GPU(s), host_domain {} of {}",
                 config.batch.contains(modality_t::image_k) ? "+image" : "",
                 config.batch.contains(modality_t::video_k) ? "+video" : "",
                 config.batch.contains(modality_t::audio_k) ? "+audio" : "", device_count, options.host_domain_index,
                 options.host_domain_count);

    if (config.eval_every && config.eval_mixture.empty() && !config.mixture.empty())
        return fail_out_("--eval-every over a mixture needs --eval-mixture, whose shards training never draws");
    mixture_t held_out_mixture;
    if (config.eval_every && !config.eval_mixture.empty()) {
        auto [eval_mixture, read_status] = mixture_t::read(config.eval_mixture);
        if (!read_status) return fail_out_(read_status.description_.view());
        held_out_mixture = std::move(eval_mixture);
    }

    // Counted before the spawn, since a caller-inclusive pool pins this thread to one core.
    fu::topology_t topology;
    if (fu::failed(topology.harvest())) return fail_out_("Topology discovery failed");
    std::size_t const allowed_cores = topology.logical_cores_count();
    fu::pool_t decoders; // empty, so the calling thread decodes, unless a mixture pairs media
    if (mixture.pairs() || held_out_mixture.pairs()) {
        auto [spawned, spawn_status] = spawn_pool<fu::pool_t>(topology, allowed_cores, fu::caller_inclusive_k);
        if (!spawn_status) return fail_out_("Spawning the decode threads failed");
        decoders = std::move(spawned);
    }
    // The readers wait for storage while the steps train, so they take no cores of their own.
    fu::pool_t readers;
    if (!config.mixture.empty()) {
        std::size_t const threads = fu::min_of(allowed_cores, std::size_t {16});
        auto [spawned, spawn_status] = spawn_pool<fu::pool_t>(topology, threads, fu::caller_exclusive_k);
        if (!spawn_status) return fail_out_("Spawning the reader threads failed");
        readers = std::move(spawned);
    }
    std::size_t const spawned_threads = decoders.threads_count();

    // The loaders open before the trainer, so the envelope leaves room for their reservoirs.
    if (expected_t installed = ul::install_device_pools(); !installed) return fail_out_(installed.description_.view());
    auto [storage, make_status] = ul::gpu_direct_storage_session_t::make(
        allowed_cores > spawned_threads ? allowed_cores - spawned_threads : 1);
    if (!make_status) return fail_out_(make_status.description_.view());
    // Each positive modality of the training mixture gets its own bias, which held-out rows share.
    if (mixture.pairs()) {
        constexpr std::size_t modalities_k =
            std::extent_v<decltype(contrastive_config_t::temperature_group_of_modality)>;
        bool present[modalities_k] = {};
        for (mixture_entry_t const& entry : mixture.datasets) present[std::size_t(entry.modality)] = true;
        u32_t groups = 0;
        for (std::size_t modality = 0; modality != modalities_k; ++modality)
            config.contrastive.temperature_group_of_modality[modality] = present[modality] ? groups++ : 0u;
        config.contrastive.temperature_groups = groups;
    }
    // The batches make room for the longest clique and the densest rows either source reads.
    auto const widen = [&](mixture_loaders_t const& opened) noexcept {
        config.batch.max_clique_segments = fu::max_of(config.batch.max_clique_segments,
                                                      static_cast<u32_t>(opened.clique_segments()));
        config.segments_per_row = fu::max_of(config.segments_per_row,
                                             opened.segments_per_row(config.batch.max_columns_per_row));
    };
    dataset_source_t datasets, held_out;
    synthetic_source_t synthetic;
    batch_source_t training = batch_source_of(synthetic), evaluated = batch_source_of(synthetic);
    u32_t const domain_gpus = static_cast<u32_t>(mesh.topology.shape.gpus_per_colocated_domain);
    if (!config.mixture.empty()) {
        auto [opened, status] = mixture_loaders_t::make(storage, std::move(mixture), config, decoders.get(),
                                                        {static_cast<u32_t>(config.batches_per_fill), domain_gpus},
                                                        entry_draw_t::by_weight_k, loads.stream(0));
        if (!status) return fail_out_(status.description_.view());
        opened.readers = readers.get();
        widen(opened);
        datasets = dataset_source_t {std::move(opened), loads};
        training = batch_source_of(datasets);
    }
    if (config.eval_every && !config.eval_mixture.empty()) {
        // An evaluation scores one batch per GPU, so its fill packs no more than that.
        auto [opened, status] = mixture_loaders_t::make(storage, std::move(held_out_mixture), config, decoders.get(),
                                                        {1u, domain_gpus}, entry_draw_t::by_gpu_k, loads.stream(0));
        if (!status) return fail_out_(status.description_.view());
        widen(opened);
        held_out = dataset_source_t {std::move(opened), loads};
        evaluated = batch_source_of(held_out);
    }

    trainer_t trainer;
    if (expected_t built = trainer_t::make(trainer, mesh, executor, config, devices,
                                           gpu_numerics_of(options.capabilities), training, evaluated);
        !built)
        return fail_out_(built.description_.view());
    envelope_t const& envelope = trainer.envelope;
    f64_t const mebibyte = 1024.0 * 1024.0;
    fmt::println(
        "uform_base: {} rows of {} columns and {} segments per GPU: {:.1f} MiB free, {:.1f} MiB fixed + " //
        "{:.1f} MiB per row, {:.1f} MiB margin, {:.1f} MiB for the reservoirs, the arena reserves {:.1f} MiB",
        envelope.rows, config.batch.max_columns_per_row, trainer.config.batch.max_segments_per_gpu,
        envelope.free_bytes / mebibyte, envelope.fixed_bytes / mebibyte, envelope.row_bytes / mebibyte,
        envelope.margin_bytes / mebibyte,
        (datasets.reservoir_bytes(trainer.config.batch) + held_out.reservoir_bytes(trainer.config.batch)) / mebibyte,
        envelope.reserve_bytes / mebibyte);
    fmt::println("uform_base: multimem tier {}", trainer.domain.description());
    if (!config.resume.empty()) {
        if (expected_t resumed = trainer.resume(config.resume); !resumed) return fail_out_(resumed.description_.view());
        fmt::println("uform_base: resumed from {} at step {}", config.resume, trainer.completed_steps);
    }
    if (trainer.completed_steps < config.cycle_start) {
        fmt::println(stderr, "uform_base: --cycle-start {} is past the {} steps completed; resume a later checkpoint",
                     config.cycle_start, trainer.completed_steps);
        return 1;
    }
    if (!config.mixture.empty() && trainer.completed_steps < config.steps)
        if (expected_t planned = datasets.plan(trainer, run.planned_steps); !planned)
            return fail_out_(planned.description_.view());
    int const stepped = step_(trainer, run, training, evaluated);
    // No host tears its queue pairs down while a peer still awaits its last acknowledgement; a
    // stopped run is a single host's, so it has no peer to wait for.
    if (stepped == 0)
        if (expected_t finished = mesh.topology.barrier("finish", mesh.timeout_seconds); !finished)
            return fail_out_(finished.description_.view());
    return stepped;
}

/** Exits with status 1 after printing that @p flag 's @p value does not parse as @p expected ,
 *  the line every flag table prints. */
template <typename value_type_>
[[noreturn]] static void exit_unparsed_(std::string_view flag, value_type_ const& value,
                                        std::string_view expected) noexcept {
    fmt::println(stderr, "{}=\"{}\" does not parse, expected {}", flag, value, expected);
    std::exit(1);
}

/** The finite non-negative real @p value , or the exit naming @p flag . */
static f32_t weight_or_exit_(std::string_view flag, double value) noexcept {
    if (!std::isfinite(value)) exit_unparsed_(flag, value, "a non-negative real");
    return static_cast<f32_t>(value);
}

/** The finite positive real @p value , or the exit naming @p flag . */
static f32_t positive_or_exit_(std::string_view flag, double value) noexcept {
    if (!std::isfinite(value) || value == 0) exit_unparsed_(flag, value, "a positive real");
    return static_cast<f32_t>(value);
}

/** A name a flag accepts, and what it selects. */
template <an_enumeration value_type_>
struct named_value {
    std::string_view name;
    value_type_ value;
};

/** The objectives @c --objective names. */
static constexpr std::array<named_value<uform_objective_t>, 3> objectives_k {{
    {"masked", uform_objective_masked_k},
    {"contrastive", uform_objective_contrastive_k},
    {"joint", uform_objective_joint_k},
}};

/** The pair losses @c --pair-loss names. */
static constexpr std::array<named_value<uform_pair_loss_form_t>, 4> pair_losses_k {{
    {"derived", uform_pair_loss_form_derived_k},
    {"balanced", uform_pair_loss_form_balanced_k},
    {"ranked", uform_pair_loss_form_ranked_k},
    {"sigmoid", uform_pair_loss_form_sigmoid_k},
}};

/** The names of @p named , in its order, as @c choice_t reads them. */
template <an_enumeration value_type_, std::size_t count_>
static constexpr std::array<std::string_view, count_> names_of_(
    std::array<named_value<value_type_>, count_> const& named) noexcept {
    std::array<std::string_view, count_> names;
    for (std::size_t index = 0; index != count_; ++index) names[index] = named[index].name;
    return names;
}

/** Parse @p argv and its @c UFORM_ variables into a run description, or exit: with status 0 after
 *  the usage on @c --help , with status 1 after one line on a value that does not parse. */
[[nodiscard]] static base_options_t parse_options_(int argc, char const* const* argv) noexcept {
    using tools::choice_t, tools::count_t, tools::flag_t, tools::switch_t;
    base_options_t options;
    trainer_config_t& config = options.config;
    std::size_t constexpr u32_max_k = (std::numeric_limits<u32_t>::max)();
    std::string_view tier_name, mixture, eval_mixture, checkpoint, resume, telemetry;
    count_t steps {config.steps, 0, u32_max_k}, rows {0, 0, u32_max_k},
        warmup_steps {config.warmup_steps, 0, u32_max_k}, cycle_start {config.cycle_start, 0, u32_max_k},
        video_frames {0, 0, u32_max_k}, batches_per_step {config.batches_per_step, 1, u32_max_k},
        batches_per_fill {config.batches_per_fill}, checkpoint_every {config.checkpoint_every, 0, u32_max_k},
        report_every {options.report_every, 0, u32_max_k}, planned_steps {0, 0, u32_max_k},
        eval_every {config.eval_every, 0, u32_max_k};
    // A negative rate is no value a flag parses to, so it stands for the tier's own.
    double learning_rate = -1, late_interaction_weight = config.late_interaction.weight,
           choices_weight = config.choices.weight, brier_weight = config.choices.brier_weight,
           tcr_lambda = config.tcr_lambda, tcr_epsilon_squared = config.tcr_epsilon_squared,
           lipschitz_lambda = config.lipschitz_lambda, grad_spike_threshold = config.grad_spike_threshold;
    std::uint32_t seed = static_cast<std::uint32_t>(config.seed);
    std::array const objective_names = names_of_(objectives_k);
    std::array const pair_loss_names = names_of_(pair_losses_k);
    choice_t objective_choice {objective_names};
    choice_t pair_loss_choice {pair_loss_names};
    switch_t eager = switch_t::absent_k;
    flag_t const flags[] {
        {"--tier", "name", "tiny, small, medium, large or xl: the width, depth, rows and learning rate", &tier_name},
        {"--mixture", "path", "a mixture JSON, or the synthetic tokens or omni draw", &mixture},
        {"--objective", "name", "masked, contrastive or joint: which losses a step relaxes", &objective_choice},
        {"--steps", "count", "the run's length in optimizer steps, counted across resumes", &steps},
        {"--planned-steps", "count", "the length the datasets' caps are spread over, zero for --steps", &planned_steps},
        {"--rows", "count", "rows per GPU, zero to measure them from free memory", &rows},
        {"--learning-rate", "real", "the peak learning rate, the tier's unless given", &learning_rate},
        {"--warmup-steps", "count", "linear warmup steps, zero for a tenth of the cycle up to 400", &warmup_steps},
        {"--cycle-start", "step", "the completed step the warmup and the cosine start over from", &cycle_start},
        {"--seed", "seed", "the run's base seed, which every draw derives from", &seed},
        {"--video-frames", "count", "frames a clip keeps while its picture alone scales, zero to scale both",
         &video_frames},
        {"--batches-per-step", "count", "batches a GPU encodes in one step for one contrastive loss over all of them",
         &batches_per_step},
        {"--batches-per-fill", "count", "steps' batches one data fill packs per GPU and mixes, at most 32",
         &batches_per_fill},
        {"--pair-loss", "name", "the contrastive pair loss, each starting at its own logit scale", &pair_loss_choice},
        {"--late-interaction-weight", "real", "the late-interaction loss's weight, zero for none",
         &late_interaction_weight},
        {"--choices-weight", "real", "the calibrated choices' weight, zero for none", &choices_weight},
        {"--brier-weight", "real", "the Brier term's weight beside the choices' cross-entropy", &brier_weight},
        {"--tcr-lambda", "real", "the Total Coding Rate's weight, zero for none", &tcr_lambda},
        {"--tcr-epsilon-squared", "real", "the Total Coding Rate's positive distortion target", &tcr_epsilon_squared},
        {"--lipschitz-lambda", "real", "the Lipschitz penalty's weight, zero for none", &lipschitz_lambda},
        {"--grad-spike-threshold", "real", "the gradient-norm spike that fails a step, zero for none",
         &grad_spike_threshold},
        {"--checkpoint", "path", "where the checkpoint is written, none unless given", &checkpoint},
        {"--checkpoint-every", "count", "steps between checkpoints, zero for the last alone", &checkpoint_every},
        {"--report-every", "count", "steps between telemetry lines, zero for none", &report_every},
        {"--eval-every", "count", "steps between held-out evaluations, zero for none", &eval_every},
        {"--eval-mixture", "path", "the mixture JSON the held-out evaluations draw from", &eval_mixture},
        {"--resume", "path", "a checkpoint to continue from, at its saved step", &resume},
        {"--telemetry", "names", "signals or timings, comma-separated: the extra ledger channels", &telemetry},
        {"--eager", "", "run every step eagerly, without capturing the model region", &eager},
    };
    tools::parse_or_exit(argc, argv, "uform_base --tier <name> [flags]", flags);

    trainer_tier_t const* tier = nullptr;
    for (trainer_tier_t const& known : trainer_tiers_k)
        if (tier_name == known.name) tier = &known;
    if (tier_name.empty())
        fmt::println(stderr, "uform_base: pass --tier tiny, small, medium, large or xl"), std::exit(1);
    if (!tier) exit_unparsed_("--tier", tier_name, "tiny, small, medium, large or xl");
    config.tier = *tier;
    config.hidden = tier->hidden, config.depth = tier->depth;
    config.learning_rate = learning_rate < 0 ? tier->learning_rate
                                             : positive_or_exit_("--learning-rate", learning_rate);
    // Every tier trains the nested prefixes 64…1024 that fit its width, then the full width.
    for (u32_t width = 64u; width <= (tier->hidden < 1024u ? tier->hidden : 1024u) && width != tier->hidden;
         width *= 2u)
        config.contrastive.matryoshka_dimensions[config.contrastive.matryoshka_count++] = width;
    config.contrastive.matryoshka_dimensions[config.contrastive.matryoshka_count++] = tier->hidden;

    if (mixture.ends_with(".json")) config.mixture = mixture;
    else if (mixture == "omni") {
        // The omni preset: 8-pixel RGB patches, 2-frame RGB tubes, 320-sample audio frames.
        config.batch.image = ue::image_batch_shape_t {8u, 3u};
        config.batch.video = ue::video_batch_shape_t {8u, 3u, 2u};
        config.batch.audio = ue::audio_batch_shape_t {320u, 16000u};
    }
    else if (!mixture.empty() && mixture != "tokens")
        exit_unparsed_("--mixture", mixture, "a path ending in .json, tokens or omni");
    if (!eval_mixture.empty() && !eval_mixture.ends_with(".json"))
        exit_unparsed_("--eval-mixture", eval_mixture, "a path ending in .json");
    config.eval_mixture = eval_mixture;
    config.checkpoint = checkpoint;
    config.resume = resume;
    for (std::string_view names = telemetry; !names.empty();) {
        std::size_t const comma = names.find(',');
        std::string_view const name = names.substr(0, comma);
        if (name == "signals") config.telemetry_channels |= telemetry_signals_k;
        else if (name == "timings") config.telemetry_channels |= telemetry_timings_k;
        else exit_unparsed_("--telemetry", telemetry, "signals or timings, comma-separated");
        names = comma == std::string_view::npos ? std::string_view {} : names.substr(comma + 1);
    }

    switch (objectives_k[objective_choice.selected].value) {
    case uform_objective_masked_k: config.objective = objective_t::masked_k; break;
    case uform_objective_contrastive_k: config.objective = objective_t::contrastive_k; break;
    case uform_objective_joint_k: config.objective = objective_t::joint_k; break;
    }
    uform_pair_loss_form_t const pair_loss = pair_losses_k[pair_loss_choice.selected].value;
    switch (pair_loss) {
    case uform_pair_loss_form_derived_k: break; // the configuration's own
    case uform_pair_loss_form_balanced_k:
        config.contrastive.pair_loss = contrastive_pair_loss_form_t::balanced_k;
        break;
    case uform_pair_loss_form_ranked_k: config.contrastive.pair_loss = contrastive_pair_loss_form_t::ranked_k; break;
    case uform_pair_loss_form_sigmoid_k: config.contrastive.pair_loss = contrastive_pair_loss_form_t::sigmoid_k; break;
    }
    // Each form starts at its own logit scale.
    uform_contrastive_t contrastive_defaults;
    uform_contrastive_defaults(pair_loss, &contrastive_defaults);
    config.contrastive.inverse_temperature = contrastive_defaults.inverse_temperature;
    config.contrastive.bias = contrastive_defaults.bias;
    config.steps = static_cast<u32_t>(steps.value);
    if (planned_steps.value != 0 && planned_steps.value < steps.value)
        exit_unparsed_("--planned-steps", planned_steps.value, "zero or no fewer than --steps");
    options.planned_steps = static_cast<u32_t>(planned_steps.value != 0 ? planned_steps.value : steps.value);
    config.batch.max_rows_per_gpu = static_cast<u32_t>(rows.value);
    config.warmup_steps = static_cast<u32_t>(warmup_steps.value);
    if (cycle_start.value > steps.value) exit_unparsed_("--cycle-start", cycle_start.value, "a step within --steps");
    config.cycle_start = static_cast<u32_t>(cycle_start.value);
    config.batches_per_step = static_cast<u32_t>(batches_per_step.value);
    config.seed = seed;
    config.batch.video.frames = static_cast<u32_t>(video_frames.value);
    if (batches_per_fill.value > max_gpus_per_host_k)
        exit_unparsed_("--batches-per-fill", batches_per_fill.value, "at most 32 batches, as many as one mix takes");
    config.batches_per_fill = batches_per_fill.value;
    config.checkpoint_every = static_cast<u32_t>(checkpoint_every.value);
    options.report_every = static_cast<u32_t>(report_every.value);
    config.eval_every = static_cast<u32_t>(eval_every.value);
    config.late_interaction.weight = weight_or_exit_("--late-interaction-weight", late_interaction_weight);
    config.choices.weight = weight_or_exit_("--choices-weight", choices_weight);
    config.choices.brier_weight = weight_or_exit_("--brier-weight", brier_weight);
    config.tcr_lambda = weight_or_exit_("--tcr-lambda", tcr_lambda);
    config.tcr_epsilon_squared = positive_or_exit_("--tcr-epsilon-squared", tcr_epsilon_squared);
    config.lipschitz_lambda = weight_or_exit_("--lipschitz-lambda", lipschitz_lambda);
    config.grad_spike_threshold = weight_or_exit_("--grad-spike-threshold", grad_spike_threshold);
    if (eager == switch_t::present_k) config.capture = eager_k;
    return options;
}

int main(int argc, char** argv) {
    // Lazy module loading deadlocks against the InfiniBand doorbell kernels' flag spins (see the
    // mixer and base conformance suites); eager loading before `cuInit` front-loads every module.
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    // The trainer's telemetry writes the descriptor directly, so every line here flushes at once.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    base_options_t run = parse_options_(argc, argv);
    trainer_config_t& config = run.config;
    mixture_t mixture;
    if (!config.mixture.empty()) {
        auto [training_mixture, status] = mixture_t::read(config.mixture);
        if (!status) return fail_out_(status.description_.view());
        mixture = std::move(training_mixture);
        bool queried = false;
        for (mixture_entry_t const& entry : mixture.datasets)
            if (auto const* const paired = std::get_if<paired_columns_t>(&entry.columns))
                for (late_interaction_side_t const side :
                     {paired->sides.anchor, paired->sides.positive_target, paired->sides.negative_target})
                    queried |= side == late_interaction_side_t::query_k ||
                               side == late_interaction_side_t::query_and_document_k;
        if (config.late_interacts() && !queried) {
            fmt::println(stderr,
                         "uform_base: late interaction needs query rows, but no entry of {} names a `query` side; " //
                         "add \"query\": \"anchor\" to an entry or pass --late-interaction-weight 0",
                         config.mixture);
            return 1;
        }
        config.batch = mixture.shape(config.batch);
        fmt::println("uform_base: mixture {} of {} datasets from {}", mixture.name, mixture.datasets.size(),
                     config.mixture);
    }
    if (config.chooses() && !config.batch.max_choices_per_segment)
        return fail_out_("--choices-weight needs a mixture with a \"choices\" entry; pass one or --choices-weight 0");
    config.batch.max_columns_per_row = config.tier.columns;
    fmt::println("uform_base: tier {}: hidden {}, depth {}, {} columns", config.tier.name, config.hidden, config.depth,
                 config.batch.max_columns_per_row);
    // The library never reads the environment, so the launcher contract places this process here.
    mesh_options_t options;
    options.host_domain_index = host_domain_index_from_environment();
    options.host_domain_count = host_domain_count_from_environment();
    if (char const* multimem = std::getenv("UFORM_GPUS_PER_MULTIMEM_DOMAIN"); multimem != nullptr)
        options.gpus_per_multimem_domain = static_cast<u32_t>(std::atoi(multimem));
    if (char const* directory = std::getenv("UFORM_EXCHANGE_DIR"); directory != nullptr)
        options.directory = sz::string_view_t {directory, std::strlen(directory)};
    if (char const* job = std::getenv("UFORM_JOB_ID"); job != nullptr)
        options.job = sz::string_view_t {job, std::strlen(job)};
    // Hosts step in lockstep, so only a lone host may leave the loop at a step of its own choosing.
    if (options.host_domain_count == 1) {
        std::signal(SIGINT, tools::request_stop);
        std::signal(SIGTERM, tools::request_stop);
    }
    return train_(run, options, std::move(mixture));
}
