/**
 *  @file test/base.cu
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief The Base training conformance test: builds the same @ref trainer_t the binary and the C
 *      verbs drive and asserts the invariants the loop never checks — deep replay conformance for
 *      tokens and omni mixtures, and a sweep over media subsets, row budgets, model-region modes.
 *
 *  This is a test: a plain @c int @c main runs every case through @ref run_test_case , consuming
 *  @c uform/train/trainer.hpp 's typed surface instead of copying the driver. Two meshes are made
 *  once in @c main — the bootstrapped world and a one-GPU narrowing of it — and every case builds
 *  its own trainer over one of them, exactly as the C verbs compose production. Launched under
 *  Slurm via @c scripts/slurm/test_base-4-8-16.sbatch , the same binary runs the distributed
 *  tiers: @c main honors @c UFORM_HOST_DOMAIN_COUNT , so a two-node world exercises the InfiniBand
 *  reduce under every case below.
 *
 *  The case matrix:
 *
 *      - @ref test_learning_rate_schedule — the warmup / cosine policy's properties, pure host
 *        math, no GPU.
 *      - @ref test_base_conformance covers the tokens and omni mixtures at full width.
 *      - @ref mixture_sweep covers every media subset on the one-GPU mesh, then at full width.
 *      - @ref test_loss_window — telemetry averages the steps since its last read.
 *      - @ref test_graph_capture — the capture contract holds and two replays agree, on the
 *        one-GPU mesh.
 *      - @ref test_choices_replay — choices alone replay through the items source: their term
 *        falls.
 *      - @ref test_spectrum_spike : the pooled-code regularizers ride a contrastive step, and a
 *        forced gradient spike refuses the next step with the weights untouched.
 *      - @ref test_spectrum_world : on two or more GPUs every rank reaches the same coding rate
 *        bitwise, matching one GPU holding every row; a one-GPU world skips it.
 *
 *  @ref test_base_conformance checks six things at full width: @b A every replica bitwise-matches
 *  the lead, @b B every member's barrier round advanced and they all agree, @b C an eager trainer
 *  of the same seed lands on the captured run, @b D each head's loss fell between its first and
 *  last scored steps, @b E every live head's loss read nonzero at least once, @b F the captured
 *  window moved the weights off their seed.
 *
 *  @ref mixture_sweep runs two width tiers: every media subset (2³) crossed with one-row and
 *  two-row budgets on the one-GPU mesh (plus the uneven five-row and 96-column omni corners), then
 *  every subset again at the bootstrapped world's full width. Each cell steps eagerly, then
 *  captures and replays over the same trainer, so both model-region modes run under every mixture.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath>   // `std::isfinite`
#include <cstdlib> // `std::getenv`, `std::strtod`
#include <cstring> // `std::memcmp`, `std::memcpy`, `std::strlen`

#include <span>    // `std::span` — device lists
#include <utility> // `std::pair`
#include <vector>  // `std::vector` — the world's pooled rows and coding rates

#include <cuda.h> // `cuInit`, `cuStreamSynchronize`

#include "uform/train/trainer.hpp" // `trainer_config_t`, `trainer_t`, `mesh_t`, `synthetic_source_t`

#include "train/numerics.hpp" // `gpu_numerics_of`

#include "harness.hpp" // `run_test_case`, `expect_true`

namespace ue = unum::uform::encoder;
using ue::audio_batch_shape_t;
using ue::image_batch_shape_t;
using ue::modality_t;
using ue::multimodal_batch_on_cpu_t;
using ue::multimodal_batch_shape_t;
using ue::video_batch_shape_t;
using namespace unum::uform::utilities;
using namespace unum::uform::train;
namespace ut = unum::uform::train;
using namespace unum::uform::test;

/** The data a test geometry batches: text tokens alone, or every media slice as well. */
enum class test_mixture_t : bool { tokens_k, omni_k };

/**
 *  @brief The tiny shared geometry — @c depth=2 , @c hidden=256 , @c 16 steps, and a two-step
 *      warmup so even the tiny run crosses both schedule phases.
 *
 *  Tokens ride a @c 2×64 rectangle; the omni variant fills every media slice over a @c 4×64 one, so
 *  the keyed partition holds all four modalities live at every step and the composite loss measures
 *  the same mixture throughout — descent stays comparable. Sixteen steps, because descent is
 *  asserted on the @b world mean: at a 16-GPU world the data spreads twice as wide as one box's,
 *  and the eight-step horizon left the token head's early-vs-late comparison genuinely marginal (a
 *  ~0.7% rise on the world mean) while every machinery invariant held.
 */
[[nodiscard]] static trainer_config_t test_geometry_(test_mixture_t mixture, u64_t seed) noexcept {
    trainer_config_t config;
    config.seed = seed;
    config.batch = multimodal_batch_shape_t {2u, 2u, 64u};
    if (mixture == test_mixture_t::omni_k) {
        config.batch = multimodal_batch_shape_t {4u, 4u, 64u};
        config.batch.image = image_batch_shape_t {8u, 3u};
        config.batch.video = video_batch_shape_t {8u, 3u, 2u, 1u};
        config.batch.audio = audio_batch_shape_t {256u, 16000u};
    }
    config.depth = 2;
    config.hidden = 256;
    config.steps = 16;
    config.warmup_steps = 2;
    // Sixteen toy-width steps need the rate the descent checks were calibrated at, not a tier's.
    config.learning_rate = 5.0e-3f;
    config.telemetry_channels = telemetry_losses_k | telemetry_signals_k | telemetry_rounds_k;
    return config;
}

/** One width tier: the mesh every cell of the tier builds its trainer over, the executor whose
 *  streams it queues on, the devices it drives, and the kernels they call. */
struct tier_t {
    mesh_t& mesh;
    cuda_executor_t& streams;
    std::span<i32_t const> devices;
    ut::gpu_numerics_t numerics;
};

/**
 *  @brief Narrow the bootstrapped @p world into @p placed : this process alone drives its first
 *      @p gpus GPUs as an isolated one-host-domain mesh — the sweep's cheap tier and the
 *      capture case's world.
 *
 *  Safe because a single-host topology has no rendezvous state; the one cross-field invariant
 *  is that @c host_domains sizes to @c shape.host_domain_count() .
 */
[[nodiscard]] static expected_t narrow_mesh_(mesh_t& placed, mesh_topology_t const& world, u32_t gpus) noexcept {
    placed.topology.shape.gpus_per_host_domain = gpus;
    placed.topology.shape.gpus_per_multimem_domain = gpus;
    placed.topology.shape.gpus_per_colocated_domain = gpus;
    placed.topology.host_domain_index = 0;
    if (st::failed(placed.topology.host_domains.resize(1)))
        return expected_t::fail(status_code_t::out_of_memory_k, "narrowed host-domain table allocation failed");
    placed.topology.host_domains[0] = world.host_domains[world.host_domain_index];
    placed.topology.host_domains[0].host_domain_index = 0;
    placed.topology.host_domains[0].device_count = gpus;
    auto [colocated, status] = colocated_domain_t::make(placed.topology);
    if (!status) return expected_t::fail(std::move(status));
    placed.colocated = std::move(colocated);
    return {};
}

/** The world's health, owned by @c main and threaded by reference into every case:
 *  a device-side fault poisons the local context (every later case fails with the same unrelated
 *  "unspecified launch failure"), and a dead peer domain makes every later rendezvous wait its full
 *  deadline — either way the first detection reports once and the remaining cases return
 *  immediately, so a faulted run finishes in seconds instead of minutes. */
struct world_health_t {

    /** Cleared at the first poisoned-context or unresponsive-peer detection; later cases skip. */
    bool alive = true;

    /** Consecutive trainer bring-up failures — a healthy world never fails one, so two in a row
     *  mean the peer domain is gone. */
    u32_t consecutive_setup_failures = 0;
};

/** The reason every case after the first unhealthy detection skips with. */
inline constexpr char const* world_unhealthy_k = "needs a healthy world";

/**
 *  @brief Probe @p health before a case: report the first poisoned-context or unresponsive-peer
 *      detection once, and tell every later case to return immediately.
 *  @param[in,out] health The world's health record, cleared at the first detection.
 */
[[nodiscard]] static bool world_still_healthy_(world_health_t& health) noexcept {
    if (!health.alive) return false;
    if (health.consecutive_setup_failures >= 2u) {
        health.alive = false;
        expect_true(false, "peer domain unresponsive — aborting the remaining cases");
        return false;
    }
    int const lead[] = {0};
    auto [probe, status] = spawn_test_executor(lead);
    if (status) return true;
    health.alive = false;
    expect_true(false, "device context poisoned — aborting the remaining cases: {}", status.description_);
    return false;
}

/** Build @p placed over @p tier for @p config , fed by @p training , and tally in @p health what
 *  failed bringing it up. */
[[nodiscard]] static expected_t make_trainer_(trainer_t& placed, tier_t tier, trainer_config_t const& config,
                                              world_health_t& health, batch_source_t training = {}) noexcept {
    expected_t built = trainer_t::make(placed, tier.mesh, tier.streams, config, tier.devices, tier.numerics, training);
    health.consecutive_setup_failures = built ? 0u : health.consecutive_setup_failures + 1u;
    return built;
}

/** Enqueue steps @b [begin,end) of the synthetic loop. */
[[nodiscard]] static expected_t run_steps_(trainer_t& trainer, u32_t begin, u32_t end) noexcept {
    synthetic_source_t source;
    step_report_t report;
    for (u32_t ordinal = begin; ordinal != end; ++ordinal)
        if (expected_t stepped = trainer.step(batch_source_of(source), optimizer_step_t {ordinal}, report); !stepped)
            return stepped;
    return {};
}

/** DtoH one replica's whole registration list into a byte-comparable host array — the snapshot
 *  behind assertions A, C, and the gradient-propagation check. */
[[nodiscard]] static expected<st::basic_vector<bf16_t>> snapshot_weights_(
    st::basic_vector<differentiable_weights_t> const& weights, executor_stream_t& stream) noexcept {
    using result_t = expected<st::basic_vector<bf16_t>>;
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "context entry failed");
    std::span<differentiable_weights_t const> const list = weights;
    std::size_t total = 0, largest = 0;
    for (differentiable_weights_t const& matrix : list) {
        std::size_t const scalars = matrix.weights.numel();
        total += scalars;
        largest = fu::max_of(largest, scalars);
    }
    st::basic_vector<bf16_t> host;
    if (st::failed(host.resize(st::assume_uninitialized, total)))
        return result_t::fail(status_code_t::out_of_memory_k, "snapshot allocation failed");
    nk::tensor<bf16_t, cuda_pinned_allocator<bf16_t>, 1> staging =
        make_uninitialized<nk::tensor<bf16_t, cuda_pinned_allocator<bf16_t>, 1>>({largest});
    if (!staging) return result_t::fail(status_code_t::out_of_memory_k, "pinned staging allocation failed");
    std::size_t cursor = 0;
    for (differentiable_weights_t const& matrix : list) {
        std::size_t const scalars = matrix.weights.numel();
        if (nk::failed(staging.resize({scalars})))
            return result_t::fail(status_code_t::out_of_memory_k, "staging resize failed");
        nk::tensor_view<bf16_t, 1> const source = matrix.weights.flatten<1>();
        if (expected_t copied = copy_device_to_host(source, staging.span(), stream); !copied)
            return result_t::fail(std::move(copied));
        if (CUresult result = cuStreamSynchronize(native_stream(stream)); result != CUDA_SUCCESS)
            return cuda_failure<st::basic_vector<bf16_t>>(result, "snapshot drain failed");
        std::memcpy(host.data() + cursor, staging.data(), scalars * sizeof(bf16_t));
        cursor += scalars;
    }
    return result_t {std::move(host)};
}

/** DtoH the lead replica's shared @c d(normalized) - the score output whose two captured
 *  replays must agree. */
[[nodiscard]] static expected<st::basic_vector<bf16_t>> snapshot_grad_(base_replica_t& replica,
                                                                       executor_stream_t& stream) noexcept {
    using result_t = expected<st::basic_vector<bf16_t>>;
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "context entry failed");
    bf16r2_view_t const view = replica.normalized_grad.view();
    std::size_t const scalars = static_cast<std::size_t>(view.extent(0)) * view.extent(1);
    nk::tensor<bf16_t, cuda_pinned_allocator<bf16_t>, 1> staging =
        make_uninitialized<nk::tensor<bf16_t, cuda_pinned_allocator<bf16_t>, 1>>({scalars});
    if (!staging) return result_t::fail(status_code_t::out_of_memory_k, "pinned staging allocation failed");
    if (expected_t copied = copy_device_to_host(view.flatten<1>(), staging.span(), stream); !copied)
        return result_t::fail(std::move(copied));
    if (CUresult result = cuStreamSynchronize(native_stream(stream)); result != CUDA_SUCCESS)
        return cuda_failure<st::basic_vector<bf16_t>>(result, "snapshot drain failed");
    st::basic_vector<bf16_t> host;
    if (st::failed(host.resize(st::assume_uninitialized, scalars)))
        return result_t::fail(status_code_t::out_of_memory_k, "snapshot allocation failed");
    std::memcpy(host.data(), staging.data(), scalars * sizeof(bf16_t));
    return result_t {std::move(host)};
}

/** Bytewise-equal two snapshots, as replicas fed one all-reduced gradient must agree exactly. */
[[nodiscard]] static bool snapshots_match_(st::basic_vector<bf16_t> const& left,
                                           st::basic_vector<bf16_t> const& right) noexcept {
    return left.size() == right.size() && std::memcmp(left.data(), right.data(), left.size() * sizeof(bf16_t)) == 0;
}

/** Two snapshots agree within 1% of the first's peak, for runs whose reductions may add
 *  in any order. */
[[nodiscard]] static bool snapshots_near_(st::basic_vector<bf16_t> const& left,
                                          st::basic_vector<bf16_t> const& right) noexcept {
    if (left.size() != right.size()) return false;
    f32_t largest = 0.0f, worst = 0.0f;
    for (std::size_t index = 0; index != left.size(); ++index) {
        f32_t const expected_value = __bfloat162float(left[index]);
        largest = fu::max_of(largest, std::fabs(expected_value));
        worst = fu::max_of(worst, std::fabs(expected_value - __bfloat162float(right[index])));
    }
    return worst <= 1.0e-2f * largest;
}

/** The warmup / cosine policy's own properties, pure host math: a strictly monotone ramp topping
 *  out exactly at the peak, a never-rising decay bounded by @b [floor, peak] , and a tail settling
 *  onto the floor. A second cycle repeats the first from its own start. */
static void test_learning_rate_schedule() {
    trainer_config_t config;
    config.seed = test_run.settings.seed;
    config.learning_rate = 1.0e-3f;
    config.min_learning_rate = 1.0e-5f;
    config.warmup_steps = 10;
    config.steps = 100;

    bool ramp_monotone = true;
    for (u32_t ordinal = 1; ordinal < config.warmup_steps; ++ordinal)
        ramp_monotone = ramp_monotone && config.learning_rate_for(optimizer_step_t {ordinal}) >
                                             config.learning_rate_for(optimizer_step_t {ordinal - 1u});
    expect_true(ramp_monotone, "the warmup ramp is strictly monotone");
    f32_t const peak = config.learning_rate_for(optimizer_step_t {config.warmup_steps - 1u});
    expect_true(peak == config.learning_rate, "the ramp tops out exactly at the peak: got {} want {}", peak,
                config.learning_rate);

    bool decay_monotone = true, bounded = true;
    f32_t previous = peak;
    for (u32_t ordinal = config.warmup_steps; ordinal < config.steps; ++ordinal) {
        f32_t const rate = config.learning_rate_for(optimizer_step_t {ordinal});
        decay_monotone = decay_monotone && rate <= previous;
        bounded = bounded && rate >= config.min_learning_rate && rate <= config.learning_rate;
        previous = rate;
    }
    expect_true(decay_monotone, "the cosine decay never rises");
    expect_true(bounded, "every decay rate stays within the floor-to-peak band");
    f32_t const tail = config.learning_rate_for(optimizer_step_t {config.steps - 1u});
    expect_true(tail <= config.min_learning_rate * 1.1f, "the tail settles onto the floor: got {} want <= {}", tail,
                config.min_learning_rate * 1.1f);

    // The whole curve as three rates, so a cycle starting at zero stays the one-cycle schedule.
    std::pair<u32_t, f32_t> const pinned[] = {{0u, 1.0e-4f}, {55u, 5.05e-4f}, {99u, 1.030154e-05f}};
    for (auto const& [ordinal, want] : pinned) {
        f32_t const rate = config.learning_rate_for(optimizer_step_t {ordinal});
        expect_true(std::fabs(rate - want) <= 1.0e-6f * want, "step {} reads {} want {}", ordinal, rate, want);
    }

    trainer_config_t second = config;
    second.cycle_start = 7500, second.steps = 7600;
    for (u32_t ordinal = 0; ordinal < config.steps; ++ordinal) {
        f32_t const rate = second.learning_rate_for(optimizer_step_t {second.cycle_start + ordinal});
        f32_t const first = config.learning_rate_for(optimizer_step_t {ordinal});
        expect_true(rate == first, "step {} of a second cycle reads {}, of the first {}", ordinal, rate, first);
    }
    second.warmup_steps = 0;
    f32_t const derived = second.learning_rate_for(optimizer_step_t {second.cycle_start + 9u});
    expect_true(derived == second.learning_rate, "the derived warmup is a tenth of the cycle: got {} want {}", derived,
                second.learning_rate);
}

/** The checkpoint naming contract over one built replica: the registration list holds the semantic
 *  per-weight names every SafeTensors parser keys by (under the driver's @c model. prefix), derived
 *  from @p config and asserted in full order — a @c fill reorder or rename fails loudly here before
 *  it silently re-keys a checkpoint. Piggybacks on an already-built trainer, so it costs no
 *  bring-up of its own. */
static void check_weight_naming_(char const* label, trainer_config_t const& config,
                                 std::span<differentiable_weights_t const> weights) {
    std::size_t index = 0;
    auto expect = [&](sz::string_view_t want) {
        if (index >= weights.size()) {
            expect_true(false, "[{}] weight {} missing: want {}", label, index, want);
            return;
        }
        expect_true(weights[index].name.view() == want, "[{}] weight {}: got {} want {}", label, index,
                    weights[index].name.view(), want);
        ++index;
    };
    expect("embedding");
    if (config.batch.contains(modality_t::image_k)) expect("image_projection");
    if (config.batch.contains(modality_t::video_k)) expect("video_projection");
    if (config.batch.contains(modality_t::audio_k)) expect("audio_projection");
    sz::string_t name;
    for (u32_t layer_index = 0; layer_index != config.depth; ++layer_index)
        for (sz::string_view_t part : {"qkv", "out", "gate_up", "down", "pre_norm", "post_norm"}) {
            name.clear();
            if (!expect_true(format_into(name, "blocks.{}.{}", layer_index, part), "[{}] weight name format failed",
                             label))
                return;
            expect(name.view());
        }
    expect("final_norm");
    expect("pool_query");
    expect("head.norm");
    expect("head.fc1");
    expect("head.fc2");
    expect("masked_tokens");
    if (config.batch.contains(modality_t::image_k)) expect("masked_image");
    if (config.batch.contains(modality_t::video_k)) expect("masked_video");
    if (config.batch.contains(modality_t::audio_k)) expect("masked_audio");
    expect_true(index == weights.size(), "[{}] registration count: got {} want {}", label, weights.size(), index);
}

/** Bring up a captured trainer for one mixture, run its loop reading telemetry every step, and fold
 *  the invariants A, B, D, E and F into the run; then an eager trainer of the same seed checks C.
 *  D and E read the ledger's running loss statistics — every local member's sample mass, not a
 *  lead-only coin flip. */
static case_result_t test_base_conformance(world_health_t& health, char const* label, trainer_config_t const& config,
                                           tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    mesh_topology_t const& topology = tier.mesh.topology;
    st::basic_vector<bf16_t> captured_lead;
    {
        trainer_t trainer;
        if (expected_t built = make_trainer_(trainer, tier, config, health);
            !expect_true(built, "[{}] trainer bring-up: {}", label, built.description_))
            return {};
        u32_t const gpus = static_cast<u32_t>(trainer.replicas.size());
        check_weight_naming_(label, config, trainer.replicas[0].weights);

        // Assertion F's reference: the lead replica's freshly seeded weights, untouched
        // by the capture.
        auto [seed_lead, snapshot_seed_lead_status] = snapshot_weights_(trainer.replicas[0].weights,
                                                                        trainer.streams->stream(0));
        if (!expect_true(snapshot_seed_lead_status, "[{}] seed snapshot: {}", label,
                         snapshot_seed_lead_status.description_))
            return {};

        // The captured run, telemetry every step. A midpoint snapshot splits the run into two
        // halves; assertion D compares their sample-weighted means, so a head scored on only some
        // steps contributes its whole sample mass, not one noisy endpoint.
        telemetry_probe_t const head_probes[4] = {trainer.probes.token, trainer.probes.image, trainer.probes.video,
                                                  trainer.probes.audio};
        telemetry_loss_stats_t mid_stats[4] {};
        synthetic_source_t source;
        step_report_t report;
        for (u32_t ordinal = 0; ordinal != config.steps; ++ordinal) {
            if (expected_t ran = trainer.step(batch_source_of(source), optimizer_step_t {ordinal}, report);
                !expect_true(ran, "[{}] captured step {}: {}", label, ordinal, ran.description_))
                return {};
            if (auto const drained = trainer.telemetry(optimizer_step_t {ordinal});
                !expect_true(drained, "[{}] telemetry {}: {}", label, ordinal, drained.description_))
                return {};
            if (ordinal + 1u == config.steps / 2u)
                for (u32_t head = 0; head != 4u; ++head) mid_stats[head] = trainer.ledger.losses(head_probes[head]);
        }
        telemetry_loss_stats_t end_stats[4] {};
        for (u32_t head = 0; head != 4u; ++head) end_stats[head] = trainer.ledger.losses(head_probes[head]);

        // At multi-domain worlds a node's telemetry sees only its slice of the objective the
        // optimizer minimizes — a local half can rise while the world mean falls, and that is
        // descent, not a defect. Fold every host_domain's summands through the mesh exchange, so D
        // judges the world mean and every node reaches the same verdict.
        u32_t const host_domains = static_cast<u32_t>(topology.host_domains.size());
        if (host_domains > 1u) {
            sz::string_t mine;
            bool formatted = true;
            for (u32_t head = 0; head != 4u; ++head)
                formatted = formatted &&
                            format_into(mine, "{:.17e} {:.17e} {:.17e} {:.17e} {}\n", mid_stats[head].weighted_sum,
                                        mid_stats[head].weight, end_stats[head].weighted_sum, end_stats[head].weight,
                                        end_stats[head].scored_steps);
            sz::string_t key;
            formatted = formatted && static_cast<bool>(format_into(key, "conformance.{}.loss_summands", label));
            if (!expect_true(formatted, "[{}] loss-summand exchange formatting failed", label)) return {};
            if (expected_t published = topology.publish_text(key.view(), mine.view());
                !expect_true(published, "[{}] loss-summand publish: {}", label, published.description_))
                return {};
            telemetry_loss_stats_t world_mid[4] {}, world_end[4] {};
            for (u32_t domain_index = 0; domain_index != host_domains; ++domain_index) {
                sz::string_t text;
                if (domain_index == topology.host_domain_index) {
                    if (!expect_true(!sz::failed(text.assign(mine.view())), "[{}] loss-summand staging failed", label))
                        return {};
                }
                else if (expected_t arrived = topology.await_text(domain_index, key.view(), text, wait_limit_k.count());
                         !expect_true(arrived, "[{}] loss-summand exchange: {}", label, arrived.description_))
                    return {};
                char const* cursor = text.c_str();
                for (u32_t head = 0; head != 4u; ++head) {
                    char* next = nullptr;
                    world_mid[head].weighted_sum += std::strtod(cursor, &next); // vendor-boundary: libc parse
                    world_mid[head].weight += std::strtod(next, &next);         // vendor-boundary
                    world_end[head].weighted_sum += std::strtod(next, &next);   // vendor-boundary
                    world_end[head].weight += std::strtod(next, &next);         // vendor-boundary
                    world_end[head].scored_steps += static_cast<u64_t>(std::strtod(next, &next)); // vendor-boundary
                    cursor = next;
                }
            }
            for (u32_t head = 0; head != 4u; ++head) {
                mid_stats[head] = world_mid[head];
                end_stats[head] = world_end[head];
            }
        }
        if (expected_t drained = trainer.synchronize();
            !expect_true(drained, "[{}] drain: {}", label, drained.description_))
            return {};
        auto [lead, snapshot_lead_status] = snapshot_weights_(trainer.replicas[0].weights, trainer.streams->stream(0));
        if (!expect_true(snapshot_lead_status, "[{}] lead snapshot: {}", label, snapshot_lead_status.description_))
            return {};
        captured_lead = std::move(lead);

        // A — every replica byte-matches the lead. Vacuous at one GPU (the peer loop is empty), but
        // the run stands.
        bool replicas_identical = true;
        for (u32_t member_index = 1; member_index < gpus; ++member_index) {
            auto [peer, snapshot_peer_status] = snapshot_weights_(trainer.replicas[member_index].weights,
                                                                  trainer.streams->stream(member_index));
            replicas_identical = replicas_identical && snapshot_peer_status && snapshots_match_(peer, captured_lead);
        }
        expect_true(replicas_identical, "[{}] every replica matches the lead bitwise (A)", label);

        // B — every member's own barrier round advanced off zero, never moved backwards, and they
        // all agree: the ledger's monotone round rows hold all three (each member's scalar counts
        // its own barriers).
        auto [lead_round, read_lead_round_status] = trainer.ledger.row(trainer.probes.rounds[0],
                                                                       trainer.streams->stream(0));
        bool rounds_read = static_cast<bool>(read_lead_round_status), round_uniform = true, round_monotone = true;
        for (u32_t member_index = 0; member_index < gpus; ++member_index) {
            auto [member_round, read_member_round_status] = trainer.ledger.row(trainer.probes.rounds[member_index],
                                                                               trainer.streams->stream(member_index));
            rounds_read = rounds_read && read_member_round_status;
            round_uniform = round_uniform && read_member_round_status && read_lead_round_status &&
                            member_round.last_scalar == lead_round.last_scalar;
            round_monotone = round_monotone && read_member_round_status && member_round.violations == 0u;
        }
        expect_true(rounds_read && lead_round.last_scalar > 0.0f, "[{}] barrier round advanced off zero: got {} (B)",
                    label, rounds_read ? lead_round.last_scalar : 0.0f);
        expect_true(round_uniform, "[{}] barrier round reads identically through every member (B)", label);
        expect_true(round_monotone, "[{}] no member's barrier round ever moved backwards (B)", label);

        // D — per live head, the sample-weighted mean of the run's late half fell below
        // the early half's;
        //     the late half is a subtraction of two monotone snapshots. A head both halves scored votes;
        //     the sums of voting heads decide. Loose by design — one deterministic descent, not convergence.
        f64_t early_mean_sum = 0.0, late_mean_sum = 0.0;
        u32_t voting_heads = 0;
        for (u32_t head = 0; head != 4u; ++head) {
            f64_t const early_weight = mid_stats[head].weight;
            f64_t const late_weight = end_stats[head].weight - mid_stats[head].weight;
            if (early_weight == 0.0 || late_weight == 0.0) continue; // unscored half — E guards coverage
            early_mean_sum += mid_stats[head].weighted_sum / early_weight;
            late_mean_sum += (end_stats[head].weighted_sum - mid_stats[head].weighted_sum) / late_weight;
            ++voting_heads;
        }
        expect_true(voting_heads != 0u && std::isfinite(late_mean_sum) && late_mean_sum < early_mean_sum,
                    "[{}] mean loss fell over {} steps: late-half {} want < early-half {} ({} heads voting) (D)", label,
                    config.steps, late_mean_sum, early_mean_sum, voting_heads);

        // E — every live head scored at least once: the keyed partition fed every modality
        // rows, and every
        //     head actually trained.
        expect_true(end_stats[0].scored_steps > 0u, "[{}] the token head trained (E)", label);
        if (config.batch.contains(modality_t::image_k))
            expect_true(end_stats[1].scored_steps > 0u, "[{}] the image head trained (E)", label);
        if (config.batch.contains(modality_t::video_k))
            expect_true(end_stats[2].scored_steps > 0u, "[{}] the video head trained (E)", label);
        if (config.batch.contains(modality_t::audio_k))
            expect_true(end_stats[3].scored_steps > 0u, "[{}] the audio head trained (E)", label);

        // F — the captured window moved the weights off their seed: gradients propagated
        // through the whole
        //     backbone and the optimizer applied them.
        expect_true(!snapshots_match_(seed_lead, captured_lead),
                    "[{}] the captured window moved the weights off their seed (F)", label);
    }

    // C — capture == eager: a fresh trainer of the same seed starts from the same weights and
    // fresh moments, runs
    //     the same steps eagerly, and lands on the captured run's weights. The strongest single check.
    trainer_config_t eager_config = config;
    eager_config.capture = eager_k;
    trainer_t eager;
    if (expected_t built = make_trainer_(eager, tier, eager_config, health);
        !expect_true(built, "[{}] eager trainer bring-up: {}", label, built.description_))
        return {};
    if (expected_t ran = run_steps_(eager, 0u, config.steps);
        !expect_true(ran, "[{}] eager run: {}", label, ran.description_))
        return {};
    if (expected_t drained = eager.synchronize();
        !expect_true(drained, "[{}] eager drain: {}", label, drained.description_))
        return {};
    auto [eager_lead, status] = snapshot_weights_(eager.replicas[0].weights, eager.streams->stream(0));
    expect_true(status && snapshots_near_(eager_lead, captured_lead), "[{}] captured replay lands on the eager run (C)",
                label);
    return {};
}

/** One sweep cell: bring up an eager trainer, run two steps, then capture and replay two more over
 *  the same trainer — both model-region modes under one mixture — asserting finite losses and the
 *  final-norm extents every head reconstructs against. */
static case_result_t test_sweep_cell(world_health_t& health, tier_t tier, sz::string_view_t label,
                                     trainer_config_t config) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    config.capture = eager_k;
    trainer_t trainer;
    if (expected_t built = make_trainer_(trainer, tier, config, health);
        !expect_true(built, "[{}] trainer bring-up: {}", label, built.description_))
        return {};

    // The eager state first, then the captured one over the same trainer — capture must also hold
    // after the optimizer has stepped (the capture-stable addresses survive weight updates).
    if (expected_t ran = run_steps_(trainer, 0u, 2u);
        !expect_true(ran, "[{}] eager steps: {}", label, ran.description_))
        return {};
    auto const eager_telemetry = trainer.telemetry(optimizer_step_t {1u});
    if (!expect_true(eager_telemetry, "eager telemetry: {}", eager_telemetry.description_)) return {};
    f32_t const eager_loss = eager_telemetry->composite();
    if (expected_t captured = trainer.capture();
        !expect_true(captured, "[{}] capture: {}", label, captured.description_))
        return {};
    if (expected_t ran = run_steps_(trainer, 2u, 4u);
        !expect_true(ran, "[{}] replayed steps: {}", label, ran.description_))
        return {};
    auto const replayed_telemetry = trainer.telemetry(optimizer_step_t {3u});
    if (!expect_true(replayed_telemetry, "replayed telemetry: {}", replayed_telemetry.description_)) return {};
    f32_t const replayed_loss = replayed_telemetry->composite();

    expect_true(std::isfinite(eager_loss) && std::isfinite(replayed_loss),
                "[{}] losses finite through both modes: eager {} replayed {}", label, eager_loss, replayed_loss);
    std::size_t const max_tokens = static_cast<std::size_t>(config.batch.max_rows_per_gpu) *
                                   config.batch.max_columns_per_row;
    bf16r2_view_t const normalized = trainer.replicas[0].tower.normalized();
    expect_true(normalized.extent(0) == max_tokens && normalized.extent(1) == config.hidden,
                "[{}] normalized spans [max_tokens, hidden]: got [{}, {}] want [{}, {}]", label, normalized.extent(0),
                normalized.extent(1), max_tokens, config.hidden);

    if (expected_t drained = trainer.synchronize(); !drained)
        expect_true(false, "[{}] end-of-case drain: {}", label, drained.description_);
    return {};
}

/** One sweep cell's config: @p subset 's media bits over @p rows full-width rows of
 *  @p columns cells. */
[[nodiscard]] static trainer_config_t sweep_config_(u32_t subset, u32_t rows, u32_t columns, u64_t seed) noexcept {
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, seed);
    config.batch = multimodal_batch_shape_t {rows, rows, columns};
    config.steps = 4;
    if (subset & 1u) config.batch.image = image_batch_shape_t {8u, 3u};
    if (subset & 2u) config.batch.video = video_batch_shape_t {8u, 3u, 2u, 1u};
    if (subset & 4u) config.batch.audio = audio_batch_shape_t {256u, 16000u};
    return config;
}

/**
 *  @brief The two-tier sweep.
 *
 *  The cheap tier walks every media subset (2³) crossed with one-row and two-row budgets on the
 *  one-GPU mesh — every modality-presence combination, the zero-live-rows corner, and the 1-member
 *  peer-read domain — plus two corners the cross-product never reaches: an omni cell with five rows
 *  over four live modalities (the uneven partition, whose extra row rotates across epochs) and an
 *  omni cell at 96 columns (the non-square patch factorization). The wide tier reruns every subset
 *  at the bootstrapped world's full width, so shape handling composes with the real collectives —
 *  and widens to the multi-node world automatically under the sbatch launcher.
 */
static void mixture_sweep(world_health_t& health, tier_t wide, tier_t cheap) {
    for (u32_t subset = 0; subset != 8u; ++subset)
        for (u32_t rows = 1; rows != 3u; ++rows) {
            sz::string_t label;
            if (!expect_true(format_into(label, "test_sweep_cell(cheap, {}, {}, 64)", subset, rows),
                             "sweep label format failed"))
                return;
            run_test_case(label.c_str(), test_sweep_cell, health, cheap, label.view(),
                          sweep_config_(subset, rows, 64u, test_run.settings.seed));
        }
    run_test_case("test_sweep_cell(cheap, 7, 5, 64)", test_sweep_cell, health, cheap,
                  "test_sweep_cell(cheap, 7, 5, 64)", sweep_config_(7u, 5u, 64u, test_run.settings.seed));
    run_test_case("test_sweep_cell(cheap, 7, 2, 96)", test_sweep_cell, health, cheap,
                  "test_sweep_cell(cheap, 7, 2, 96)", sweep_config_(7u, 2u, 96u, test_run.settings.seed));
    for (u32_t subset = 0; subset != 8u; ++subset) {
        sz::string_t label;
        if (!expect_true(format_into(label, "test_sweep_cell(wide, {}, 2, 64)", subset), "sweep label format failed"))
            return;
        run_test_case(label.c_str(), test_sweep_cell, health, wide, label.view(),
                      sweep_config_(subset, 2u, 64u, test_run.settings.seed));
    }
}

/** @ref batch_capacity keeps a segment per row at least and one per cell at most, and otherwise
 *  gives the rows times the density rounded up to whole segments. */
static void test_segment_budget() {
    multimodal_batch_shape_t const shape {0u, 0u, 64u};
    expect_true(batch_capacity(shape, 64u, 3.05).max_segments_per_gpu == 256u,
                "64 rows at 3.05 segments per row hold 4 segments each");
    expect_true(batch_capacity(shape, 64u, 0.5).max_segments_per_gpu == 64u, "a row holds one segment at least");
    expect_true(batch_capacity(shape, 2u, 1000.0).max_segments_per_gpu == 128u, "a row holds one per cell at most");
    expect_true(batch_capacity(shape, 7u, 1.0).max_rows_per_gpu == 7u, "the rows stay as given");
}

/** A trainer detaches its sources before anything else of it goes, the held-out one first: they are
 *  its last member, since the arenas their batches live in are members too. */
static void test_sources_detach_first() {
    std::string detached;
    struct source_t {
        std::string& detached;
        char name;
        [[nodiscard]] expected<u32_t> fill(trainer_t&, data_step_t, u32_t first_segment, step_report_t&) noexcept {
            return expected<u32_t> {first_segment};
        }
        [[nodiscard]] expected_t relate(trainer_t&, u32_t) noexcept { return {}; }
        [[nodiscard]] expected_t attach(trainer_t&) noexcept { return {}; }
        void detach() noexcept { detached += name; }
    } training {detached, 't'}, held_out {detached, 'h'};
    {
        trainer_t trainer;
        trainer.attached.training = batch_source_of(training);
        trainer.attached.held_out = batch_source_of(held_out);
        expect_true(static_cast<void const*>(&trainer.attached + 1) == static_cast<void const*>(&trainer + 1),
                    "a member declared after the sources would go before them");
    }
    expect_true(detached == "ht", "each source detaches once, the held-out one first, not \"{}\"", detached);
}

/** The synthetic corpus packs every token row with the segment budget's share of it, so the
 *  envelope probe measures the real batch's density: at three segments per row, each row's
 *  segments cover it exactly once and in order, and the step still trains finitely. */
static case_result_t test_packed_rows(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    config.batch = batch_capacity(config.batch, 2u, 3.0);
    config.capture = eager_k;
    trainer_t trainer;
    if (expected_t built = make_trainer_(trainer, tier, config, health);
        !expect_true(built, "packed trainer bring-up: {}", built.description_))
        return {};
    [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(0)).bind();
    if (!expect_true(gpu_scope.succeeded(), "packed context entry")) return {};
    base_replica_t& lead = trainer.replicas[0];
    if (expected_t drawn = lead.draw(config, 0u, data_step_t {0u}, trainer.streams->stream(0));
        !expect_true(drawn, "packed draw: {}", drawn.description_))
        return {};
    std::size_t const rows = config.batch.max_rows_per_gpu, columns = config.batch.max_columns_per_row;
    std::size_t const segments = config.batch.max_segments_per_gpu;
    u32r1_tensor_pinned_t offsets = make_uninitialized<u32r1_tensor_pinned_t>({segments + 1});
    u32r1_tensor_pinned_t lengths = make_uninitialized<u32r1_tensor_pinned_t>({segments});
    if (!expect_true(
            offsets && lengths &&
                copy_device_to_host(lead.batch.segment_offsets.view(), offsets.span(), trainer.streams->stream(0)) &&
                copy_device_to_host(lead.batch.segment_lengths.view(), lengths.span(), trainer.streams->stream(0)) &&
                cuStreamSynchronize(native_stream(trainer.streams->stream(0))) == CUDA_SUCCESS,
            "packed readback"))
        return {};
    bool covered = segments == 3u * rows && offsets[segments] == rows * columns;
    for (std::size_t row = 0; covered && row != rows; ++row) {
        std::size_t cursor = row * columns;
        for (std::size_t index = 3u * row; covered && index != 3u * row + 3u; ++index) {
            covered = offsets[index] == cursor && lengths[index] != 0u;
            cursor += lengths[index];
        }
        covered = covered && cursor == (row + 1u) * columns;
    }
    expect_true(covered, "{} rows of {} columns cut into three segments each, in order", rows, columns);
    if (expected_t ran = run_steps_(trainer, 0u, 2u); !expect_true(ran, "packed steps: {}", ran.description_))
        return {};
    auto const telemetry = trainer.telemetry(optimizer_step_t {1u});
    if (!expect_true(telemetry, "packed telemetry: {}", telemetry.description_)) return {};
    f32_t const loss = telemetry->composite();
    expect_true(std::isfinite(loss), "packed rows train finitely: loss {}", loss);
    if (expected_t drained = trainer.synchronize(); !drained)
        expect_true(false, "packed end-of-case drain: {}", drained.description_);
    return {};
}

/** A read of the telemetry averages the steps since the last one, however far apart the reads are:
 *  after three steps and then four more, each reads what a twin read at every step adds up to. */
static case_result_t test_loss_window(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    config.capture = eager_k;
    trainer_t spaced, stepped;
    if (expected_t built = make_trainer_(spaced, tier, config, health);
        !expect_true(built, "spaced trainer bring-up: {}", built.description_))
        return {};
    if (expected_t built = make_trainer_(stepped, tier, config, health);
        !expect_true(built, "stepped trainer bring-up: {}", built.description_))
        return {};
    [[maybe_unused]] status_t const gpu_scope = (spaced.streams->stream(0)).bind();
    u32_t begin = 0;
    for (u32_t const end : {3u, 7u}) {
        summand_pair_t wanted;
        for (u32_t ordinal = begin; ordinal != end; ++ordinal) {
            expected_t ran = run_steps_(stepped, ordinal, ordinal + 1u);
            auto [reading, status] = stepped.replicas[0].losses.read_window(stepped.streams->stream(0));
            if (!expect_true(ran && status, "step {}: {}{}", ordinal, ran.description_, status.description_)) return {};
            wanted.sum += reading.tokens.sum, wanted.count += reading.tokens.count;
        }
        expected_t ran = run_steps_(spaced, begin, end);
        auto [reading, status] = spaced.replicas[0].losses.read_window(spaced.streams->stream(0));
        if (!expect_true(ran && status, "steps {} to {}: {}{}", begin, end, ran.description_, status.description_))
            return {};
        expect_true(reading.tokens.count != 0.0 && reading.tokens.count == wanted.count &&
                        std::fabs(reading.tokens.sum - wanted.sum) <= 1.0e-4 * std::fabs(wanted.sum),
                    "steps {} to {} read {} over {} tokens, and one by one {} over {}", begin, end, reading.tokens.sum,
                    reading.tokens.count, wanted.sum, wanted.count);
        begin = end;
    }
    return {};
}

/** The capture contract holds, one forward and one backward replay graph per replica build, and
 *  two forward replays over one fixed eager preamble produce the same shared @c d(normalized) up
 *  to reduction order. */
static case_result_t test_graph_capture(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    trainer_config_t const config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    trainer_t trainer;
    if (expected_t built = make_trainer_(trainer, tier, config, health);
        !expect_true(built, "capture trainer bring-up: {}", built.description_))
        return {};
    std::size_t const gpus = trainer.replicas.size();
    expect_true(trainer.forward_graphs.size() == gpus && trainer.backward_graphs.size() == gpus,
                "one captured forward and backward region per replica: got {} and {} want {}",
                trainer.forward_graphs.size(), trainer.backward_graphs.size(), gpus);
    if (trainer.forward_graphs.size() != gpus) return {};

    [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(0)).bind();
    if (!expect_true(gpu_scope.succeeded(), "capture context entry")) return {};
    base_replica_t& lead = trainer.replicas[0];
    expected_t prepared = lead.draw(config, 0u, data_step_t {0u}, trainer.streams->stream(0));
    if (prepared) prepared = lead.prepare(config, data_step_t {0u}, trainer.streams->stream(0));
    if (!expect_true(prepared, "capture preamble: {}", prepared.description_)) return {};
    if (expected_t first = trainer.forward_graphs[0].launch(native_stream(trainer.streams->stream(0)));
        !expect_true(first, "first replay: {}", first.description_))
        return {};
    auto [first_grad, snapshot_first_grad_status] = snapshot_grad_(lead, trainer.streams->stream(0));
    if (expected_t second = trainer.forward_graphs[0].launch(native_stream(trainer.streams->stream(0)));
        !expect_true(second, "second replay: {}", second.description_))
        return {};
    auto [second_grad, snapshot_second_grad_status] = snapshot_grad_(lead, trainer.streams->stream(0));
    expect_true(snapshot_first_grad_status && snapshot_second_grad_status && snapshots_near_(first_grad, second_grad),
                "two captured replays agree");
    return {};
}

/** Download one replica's @b [groups] Float32 temperatures, β then bias, into @p host . */
[[nodiscard]] static bool read_temperatures_(base_replica_t& replica, executor_stream_t& stream,
                                             st::basic_vector<f32_t>& host) noexcept {
    std::size_t const groups = replica.token_temperatures.inverse_temperatures().numel();
    if (st::failed(host.resize(st::assume_uninitialized, 2u * groups))) return false;
    f32r1_tensor_pinned_t staging = make_uninitialized<f32r1_tensor_pinned_t>({2u * groups});
    if (!staging) return false;
    f32r1_span_t const halves = staging.span();
    if (!copy_device_to_host(replica.token_temperatures.inverse_temperatures(), halves[nk::range(0, groups), nk::slice],
                             stream) ||
        !copy_device_to_host(replica.token_temperatures.biases(), halves[nk::range(groups, 2u * groups), nk::slice],
                             stream))
        return false;
    cuStreamSynchronize(native_stream(stream));
    std::memcpy(host.data(), staging.data(), 2u * groups * sizeof(f32_t));
    return true;
}

/** Saved temperature groups match a run's by modality: text, images and sound resume beside a new
 *  video group, a run without text leaves its group behind, and groups that number no modalities
 *  are refused, unless the run has the same media and count. */
static void test_temperature_groups_match_by_modality() {
    checkpoint_to_save_t checkpoint;
    f32_t const values[3] = {1.0f, 2.0f, 3.0f};
    scratch_directory_t const scratch;
    sz::string_t path;
    bool const written = format_into(path, "{}/groups.safetensors", scratch.path.c_str()) &&
                         checkpoint.insert("contrastive.inverse_temperatures", f32r2_view_t {values, 1, 3}) &&
                         checkpoint.metadata("image_patch_side", "16") &&
                         checkpoint.metadata("video_patch_side", "0") &&
                         checkpoint.metadata("audio_chunk_samples", "320") && checkpoint.save(path.view());
    auto [saved, status] = checkpoint_to_load_t::make(path.view());
    if (!expect_true(written && status, "the checkpoint should write and open: {}", status.description_)) return;

    trainer_config_t config;
    config.objective = objective_t::contrastive_k;
    config.batch.image = image_batch_shape_t {16u, 4u};
    config.batch.video = video_batch_shape_t {16u, 3u, 2u};
    config.batch.audio = audio_batch_shape_t {320u, 16000u};
    config.contrastive.temperature_groups = 4;
    auto const all = match_temperature_groups(saved, config);
    expect_true(all && (*all)[0] == 0u && (*all)[1] == 1u && (*all)[2] == new_temperature_group_k && (*all)[3] == 2u,
                "a video group starts between the images' and the sound's: {}", all.description_);
    config.contrastive.temperature_groups = 3;
    auto const media = match_temperature_groups(saved, config);
    expect_true(media && (*media)[0] == 1u && (*media)[1] == new_temperature_group_k && (*media)[2] == 2u,
                "a run without text leaves its group behind: {}", media.description_);
    config.contrastive.temperature_groups = 2;
    expect_true(match_temperature_groups(saved, config).status_ == status_code_t::unsupported_k,
                "two groups over three media number no modalities");
    config.batch = multimodal_batch_shape_t {};
    config.batch.audio = audio_batch_shape_t {320u, 16000u};
    config.contrastive.temperature_groups = 3;
    expect_true(!match_temperature_groups(saved, config), "three groups over sound alone number no modalities");
    checkpoint.clear();
    bool const rewritten = checkpoint.insert("contrastive.inverse_temperatures", f32r2_view_t {values, 1, 3}) &&
                           checkpoint.metadata("audio_chunk_samples", "320") && checkpoint.save(path.view());
    auto [own, own_status] = checkpoint_to_load_t::make(path.view());
    auto const alike = match_temperature_groups(own, config);
    expect_true(rewritten && own_status && alike && (*alike)[0] == 0u && (*alike)[1] == 1u && (*alike)[2] == 2u,
                "a caller's own numbering resumes group for group: {}", alike.description_);
}

/** The late-interaction temperatures and their Adafactor moments survive a checkpoint: a
 *  trainer resumed from another's file takes the identical next temperature step, which zeroed
 *  moments would not. A run adding images between the saved text and audio keeps the temperatures
 *  and moments of both and starts the images' own. */
static case_result_t test_late_interaction_resume(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    config.objective = objective_t::contrastive_k;
    config.late_interaction.weight = 1.0f;
    config.late_interaction.width = 32;
    config.capture = eager_k;
    config.batch = multimodal_batch_shape_t {4u, 4u, 64u};
    config.batch.audio = audio_batch_shape_t {256u, 16000u};
    config.contrastive.temperature_groups = 2;
    scratch_directory_t const scratch;
    sz::string_t path, grown_path;
    if (!expect_true(format_into(path, "{}/late_interaction.safetensors", scratch.path.c_str()) &&
                         format_into(grown_path, "{}/grown.safetensors", scratch.path.c_str()),
                     "checkpoint path formatting failed"))
        return {};
    st::basic_vector<f32_t> started, continued, resumed;
    {
        trainer_t trainer;
        if (expected_t built = make_trainer_(trainer, tier, config, health);
            !expect_true(built, "late-interaction trainer bring-up: {}", built.description_))
            return {};
        [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(0)).bind();
        expected_t stepped = read_temperatures_(trainer.replicas[0], trainer.streams->stream(0), started)
                                 ? run_steps_(trainer, 0, 3)
                                 : expected_t::fail(status_code_t::device_k, "temperature download failed");
        if (stepped) stepped = trainer.synchronize();
        if (stepped) stepped = trainer.save(path.view());
        if (stepped) stepped = run_steps_(trainer, 3, 4);
        if (stepped) stepped = trainer.synchronize();
        if (!expect_true(stepped && read_temperatures_(trainer.replicas[0], trainer.streams->stream(0), continued),
                         "late-interaction steps: {}", stepped.description_))
            return {};
    }
    {
        trainer_t trainer;
        if (expected_t built = make_trainer_(trainer, tier, config, health);
            !expect_true(built, "resumed trainer bring-up: {}", built.description_))
            return {};
        [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(0)).bind();
        expected_t stepped = trainer.resume(path.view());
        if (stepped) stepped = run_steps_(trainer, 3, 4);
        if (stepped) stepped = trainer.synchronize();
        if (!expect_true(stepped && read_temperatures_(trainer.replicas[0], trainer.streams->stream(0), resumed),
                         "resumed step: {}", stepped.description_))
            return {};
    }
    expect_true(std::memcmp(started.data(), continued.data(), started.size() * sizeof(f32_t)) != 0,
                "four late-interaction steps move the temperatures");
    expect_true(std::memcmp(continued.data(), resumed.data(), continued.size() * sizeof(f32_t)) == 0,
                "the resumed trainer takes the identical temperature step: β {} vs {}, bias {} vs {}", continued[0],
                resumed[0], continued[continued.size() / 2], resumed[resumed.size() / 2]);

    // Other starts than the saved run's tell a group that starts from one that resumes.
    config.batch.image = image_batch_shape_t {8u, 3u};
    config.contrastive.temperature_groups = 3;
    config.contrastive.inverse_temperature = 3.0f, config.contrastive.bias = -3.0f;
    config.late_interaction.inverse_temperature = 5.0f, config.late_interaction.bias = -5.0f;
    trainer_t trainer;
    if (expected_t built = make_trainer_(trainer, tier, config, health);
        !expect_true(built, "grown trainer bring-up: {}", built.description_))
        return {};
    [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(0)).bind();
    expected_t grown_saved = trainer.resume(path.view());
    if (grown_saved) grown_saved = trainer.save(grown_path.view());
    auto [saved, saved_status] = checkpoint_to_load_t::make(path.view());
    auto [grown, grown_status] = checkpoint_to_load_t::make(grown_path.view());
    if (!expect_true(grown_saved && saved_status && grown_status, "grown checkpoint: {}", grown_saved.description_))
        return {};
    std::pair<char const*, f32_t> const starts[] = {
        {"contrastive.inverse_temperatures", 3.0f}, {"contrastive.biases", -3.0f},
        {"contrastive.temperature_moments", 0.0f},  {"late_interaction.inverse_temperatures", 5.0f},
        {"late_interaction.biases", -5.0f},         {"late_interaction.temperature_moments", 0.0f}};
    for (auto const& [name, start] : starts) {
        f32r2_view_t const before = saved.float32(name), after = grown.float32(name);
        std::size_t const rows = before.numel() / 2u;
        if (!expect_true(rows != 0 && after.numel() == rows * 3u, "{} holds {} values, then {}", name, before.numel(),
                         after.numel()))
            continue;
        f32r2_view_t const two {before.data(), rows, 2}, three {after.data(), rows, 3};
        for (std::size_t row = 0; row != rows; ++row)
            expect_true(three[row, 0] == two[row, 0] && three[row, 1] == start && three[row, 2] == two[row, 1],
                        "{} resumes as {}, {}, {} from {}, {}", name, three[row, 0], three[row, 1], three[row, 2],
                        two[row, 0], two[row, 1]);
    }
    return {};
}

/** Fills a step from batches kept on the host. */
struct kept_source_t {
    static constexpr contrastive_forces_t forces_k = contrastive_forces_t::whole_rows_k;

    /** Every GPU's batch of the first data step, then of the next. */
    std::span<multimodal_batch_on_cpu_t const> batches {};

    [[nodiscard]] expected<u32_t> fill(trainer_t& trainer, data_step_t data_step, u32_t first_segment,
                                       step_report_t&) noexcept {
        std::size_t const gpus = trainer.replicas.size();
        for (std::size_t member = 0; member != gpus; ++member) {
            executor_stream_t& stream = trainer.streams->stream(member);
            if (stream.bind().failed()) return expected<u32_t>::fail(status_code_t::device_k, "Context entry failed");
            std::size_t const kept = data_step.ordinal * gpus + member;
            if (expected_t filled = upload(batches[kept], trainer.replicas[member].batch, stream); !filled)
                return expected<u32_t>::fail(std::move(filled));
        }
        return expected<u32_t> {first_segment + trainer.config.batch.max_segments_per_gpu};
    }
    [[nodiscard]] expected_t relate(trainer_t& trainer, u32_t segments) noexcept {
        return synthetic_source_t {}.relate(trainer, segments);
    }
};

/** Write @p parts , batches of one shape, one after another into @p whole , whose rows and
 *  segments are theirs together. */
static void join_batches_(std::span<multimodal_batch_on_cpu_t const> parts, multimodal_batch_on_cpu_t& whole) noexcept {
    auto join = [&](auto column) noexcept {
        auto joined = (whole.*column).data();
        for (multimodal_batch_on_cpu_t const& part : parts)
            joined = std::copy_n((part.*column).data(), (part.*column).numel(), joined);
    };
    join(&multimodal_batch_on_cpu_t::segment_lengths), join(&multimodal_batch_on_cpu_t::segment_modality);
    join(&multimodal_batch_on_cpu_t::segment_clique), join(&multimodal_batch_on_cpu_t::segment_role);
    join(&multimodal_batch_on_cpu_t::segment_prefix_length), join(&multimodal_batch_on_cpu_t::segment_identity);
    join(&multimodal_batch_on_cpu_t::segment_side), join(&multimodal_batch_on_cpu_t::tokens);
    join(&multimodal_batch_on_cpu_t::image_shapes), join(&multimodal_batch_on_cpu_t::video_shapes);
    join(&multimodal_batch_on_cpu_t::images), join(&multimodal_batch_on_cpu_t::videos);
    join(&multimodal_batch_on_cpu_t::audio_samples);
    std::size_t const segments = parts.front().segment_lengths.numel(), tokens = parts.front().tokens.numel();
    for (std::size_t part = 0; part != parts.size(); ++part) {
        std::size_t const first_segment = part * segments;
        u32_t const first_token = static_cast<u32_t>(part * tokens);
        for (std::size_t segment = 0; segment <= segments; ++segment)
            whole.segment_offsets[first_segment + segment] = parts[part].segment_offsets[segment] + first_token;
    }
}

/** Download the Float32 vector @p values and drain @p stream . */
[[nodiscard]] static std::vector<f32_t> read_floats_(f32r1_view_t values, executor_stream_t& stream) {
    f32r1_tensor_pinned_t staging = make_uninitialized<f32r1_tensor_pinned_t>({values.numel()});
    if (!staging || !copy_device_to_host(values, staging.span(), stream) ||
        cuStreamSynchronize(native_stream(stream)) != CUDA_SUCCESS)
        return {};
    return {staging.data(), staging.data() + values.numel()};
}

/** The L2 norm of @p left minus @p right relative to that of @p right . */
[[nodiscard]] static f64_t relative_distance_(std::span<f32_t const> left, std::span<f32_t const> right) noexcept {
    f64_t distance = 0.0, norm = 0.0;
    for (std::size_t index = 0; index != right.size(); ++index) {
        f64_t const difference = f64_t(left[index]) - f64_t(right[index]);
        distance += difference * difference, norm += f64_t(right[index]) * f64_t(right[index]);
    }
    return norm > 0.0 ? std::sqrt(distance / norm) : std::sqrt(distance);
}

/** A step of @p batches batches on every GPU of @p split_tier takes the step one GPU of
 *  @p whole_tier takes on one batch of all their rows: the same loss, temperature gradients and
 *  gradient of every matrix. The second encoding of a kept batch repeats its vertices bit for bit,
 *  though a segment whose media lie in the grid has lost its length. */
static case_result_t batches_equal_one_batch_(world_health_t& health, tier_t split_tier, tier_t whole_tier,
                                              u32_t batches) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    u32_t const gpus = static_cast<u32_t>(split_tier.devices.size()), parts = gpus * batches;
    trainer_config_t config = test_geometry_(test_mixture_t::omni_k, test_run.settings.seed);
    config.objective = objective_t::contrastive_k;
    config.tcr_lambda = 0.1f;
    // Each GPU penalizes the largest singular value of its own rows, so two GPUs and one differ.
    config.lipschitz_lambda = gpus == 1u ? 1.0e-3f : 0.0f;
    config.batches_per_step = batches;
    trainer_config_t whole_config = config;
    whole_config.batches_per_step = 1;
    whole_config.batch.max_rows_per_gpu *= parts;
    whole_config.batch.max_segments_per_gpu *= parts;

    // A trainer bakes its forces from the source it is made over.
    static_assert(a_forces_source<kept_source_t> && kept_source_t::forces_k == contrastive_forces_t::whole_rows_k,
                  "the proof must take the forces a real run takes");
    kept_source_t split_source, whole_source;
    trainer_t split, whole;
    expected_t ready = make_trainer_(split, split_tier, config, health, batch_source_of(split_source));
    if (ready) ready = make_trainer_(whole, whole_tier, whole_config, health, batch_source_of(whole_source));
    if (!expect_true(ready, "split trainers bring-up: {}", ready.description_)) return {};
    executor_stream_t& split_stream = split.streams->stream(0);
    if (!expect_true(split_stream.bind().succeeded(), "split context entry")) return {};
    base_replica_t& lead = split.replicas[0];

    std::vector<multimodal_batch_on_cpu_t> kept, joined;
    for (u32_t part = 0; part != parts; ++part) {
        // Draining a world of several GPUs leaves the last one's context current.
        if (!expect_true(split_stream.bind().succeeded(), "split context entry")) return {};
        auto [batch, status] = multimodal_batch_on_cpu_t::make(cuda_pinned_allocator_t {}, config.batch);
        expected_t drawn = status ? lead.draw(config, 0u, data_step_t {part}, split_stream)
                                  : expected_t::fail(std::move(status));
        if (drawn) drawn = download(lead.batch, batch, split_stream);
        if (drawn) drawn = split.synchronize();
        if (!expect_true(drawn, "batch {} draw: {}", part, drawn.description_)) return {};
        kept.push_back(std::move(batch));
    }
    kept[0].segment_lengths[1] = 0u;
    auto [both, both_status] = multimodal_batch_on_cpu_t::make(cuda_pinned_allocator_t {}, whole_config.batch);
    if (!expect_true(both_status, "whole batch: {}", both_status.description_)) return {};
    join_batches_(kept, both);
    joined.push_back(std::move(both));

    split_source.batches = kept;
    whole_source.batches = joined;
    step_report_t report;
    expected_t stepped = split.step(batch_source_of(split_source), optimizer_step_t {0u}, report);
    if (stepped) stepped = whole.step(batch_source_of(whole_source), optimizer_step_t {0u}, report);
    if (!expect_true(stepped, "split steps: {}", stepped.description_)) return {};

    executor_stream_t& whole_stream = whole.streams->stream(0);
    std::vector<f32_t> const split_temperatures = read_floats_(split.contrastive.temperature_grads(0), split_stream);
    std::vector<f32_t> const whole_temperatures = read_floats_(whole.contrastive.temperature_grads(0), whole_stream);
    // In one multimem domain a step reduces into its own buffer, so a window keeps its GPU's sum.
    std::vector<f32_t> split_gradients = read_floats_(split.optimizer.accumulated(0), split_stream);
    for (u32_t member = 1; member != gpus; ++member) {
        executor_stream_t& stream = split.streams->stream(member);
        if (!expect_true(stream.bind().succeeded(), "context entry of GPU {}", member)) return {};
        std::vector<f32_t> const added = read_floats_(split.optimizer.accumulated(member), stream);
        if (!expect_true(added.size() == split_gradients.size(), "GPU {} holds {} gradients", member, added.size()))
            return {};
        for (std::size_t index = 0; index != added.size(); ++index) split_gradients[index] += added[index];
    }
    if (!expect_true(split_stream.bind().succeeded(), "split context entry")) return {};
    std::vector<f32_t> const whole_gradients = read_floats_(whole.optimizer.accumulated(0), whole_stream);
    auto const split_telemetry = split.telemetry(optimizer_step_t {0u});
    if (!expect_true(split_telemetry, "split telemetry: {}", split_telemetry.description_)) return {};
    f32_t const split_loss = split_telemetry->composite();
    auto const whole_telemetry = whole.telemetry(optimizer_step_t {0u});
    if (!expect_true(whole_telemetry, "whole telemetry: {}", whole_telemetry.description_)) return {};
    f32_t const whole_loss = whole_telemetry->composite();
    // Each backward rounds its gradients to BFloat16, so two of them round once more than one.
    expect_true(std::fabs(split_loss - whole_loss) <= 1.0e-5f * std::fabs(whole_loss), "the loss {} against {}",
                split_loss, whole_loss);
    expect_true(!whole_temperatures.empty() && split_temperatures.size() == whole_temperatures.size() &&
                    relative_distance_(split_temperatures, whole_temperatures) <= 1.0e-5,
                "the temperature gradients differ by {:.3g}",
                relative_distance_(split_temperatures, whole_temperatures));
    if (!expect_true(!whole_gradients.empty() && split_gradients.size() == whole_gradients.size(),
                     "{} gradients against {}", split_gradients.size(), whole_gradients.size()))
        return {};
    std::size_t begin = 0;
    for (differentiable_weights_t const& matrix : lead.weights) {
        std::size_t const scalars = matrix.weights.numel();
        f64_t const distance = relative_distance_(std::span {split_gradients}.subspan(begin, scalars),
                                                  std::span {whole_gradients}.subspan(begin, scalars));
        expect_true(distance <= 0x1.0p-7, "the gradient of {} differs by {:.3g}", matrix.name.view(), distance);
        begin += scalars;
    }

    std::size_t const scalars = lead.vertices.numel();
    nk::tensor<bf16_t, cuda_pinned_allocator<bf16_t>, 2> encoded =
        make_uninitialized<nk::tensor<bf16_t, cuda_pinned_allocator<bf16_t>, 2>>({2u, scalars});
    u32_t const segments = config.batch.max_segments_per_gpu;
    bf16r2_view_t const scored = lead.scored_vertices();
    expected_t copied = copy_device_to_host(scored[nk::range(0u, segments), nk::slice].flatten<1>(),
                                            encoded[0, nk::slice], split_stream);
    if (copied) copied = copy_device_to_host(lead.vertices.view().flatten<1>(), encoded[1, nk::slice], split_stream);
    if (copied) copied = split.synchronize();
    expect_true(copied && std::memcmp(&encoded[0, 0], &encoded[1, 0], scalars * sizeof(bf16_t)) == 0,
                "the second encoding repeats the first bit for bit: {}", copied.description_);
    if (expected_t drained = whole.synchronize(); !drained)
        expect_true(false, "split end-of-case drain: {}", drained.description_);
    return {};
}

/** The cached step against the uncached one: four batches on one GPU, then two batches on each GPU
 *  of a world of one multimem domain against one GPU. */
static case_result_t test_batches_equal_one_batch(world_health_t& health, tier_t wide, tier_t cheap) {
    std::size_t const failed_before = test_run.failed_checks.load();
    case_result_t const one_gpu = batches_equal_one_batch_(health, cheap, cheap, 4u);
    bool const failed = test_run.failed_checks.load() != failed_before;
    bool const one_domain = wide.mesh.topology.shape.multimem_domain_count() == 1u;
    if (one_gpu.skip_reason != nullptr || failed || wide.devices.size() < 2u || !one_domain) return one_gpu;
    return batches_equal_one_batch_(health, wide, cheap, 2u);
}

/** Sixteen batches a step score more tiles than a GPU's stream has room for, so every GPU's barrier
 *  must be enqueued before any GPU's tiles, and the GPUs' tiles in turn: with one GPU's tiles all
 *  queued before the next GPU's, it waits at its next barrier for the whole of theirs, long enough
 *  at these sizes to pass the short limit set here. */
static case_result_t test_batches_on_every_gpu(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    if (tier.devices.size() < 2u) return case_result_t::skipped("needs two CUDA devices");
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    config.batch = multimodal_batch_shape_t {64u, 1792u, 64u};
    config.objective = objective_t::contrastive_k;
    config.batches_per_step = 16;
    f64_t const usual_limit = tier.mesh.timeout_seconds;
    tier.mesh.timeout_seconds = 3.0;
    trainer_t trainer;
    expected_t stepped = make_trainer_(trainer, tier, config, health);
    if (stepped) stepped = run_steps_(trainer, 0u, 1u);
    if (stepped) stepped = trainer.synchronize();
    tier.mesh.timeout_seconds = usual_limit;
    expect_true(stepped, "a step of sixteen batches: {}", stepped.description_);
    return {};
}

/** A resumed run of two batches a step draws on where the saved one stopped, and at one batch a
 *  step it moves the biases by the logarithm of two, once. */
static case_result_t test_batches_per_step_resume(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    config.objective = objective_t::contrastive_k;
    config.batches_per_step = 2;
    scratch_directory_t const scratch;
    sz::string_t path;
    if (!expect_true(format_into(path, "{}/two.safetensors", scratch.path.c_str()),
                     "checkpoint path formatting failed"))
        return {};
    st::basic_vector<bf16_t> weights[2];
    std::vector<f32_t> biases;
    for (bool const resumes : {false, true}) {
        trainer_t trainer;
        expected_t stepped = make_trainer_(trainer, tier, config, health);
        if (stepped) stepped = resumes ? trainer.resume(path.view()) : run_steps_(trainer, 0u, 2u);
        if (stepped && !resumes) stepped = trainer.save(path.view());
        if (stepped && !resumes)
            biases = read_floats_(trainer.replicas[0].temperatures.biases(), trainer.streams->stream(0));
        if (stepped) stepped = run_steps_(trainer, 2u, 3u);
        if (stepped) stepped = trainer.synchronize();
        if (!expect_true(stepped, "steps of two batches: {}", stepped.description_)) return {};
        expect_true(trainer.drawn_batches == 6u, "three steps of two drew {}", trainer.drawn_batches);
        auto [snapshot, status] = snapshot_weights_(trainer.replicas[0].weights, trainer.streams->stream(0));
        if (!expect_true(status, "weights download: {}", status.description_)) return {};
        weights[resumes] = std::move(snapshot);
    }
    expect_true(snapshots_match_(weights[0], weights[1]), "a resumed step repeats the uninterrupted one");

    config.batches_per_step = 1;
    config.learning_rate = config.min_learning_rate = 0.0f; // so only the count moves the biases
    trainer_t halved;
    expected_t resumed = make_trainer_(halved, tier, config, health);
    if (resumed) resumed = halved.resume(path.view());
    for (u32_t ordinal = 2; ordinal != 4u; ++ordinal) {
        if (resumed) resumed = run_steps_(halved, ordinal, ordinal + 1u);
        if (!expect_true(resumed, "resume at one batch a step: {}", resumed.description_)) return {};
        std::vector<f32_t> const moved = read_floats_(halved.replicas[0].temperatures.biases(),
                                                      halved.streams->stream(0));
        expect_true(!biases.empty() && moved.size() == biases.size() &&
                        std::fabs(moved[0] - biases[0] - std::log(2.0f)) < 1.0e-5f,
                    "half the segments move the bias {} by ln 2 once", biases.empty() ? 0.0f : biases[0]);
    }

    config.batches_per_step = 2, config.objective = objective_t::joint_k;
    trainer_t refused;
    expected_t const made = trainer_t::make(refused, tier.mesh, tier.streams, config, tier.devices, tier.numerics);
    expect_true(made.status_ == status_code_t::unsupported_k, "reconstruction refuses two batches a step: {}",
                made.description_);
    return {};
}

/** Calibrated choices train end to end through the items source the C verb drives: four text
 *  states, each offering two or three legal bytes against a one-hot or soft target, replay eight
 *  captured steps with the masked term weighted out — the choices term reads finite and positive
 *  first, falls by the last step, and the token term stays zero throughout. */
static case_result_t test_choices_replay(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    // Rows as wide as the model: the envelope's smallest probe reads choices off its tokens.
    config.batch = multimodal_batch_shape_t {2u, 4u, 256u};
    config.batch.max_choices_per_segment = 4u;
    config.steps = 8;
    config.text_weight = 0.0f;
    config.choices.weight = 1.0f;
    items_source_t source;
    trainer_t trainer;
    if (expected_t built = make_trainer_(trainer, tier, config, health, batch_source_of(source));
        !expect_true(built, "choices trainer bring-up: {}", built.description_))
        return {};

    char const text[] = "2+2="           //
                        "is ice cold? "  //
                        "pick a vowel: " //
                        "is fire cold? ";
    std::size_t const offsets[] = {0, 4, 17, 31, sizeof(text) - 1};
    modality_t const modalities[] = {modality_t::text_k, modality_t::text_k, modality_t::text_k, modality_t::text_k};
    std::size_t const choice_offsets[] = {0, 3, 5, 8, 10};
    u8_t const choice_bytes[] = {'3', '4', '5', 'Y', 'N', 'a', 'e', 'x', 'Y', 'N'};
    f32_t const targets[] = {0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 1.0f};
    source.items.modalities = modalities;
    source.items.contents = {std::as_bytes(std::span {text}), offsets};
    source.items.choices = {{choice_bytes, choice_offsets}, {targets, choice_offsets}};

    f32_t first = 0.0f, last = 0.0f, token = 0.0f;
    step_report_t report;
    for (u32_t ordinal = 0; ordinal != config.steps; ++ordinal) {
        if (expected_t stepped = trainer.step(batch_source_of(source), optimizer_step_t {ordinal}, report);
            !expect_true(stepped, "choices step {}: {}", ordinal, stepped.description_))
            return {};
        auto [telemetry, read_status] = trainer.telemetry(optimizer_step_t {ordinal});
        if (!expect_true(read_status, "choices telemetry {}: {}", ordinal, read_status.description_)) return {};
        if (ordinal == 0u) first = telemetry.choices;
        last = telemetry.choices;
        token = fu::max_of(token, std::fabs(telemetry.token_ce));
    }
    expect_true(std::isfinite(first) && first > 0.0f, "the first choices term is finite and positive: {}", first);
    // Seed 42 settles from 1.17 onto the soft target's entropy floor, ln2/4 ≈ 0.17: a wide margin.
    expect_true(std::isfinite(last) && last < 0.5f * first, "the choices term halves: first {} last {}", first, last);
    expect_true(token == 0.0f, "the weighted-out token term reads zero: peak {}", token);
    if (expected_t drained = trainer.synchronize(); !drained)
        expect_true(false, "choices end-of-case drain: {}", drained.description_);
    return {};
}

/** The arena reserves what one more row takes, so items packed into one batch a step are charged
 *  for that one and never for the @c batches_per_fill of a mixture. The batch, 4×256 positions of
 *  4096 Float32 samples, outweighs the rest of the run. */
static case_result_t test_items_are_charged_for_one_batch(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    config.batch = multimodal_batch_shape_t {4u, 4u, 256u};
    config.batch.audio = audio_batch_shape_t {4096u, 16000u};
    config.depth = 1, config.hidden = 128;
    config.objective = objective_t::contrastive_k;
    items_source_t source;
    trainer_t trainer;
    if (expected_t built = make_trainer_(trainer, tier, config, health, batch_source_of(source));
        !expect_true(built, "items trainer bring-up: {}", built.description_))
        return {};
    // Nothing grows faster than the rows squared, so a fifth row adds less than what four use
    std::size_t const reserved = trainer.envelope.reserve_bytes, used = trainer.arenas[0].used();
    expect_true(reserved < 2 * used, "{} bytes reserved for the {} that four rows use", reserved, used);
    return {};
}

/** The regularizers ride a contrastive step, and a forced gradient spike fails the next step before
 *  the optimizer moves a weight: a threshold far below one makes every second gradient a spike. */
static case_result_t test_spectrum_spike(world_health_t& health, tier_t tier) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    trainer_config_t config = test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed);
    config.objective = objective_t::contrastive_k;
    config.tcr_lambda = 0.1f;
    config.lipschitz_lambda = 1.0e-3f;
    config.grad_spike_threshold = 1.0e-6f;
    trainer_t trainer;
    if (expected_t built = make_trainer_(trainer, tier, config, health);
        !expect_true(built, "spectrum trainer bring-up: {}", built.description_))
        return {};
    if (expected_t first = run_steps_(trainer, 0u, 1u);
        !expect_true(first, "the first step, with nothing to spike against: {}", first.description_))
        return {};
    [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(0)).bind();
    f32_t terms[2] = {};
    if (expected_t copied = copy_device_to_host(trainer.spectrum.terms(0), std::span<f32_t> {terms},
                                                trainer.streams->stream(0));
        !expect_true(copied, "terms download: {}", copied.description_))
        return {};
    cuStreamSynchronize(native_stream(trainer.streams->stream(0)));
    expect_true(std::isfinite(terms[0]) && terms[0] > 0.0f && std::isfinite(terms[1]) && terms[1] > 0.0f,
                "the coding rate {} and the top eigenvalue {} read finite and positive", terms[0], terms[1]);
    auto [weights_before, snapshot_weights_before_status] = snapshot_weights_(trainer.replicas[0].weights,
                                                                              trainer.streams->stream(0));
    expected_t const spiked = run_steps_(trainer, 1u, 2u);
    auto [weights_after, snapshot_weights_after_status] = snapshot_weights_(trainer.replicas[0].weights,
                                                                            trainer.streams->stream(0));
    expect_true(!spiked && spiked.status_ == status_code_t::internal_k, "a threshold of {} refuses the second step",
                config.grad_spike_threshold);
    expect_true(snapshot_weights_before_status && snapshot_weights_after_status &&
                    snapshots_match_(weights_before, weights_after),
                "the refused step leaves the weights untouched");
    if (expected_t drained = trainer.synchronize(); !drained)
        expect_true(false, "spectrum end-of-case drain: {}", drained.description_);
    return {};
}

/** Every rank of a world of two or more GPUs reaches the same coding rate bit for bit, and it
 *  matches one GPU holding every row of the world. */
static case_result_t test_spectrum_world(world_health_t& health, tier_t wide, tier_t cheap) {
    if (!world_still_healthy_(health)) return case_result_t::skipped(world_unhealthy_k);
    mesh_topology_t& topology = wide.mesh.topology;
    std::size_t const gpus = wide.devices.size(), world_gpus = topology.shape.gpus_per_colocated_domain;
    if (world_gpus < 2u) return case_result_t::skipped("needs two GPUs in the world");
    std::size_t const rows = 24, hidden = 64, world_rows = rows * world_gpus;
    // A shared offset gives the rows the anisotropy pooled codes have.
    std::vector<f64_t> world_values(world_rows * hidden);
    std::vector<bf16_t> world_pooled(world_rows * hidden);
    for (std::size_t index = 0; index != world_values.size(); ++index)
        world_values[index] = 0.3 + f64_t(splitmix64_hash_t {}(test_run.settings.seed, 13u, index) >> 40) * 0x1.0p-23 -
                              1.0;
    if (!expect_true(narrow_to_bf16(world_values, world_pooled), "host rounding failed")) return {};

    // The coding rate over `devices`, each holding its slice of the world rows from `first_row`,
    // read back from every rank.
    auto coding_rates = [&](mesh_t& mesh, std::span<i32_t const> devices, ut::gpu_numerics_t const& numerics,
                            std::size_t rows_per_gpu, std::size_t first_row,
                            std::vector<f32_t>& rates) noexcept -> expected_t {
        pooled_spectrum_config_t config;
        config.rows_per_gpu = static_cast<u32_t>(rows_per_gpu);
        config.hidden = static_cast<u32_t>(hidden);
        config.rows_per_world = static_cast<u32_t>(world_rows);
        config.coding_rate_weight = 1.0f;
        auto [streams, spawn_status] = spawn_test_executor(devices);
        if (!spawn_status) return expected_t::fail(std::move(spawn_status));
        per_gpu_array<cuda_arena_t> arenas;
        per_gpu_array<bf16r2_tensor_arena_t> pooled, pooled_grad;
        for (std::size_t rank = 0; rank != devices.size(); ++rank) {
            [[maybe_unused]] status_t const gpu_scope = (streams.stream(rank)).bind();
            auto [arena, make_arena_status] = cuda_arena_t::make(devices[rank], 1ull << 28, devices);
            if (!make_arena_status) return expected_t::fail(std::move(make_arena_status));
            if (arenas.push_back(std::move(arena)) != status_code_t::success_k)
                return expected_t::fail(status_code_t::out_of_memory_k, "arena table full");
            cuda_arena_allocator<bf16_t> bf16_allocator {arenas[rank]};
            if (pooled.push_back(make_uninitialized<bf16r2_tensor_arena_t>({rows_per_gpu, hidden}, bf16_allocator)) !=
                    status_code_t::success_k ||
                pooled_grad.push_back(make_uninitialized<bf16r2_tensor_arena_t>(
                    {rows_per_gpu, hidden}, bf16_allocator)) != status_code_t::success_k ||
                !pooled[rank] || !pooled_grad[rank])
                return expected_t::fail(status_code_t::out_of_memory_k, "pooled rows allocation failed");
            std::size_t const begin = (first_row + rank * rows_per_gpu) * hidden;
            if (expected_t uploaded = copy_host_to_device(
                    std::span<bf16_t const> {world_pooled.data() + begin, rows_per_gpu * hidden},
                    pooled[rank].span().flatten<1>(), streams.stream(rank));
                !uploaded)
                return uploaded;
            if (expected_t zeroed = zero_async(pooled_grad[rank].span(), streams.stream(rank)); !zeroed) return zeroed;
        }
        auto [domain, make_domain_status] = multimem_domain_t::make(
            mesh.topology, devices, distributed_pooled_spectrum_t::payload_scalars_needed(config), streams,
            wait_limit_k.count());
        if (!make_domain_status) return expected_t::fail(std::move(make_domain_status));
        auto [spectrum, make_spectrum_status] = distributed_pooled_spectrum_t::make(
            domain, mesh.colocated, arenas.span(), streams, config, numerics, wait_limit_k.count());
        if (!make_spectrum_status) return expected_t::fail(std::move(make_spectrum_status));
        for (std::size_t rank = 0; rank != devices.size(); ++rank)
            if (expected_t shaped = spectrum(rank, pooled[rank].view(), pooled_grad[rank].span(), streams.stream(rank));
                !shaped)
                return shaped;
        rates.assign(devices.size(), 0.0f);
        for (std::size_t rank = 0; rank != devices.size(); ++rank) {
            [[maybe_unused]] status_t const gpu_scope = (streams.stream(rank)).bind();
            f32_t terms[2] = {};
            if (expected_t copied = copy_device_to_host(spectrum.terms(rank), std::span<f32_t> {terms},
                                                        streams.stream(rank));
                !copied)
                return copied;
            if (CUresult result = cuStreamSynchronize(native_stream(streams.stream(rank))); result != CUDA_SUCCESS)
                return cuda_failure(result, "rank {} drain failed", rank);
            rates[rank] = terms[0];
        }
        return {};
    };

    std::vector<f32_t> world_rates, single_rate;
    std::size_t const first_row = topology.first_gpu_index() * rows;
    if (expected_t ran = coding_rates(wide.mesh, wide.devices, wide.numerics, rows, first_row, world_rates);
        !expect_true(ran, "world coding rate: {}", ran.description_))
        return {};
    if (expected_t ran = coding_rates(cheap.mesh, cheap.devices, cheap.numerics, world_rows, 0, single_rate);
        !expect_true(ran, "single-GPU coding rate: {}", ran.description_))
        return {};
    for (std::size_t rank = 1; rank != gpus; ++rank)
        expect_true(std::memcmp(&world_rates[rank], &world_rates[0], sizeof(f32_t)) == 0,
                    "rank {} reads the coding rate {} where rank 0 reads {}", rank, world_rates[rank], world_rates[0]);
    // The world sums Float32 Grams in another order than one GPU's NumKong product does.
    expect_true(std::fabs(world_rates[0] - single_rate[0]) <= 1.0e-4f * single_rate[0],
                "the world's coding rate {} against one GPU holding every row {}", world_rates[0], single_rate[0]);
    return {};
}

int main(int argc, char** argv) {
    // Lazy module loading deadlocks against the InfiniBand doorbell kernels' flag spins: the
    // spinning wait blocks its context, the peer's next launch blocks on module loading behind it,
    // and neither side progresses. Eager loading before `cuInit` front-loads every module — the
    // mixer suite's fix.
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 1);

    start_test_run(argc, argv);

    // The schedule and the segment budget are pure host math — asserted before any GPU work.
    run_test_case("test_learning_rate_schedule", test_learning_rate_schedule);
    run_test_case("test_temperature_groups_match_by_modality", test_temperature_groups_match_by_modality);
    run_test_case("test_segment_budget", test_segment_budget);
    run_test_case("test_sources_detach_first", test_sources_detach_first);

    int device_count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count <= 0) {
        for (char const* label :
             {"test_packed_rows", "test_loss_window", "test_graph_capture", "test_late_interaction_resume",
              "test_batches_equal_one_batch", "test_batches_on_every_gpu", "test_batches_per_step_resume",
              "test_choices_replay", "test_spectrum_spike", "test_spectrum_world", "test_base_conformance(\"tokens\")",
              "test_base_conformance(\"omni\")", "mixture_sweep"})
            run_test_case(label, [] { return case_result_t::skipped(no_gpu_device_k); });
        return finish_test_run();
    }
    st::basic_vector<i32_t> devices;
    for (int device = 0; device != device_count; ++device)
        if (!expect_true(!st::failed(devices.push_back(static_cast<i32_t>(device))), "device table allocation failed"))
            return finish_test_run();

    // One process per host_domain; the sbatch launcher raises UFORM_HOST_DOMAIN_COUNT for the
    // two-node tier and names the exchange, which this main maps onto the mesh options, as the
    // library reads no environment.
    mesh_options_t options;
    options.host_domain_index = host_domain_index_from_environment();
    options.host_domain_count = host_domain_count_from_environment();
    options.timeout_seconds = wait_limit_k.count();
    if (char const* directory = std::getenv("UFORM_EXCHANGE_DIR"); directory != nullptr)
        options.directory = sz::string_view_t {directory, std::strlen(directory)};
    if (char const* job = std::getenv("UFORM_JOB_ID"); job != nullptr)
        options.job = sz::string_view_t {job, std::strlen(job)};
    if (!expect_true(nk_capabilities_enabled_cuda(0, &options.capabilities) == nk_success_k,
                     "NumKong cannot query device 0"))
        return finish_test_run();
    mesh_t wide_mesh;
    if (expected_t joined = mesh_t::make(wide_mesh, options, devices);
        !expect_true(joined, "mesh bootstrap: {}", joined.description_))
        return finish_test_run();
    mesh_t cheap_mesh;
    if (expected_t narrowed = narrow_mesh_(cheap_mesh, wide_mesh.topology, 1u);
        !expect_true(narrowed, "narrowed mesh: {}", narrowed.description_))
        return finish_test_run();
    ut::gpu_numerics_t const numerics = gpu_numerics_of(options.capabilities);
    auto [wide_streams, wide_spawn_status] = spawn_test_executor(devices);
    auto [cheap_streams, cheap_spawn_status] = spawn_test_executor({devices.data(), 1});
    if (!expect_true(wide_spawn_status && cheap_spawn_status, "tier executors: {}{}", wide_spawn_status.description_,
                     cheap_spawn_status.description_))
        return finish_test_run();
    tier_t const wide {wide_mesh, wide_streams, devices, numerics};
    tier_t const cheap {cheap_mesh, cheap_streams, std::span<i32_t const> {devices}.first(1), numerics};

    world_health_t health;
    run_test_case("test_packed_rows", test_packed_rows, health, cheap);
    run_test_case("test_loss_window", test_loss_window, health, cheap);
    run_test_case("test_graph_capture", test_graph_capture, health, cheap);
    run_test_case("test_late_interaction_resume", test_late_interaction_resume, health, cheap);
    run_test_case("test_batches_equal_one_batch", test_batches_equal_one_batch, health, wide, cheap);
    run_test_case("test_batches_on_every_gpu", test_batches_on_every_gpu, health, wide);
    run_test_case("test_batches_per_step_resume", test_batches_per_step_resume, health, cheap);
    run_test_case("test_choices_replay", test_choices_replay, health, cheap);
    run_test_case("test_items_are_charged_for_one_batch", test_items_are_charged_for_one_batch, health, cheap);
    run_test_case("test_spectrum_spike", test_spectrum_spike, health, cheap);
    run_test_case("test_spectrum_world", test_spectrum_world, health, wide, cheap);
    run_test_case(R"(test_base_conformance("tokens"))", test_base_conformance, health, "tokens",
                  test_geometry_(test_mixture_t::tokens_k, test_run.settings.seed), wide);
    run_test_case(R"(test_base_conformance("omni"))", test_base_conformance, health, "omni",
                  test_geometry_(test_mixture_t::omni_k, test_run.settings.seed), wide);
    mixture_sweep(health, wide, cheap);
    return finish_test_run();
}
