/**
 *  @file test/inference.cpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief Parity of the encoder's class variants with each other, with a device, and with the Rust
 *      crate, on the seeded tiny checkpoint.
 *
 *  Loads the checkpoint `test/tiny_checkpoint.cpp` writes and encodes three texts in BFloat16 and
 *  E4M3 through the serial floor's variant, the reference every other run compares with:
 *
 *  - Every CPU class this build compiled encodes through the C interface, loaded under a
 *    @c cpu_class_ceiling naming it, and matches the floor at the BFloat16 floor, its kernels
 *    summing in another order. A ceiling the load resolves to a lower class, one this machine does
 *    not run or whose kits match its parent's, skips. A class without kits for a precision refuses
 *    it with its note, and only the serial class serves the serial kernels.
 *  - Every device @c UFORM_DEVICES selects encodes through each class of its vendor's ladder it
 *    runs and matches the floor again at the same bound, its products accumulating in another
 *    order. Its probabilities over random choices match the host's within a few Float32 steps.
 *  - With the Rust crate's dumps, the floor's BFloat16 states and embeddings match them. The crate
 *    deviates from the training recipe in three known places, so agreement is expected at the
 *    BFloat16 floor, not bitwise: its QK-norm reads BFloat16 rather than the Float32 product, its
 *    pooled rows stay Float32, and its head's SiLU runs in Float32.
 *
 *  The checkpoint also round-trips: every tensor and metadata pair is saved twice beside it, the
 *  second save replacing the first, and must read back byte for byte with no staging file left.
 *  And it passes the checkup of @c tools/checkup.hpp that @c uform_eval runs without a task.
 *
 *  Usage: <tt>uform_test_inference --checkpoint tiny.safetensors</tt>, adding
 *  <tt>--states rust_states.f32 --embeddings rust_embeddings.f32</tt> for the Rust parity case,
 *  and <tt>--cpu-class</tt> or @c UFORM_TEST_CPU_CLASS for the class a load must pick.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath>   // `std::fabs`, `std::sqrt`, `std::isfinite`, `std::isnan`
#include <cstdio>  // `std::fopen`, `std::fread`
#include <cstring> // `std::strlen`, `std::memset`, `std::strcmp`

#include <algorithm>  // `std::equal`
#include <array>      // `std::array`
#include <atomic>     // `std::memory_order` - the order racing closes report in
#include <barrier>    // `std::barrier` — a close paused in its drain
#include <bit>        // `std::bit_cast` — BFloat16 steps between two results
#include <filesystem> // `std::filesystem::exists`, `std::filesystem::remove` — the round trip's files
#include <limits>     // `std::numeric_limits` — a mismatched non-finite lane's difference
#include <memory>     // `std::align` — the fused products' packs
#include <random>     // `std::minstd_rand` — the choices' logits
#include <span>       // `std::span` — the Rust dumps' destination
#include <string>     // `std::string` — the round trip's path
#include <thread>     // `std::thread` — racing closes
#include <utility>    // `std::in_range` — whether a mapping fits the address space
#include <vector>     // `std::vector`

#include <numkong/capabilities.h>
#include <numkong/memory.hpp> // `nk::policy_allocator`

#include "uform/utilities/blocking_files.hpp"
#include "uform/utilities/safetensors_format.hpp"
#include "uform/encoder/multimodal_batch.hpp"
#include "uform/encoder/geometry.hpp"
#include "uform/encoder/ram_tower.hpp" // `ram_steps`
#include "uform/encoder/tower.hpp"     // `tower_status_of`
#include "uform/media/video.hpp"       // `demux_video`, `decode_video_frames`

#include "uform/arrow_abi.h" // `ARROW_DEVICE_CUDA`, `ARROW_DEVICE_ROCM` - what an export names
#include "uform/uform.h"     // `uform_model_load_ram`, `uform_text_encode` - the class cells' path

#include "checkup.hpp"        // `checkup`, the self-check `uform_eval` runs without a task
#include "encoder_punned.hpp" // `encoder_verbs`, `encoder_class_tables`, `pick_gpu_variant`, `visit_vram_residency`
#include "harness.hpp"        // `run_test_case`, `expect_true`

using namespace unum::uform;
using namespace unum::uform::utilities;
using namespace unum::uform::encoder;
using namespace unum::uform::test;

static_assert(a_products_kit<bf16_serial_products_kit_t> && an_attention_kit<bf16_serial_attention_kit_t> &&
                  a_host_elementwise_kit<serial_elementwise_kit_t>,
              "Every serial kit fills its role, so the serial class's tower compiles in every build");
static_assert(!an_attention_kit<bf16_serial_products_kit_t> && !a_products_kit<bf16_serial_attention_kit_t> &&
                  !a_products_kit<serial_elementwise_kit_t>,
              "No kit passes for another role, so swapped kits fail where they are passed");
static_assert(an_entries_kit<vram_nvidia_entries_kit_t> && an_entries_kit<vram_amd_entries_kit_t> &&
                  an_entries_kit<vram_apple_entries_kit_t>,
              "Every vendor's entries kit is declared in every build, so each residency names its own");
static_assert(!a_products_kit<uncompiled_kit_t> && !an_attention_kit<uncompiled_kit_t> &&
                  !an_elementwise_kit<uncompiled_kit_t> && !an_entries_kit<uncompiled_kit_t>,
              "A rung the build left out fills no role, so no tower takes it");
static_assert(a_block_precision<bf16_block_precision_t> && a_block_precision<e4m3_block_precision_t> &&
                  !a_block_precision<nk_bf16_t> && !a_block_precision<uncompiled_kit_t>,
              "Only a precision naming its scalar and residual types runs a block");

static char const* const texts_k[] = {"Hello, world!", "UForm encodes bytes.", "a"};
static constexpr std::size_t items_k = 3;

/** The largest absolute difference relative to the reference's largest magnitude, and the
 *  worst row cosine. */
struct agreement_t {
    double relative = 0, cosine = 1;
};

/** What one variant encoded from the texts, every surface in Float32; a surface a run
 *  skips is empty. */
struct encoded_t {
    std::vector<float> states, embeddings, token_vectors, masked_logits;
};

/** Whether this build compiles block products in @p quantization , by the query a binding reads. */
static bool precision_compiled(uform_dtype_t quantization) {
    return (uform_encoder_dtypes_compiled() >> quantization) & 1;
}

static constexpr char const* left_out_k = "needs the precision in UFORM_ENCODER_DTYPES";

/** Encodes the texts through @p verbs into @p encoded : on @p executor , a pool for a host variant
 *  or a stream for a device one, the batch and the outputs in memory @p shared allocates, which
 *  both the host and the device address, waiting through @p wait after the packs and after the
 *  encode. Leaves @p encoded empty unless every step succeeded. */
template <vendored_residency_t residency_, typename wait_type_>
static case_result_t encode(encoder_verbs<residency_> const& verbs, checkpoint_to_load_t const& checkpoint,
                            geometry_t const& geometry, typename vendored_residency_executor<residency_>::type executor,
                            nk_stream_t stream, nk_allocator_t shared, wait_type_ const& wait, encoded_t& encoded) {
    auto [tower, create_status] = [&]() noexcept {
        if constexpr (residency_ == vendored_residency_t::ram_k) return verbs.create(checkpoint, geometry, {});
        else return verbs.create(checkpoint, geometry, executor);
    }();
    if (!expect_true(create_status, "tower: {}", create_status.description_)) return {};
    if (!expect_true(wait(), "tower: the packs failed to land")) return verbs.destroy(tower), case_result_t {};

    // A device variant computes in its device's memory, and a host one in the shared pages
    nk_allocator_t scratch_policy = shared;
    if constexpr (residency_ != vendored_residency_t::ram_k && gpu_vendor_compiled(vendor_of(residency_)))
        scratch_policy = entries_kit_of<residency_>::policy(executor);
    if (!expect_true(shared.allocate && scratch_policy.allocate, "allocators: none for the device"))
        return verbs.destroy(tower), case_result_t {};
    nk::policy_allocator<b8_t> const allocator {shared, stream};

    using batch_t = encoder::multimodal_batch<nk::policy_allocator<b8_t>>;
    encoder::multimodal_batch_shape_t shape;
    shape.max_rows_per_gpu = items_k, shape.max_segments_per_gpu = items_k,
    shape.max_columns_per_row = geometry.context;
    auto [batch, make_status] = batch_t::make(allocator, shape);
    if (!expect_true(make_status, "batch: {}", make_status.description_)) return verbs.destroy(tower), case_result_t {};
    auto offsets = batch.segment_offsets.span();
    auto lengths = batch.segment_lengths.span();
    auto modalities = batch.segment_modality.span();
    auto grid = batch.tokens.span();
    std::size_t tokens = 0;
    for (std::size_t item = 0; item != items_k; ++item) {
        std::size_t const length = std::strlen(texts_k[item]);
        offsets[item] = static_cast<u32_t>(item * geometry.context);
        lengths[item] = static_cast<u32_t>(length);
        modalities[item] = encoder::modality_t::text_k;
        for (std::size_t cell = 0; cell != length; ++cell)
            grid[item, cell] = static_cast<token_id_t>(static_cast<unsigned char>(texts_k[item][cell]));
        tokens += length;
    }
    offsets[items_k] = static_cast<u32_t>(items_k * geometry.context);

    auto [bytes, measure_status] = verbs.scratch_bytes(tower, tokens, items_k, executor);
    if (!expect_true(measure_status, "scratch: {}", measure_status.description_))
        return verbs.destroy(tower), case_result_t {};
    st::basic_vector<b8_t, nk::policy_allocator<b8_t>> scratch {nk::policy_allocator<b8_t> {scratch_policy, stream}};
    using shared_floats_t = st::basic_vector<float, nk::policy_allocator<float>>;
    shared_floats_t states {nk::policy_allocator<float> {allocator}},
        embeddings {nk::policy_allocator<float> {allocator}}, token_vectors {nk::policy_allocator<float> {allocator}},
        masked_logits {nk::policy_allocator<float> {allocator}};
    bool const allocated = !st::failed(scratch.resize(st::assume_uninitialized, bytes)) &&
                           !st::failed(states.resize(st::assume_uninitialized, tokens * geometry.hidden)) &&
                           !st::failed(embeddings.resize(st::assume_uninitialized, items_k * geometry.hidden)) &&
                           !st::failed(token_vectors.resize(st::assume_uninitialized, tokens * geometry.token_width)) &&
                           !st::failed(
                               masked_logits.resize(st::assume_uninitialized, items_k * geometry.masked_vocabulary));
    if (!expect_true(allocated, "scratch and outputs allocation failed")) return verbs.destroy(tower), case_result_t {};
    outputs_t const outputs {{f32r2_span_t {embeddings.data(), items_k, geometry.hidden}, nk_f32_k},
                             {f32r2_span_t {states.data(), tokens, geometry.hidden}, nk_f32_k},
                             {f32r2_span_t {token_vectors.data(), tokens, geometry.token_width}, nk_f32_k},
                             {masked_logits.data(), items_k, geometry.masked_vocabulary}};
    expected_t ran = verbs.encode(tower, batch.view(), outputs, scratch, executor);
    bool const finished = wait();
    verbs.destroy(tower);
    if (!expect_true(ran, "encode: {}", ran.description_)) return {};
    if (!expect_true(finished, "encode: the device failed the queued work")) return {};
    encoded.states.assign(states.begin(), states.end());
    encoded.embeddings.assign(embeddings.begin(), embeddings.end());
    encoded.token_vectors.assign(token_vectors.begin(), token_vectors.end());
    encoded.masked_logits.assign(masked_logits.begin(), masked_logits.end());
    return {};
}

static agreement_t compare(f32r2_view_t tower, f32r2_view_t reference) {
    agreement_t agreement;
    double largest_difference = 0, largest_reference = 0;
    for (std::size_t row = 0; row != tower.extent(0); ++row) {
        double dot = 0, tower_norm = 0, reference_norm = 0;
        for (std::size_t column = 0; column != tower.extent(1); ++column) {
            double const t = tower[row, column], r = reference[row, column];
            // `fmax` drops NaN, so a non-finite lane is infinitely off unless both match
            bool const finite = std::isfinite(t) && std::isfinite(r);
            bool const same_special = t == r || (std::isnan(t) && std::isnan(r));
            double const difference = finite         ? std::fabs(t - r)
                                      : same_special ? 0.0
                                                     : std::numeric_limits<double>::infinity();
            largest_difference = std::fmax(largest_difference, difference);
            if (std::isfinite(r)) largest_reference = std::fmax(largest_reference, std::fabs(r));
            dot += t * r, tower_norm += t * t, reference_norm += r * r;
        }
        agreement.cosine = std::fmin(agreement.cosine, dot / std::sqrt(tower_norm * reference_norm));
    }
    agreement.relative = largest_difference / largest_reference;
    return agreement;
}

/** Checks @p encoded against @p reference within @p tolerance , naming @p who in the message. */
static void check_agreement(char const* who, encoded_t const& encoded, encoded_t const& reference, std::size_t hidden,
                            double tolerance) {
    std::size_t const rows = reference.states.size() / hidden;
    auto const check = [&](char const* surface, std::vector<float> const& tower, std::vector<float> const& floor,
                           std::size_t surface_rows) {
        if (tower.empty() || floor.empty()) return;
        std::size_t const width = floor.size() / surface_rows;
        agreement_t const agreement = compare({tower.data(), surface_rows, width}, {floor.data(), surface_rows, width});
        expect_true(agreement.relative < tolerance,
                    "{} {} match the serial floor: max relative {:.4e} worst cosine {:.6f}", who, surface,
                    agreement.relative, agreement.cosine);
    };
    check("states", encoded.states, reference.states, rows);
    check("embeddings", encoded.embeddings, reference.embeddings, items_k);
    check("token vectors", encoded.token_vectors, reference.token_vectors, rows);
    check("masked logits", encoded.masked_logits, reference.masked_logits, items_k);
}

/** The exact spelling of each CPU class constant, for labels and messages. */
struct cpu_class_spelling_t {
    uform_cpu_class_t value;
    char const* spelling;
};
static constexpr cpu_class_spelling_t cpu_class_spellings_k[] = {
    {uform_cpu_class_serial_k, "uform_cpu_class_serial_k"},
    {uform_cpu_class_monoversioned_k, "uform_cpu_class_monoversioned_k"},
    {uform_cpu_class_intel_haswell_k, "uform_cpu_class_intel_haswell_k"},
    {uform_cpu_class_intel_sierra_k, "uform_cpu_class_intel_sierra_k"},
    {uform_cpu_class_intel_skylake_k, "uform_cpu_class_intel_skylake_k"},
    {uform_cpu_class_intel_icelake_k, "uform_cpu_class_intel_icelake_k"},
    {uform_cpu_class_amd_genoa_k, "uform_cpu_class_amd_genoa_k"},
    {uform_cpu_class_intel_sapphire_k, "uform_cpu_class_intel_sapphire_k"},
    {uform_cpu_class_intel_granite_k, "uform_cpu_class_intel_granite_k"},
    {uform_cpu_class_intel_diamond_k, "uform_cpu_class_intel_diamond_k"},
    {uform_cpu_class_aws_g2_k, "uform_cpu_class_aws_g2_k"},
    {uform_cpu_class_apple_m2_k, "uform_cpu_class_apple_m2_k"},
    {uform_cpu_class_apple_m4_k, "uform_cpu_class_apple_m4_k"},
    {uform_cpu_class_aws_g5_k, "uform_cpu_class_aws_g5_k"},
    {uform_cpu_class_nvidia_vera_k, "uform_cpu_class_nvidia_vera_k"},
    {uform_cpu_class_alibaba_c930_k, "uform_cpu_class_alibaba_c930_k"},
    {uform_cpu_class_ibm_power10_k, "uform_cpu_class_ibm_power10_k"},
    {uform_cpu_class_wasm32_v128_k, "uform_cpu_class_wasm32_v128_k"},
    {uform_cpu_class_wasm64_extended_k, "uform_cpu_class_wasm64_extended_k"},
    {uform_cpu_class_loongson_3a6000_k, "uform_cpu_class_loongson_3a6000_k"},
};

static char const* cpu_class_spelling(uform_cpu_class_t value) {
    for (cpu_class_spelling_t const& entry : cpu_class_spellings_k)
        if (entry.value == value) return entry.spelling;
    return "uform_cpu_class_unknown_k";
}

/** Copies @p rows rows of @p view , written as Float32, into @p values . */
static void copy_rows(uform_rows_view_t const& view, std::size_t rows, std::vector<float>& values) {
    values.resize(rows * view.columns);
    for (std::size_t row = 0; row != rows; ++row)
        std::memcpy(values.data() + row * view.columns, static_cast<char const*>(view.data) + row * view.stride,
                    view.columns * sizeof(float));
}

/** Loads the checkpoint at @p path through the C interface under the ceiling @p class_ , in
 *  @p quantization , and when the load picks that class, encodes the texts through
 *  @c uform_text_encode and compares with the serial floor's @p reference . A ceiling the load
 *  resolves lower, as one the machine cannot run or whose kits match its parent's, would only
 *  repeat that lower class. Where the class has no kits for the precision, a machine running it
 *  answers unsupported with its @p refusal note, as @c pick_cpu_variant ends the walk there. */
[[maybe_unused]] static case_result_t test_class_parity(char const* path, uform_cpu_class_t class_,
                                                        uform_dtype_t quantization, char const* refusal,
                                                        encoded_t const& reference, double tolerance) {
    uform_outcome_t outcome {};
    uform_model_t model = nullptr;
    uform_model_load_ram_t load {.model = &model,
                                 .outcome = &outcome,
                                 .path = {reinterpret_cast<std::uint8_t const*>(path), std::strlen(path)},
                                 .cpu_class_ceiling = class_,
                                 .quantization = quantization};
    uform_model_load_ram(&load);
    if (!precision_compiled(quantization))
        return expect_true(outcome.status == uform_status_unsupported_k && !model,
                           "load: a left-out precision answers unsupported, not {}", uform_status_name(outcome.status))
                   ? case_result_t::skipped(left_out_k)
                   : case_result_t {};
    if (refusal) {
        auto [machine, machine_status] = pick_cpu_ceiling(uform_cpu_class_unknown_k);
        if (!machine_status || !cpu_rung_fits(cpu_class_of(class_), machine))
            return uform_model_free(model), case_result_t::skipped("needs a machine that runs the class");
        expect_true(outcome.status == uform_status_unsupported_k && !model && outcome.message &&
                        std::strcmp(outcome.message, refusal) == 0,
                    "load: {} answers {} rather than its refusal", cpu_class_spelling(class_),
                    uform_status_name(outcome.status));
        return uform_model_free(model), case_result_t {};
    }
    if (!expect_true(outcome.status == uform_status_success_k, "load: {}", outcome.message)) return {};
    uform_model_description_t description {};
    uform_model_describe_t describe {.model = model, .outcome = &outcome, .description = &description};
    uform_model_describe(&describe);
    if (description.cpu_class != class_) {
        uform_model_free(model);
        return case_result_t::skipped("needs a machine that runs the class");
    }

    uform_arena_t arena = nullptr;
    uform_arena_init_t init {.arena = &arena, .outcome = &outcome};
    uform_arena_init(&init);
    if (!expect_true(outcome.status == uform_status_success_k, "arena: {}", outcome.message))
        return uform_model_free(model), case_result_t {};
    std::string bytes;
    std::size_t offsets[items_k + 1] {};
    for (std::size_t item = 0; item != items_k; ++item) bytes += texts_k[item], offsets[item + 1] = bytes.size();
    uform_rows_view_t embeddings {};
    uform_rows_tape_view_t states {}, token_vectors {};
    uform_text_encode_t encode {.model = model,
                                .outcome = &outcome,
                                .count = items_k,
                                .texts = {bytes.data(), offsets, uform_dtype_u8_k},
                                .embeddings = &embeddings,
                                .states = &states,
                                .token_vectors = description.token_width ? &token_vectors : nullptr,
                                .arena = arena,
                                .outputs_dtype = uform_dtype_f32_k};
    uform_text_encode(&encode);
    encoded_t encoded;
    if (outcome.status == uform_status_success_k) {
        copy_rows(embeddings, items_k, encoded.embeddings);
        copy_rows(states.rows, states.offsets[items_k], encoded.states);
        if (description.token_width)
            copy_rows(token_vectors.rows, token_vectors.offsets[items_k], encoded.token_vectors);
    }
    uform_arena_free(arena);
    uform_model_free(model);
    if (!expect_true(outcome.status == uform_status_success_k, "encode: {}", outcome.message)) return {};
    check_agreement(cpu_class_spelling(class_), encoded, reference, states.rows.columns, tolerance);
    return {};
}

/** Encodes on @p stream through @p verbs , the variant a device's vendor ladder picked, and
 *  compares with the serial floor's @p reference . */
template <vendored_residency_t residency_, typename stream_type_>
static case_result_t device_variant_parity(encoder_verbs<residency_> const* verbs,
                                           checkpoint_to_load_t const& checkpoint, geometry_t const& geometry,
                                           stream_type_& stream, nk_allocator_t shared, encoded_t const& reference,
                                           double tolerance) {
    if (!verbs) return case_result_t::skipped("needs a variant for the device's vendor");
    encoded_t encoded;
    nk_stream_t const raw = entries_kit_of<residency_>::raw(stream);
    case_result_t const encoded_or_skipped = encode(
        *verbs, checkpoint, geometry, stream, raw, shared, [&] { return stream.wait().succeeded(); }, encoded);
    check_agreement(uform_gpu_class_name(static_cast<uform_gpu_class_t>(verbs->gpu_class)), encoded, reference,
                    geometry.hidden, tolerance);
    return encoded_or_skipped;
}

/** Host pages that @p device also addresses, through its vendor's driver, which the batch's
 *  segments and the outputs take: the device's kernels read the one in place, and the host reads
 *  the other there too. */
[[maybe_unused]] static nk_allocator_t pinned_policy(gpu_device_t const& device) {
    nk_allocator_t policy {};
    if (device.vendor == gpu_vendor_t::nvidia_k) {
        policy.allocate = [](nk_size_t bytes, void*, nk_stream_t) noexcept -> void* {
            void* pages = nullptr;
            return gpu_drivers().cuda.allocate_host(&pages, bytes, cuda_host_portable_k) == cuda_success_k ? pages
                                                                                                           : nullptr;
        };
        policy.free = [](void* pages, nk_size_t, void*, nk_stream_t) noexcept { gpu_drivers().cuda.free_host(pages); };
    }
    else if (device.vendor == gpu_vendor_t::amd_k) {
        policy.allocate = [](nk_size_t bytes, void*, nk_stream_t) noexcept -> void* {
            void* pages = nullptr;
            return gpu_drivers().hip.host_malloc(&pages, bytes, hip_host_portable_k) == hip_success_k ? pages : nullptr;
        };
        policy.free = [](void* pages, nk_size_t, void*, nk_stream_t) noexcept { gpu_drivers().hip.host_free(pages); };
    }
    else if (device.vendor == gpu_vendor_t::apple_k) {
        policy.handle = gpu_drivers().metal_contexts.context(static_cast<int>(device.vendor_ordinal));
        policy.allocate = [](nk_size_t bytes, void* context, nk_stream_t) noexcept -> void* {
            auto [address, status] = metal_allocate_block(*static_cast<metal_context_t*>(context), bytes);
            return status.succeeded() ? reinterpret_cast<void*>(address) : nullptr;
        };
        policy.free = [](void* pages, nk_size_t, void* context, nk_stream_t) noexcept {
            metal_free_block(*static_cast<metal_context_t*>(context), reinterpret_cast<std::uintptr_t>(pages));
        };
    }
    return policy;
}

/** Scores random logits on @p stream and on the host, one item more than a grid has threads, each
 *  offering from no byte to sixteen at its own inverse temperature, and compares the probabilities
 *  within a few Float32 steps; a lone NaN or +Inf among an item's choices, like a whole row of one
 *  non-finite logit, scores NaN on both. */
template <vendored_residency_t residency_, typename stream_type_>
[[maybe_unused]] static void device_choice_parity(stream_type_& stream, nk_allocator_t shared) {
    constexpr std::size_t items = std::size_t(entries_grid_blocks_max_k) * entries_block_threads_k + 1;
    constexpr std::size_t vocabulary = 16, most = 17, tolerated_steps = 16;
    constexpr float infinity = std::numeric_limits<float>::infinity();
    struct inputs_t {
        std::size_t offsets[items + 1];
        float logits[items * vocabulary], inverse_temperatures[items], probabilities[items * most];
        std::uint8_t bytes[items * most];
    };
    nk_stream_t const raw = entries_kit_of<residency_>::raw(stream);
    auto* const inputs = static_cast<inputs_t*>(shared.allocate(sizeof(inputs_t), shared.handle, raw));
    if (!expect_true(inputs != nullptr, "device choices: allocated")) return;
    std::minstd_rand random(42);
    std::uniform_real_distribution<float> logit(-20.0f, 20.0f), inverse_temperature(0.05f, 8.0f);
    for (float& value : inputs->logits) value = logit(random);
    std::fill_n(inputs->logits + 14 * vocabulary, vocabulary, std::numeric_limits<float>::quiet_NaN());
    std::fill_n(inputs->logits + 15 * vocabulary, vocabulary, infinity);
    std::fill_n(inputs->logits + 16 * vocabulary, vocabulary, -infinity);
    for (float& value : inputs->probabilities) value = -1.0f; // an item left unscored stays far off
    for (float& value : inputs->inverse_temperatures) value = inverse_temperature(random);
    for (std::uint8_t& byte : inputs->bytes) byte = static_cast<std::uint8_t>(random() % vocabulary);
    inputs->offsets[0] = 0;
    for (std::size_t item = 0; item != items; ++item) inputs->offsets[item + 1] = inputs->offsets[item] + item % most;
    inputs->logits[31 * vocabulary + inputs->bytes[inputs->offsets[31]]] = std::numeric_limits<float>::quiet_NaN();
    inputs->logits[32 * vocabulary + inputs->bytes[inputs->offsets[32]]] = infinity;
    std::size_t const values = inputs->offsets[items];
    f32r2_view_t const logits {inputs->logits, items, vocabulary};
    nk_status_t const launched = entries_kit_of<residency_>::choose_bytes(
        logits, {{inputs->offsets, items + 1}, {inputs->bytes, values}, {inputs->inverse_temperatures, items}},
        {inputs->probabilities, values}, stream);
    if (expect_true(launched == nk_success_k && stream.wait().succeeded(), "device choices: scored")) {
        std::vector<float> reference(values);
        float worst = 0;
        for (std::size_t item = 0; item != items; ++item)
            choose_bytes_item(logits, item, inputs->bytes, inputs->offsets[item], inputs->offsets[item + 1],
                              inputs->inverse_temperatures[item], reference.data());
        for (std::size_t value = 0; value != values; ++value) {
            // `fmax` drops NaN, so a NaN on one side alone is infinitely off
            float const got = inputs->probabilities[value], wanted = reference[value];
            float const difference = std::isnan(got) && std::isnan(wanted) ? 0.0f : std::fabs(got - wanted);
            worst = std::fmax(worst, std::isnan(difference) ? infinity : difference);
        }
        expect_true(worst <= tolerated_steps * std::numeric_limits<float>::epsilon(),
                    "device choices: largest difference {:.3e}", worst);
    }
    shared.free(inputs, sizeof(inputs_t), shared.handle, raw);
}

/** Encodes in @p quantization on @p device through every class of its vendor's ladder it runs,
 *  and compares each with the serial floor's @p reference . */
static case_result_t test_device_parity(checkpoint_to_load_t const& checkpoint, geometry_t const& geometry,
                                        uform_gpu_device_t device, uform_dtype_t quantization,
                                        encoded_t const& reference, double tolerance) {
    if (!precision_compiled(quantization)) return case_result_t::skipped(left_out_k);
    nk_capability_t vendor = nk_cap_cuda_k;
    if (device.vendor == uform_gpu_vendor_amd_k) vendor = nk_cap_rocm_k;
    if (device.vendor == uform_gpu_vendor_apple_k) vendor = nk_cap_metal_k;
    case_result_t result = case_result_t::skipped("needs the device's vendor in this build");
    visit_vram_residency(vendor, [&]<vendored_residency_t residency_, typename ladder_type_>() {
        if constexpr (gpu_vendor_compiled(vendor_of(residency_))) {
            using kit_t = entries_kit_of<residency_>;
            i32_t const listed = listed_ordinal(static_cast<gpu_vendor_t>(device.vendor), device.vendor_ordinal);
            if (!expect_true(listed >= 0, "device: {}", device.vendor_ordinal)) return true;
            std::span<gpu_device_t const> const rows = gpu_devices();
            gpu_device_t const row = rows[static_cast<std::size_t>(listed)];
            nk_capability_t const capabilities = kit_t::capabilities_compiled(row);
            if (!capabilities) return result = case_result_t::skipped("needs kernels for the device"), true;
            // One stream on the device, from an executor like any call's
            std::size_t scratch_limit = 0;
            auto [spawned, spawn_status] = spawn_gpu_executor(gpu_drivers(), std::span {&row, 1}, {}, gpu_runtime(),
                                                              scratch_limit);
            if (!expect_true(spawn_status.succeeded(), "device stream: {}", to_string(status_t {spawn_status})))
                return true;
            auto& stream = std::get<executor_of<residency_>>(spawned).stream(0);
            if (!expect_true(stream.bind().succeeded(), "device: {}", device.vendor_ordinal)) return true;
            device_choice_parity<residency_>(stream, pinned_policy(row));
            // Each class the device runs, newest first, as a ceiling picks the newest under it
            [&]<gpu_class_t... classes_>(gpu_ladder<classes_...>) {
                encoder_verbs<residency_> const* previous = nullptr;
                auto run = [&](uform_gpu_class_t ceiling) {
                    auto [picked, status] = pick_gpu_variant<residency_>(ladder_type_ {}, quantization, ceiling,
                                                                         capabilities);
                    if (!expect_true(status.succeeded(), "device variant: {}", to_string(status.status_))) return;
                    if (!picked || picked == previous) return;
                    previous = picked;
                    result = device_variant_parity(picked, checkpoint, geometry, stream, pinned_policy(row), reference,
                                                   tolerance);
                };
                (run(static_cast<uform_gpu_class_t>(classes_)), ...);
            }(ladder_type_ {});
        }
        return true;
    });
    return result;
}

/** A move-only value the Shared VRAM text returns, as an executor's claim or a stream owner is. */
struct move_only_t {
    int held = 0;
    move_only_t() noexcept = default;
    explicit move_only_t(int value) noexcept : held(value) {}
    move_only_t(move_only_t&& other) noexcept : held(std::exchange(other.held, 0)) {}
    move_only_t& operator=(move_only_t&& other) noexcept { return held = std::exchange(other.held, 0), *this; }
    move_only_t(move_only_t const&) = delete;
    move_only_t& operator=(move_only_t const&) = delete;
};

/** The forms the Shared VRAM text returns, each read back through <tt>auto [value, status]</tt> . */
static expected<move_only_t> held_(int value) noexcept { return {move_only_t {value}, status_code_t::success_k}; }
static expected<move_only_t> contended_() noexcept { return {{}, {status_code_t::contended_k, "held"}}; }
static expected<move_only_t> forwarded_(status_t status) noexcept { return {{}, status}; }

/** The value-and-status constructor keeps the value only on success, and the binding hands back a
 *  move-only value and a status that reads as a @c status_t . */
static case_result_t test_expected_value_and_status() {
    auto [value, status] = held_(7);
    expect_true(!status.failed() && value.held == 7, "a success keeps its value");
    auto [refused, refused_status] = contended_();
    expect_true(refused_status.failed() && refused.held == 0, "a failure keeps no value");
    status_t const passed = refused_status;
    expect_true(passed.code == status_code_t::contended_k, "the bound status passes on as a status_t");
    auto [forwarded, forwarded_status] = forwarded_(passed);
    status_t const forwarded_result = forwarded_status;
    expect_true(forwarded_result.code == passed.code && forwarded.held == 0, "a forwarded failure keeps its code");
    return {};
}

/** A device failure carries a note naming its cause, while memory and shape failures leave the
 *  tower's own sentence in place. */
static case_result_t test_tower_names_device_causes() {
    for (nk_status_t const device : {nk_missing_gpu_k, nk_device_code_mismatch_k, nk_device_memory_mismatch_k})
        expect_true(tower_status_of(device).code == status_code_t::internal_k && tower_status_of(device).note,
                    "a device failure names its cause");
    expect_true(!tower_status_of(nk_bad_alloc_k).note && !tower_status_of(nk_missing_kernel_k).note,
                "memory and shape failures keep the tower's sentences");
    return {};
}

/** Counts what an arena holds, refusing to hold more than @c most bytes. */
struct counted_pages_t {
    std::size_t held = 0, most = 0, allocations = 0;
};

/** Heap pages counted by a @ref counted_pages_t , as a device's memory runs out. */
struct counting_allocator_t {
    using value_type = std::byte;
    template <typename>
    struct rebind {
        using other = counting_allocator_t;
    };
    counted_pages_t* pages = nullptr;

    std::byte* allocate(std::size_t count) noexcept {
        if (count > pages->most - pages->held) return nullptr;
        pages->held += count, ++pages->allocations;
        return forkunion_allocator<> {}.allocate(count);
    }
    void deallocate(std::byte* pointer, std::size_t count) noexcept {
        pages->held -= count;
        forkunion_allocator<> {}.deallocate(pointer, count);
    }
};

/** A reservation takes exactly its bytes and up to its limit, moves nothing already handed out, and
 *  a call repeated with several reservations allocates in its first run alone. */
static case_result_t test_arena_reserves() {
    using arena_t = growing_arena<counting_allocator_t>;
    counted_pages_t pages {.most = 4096};
    arena_t limited {counting_allocator_t {&pages}, 1024};
    expect_true(limited.reserve(1024).succeeded() && limited.allocate(1024, 64), "exactly the limit lands");
    expect_true(limited.reserve(64).failed() && limited.capacity() == 1024, "a refusal keeps the live chunk");
    limited.clear();
    expect_true(limited.reserve(2048).failed() && limited.capacity() == 1024, "the limit refuses before it frees");
    limited.reset();
    expect_true(!pages.held, "a reset frees every page");

    arena_t arena {counting_allocator_t {&pages}};
    std::size_t const plans = arena_footprint(40);
    pages.allocations = 0;
    for (std::size_t call = 0; call != 4; ++call) {
        arena.clear();
        if (!expect_true(arena.reserve(plans).succeeded(), "the plans fit")) return {};
        std::byte* const first = allocate_values<std::byte>(arena, 40);
        if (!expect_true(arena.reserve(1024).succeeded(), "the outputs fit")) return {};
        expect_true(arena.contains(first) && allocate_values<std::byte>(arena, 1024),
                    "a second reservation keeps the first");
    }
    expect_true(pages.allocations == 2 && pages.held == plans + 1024,
                "only the first call allocates, whatever it pads");
    arena.clear();
    expect_true(arena.reserve(8192).failed() && !pages.held, "a refused growth already freed the old chunk");
    return {};
}

/** A stream of a stand-in driver: its device, and whether its owner destroyed it. */
struct stand_in_stream_t {
    int device = 0;
    bool destroyed = false;
};

/** What the stand-in drivers of three devices were asked, and what they refuse; a driver's entries
 *  take no pointer of the caller's, so a case resets this one before it starts. */
static struct {

    /** The context that is current, its device's number past one, or none. */
    std::uintptr_t current_context = 0;

    /** The streams the driver opened, how many of them, how many streams it was told to destroy,
     *  and the calls naming one after its owner destroyed it. */
    std::array<stand_in_stream_t, 4> streams {};
    std::size_t opened = 0, destroyed = 0, misnamed = 0;

    /** The waits asked of each device, the first of them it refuses, and the first after that it
     *  answers again. */
    std::array<std::size_t, 3> waits {}, refusing {}, answering {};

    /** The chunks still page-locked and still on a device, the unpins and the plain frees the
     *  driver took, the frees queued on a stream since the last wait, and the bytes handed out. */
    std::size_t chunks = 0, device_chunks = 0, unpins = 0, frees = 0, undrained = 0, bytes = 0;

    /** Whether the driver refuses every free and unpin. */
    bool refusing_frees = false;

    /** Where the next wait stops, twice, so a case acts while it lasts; null for nowhere. */
    std::barrier<>* barrier = nullptr;
} stand_in;

/** The device of @p stream , counting the call when its owner destroyed the stream before. */
static int stand_in_device_of(void* stream) noexcept {
    stand_in_stream_t const& named = *static_cast<stand_in_stream_t const*>(stream);
    return stand_in.misnamed += named.destroyed, named.device;
}

/** Whether @p device refuses the wait asked of it, counting it. */
static bool stand_in_refuses_wait(std::size_t device) noexcept {
    if (std::barrier<>* const barrier = std::exchange(stand_in.barrier, nullptr))
        barrier->arrive_and_wait(), barrier->arrive_and_wait();
    std::size_t const wait = stand_in.waits[device]++;
    if (wait >= stand_in.refusing[device] && wait < stand_in.answering[device]) return true;
    return stand_in.undrained = 0, false;
}

/** What the stand-in drivers hand out, so a chunk given up for good is no leak. */
alignas(nk_default_alignment_k) static std::byte stand_in_memory[1u << 16];

/** Hands out @p bytes as one of @p chunks , or null without a current context. */
static void* stand_in_allocates(std::size_t bytes, std::size_t& chunks) noexcept {
    std::size_t const first = stand_in.bytes, past = first + arena_footprint(bytes);
    if (!stand_in.current_context || past > sizeof(stand_in_memory)) return nullptr;
    return ++chunks, stand_in.bytes = past, stand_in_memory + first;
}

/** Takes back one of @p chunks , counting it in @p returned , unless frees are refused or no
 *  context is current. */
static bool stand_in_takes_back(std::size_t& chunks, std::size_t& returned) noexcept {
    if (!stand_in.current_context || stand_in.refusing_frees) return false;
    return --chunks, ++returned, true;
}

/** An NVIDIA driver without a device, whose contexts are their devices' numbers past one, as its
 *  events are. */
static cuda_api_t stand_in_driver() noexcept {
    cuda_api_t api;
    for (fu_memory_domain_id_t& domain : api.memory_domains) domain = no_memory_domain_k;
    api.get_device = [](int* device, int ordinal) noexcept { return *device = ordinal, cuda_success_k; };
    api.get_primary_context_state = [](int, unsigned*, int* open) noexcept { return *open = 1, cuda_success_k; };
    api.retain_primary_context = [](cuda_context_handle_t* context, int device) noexcept {
        return *context = reinterpret_cast<cuda_context_handle_t>(std::uintptr_t(device) + 1), cuda_success_k;
    };
    api.get_current_context = [](cuda_context_handle_t* context) noexcept {
        return *context = reinterpret_cast<cuda_context_handle_t>(stand_in.current_context), cuda_success_k;
    };
    api.set_current_context = [](cuda_context_handle_t context) noexcept {
        return stand_in.current_context = reinterpret_cast<std::uintptr_t>(context), cuda_success_k;
    };
    api.stream_create = [](cuda_stream_handle_t* stream, unsigned) noexcept {
        stand_in_stream_t& opened = stand_in.streams[stand_in.opened++];
        opened.device = static_cast<int>(stand_in.current_context) - 1;
        return *stream = reinterpret_cast<cuda_stream_handle_t>(&opened), cuda_success_k;
    };
    api.stream_destroy = [](cuda_stream_handle_t stream) noexcept {
        stand_in_device_of(stream);
        return reinterpret_cast<stand_in_stream_t*>(stream)->destroyed = true, ++stand_in.destroyed, cuda_success_k;
    };
    api.stream_get_context = [](cuda_stream_handle_t stream, cuda_context_handle_t* context) noexcept {
        std::uintptr_t const device = static_cast<std::uintptr_t>(stand_in_device_of(stream));
        return *context = reinterpret_cast<cuda_context_handle_t>(device + 1), cuda_success_k;
    };
    api.stream_synchronize = [](cuda_stream_handle_t stream) noexcept {
        return stand_in_refuses_wait(stand_in_device_of(stream)) ? cuda_error_not_ready_k : cuda_success_k;
    };
    api.event_create = [](cuda_event_handle_t* event, unsigned) noexcept {
        return *event = reinterpret_cast<cuda_event_handle_t>(stand_in.current_context), cuda_success_k;
    };
    api.event_destroy = [](cuda_event_handle_t) noexcept { return cuda_success_k; };
    api.event_record = [](cuda_event_handle_t, cuda_stream_handle_t stream) noexcept {
        return stand_in_device_of(stream), cuda_success_k;
    };
    api.event_synchronize = [](cuda_event_handle_t event) noexcept {
        return stand_in_refuses_wait(reinterpret_cast<std::uintptr_t>(event) - 1) ? cuda_error_not_ready_k
                                                                                  : cuda_success_k;
    };
    api.allocate_host = [](void** pages, std::size_t bytes, unsigned) noexcept {
        *pages = stand_in_allocates(bytes, stand_in.chunks);
        return *pages ? cuda_success_k : cuda_error_not_initialized_k;
    };
    api.free_host = [](void*) noexcept {
        return stand_in_takes_back(stand_in.chunks, stand_in.unpins) ? cuda_success_k : cuda_error_not_initialized_k;
    };
    api.register_host = [](void const*, std::size_t, unsigned) noexcept { return ++stand_in.chunks, cuda_success_k; };
    api.unregister_host = [](void const*) noexcept {
        return stand_in_takes_back(stand_in.chunks, stand_in.unpins) ? cuda_success_k : cuda_error_not_initialized_k;
    };
    api.allocate = [](cuda_device_address_t* address, std::size_t bytes) noexcept {
        *address = reinterpret_cast<cuda_device_address_t>(stand_in_allocates(bytes, stand_in.device_chunks));
        return *address ? cuda_success_k : cuda_error_not_initialized_k;
    };
    api.free = [](cuda_device_address_t) noexcept {
        return stand_in_takes_back(stand_in.device_chunks, stand_in.frees) ? cuda_success_k
                                                                           : cuda_error_not_initialized_k;
    };
    api.allocate_async = [](cuda_device_address_t* address, std::size_t bytes, cuda_stream_handle_t stream) noexcept {
        stand_in_device_of(stream);
        *address = reinterpret_cast<cuda_device_address_t>(stand_in_allocates(bytes, stand_in.device_chunks));
        return *address ? cuda_success_k : cuda_error_not_initialized_k;
    };
    api.free_async = [](cuda_device_address_t, cuda_stream_handle_t stream) noexcept {
        stand_in_device_of(stream);
        return stand_in_takes_back(stand_in.device_chunks, stand_in.undrained) ? cuda_success_k
                                                                               : cuda_error_not_initialized_k;
    };
    api.launch_kernel = [](cuda_launch_config_t const*, cuda_function_handle_t, void**, void**) noexcept {
        return cuda_error_not_initialized_k;
    };
    return api;
}

/** The AMD twin of @ref stand_in_driver , over the same counts. */
static hip_api_t stand_in_runtime() noexcept {
    hip_api_t api;
    for (fu_memory_domain_id_t& domain : api.memory_domains) domain = no_memory_domain_k;
    api.get_current_device = [](int* device) noexcept {
        return *device = static_cast<int>(stand_in.current_context) - 1, hip_success_k;
    };
    api.get_primary_context_state = [](int device, unsigned*, int* active) noexcept {
        return *active = device >= 0, hip_success_k;
    };
    api.set_device = [](int device) noexcept {
        return stand_in.current_context = static_cast<std::uintptr_t>(device) + 1, hip_success_k;
    };
    api.stream_create_with_flags = [](hip_stream_handle_t* stream, unsigned) noexcept {
        stand_in_stream_t& opened = stand_in.streams[stand_in.opened++];
        opened.device = static_cast<int>(stand_in.current_context) - 1;
        return *stream = reinterpret_cast<hip_stream_handle_t>(&opened), hip_success_k;
    };
    api.stream_destroy = [](hip_stream_handle_t stream) noexcept {
        stand_in_device_of(stream);
        return reinterpret_cast<stand_in_stream_t*>(stream)->destroyed = true, ++stand_in.destroyed, hip_success_k;
    };
    api.stream_get_device = [](hip_stream_handle_t stream, int* device) noexcept {
        return *device = stand_in_device_of(stream), hip_success_k;
    };
    api.stream_synchronize = [](hip_stream_handle_t stream) noexcept {
        return stand_in_refuses_wait(stand_in_device_of(stream)) ? hip_error_not_ready_k : hip_success_k;
    };
    api.event_create_with_flags = [](hip_event_handle_t* event, unsigned) noexcept {
        return *event = reinterpret_cast<hip_event_handle_t>(stand_in.current_context), hip_success_k;
    };
    api.event_destroy = [](hip_event_handle_t) noexcept { return hip_success_k; };
    api.event_record = [](hip_event_handle_t, hip_stream_handle_t stream) noexcept {
        return stand_in_device_of(stream), hip_success_k;
    };
    api.event_synchronize = [](hip_event_handle_t event) noexcept {
        return stand_in_refuses_wait(reinterpret_cast<std::uintptr_t>(event) - 1) ? hip_error_not_ready_k
                                                                                  : hip_success_k;
    };
    api.host_malloc = [](void** pages, std::size_t bytes, unsigned) noexcept {
        *pages = stand_in_allocates(bytes, stand_in.chunks);
        return *pages ? hip_success_k : hip_error_not_initialized_k;
    };
    api.host_free = [](void*) noexcept {
        return stand_in_takes_back(stand_in.chunks, stand_in.unpins) ? hip_success_k : hip_error_not_initialized_k;
    };
    api.host_register = [](void*, std::size_t, unsigned) noexcept { return ++stand_in.chunks, hip_success_k; };
    api.host_unregister = [](void*) noexcept {
        return stand_in_takes_back(stand_in.chunks, stand_in.unpins) ? hip_success_k : hip_error_not_initialized_k;
    };
    api.malloc = [](void** address, std::size_t bytes) noexcept {
        *address = stand_in_allocates(bytes, stand_in.device_chunks);
        return *address ? hip_success_k : hip_error_not_initialized_k;
    };
    api.free = [](void*) noexcept {
        return stand_in_takes_back(stand_in.device_chunks, stand_in.frees) ? hip_success_k
                                                                           : hip_error_not_initialized_k;
    };
    api.malloc_async = [](void** address, std::size_t bytes, hip_stream_handle_t stream) noexcept {
        stand_in_device_of(stream);
        *address = stand_in_allocates(bytes, stand_in.device_chunks);
        return *address ? hip_success_k : hip_error_not_initialized_k;
    };
    api.free_async = [](void*, hip_stream_handle_t stream) noexcept {
        stand_in_device_of(stream);
        return stand_in_takes_back(stand_in.device_chunks, stand_in.undrained) ? hip_success_k
                                                                               : hip_error_not_initialized_k;
    };
    api.module_launch_kernel = [](hip_function_handle_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                  unsigned, hip_stream_handle_t, void**,
                                  void**) noexcept { return hip_error_not_initialized_k; };
    return api;
}

/** Runs @p check over the stand-in driver of each vendor, no context being current. */
template <typename check_type_>
static void check_on_stand_ins(check_type_ const& check) {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    stand_in = {};
    check.template operator()<cuda_executor_t>(cuda);
    stand_in = {};
    check.template operator()<hip_executor_t>(hip);
}

/** Opens @p devices of the stand-in @p api , over @p streams unless empty, as
 *  @c uform_executor_for_vram does but without decoders. */
template <typename executor_type_, typename api_type_>
static uform_executor_t open_stand_in_executor(api_type_& api, std::span<int const> devices,
                                               std::span<void* const> streams = {}) {
    std::size_t no_limit = 0;
    auto [spawned, status] = executor_type_::spawn(api, devices, streams, gpu_runtime(), no_limit);
    expect_true(status.succeeded(), "the stand-in opens its streams");
    auto executor = allocate_unique<uform_executor_handle_t>(st::default_allocator_t {});
    executor->device.template emplace<executor_type_>(std::move(spawned));
    return executor.release();
}

/** Makes an arena of @p executor in @p residency and puts 64 bytes in it, as a call does. */
static uform_arena_t fill_arena(uform_executor_t executor, uform_residency_t residency) {
    uform_arena_t arena = nullptr;
    uform_outcome_t outcome {};
    uform_arena_init_t init {&arena, executor, residency, &outcome};
    uform_arena_init(&init);
    expect_true(outcome.status == uform_status_success_k && reserve_arena(*arena, arena_footprint(64)).succeeded() &&
                    allocate_values<std::byte>(arena->memory, 64),
                "the outputs land");
    return arena;
}

/** Closes @p executor , answering what its outcome holds on return. */
static uform_status_t close_executor(uform_executor_t executor) {
    uform_outcome_t outcome {.status = uform_status_deferred_k};
    uform_executor_close_t closing {.executor = executor, .outcome = &outcome};
    uform_executor_close(&closing);
    return outcome.status;
}

/** Closes @p arena , answering what its outcome holds on return. */
static uform_status_t close_arena(uform_arena_t arena) {
    uform_outcome_t outcome {.status = uform_status_deferred_k};
    uform_arena_close_t closing {.arena = arena, .outcome = &outcome};
    uform_arena_close(&closing);
    return outcome.status;
}

/** An arena of a GPU executor refuses a second reservation between two rewinds, as growing under
 *  live outputs would free pages a stream still reads, and its close reports a refused free. */
static case_result_t test_gpu_arena_reserved_once() {
    check_on_stand_ins([]<typename executor_type_>(auto& api) {
        int const devices[] {0};
        uform_executor_t const executor = open_stand_in_executor<executor_type_>(api, devices);
        uform_arena_t const arena = fill_arena(executor, uform_residency_ram_k);
        expect_true(reserve_arena(*arena, 64) == status_code_t::internal_k, "a second reservation is refused");
        stand_in.refusing_frees = true;
        expect_true(close_arena(arena) == uform_status_device_k, "a refused free reaches the close");
        uform_arena_free(arena), uform_executor_free(executor);
    });
    return {};
}

/** Pages of the first memory domain that the driver of @p allocator refuses to unpin stay mapped,
 *  and are freed once it lets go of them. */
template <typename allocator_type_>
static void check_refused_unpin_keeps_pages(allocator_type_ allocator, status_t const& refused) noexcept {
    stand_in = {};
    std::byte* const page = allocator.allocate(4096);
    if (!expect_true(page != nullptr, "the pages pin")) return;
    stand_in.refusing_frees = true;
    allocator.deallocate(page, 4096);
    expect_true(refused == status_code_t::device_k && stand_in.chunks == 1, "the refusal is reported");
    page[0] = std::byte {1};
    stand_in.refusing_frees = false;
    allocator.deallocate(page, 4096);
    expect_true(stand_in.unpins == 1 && !stand_in.chunks, "the pages unpin once the driver allows it");
}

static case_result_t test_refused_unpin_keeps_pages() {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    status_t cuda_refused, hip_refused;
    expect_true(cuda.retain_device(0) == cuda_success_k, "the device opens");
    check_refused_unpin_keeps_pages(cuda_allocators_t::pinned_allocator<> {&cuda, 0, &cuda_refused, 0}, cuda_refused);
    check_refused_unpin_keeps_pages(hip_pinned_allocator<> {&hip, 0, &hip_refused, 0}, hip_refused);
    return {};
}

/** A caller's stream is idle and theirs once the executor over it closed, so they may destroy it
 *  while an arena is open, which is then freed through no stream. */
static case_result_t test_adopted_streams_stay_the_callers() {
    check_on_stand_ins([]<typename executor_type_>(auto& api) {
        int const devices[] {2};
        stand_in_stream_t callers_stream {devices[0]};
        void* const streams[] {&callers_stream};
        uform_executor_t const executor = open_stand_in_executor<executor_type_>(api, devices, streams);
        uform_arena_t const arena = fill_arena(executor, uform_residency_vram_k);
        auto& stream = std::get<executor_type_>(executor->device).stream(0);
        expect_true(stream.bind().succeeded() && stream.memory.reserve(stream, 64).succeeded(),
                    "the scratch grows on the caller's stream");
        expect_true(close_executor(executor) == uform_status_success_k, "the streams drain");
        expect_true(!stand_in.undrained && !stand_in.destroyed, "the scratch's free is waited for");
        expect_true(stand_in.device_chunks == 1 && !stand_in.frees, "the arena stays");
        callers_stream.destroyed = true;
        expect_true(close_arena(arena) == uform_status_success_k && stand_in.frees == 1, "one plain free");
        uform_arena_free(arena), uform_executor_free(executor);
        expect_true(!stand_in.misnamed && !stand_in.destroyed && !stand_in.device_chunks,
                    "nothing names the stream again");
    });
    return {};
}

/** Refuses every request, as a full heap does. */
template <typename value_type_>
struct refusing_allocator {
    using value_type = value_type_;
    value_type_* allocate(std::size_t) noexcept { return nullptr; }
    void deallocate(value_type_*, std::size_t) noexcept {}
};

/** A stream whose record found no room, or no event, is destroyed once where the executor opened it
 *  and left alone where the caller did. */
static case_result_t test_refused_records_let_go_of_streams() {
    check_on_stand_ins([]<typename executor_type_>(auto& api) {
        using record_t = typename executor_type_::stream_t;
        using opened_t = std::conditional_t<std::is_same_v<executor_type_, cuda_executor_t>, cuda_opened_stream_t,
                                            hip_opened_stream_t>;
        stand_in.current_context = 1;
        {
            auto [owned, status] = opened_t::open(api);
            expect_true(!allocate_unique<record_t>(refusing_allocator<record_t> {}, std::size_t {0}, std::move(owned)),
                        "the record finds no room");
        }
        expect_true(stand_in.destroyed == 1, "the refused record's stream is destroyed once");

        if constexpr (std::is_same_v<executor_type_, cuda_executor_t>)
            api.event_create = [](cuda_event_handle_t*, unsigned) noexcept { return cuda_error_not_initialized_k; };
        else
            api.event_create_with_flags = [](hip_event_handle_t*, unsigned) noexcept {
                return hip_error_not_initialized_k;
            };
        std::size_t no_limit = 0;
        int const devices[] {0};
        stand_in_stream_t callers_stream;
        void* const streams[] {&callers_stream};
        for (std::span<void* const> const named : {std::span<void* const> {}, std::span<void* const> {streams}})
            expect_true(executor_type_::spawn(api, devices, named, gpu_runtime(), no_limit).status_.failed(),
                        "a stream without an event is refused");
        expect_true(stand_in.opened == 2 && stand_in.destroyed == 2 && !callers_stream.destroyed,
                    "only opened streams go");
    });
    return {};
}

/** Which of an executor and the arenas it made closes first. */
enum class closing_order_t { executor_k, arenas_k };

/** Two devices fill the arenas of an executor, and the second refuses some of its waits. The
 *  arenas' memory goes back once where the wait that decides saw both finish, and never otherwise.
 *  A close decides for good, as nothing can ask the streams after it, whatever they would say. */
static case_result_t test_arenas_outlive_failed_drains() {
    static constexpr std::size_t never_k = (std::numeric_limits<std::size_t>::max)();
    struct drain_t {
        std::size_t refusing, answering;
        closing_order_t first;
        std::size_t freed;
    };
    static constexpr drain_t drains_k[] = {
        {0, 0, closing_order_t::executor_k, 1},       //
        {0, 1, closing_order_t::executor_k, 0},       //
        {0, never_k, closing_order_t::executor_k, 0}, //
        {1, never_k, closing_order_t::executor_k, 1}, //
        {0, 0, closing_order_t::arenas_k, 1},         //
        {0, never_k, closing_order_t::arenas_k, 0},   //
    };
    check_on_stand_ins([]<typename executor_type_>(auto& api) {
        for (drain_t const& drain : drains_k) {
            stand_in = {};
            stand_in.refusing[1] = drain.refusing, stand_in.answering[1] = drain.answering;
            int const devices[] {0, 1};
            uform_executor_t const executor = open_stand_in_executor<executor_type_>(api, devices);
            uform_arena_t const arenas[] {fill_arena(executor, uform_residency_ram_k),
                                          fill_arena(executor, uform_residency_vram_k)};
            uform_status_t const answered = drain.freed ? uform_status_success_k : uform_status_device_k;
            if (drain.first == closing_order_t::executor_k) {
                expect_true(close_executor(executor) == answered, "waits {} to {} refused", drain.refusing,
                            drain.answering);
                expect_true(close_executor(executor) == uform_status_success_k, "a second close finds nothing left");
            }
            for (uform_arena_t const arena : arenas)
                expect_true(close_arena(arena) == answered, "waits {} to {} refused", drain.refusing, drain.answering);
            expect_true(stand_in.waits[0] && stand_in.waits[1], "both devices are waited for");
            expect_true(finished(*executor) == (drain.freed != 0), "a trainer is told what the arenas were");
            for (uform_arena_t const arena : arenas) uform_arena_free(arena);
            uform_executor_free(executor);
            expect_true(stand_in.unpins == drain.freed && stand_in.frees == drain.freed, "{} unpins and {} frees",
                        stand_in.unpins, stand_in.frees);
            expect_true(stand_in.chunks == 1 - drain.freed && stand_in.device_chunks == 1 - drain.freed,
                        "a failed device keeps both");
        }
    });
    return {};
}

/** A close finding another one draining the streams returns only once they are gone. */
static case_result_t test_racing_closes_return_after_the_release() {
    if (!(fu::comptime_capabilities() & fu::capability_os_threads_k)) return case_result_t::skipped("needs threads");
    check_on_stand_ins([]<typename executor_type_>(auto& api) {
        int const devices[] {0};
        uform_executor_t const executor = open_stand_in_executor<executor_type_>(api, devices);
        std::barrier<> draining {2};
        stand_in.barrier = &draining;
        u32_t started_closes = 0, returned_closes = 0;
        fu::standard_atomic_ref<u32_t> const started {started_closes}, returned {returned_closes};
        std::size_t destroyed[2] {};
        auto const close = [&](std::size_t closer) {
            started.fetch_add(1, std::memory_order_acq_rel);
            expect_true(close_executor(executor) == uform_status_success_k, "both closes succeed");
            destroyed[closer] = stand_in.destroyed;
            returned.fetch_add(1, std::memory_order_acq_rel);
        };
        std::thread first {close, 0};
        draining.arrive_and_wait();
        std::thread second {close, 1};
        while (started.load(std::memory_order_acquire) != 2) std::this_thread::yield();
        // Turns enough for a close that waits for nothing to return
        for (std::size_t turn = 0; turn != 10000 && !returned.load(std::memory_order_acquire); ++turn)
            std::this_thread::yield();
        expect_true(!returned.load(std::memory_order_acquire), "neither close returns before the drain");
        draining.arrive_and_wait();
        first.join(), second.join();
        expect_true(destroyed[0] == 1 && destroyed[1] == 1, "both closes return after the one release");
        uform_executor_free(executor);
        expect_true(stand_in.destroyed == 1 && !stand_in.misnamed, "the free finds nothing left");
    });
    return {};
}

/** Reports its progress once, as the load of one model does. */
static prepared_call_t report_progress(uform_model_load_ram_t& call) noexcept {
    call.progress.callback(1, 1, call.progress.state);
    return {{uform_status_success_k, nullptr}};
}

/** A progress handler frees another arena of its executor while a second thread closes it, which
 *  waits for the handler's call, so the handler must not wait for the close. */
static case_result_t test_handler_frees_an_arena_under_a_close() {
    if (!(fu::comptime_capabilities() & fu::capability_os_threads_k)) return case_result_t::skipped("needs threads");
    check_on_stand_ins([]<typename executor_type_>(auto& api) {
        struct handler_t {
            uform_executor_t executor = nullptr;
            uform_arena_t arena = nullptr;
            std::thread closer;
        } handler;
        int const devices[] {0};
        handler.executor = open_stand_in_executor<executor_type_>(api, devices);
        handler.arena = fill_arena(handler.executor, uform_residency_vram_k);
        uform_outcome_t outcome {};
        uform_model_t model = nullptr;
        uform_model_load_ram_t load {.model = &model, .executor = handler.executor, .outcome = &outcome};
        load.progress.state = &handler;
        load.progress.callback = [](std::size_t, std::size_t, void* state) -> uform_continuation_t {
            handler_t& handler = *static_cast<handler_t*>(state);
            handler.closer = std::thread {close_executor, handler.executor};
            while (!closed(handler.executor->lifetime)) std::this_thread::yield();
            expect_true(close_arena(handler.arena) == uform_status_success_k && stand_in.frees == 1,
                        "the handler frees the arena");
            return uform_continue_k;
        };
        route<&report_progress>(&load);
        handler.closer.join();
        expect_true(outcome.status == uform_status_success_k && stand_in.destroyed == 1, "the close follows the call");
        uform_arena_free(handler.arena), uform_executor_free(handler.executor);
    });
    return {};
}

/** Outputs held before their executor's close still name the GPU after it, and stay allocated until
 *  they are released. */
static case_result_t test_held_outputs_outlive_their_executor() {
    check_on_stand_ins([]<typename executor_type_>(auto& api) {
        int const devices[] {1};
        uform_executor_t const executor = open_stand_in_executor<executor_type_>(api, devices);
        uform_arena_t const arena = fill_arena(executor, uform_residency_vram_k);
        uform_outcome_t held {};
        uform_arena_hold_outputs_t hold {.arena = arena, .outcome = &held};
        uform_arena_hold_outputs(&hold);
        expect_true(held.status == uform_status_success_k, "the outputs are held");
        expect_true(close_executor(executor) == uform_status_success_k, "the executor closes under them");
        std::int32_t device_type = 0;
        std::int64_t device_id = -1;
        uform_arena_device(arena, &device_type, &device_id);
        bool const nvidia = std::is_same_v<executor_type_, cuda_executor_t>;
        expect_true(device_type == (nvidia ? ARROW_DEVICE_CUDA : ARROW_DEVICE_ROCM) && device_id == devices[0],
                    "the arena names device {} of type {}", device_id, device_type);
        expect_true(close_arena(arena) == uform_status_contended_k && !stand_in.frees, "the hold keeps it open");
        uform_arena_release_outputs(arena);
        expect_true(close_arena(arena) == uform_status_success_k && stand_in.frees == 1, "then it goes");
        uform_arena_free(arena), uform_executor_free(executor);
    });
    return {};
}

/** An encode on an NVIDIA GPU refuses memory it cannot write: host pages, and an AMD GPU's arena,
 *  its executor closed or not. */
static case_result_t test_gpu_encode_refuses_unwritable_arenas() {
    if constexpr (!gpu_vendor_compiled(nk_cap_cuda_k)) return case_result_t::skipped("needs a CUDA build");
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    stand_in = {};
    int const devices[] {0};
    uform_executor_t const executor = open_stand_in_executor<cuda_executor_t>(cuda, devices);
    uform_executor_t const foreign = open_stand_in_executor<hip_executor_t>(hip, devices);
    uform_arena_t const arenas[] {fill_arena(nullptr, uform_residency_ram_k),
                                  fill_arena(foreign, uform_residency_vram_k)};
    uform_model_handle_t model;
    model.tables = static_cast<encoder_verbs<vendored_residency_t::vram_nvidia_k> const*>(nullptr);
    std::size_t const offsets[] {0, 1};
    uform_outcome_t outcome {};
    uform_rows_view_t embeddings {};
    uform_text_encode_t call {.model = &model,
                              .executor = executor,
                              .outcome = &outcome,
                              .count = 1,
                              .texts = {"a", offsets, uform_dtype_u8_k},
                              .embeddings = &embeddings,
                              .outputs_dtype = uform_dtype_f32_k};
    for (bool const closed : {false, true}) {
        if (closed) expect_true(close_executor(foreign) == uform_status_success_k, "the AMD executor closes");
        for (uform_arena_t const arena : arenas) {
            call.arena = arena;
            uform_text_encode(&call);
            expect_true(outcome.status == uform_status_device_k &&
                            sz::string_view_t {outcome.message} == "The GPU cannot write the arena's memory",
                        "refused as: {}", outcome.message ? outcome.message : "nothing");
            expect_true(!uform_arena_generation(arena), "the refused call keeps the arena's outputs");
        }
    }
    for (uform_arena_t const arena : arenas) uform_arena_free(arena);
    uform_executor_free(foreign), uform_executor_free(executor);
    return {};
}

/** A step that reported its stats before its embeddings failed to land. */
static prepared_call_t fail_after_stats(uform_trainer_step_t& step) noexcept {
    step.stats->step = 7;
    return {{uform_status_out_of_memory_k, "Failed to allocate the embeddings"}};
}

/** The router clears what a body wrote before it failed, so no output of a failed call reads as
 *  landed. */
static case_result_t test_failed_step_leaves_no_stats() {
    uform_outcome_t outcome {};
    uform_trainer_step_stats_t stats {};
    uform_trainer_step_t step {};
    step.outcome = &outcome, step.stats = &stats;
    route<&fail_after_stats>(&step);
    expect_true(outcome.status == uform_status_out_of_memory_k, "the body's failure reaches the caller");
    expect_true(stats.step == 0, "the stats of a failed step read zero");
    return {};
}

#if UFORM_WITH_CODECS

/** Eight 32×32 H.264 pictures as raw Annex-B, four of them bidirectional and referenced by none. */
static constexpr u8_t reordered_clip_k[] = {
    0x00, 0x00, 0x00, 0x01, 0x67, 0x4D, 0x40, 0x0A, 0xE8, 0x84, 0xB6, 0x02, 0x20, 0x00, 0x00, 0x03, 0x00, 0x20, 0x00,
    0x00, 0x03, 0x02, 0x81, 0xE2, 0x44, 0xA2, 0x40, 0x00, 0x00, 0x00, 0x01, 0x68, 0xEB, 0xE0, 0x49, 0x2C, 0x80, 0x00,
    0x00, 0x01, 0x65, 0x88, 0x84, 0x01, 0xFF, 0x35, 0xC7, 0x80, 0xA8, 0x73, 0x60, 0x60, 0x34, 0xC7, 0x60, 0x7A, 0xC9,
    0x71, 0x8C, 0x3F, 0xC8, 0xF2, 0xF1, 0x1D, 0x53, 0x40, 0x28, 0x0B, 0x81, 0x15, 0x32, 0x57, 0xD0, 0xAD, 0x74, 0x4D,
    0x93, 0xE9, 0xE2, 0xD0, 0x60, 0xC5, 0xC9, 0x03, 0xB5, 0xAE, 0xB2, 0xFA, 0xA1, 0x77, 0xEA, 0xB4, 0xFB, 0xCC, 0x63,
    0x17, 0x70, 0x25, 0xCA, 0x6E, 0x45, 0x62, 0x94, 0x85, 0x39, 0xDE, 0x05, 0xA4, 0x62, 0xC2, 0x84, 0xAF, 0xB9, 0xAE,
    0xB1, 0xBD, 0x42, 0xB1, 0x50, 0x08, 0x60, 0xC1, 0xB6, 0x4F, 0xF5, 0x12, 0xE7, 0x7D, 0x42, 0x0F, 0x14, 0x84, 0x4F,
    0x79, 0x88, 0x52, 0x28, 0x1F, 0x06, 0xF7, 0x85, 0x16, 0x91, 0x5C, 0xBF, 0x6C, 0x3D, 0x4A, 0x1E, 0xCA, 0x73, 0x2F,
    0x26, 0x04, 0xAB, 0x90, 0x06, 0x6E, 0xCA, 0x12, 0xF1, 0x4C, 0x2C, 0x5D, 0x7A, 0x3F, 0x04, 0xAD, 0x7E, 0xC6, 0x0B,
    0x7F, 0xFE, 0xDA, 0xB9, 0xF7, 0x14, 0xFF, 0x5F, 0x0F, 0x6E, 0xDC, 0x7C, 0xB7, 0x64, 0xBE, 0x2B, 0x9C, 0xE5, 0xFE,
    0xAA, 0x2B, 0xD0, 0x44, 0x2D, 0xB5, 0x7F, 0x8B, 0xBC, 0x11, 0x26, 0xFA, 0x51, 0xD0, 0xD3, 0x74, 0x35, 0x58, 0x74,
    0xE2, 0xA6, 0xCA, 0x7B, 0x19, 0xF4, 0xE2, 0x6E, 0x5B, 0x60, 0x78, 0x1F, 0xF5, 0x31, 0x9D, 0x3A, 0x43, 0x01, 0x4D,
    0x83, 0x27, 0xD9, 0x85, 0x00, 0x00, 0x00, 0x01, 0x41, 0x9A, 0x26, 0xD8, 0xFF, 0xEC, 0x0C, 0x23, 0xBD, 0x0B, 0xB0,
    0x2D, 0xD7, 0x75, 0xD6, 0x1C, 0x99, 0x13, 0x7A, 0xE8, 0xCF, 0xFB, 0x09, 0xE2, 0x85, 0x79, 0x00, 0x00, 0x00, 0x01,
    0x01, 0x9E, 0x42, 0xF2, 0x4F, 0xFB, 0x69, 0x41, 0x00, 0x00, 0x00, 0x01, 0x01, 0x9E, 0x44, 0xF2, 0x4F, 0xFE, 0xEE,
    0xE8, 0x90, 0xE4, 0xF4, 0xAC, 0x0C, 0xFE, 0xF0, 0x35, 0xC4, 0x56, 0xF0, 0x00, 0x00, 0x00, 0x01, 0x41, 0x9A, 0x4C,
    0x78, 0x43, 0x26, 0x53, 0x0F, 0xFF, 0xEB, 0x26, 0xD3, 0xB4, 0xD8, 0xCB, 0x4F, 0x2D, 0x91, 0x00, 0x00, 0x00, 0x01,
    0x01, 0x9E, 0x68, 0xD4, 0x93, 0xFF, 0xDC, 0x81, 0x00, 0x00, 0x00, 0x01, 0x01, 0x9E, 0x6A, 0xD4, 0x93, 0xFF, 0xDC,
    0x81, 0x00, 0x00, 0x00, 0x01, 0x41, 0x9A, 0x6E, 0x93, 0xC2, 0x1E, 0x4C, 0xA6, 0x07, 0xFF, 0xEB, 0x18, 0x48, 0x97};

/** A clip whose container ranks its pictures wrongly decodes to the frames a decode that skips
 *  nothing samples, as does one it ranks rightly. */
static case_result_t test_broken_display_order_decodes_in_full() {
    static constexpr u64_t offsets_k[] = {0, 232, 262, 274, 297, 319, 331, 343, 361};
    static constexpr u32_t displayed_k[] = {0, 3, 1, 2, 6, 4, 5, 7}, decoded_k[] = {0, 1, 2, 3, 4, 5, 6, 7};
    static constexpr u32_t repeated_k[] = {1, 3, 1, 2, 6, 4, 5, 7}, outside_k[] = {0, 3, 1, 2, 6, 4, 5, 1u << 30};
    auto [clip, demux_status] = media::demux_video(std::as_bytes(std::span {reordered_clip_k}));
    if (!expect_true(demux_status && !st::failed(clip.packet_offsets.resize(std::size(offsets_k))),
                     "the clip should allocate"))
        return {};
    clip.frames = 8;
    std::copy(std::begin(offsets_k), std::end(offsets_k), clip.packet_offsets.data());
    video_batch_shape_t const shape {.patch_side = 16, .tube_frames = 2};
    using cells_t = std::array<pixel_t, 2 * 4 * 2 * 16 * 16 * 3>;
    auto const decode = [&](std::span<u32_t const> order, cells_t& cells) {
        if (st::failed(clip.display_order.resize(order.size())))
            return expected_t::fail(status_code_t::out_of_memory_k, "The order should allocate");
        std::copy(order.begin(), order.end(), clip.display_order.data());
        return media::decode_video_frames(clip, {2, 2, 2}, shape, {cells.data(), {2, 4, 2, 16, 16, 3}});
    };
    static cells_t full, ranked, broken;
    expected_t const decoded = decode({}, full);
    if (decoded.status_ == status_code_t::unsupported_k) return case_result_t::skipped("needs FFmpeg 8");
    if (!expect_true(decoded, "the clip decodes: {}", decoded.description_)) return {};
    expect_true(decode(displayed_k, ranked) && ranked == full, "a right order samples the full decode's frames");
    std::span<u32_t const> const broken_orders[] {decoded_k, repeated_k, outside_k, std::span {displayed_k}.first(3)};
    for (std::span<u32_t const> const order : broken_orders)
        expect_true(decode(order, broken) && broken == full, "a wrong order samples the full decode's frames");
    ++clip.packet_offsets.back();
    expect_true(decode({}, broken).status_ == status_code_t::invalid_argument_k, "a packet past the stream is refused");
    return {};
}

#endif

/** Reads the Float32 values at @p path into @p values , as many as fit, answering how many the
 *  file holds, none when it is missing. */
static std::size_t read_floats(char const* path, std::span<float> values) {
    std::FILE* file = std::fopen(path, "rb");
    if (!file) return 0;
    std::size_t count = 0;
    for (float value; std::fread(&value, sizeof(value), 1, file) == 1; ++count)
        if (count < values.size()) values[count] = value;
    std::fclose(file);
    return count;
}

/** Compares the serial floor's BFloat16 @p reference with the Rust crate's dumps at @p states_path
 *  and @p embeddings_path , which skips without them. */
static case_result_t test_rust_parity(char const* states_path, char const* embeddings_path, encoded_t const& reference,
                                      std::size_t hidden) {
    if (states_path == nullptr || embeddings_path == nullptr)
        return case_result_t::skipped("needs the states and embeddings dumps, through --states and --embeddings");
    if (!precision_compiled(uform_dtype_bf16_k)) return case_result_t::skipped(left_out_k);
    encoded_t rust;
    rust.states.resize(reference.states.size()), rust.embeddings.resize(reference.embeddings.size());
    std::size_t const states_count = read_floats(states_path, rust.states);
    std::size_t const embeddings_count = read_floats(embeddings_path, rust.embeddings);
    if (!expect_true(states_count == reference.states.size() && embeddings_count == reference.embeddings.size(),
                     "rust dumps hold {} and {} floats, expected {} and {}", states_count, embeddings_count,
                     reference.states.size(), reference.embeddings.size()))
        return {};
    check_agreement("the Rust crate", rust, reference, hidden, 5e-2);
    return {};
}

/** Checks every token vector of the serial floor's @p reference has unit length at
 *  the BFloat16 floor. */
static case_result_t test_token_vectors_unit_length(encoded_t const& reference, std::size_t width) {
    if (!precision_compiled(uform_dtype_bf16_k)) return case_result_t::skipped(left_out_k);
    if (reference.token_vectors.empty()) return case_result_t::skipped("needs a checkpoint with a token head");
    f32r2_view_t const vectors {reference.token_vectors.data(), reference.token_vectors.size() / width, width};
    double worst = 0;
    for (std::size_t row = 0; row != vectors.extent(0); ++row) {
        double squares = 0;
        for (std::size_t column = 0; column != width; ++column)
            squares += double(vectors[row, column]) * vectors[row, column];
        worst = std::fmax(worst, std::fabs(std::sqrt(squares) - 1));
    }
    expect_true(worst < 1e-2, "token vectors have unit length: worst deviation {:.4e}", worst);
    return {};
}

/** Encodes through @p encode_on_floor a copy of @p checkpoint , saved to @p path , whose token head
 *  has zero rows appended up to a width past @p blocks_widest , the columns of the blocks' widest
 *  buffer, and compares with the narrow head's @p reference : the same vectors with zeros behind
 *  them, and nothing else moved. */
template <typename encode_type_>
static case_result_t test_token_head_wider_than_blocks(checkpoint_to_load_t const& checkpoint, std::string const& path,
                                                       uform_dtype_t quantization, std::size_t blocks_widest,
                                                       encoded_t const& reference,
                                                       encode_type_ const& encode_on_floor) {
    if constexpr (UFORM_OS_WASI_) return case_result_t::skipped("needs durable saves, which WASI refuses");
    if (!precision_compiled(quantization)) return case_result_t::skipped(left_out_k);
    sz::string_view_t const widened {"model.token_head.projection"};
    bf16r2_view_t const head = checkpoint[widened];
    if (head.empty()) return case_result_t::skipped("needs a checkpoint with a token head");
    std::size_t const narrow = head.extent(0), hidden = head.extent(1);
    std::size_t const columns = fu::max_of(narrow, blocks_widest) + 16;
    std::vector<nk_bf16_t> wide_head(columns * hidden);
    std::copy_n(head.data(), narrow * hidden, wide_head.data());

    checkpoint_to_save_t saved;
    for (checkpoint_metadata_t const& pair : checkpoint.metadata())
        expect_true(saved.metadata(pair.key.view(), pair.value.view()), "metadata {}", pair.key.view());
    for (checkpoint_entry_t const& entry : checkpoint.entries()) {
        if (entry.dtype != checkpoint_dtype_t::bf16_k) continue; // the choices' temperatures, which no encode reads
        sz::string_view_t const name = entry.name.view();
        bf16r2_view_t const tensor = name == widened ? bf16r2_view_t {wide_head.data(), columns, hidden}
                                                     : checkpoint[name];
        expect_true(saved.insert(name, tensor), "insert {}", name);
    }
    expected_t const written = saved.save(sz::string_view_t {path});
    if (!expect_true(written, "save: {}", written.description_)) return {};
    auto [wide, load_status] = checkpoint_to_load_t::make(sz::string_view_t {path});
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    if (!expect_true(load_status, "load: {}", load_status.description_)) return {};
    auto [geometry, read_status] = geometry_t::from(wide);
    if (!expect_true(read_status, "geometry: {}", read_status.description_)) return {};

    encoded_t encoded, expected = reference;
    case_result_t const result = encode_on_floor(wide, geometry, quantization, encoded);
    if (encoded.states.empty()) return result;
    std::size_t const rows = reference.token_vectors.size() / narrow;
    expected.token_vectors.assign(rows * columns, 0.0f);
    for (std::size_t row = 0; row != rows; ++row)
        std::copy_n(reference.token_vectors.data() + row * narrow, narrow,
                    expected.token_vectors.data() + row * columns);
    if (!expect_true(encoded.token_vectors.size() == expected.token_vectors.size(), "every token has a wide vector"))
        return {};
    check_agreement("the wide token head's", encoded, expected, hidden, 1e-2);
    expect_true(encoded.embeddings == reference.embeddings, "the embeddings keep every bit under a wide token head");
    return {};
}

/** The checkup @c uform_eval runs without a task keeps every invariant on the checkpoint at
 *  @p path , loaded through the C interface onto the calling thread in each compiled dtype the
 *  machine's class has kits for. Where @p expected_cpu_class is named, some loaded precision
 *  must pick it, so an emulated core that falls to a lower class fails; a class may advance in
 *  one precision only, as Diamond Rapids does in E4M3. */
static case_result_t test_checkup(char const* path, char const* expected_cpu_class) {
    bool checked = false, matched = false;
    char const* refused = nullptr;
    char const* picked = "none";
    for (uform_dtype_t const quantization : {uform_dtype_bf16_k, uform_dtype_e4m3_k}) {
        if (!precision_compiled(quantization)) continue;
        char const* const name = uform_dtype_name(quantization);
        uform_outcome_t outcome {};
        tools::checkup_model_t host;
        uform_model_load_ram_t load {.model = &host.model,
                                     .outcome = &outcome,
                                     .path = {reinterpret_cast<std::uint8_t const*>(path), std::strlen(path)},
                                     .quantization = quantization};
        uform_model_load_ram(&load);
        if (outcome.status == uform_status_unsupported_k) {
            refused = outcome.message; // the refusal itself is test_class_parity's to check
            continue;
        }
        checked = true;
        if (expected_cpu_class && outcome.status == uform_status_success_k) {
            uform_outcome_t described {};
            uform_model_description_t description {};
            uform_model_describe_t describe {.model = host.model, .outcome = &described, .description = &description};
            uform_model_describe(&describe);
            if (expect_true(described.status == uform_status_success_k, "describe {}: {}", name, described.message)) {
                picked = uform_cpu_class_name(description.cpu_class);
                matched = matched || std::strcmp(picked, expected_cpu_class) == 0;
            }
        }
        uform_arena_init_t init {.arena = &host.arena, .outcome = &outcome};
        if (outcome.status == uform_status_success_k) uform_arena_init(&init);
        if (expect_true(outcome.status == uform_status_success_k, "load {}: {}", name, outcome.message))
            expect_true(tools::checkup(host, nullptr, 16, {}), "the checkup keeps every invariant in {}", name);
        uform_arena_free(host.arena);
        uform_model_free(host.model);
    }
    if (expected_cpu_class) expect_true(matched, "CPU class: expected {}, got {}", expected_cpu_class, picked);
    return checked || expected_cpu_class ? case_result_t {} : case_result_t::skipped(refused ? refused : left_out_k);
}

/** Saves every tensor and metadata pair of @p checkpoint to @p path twice, the second save
 *  replacing the first, and reads them back byte for byte with no @c .tmp sibling left behind.
 *  Float32 entries go first, as the payload packs them ahead of the BFloat16 ones. */
static void test_checkpoint_round_trip(checkpoint_to_load_t const& checkpoint, std::string const& path) {
    checkpoint_to_save_t saved;
    for (checkpoint_metadata_t const& pair : checkpoint.metadata())
        expect_true(saved.metadata(pair.key.view(), pair.value.view()), "metadata {}", pair.key.view());
    for (checkpoint_dtype_t const dtype : {checkpoint_dtype_t::f32_k, checkpoint_dtype_t::bf16_k})
        for (checkpoint_entry_t const& entry : checkpoint.entries()) {
            if (entry.dtype != dtype) continue;
            sz::string_view_t const name = entry.name.view();
            expected_t inserted = dtype == checkpoint_dtype_t::f32_k ? saved.insert(name, checkpoint.float32(name))
                                                                     : saved.insert(name, checkpoint[name]);
            expect_true(inserted, "insert {}: {}", name, inserted.description_);
        }
    if constexpr (UFORM_OS_WASI_) {
        expected_t const refused = saved.save(sz::string_view_t {path});
        expect_true(!refused && refused.status_ == status_code_t::unsupported_k,
                    "WASI refuses durable replacement without directory sync");
        expect_true(!std::filesystem::exists(path + ".tmp"), "{}.tmp must not be created on refusal", path);
        expect_true(!std::filesystem::exists(path), "{} must not be created on refusal", path);
        return;
    }
    for (std::size_t round = 0; round != 2; ++round) {
        expected_t written = saved.save(sz::string_view_t {path});
        expect_true(written, "save {}: {}", round, written.description_);
    }
    expect_true(!std::filesystem::exists(path + ".tmp"), "{}.tmp outlived the save", path);

    auto [checkpoint_loaded, status] = checkpoint_to_load_t::make(sz::string_view_t {path});
    if (expect_true(status, "load: {}", status.description_)) {
        expect_equal(checkpoint_loaded.size(), checkpoint.size(), "tensors");
        expect_equal(checkpoint_loaded.metadata().size(), checkpoint.metadata().size(), "metadata pairs");
        for (checkpoint_entry_t const& entry : checkpoint.entries()) {
            sz::string_view_t const name = entry.name.view();
            auto const [original, read_status] = entry.dtype == checkpoint_dtype_t::f32_k
                                                     ? nk::as_bytes(checkpoint.float32(name)).values()
                                                     : nk::as_bytes(checkpoint[name]).values();
            auto const [reread, reread_status] = entry.dtype == checkpoint_dtype_t::f32_k
                                                     ? nk::as_bytes(checkpoint_loaded.float32(name)).values()
                                                     : nk::as_bytes(checkpoint_loaded[name]).values();
            expect_true(nk::succeeded(read_status) && nk::succeeded(reread_status) &&
                            std::equal(original.begin(), original.end(), reread.begin(), reread.end()),
                        "{} differs", name);
        }
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

/** Rejects safetensors headers whose shape axes or data offsets are negative, non-integer or
 *  missing, or whose row stride overflows, including tensors that hold no bytes. */
static void test_checkpoint_rejects_malformed_headers() {
    for (std::string_view const json : {
             std::string_view {R"({"t":{"dtype":"BF16","shape":[-1,0],"data_offsets":[0,0]}})"},
             std::string_view {R"({"t":{"dtype":"BF16","shape":[0,1],"data_offsets":[0]}})"},
             std::string_view {R"({"t":{"dtype":"BF16","shape":[0,1],"data_offsets":[0,"0"]}})"},
             std::string_view {R"({"t":{"dtype":"BF16","shape":[9223372036854775808,0],"data_offsets":[0,0]}})"},
             std::string_view {R"({"t":{"dtype":"BF16","shape":[0,4611686018427387904],"data_offsets":[0,0]}})"},
         }) {
        std::array<b8_t, 128> image {};
        u64_t const header_length = json.size();
        std::memcpy(image.data(), &header_length, sizeof(header_length));
        std::memcpy(image.data() + sizeof(header_length), json.data(), json.size());
        auto [loaded, status] = checkpoint_to_load_t::view(std::span {image}.first(sizeof(u64_t) + json.size()));
        expect_true(!status && status.status_ == status_code_t::invalid_argument_k, "{} must be rejected", json);
    }
}

/** Rejects null data, overflowing tensor shapes before copying, and oversized reservations. */
static void test_checkpoint_bounds() {
    checkpoint_to_save_t saved;
    constexpr std::size_t half_bits_k = sizeof(std::size_t) * 4;
    constexpr std::size_t huge_rows_k = std::size_t {1} << half_bits_k;
    constexpr std::size_t huge_cols_k = std::size_t {1} << (half_bits_k - 1);

    nk_bf16_t const one_bf16 {};
    nk::tensor_view<nk_bf16_t, 2> const null_bf16 {nullptr, 1, 1};
    expected_t const null_status = saved.insert("null_bf16", null_bf16);
    expect_true(!null_status && null_status.status_ == status_code_t::invalid_argument_k,
                "null tensor pointer rejected");

    std::array<nk_bf16_t, 4> const strided_backing {};
    nk::tensor_view<nk_bf16_t, 2> const strided_bf16 {
        strided_backing.data(),
        std::array<std::size_t, 2> {1, 2},
        std::array<std::ptrdiff_t, 2> {static_cast<std::ptrdiff_t>(4 * sizeof(nk_bf16_t)),
                                       static_cast<std::ptrdiff_t>(2 * sizeof(nk_bf16_t))},
    };
    expected_t const strided_status = saved.insert("strided_bf16", strided_bf16);
    expect_true(!strided_status && strided_status.status_ == status_code_t::unsupported_k,
                "strided last-axis bf16 view rejected");

    nk::tensor_view<nk_bf16_t, 2> const overflow_bf16 {&one_bf16, huge_rows_k, huge_cols_k};
    expected_t const bf16_status = saved.insert("overflow_bf16", overflow_bf16);
    expect_true(!bf16_status && bf16_status.status_ == status_code_t::out_of_memory_k,
                "overflowing bf16 shape rejected before copy");

    nk::tensor_view<nk_bf16_t, 2> const single_bf16 {&one_bf16, 1, 1};
    expect_true(saved.insert("seed", single_bf16), "seed entry inserts after rejected overflows");

    if constexpr (sizeof(std::size_t) < sizeof(u64_t)) {
        expected_t const reserve_status = saved.reserve((u64_t {1} << 32) + 8, 1);
        expect_true(!reserve_status && reserve_status.status_ == status_code_t::out_of_memory_k,
                    "reservation past size_t limit rejected");
    }
}

/** Verifies 64-bit native file offsets, sparse I/O past 2 and 4 GiB, rejection of out-of-range
 *  offsets, and mappings past 4 GiB, refused where @c std::size_t cannot span them. */
static void test_large_file_offsets(std::string const& path) {
#if !UFORM_OS_WINDOWS_
    static_assert(sizeof(off_t) == 8, "The test seeks past 4 GiB, which a 32-bit off_t cannot address");
    auto [file, open_status] = open_native_file(sz::string_view_t {path}, file_access_t::truncate_read_write_k);
    if (!expect_true(open_status, "open sparse file: {}", open_status.description_)) return;

    std::array<b8_t, 8> const written {
        b8_t {0x55}, b8_t {0x46}, b8_t {0x4f}, b8_t {0x52}, b8_t {0x4d}, b8_t {0x36}, b8_t {0x34}, b8_t {0x21},
    };
    std::array<b8_t, 8> read_back {};
    constexpr u64_t max_offset_k = static_cast<u64_t>((std::numeric_limits<off_t>::max)());
    constexpr u64_t overflow_offset_k = (std::numeric_limits<u64_t>::max)();

    auto [ignored_read, read_overflow_status] = read_native_file(file, overflow_offset_k, read_back);
    expect_true(!read_overflow_status && read_overflow_status.status_ == status_code_t::invalid_argument_k,
                "read past off_t limit rejected");
    auto [ignored_write, write_overflow_status] = write_native_file(file, overflow_offset_k, written);
    expect_true(!write_overflow_status && write_overflow_status.status_ == status_code_t::invalid_argument_k,
                "write past off_t limit rejected");
    auto [ignored_straddle, straddle_status] = write_native_file(file, max_offset_k - 3, written);
    expect_true(!straddle_status && straddle_status.status_ == status_code_t::invalid_argument_k,
                "write straddling off_t limit rejected");

    constexpr u64_t high_offset_k = (u64_t {1} << 31) + 4096;
    auto [landed, write_status] = write_native_file(file, high_offset_k, written);
    expect_true(write_status && landed == written.size(), "write past 2 GiB: {}", write_status.description_);
    auto [arrived, read_status] = read_native_file(file, high_offset_k, read_back);
    expect_true(read_status && arrived == read_back.size() &&
                    std::equal(written.begin(), written.end(), read_back.begin(), read_back.end()),
                "read back past 2 GiB");

    constexpr u64_t over_size_max_k = (u64_t {1} << 32) + 4096;
    auto [tail_landed, tail_status] = write_native_file(file, over_size_max_k, std::span {written}.first(1));
    expect_true(tail_status && tail_landed == 1, "write past 4 GiB: {}", tail_status.description_);
    expect_true(close_native_file(file), "close sparse file");

    auto [mapped, map_status] = mapped_file_t::map(sz::string_view_t {path});
    if (std::in_range<std::size_t>(over_size_max_k + 1))
        expect_true(map_status && mapped.bytes().size() == over_size_max_k + 1 && mapped.bytes().back() == written[0],
                    "mapping a file past 4 GiB: {}", map_status.description_);
    else
        expect_true(!map_status && map_status.status_ == status_code_t::out_of_memory_k,
                    "mapping a file past 4 GiB refused");

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
#endif // !UFORM_OS_WINDOWS_
}

/** The most steps of a format keeping @p fraction_bits between columns @c [begin,end) of @p got and
 *  @p want , each difference counted at the scale of the larger value or of the row's RMS, so
 *  results near zero compare at the row's magnitude; a non-finite value matches only itself. */
static f64_t most_steps(bf16r2_view_t got, bf16r2_view_t want, std::size_t begin, std::size_t end,
                        int fraction_bits = 7) noexcept {
    auto const widened = [](nk_bf16_t value) noexcept {
        return static_cast<f64_t>(std::bit_cast<f32_t>(std::uint32_t {std::bit_cast<std::uint16_t>(value)} << 16));
    };
    f64_t most = 0;
    for (std::size_t row = 0; row != got.extent(0); ++row) {
        f64_t squares = 0;
        for (std::size_t column = begin; column != end; ++column)
            squares += widened(want[row, column]) * widened(want[row, column]);
        f64_t const rms = std::sqrt(squares / static_cast<f64_t>(end - begin));
        for (std::size_t column = begin; column != end; ++column) {
            f64_t const got_value = widened(got[row, column]), want_value = widened(want[row, column]);
            if (!std::isfinite(got_value) || !std::isfinite(want_value)) {
                if (std::bit_cast<std::uint16_t>(got[row, column]) != std::bit_cast<std::uint16_t>(want[row, column]))
                    return std::numeric_limits<f64_t>::infinity();
                continue;
            }
            f64_t const scale = fu::max_of(fu::max_of(std::fabs(got_value), std::fabs(want_value)), rms);
            if (scale == 0.0) continue; // both values and the whole row are zero
            f64_t const step = std::ldexp(1.0, std::ilogb(scale) - fraction_bits);
            most = fu::max_of(most, std::fabs(got_value - want_value) / step);
        }
    }
    return most;
}

/**
 *  @brief The host fused products' strip bodies against the split composition of the same serial
 *      kits, over 70 rows, two strips: four 128-wide heads and a 512-wide SwiGLU.
 *
 *  The residual lands within 1 BFloat16 step and the SwiGLU within 1 or 3. A BFloat16 block's Q
 *  and K land within 3 steps and its V within 1, as the split path rounds after its norm and its
 *  rotation, where the strip rounds once. An E4M3 block's Q|K|V land within 1 E4M3 step of the
 *  split path's, which rounds them through BFloat16 first, where the strip rounds them once.
 */
template <a_products_kit products_kit_type_>
static case_result_t test_fused_products() {
    using elementwise_t = serial_elementwise_kit_t;
    using scalar_t = typename products_kit_type_::scalar_t;
    constexpr bool e4m3_k = std::is_same_v<scalar_t, nk_e4m3_t>;
    constexpr nk_dtype_t dtype_k = e4m3_k ? nk_e4m3_k : nk_bf16_k;
    constexpr std::size_t tokens = 70, heads = 4, head_width = 128, hidden = heads * head_width, ffn = 512;
    constexpr std::size_t pairs = head_width / 2, positions = 8, strip_rows = product_tile_rows_k;
    split_mix_generator_t random {case_stream_key()};
    auto const uniform = [&](f32_t low, f32_t high) noexcept {
        return low + (high - low) * static_cast<f32_t>(random.below(1u << 20)) / static_cast<f32_t>(1u << 20);
    };
    auto const narrowed = [&](std::size_t count) {
        std::vector<f32_t> wide(count);
        for (f32_t& value : wide) value = uniform(-1.0f, 1.0f);
        std::vector<scalar_t> narrow(count);
        [[maybe_unused]] nk_status_t const cast = elementwise_t::cast(wide.data(), nk_f32_k, narrow.data(), dtype_k,
                                                                      count, nullptr);
        return narrow;
    };
    std::vector<scalar_t> const inputs = narrowed(tokens * hidden), ffn_inputs = narrowed(tokens * ffn);
    std::vector<f32_t> token_scales(tokens);
    for (f32_t& scale : token_scales) scale = uniform(0.5f, 2.0f);
    f32_t const descale = 0.75f;
    f32r1_view_t const scales_view = e4m3_k ? f32r1_view_t {token_scales.data(), tokens} : f32r1_view_t {};
    f32r1_view_t const descale_view = e4m3_k ? f32r1_view_t {&descale, 1} : f32r1_view_t {};
    scaled_rows_view<scalar_t> const a {{inputs.data(), tokens, hidden}, scales_view};
    scaled_rows_view<scalar_t> const a_ffn {{ffn_inputs.data(), tokens, ffn}, scales_view};

    // Each weight packs into its own buffer, aligned for NumKong's packs.
    std::vector<std::vector<b8_t>> packs;
    auto const packed_of = [&](std::size_t columns, std::size_t depth) {
        std::vector<scalar_t> const weights = narrowed(columns * depth);
        nk_workspace_t pack {};
        [[maybe_unused]] nk_status_t const sized = products_kit_type_::pack_size(columns, depth, &pack);
        std::size_t const bytes = pack.device.fastest_bytes;
        std::vector<b8_t>& buffer = packs.emplace_back(bytes + 64);
        void* aligned = buffer.data();
        std::size_t room = buffer.size();
        aligned = std::align(64, bytes, aligned, room);
        [[maybe_unused]] nk_status_t const packed = products_kit_type_::pack(
            weights.data(), columns, depth, depth * sizeof(scalar_t), aligned, 0, columns, nullptr);
        return scaled_pack_view_t {{static_cast<b8_t const*>(aligned), bytes}, descale_view};
    };
    scaled_pack_view_t const qkv_pack = packed_of(3 * hidden, hidden), gate_up_pack = packed_of(2 * ffn, hidden);
    scaled_pack_view_t const down_pack = packed_of(hidden, ffn);

    // The split path's products and BFloat16 rows, E4M3 sums rescaled as that path does
    std::vector<f32_t> products(tokens * 3 * hidden), wide(4 * 3 * hidden);
    auto const split_products = [&](scaled_rows_view<scalar_t> rows, scaled_pack_view_t pack, std::size_t columns) {
        [[maybe_unused]] nk_status_t const multiplied = products_kit_type_::multiply(
            rows.values.data(), pack.bytes.data(), products.data(), tokens, columns, rows.values.extent(1),
            rows.values.stride_bytes(0), columns * sizeof(f32_t), nullptr, 0, nullptr);
        return f32r2_span_t {products.data(), tokens, columns};
    };
    auto const rescaled_rows = [&](f32r2_view_t sums, bf16r2_view_t residual, bf16r2_span_t values) {
        for (std::size_t row = 0; row != tokens; ++row) [[maybe_unused]]
            nk_status_t const rescaled = rescale_tokens<elementwise_t>(sums, row, scales_view, descale, residual,
                                                                       values, f32r1_span_t {std::span<f32_t> {wide}});
    };
    std::vector<f32_t> strip(strip_rows * 3 * hidden);
    auto const strips = [&](std::size_t columns, auto const& body) {
        for (std::size_t first = 0; first < tokens; first += strip_rows) {
            nk_status_t const done = body(first, fu::min_of(strip_rows, tokens - first),
                                          f32r2_span_t {strip.data(), strip_rows, columns});
            expect_true(done == nk_success_k, "the strip at row {} failed: {}", first, nk_status_name(done));
        }
    };

    // SwiGLU
    std::vector<nk_bf16_t> fused_silu(tokens * ffn), split_silu(tokens * ffn), gate_up(tokens * 2 * ffn);
    bf16r2_span_t const fused_silu_rows {fused_silu.data(), tokens, ffn},
        split_silu_rows {split_silu.data(), tokens, ffn};
    strips(2 * ffn, [&](std::size_t first, std::size_t count, f32r2_span_t tile) {
        return swiglu_product_tile<products_kit_type_, elementwise_t>(a, gate_up_pack, first, count, tile,
                                                                      fused_silu_rows);
    });
    f32r2_span_t const gate_up_sums = split_products(a, gate_up_pack, 2 * ffn);
    std::size_t const sums_stride = gate_up_sums.stride_bytes(0);
    if constexpr (e4m3_k) {
        bf16r2_span_t const gate_up_rows {gate_up.data(), tokens, 2 * ffn};
        rescaled_rows(gate_up_sums, {}, gate_up_rows);
        [[maybe_unused]] nk_status_t const gated = elementwise_t::swiglu_bf16(
            gate_up.data(), gate_up.data() + ffn, split_silu.data(), tokens, ffn, gate_up_rows.stride_bytes(0),
            gate_up_rows.stride_bytes(0), split_silu_rows.stride_bytes(0), 1.0f, 1.0f, nullptr);
    }
    else {
        [[maybe_unused]] nk_status_t const gated = elementwise_t::swiglu_f32(
            gate_up_sums.data(), gate_up_sums.data() + ffn, gate_up_sums.data(), tokens, ffn, sums_stride, sums_stride,
            sums_stride, 1.0f, 1.0f, nullptr);
        for (std::size_t row = 0; row != tokens; ++row) [[maybe_unused]]
            nk_status_t const narrowed_row = elementwise_t::cast(
                gate_up_sums.row(row).data(), nk_f32_k, split_silu_rows.row(row).data(), nk_bf16_k, ffn, nullptr);
    }
    f64_t const silu_steps = most_steps(fused_silu_rows, split_silu_rows, 0, ffn);
    expect_true(silu_steps <= (e4m3_k ? 3.0 : 1.0), "SwiGLU: {} BFloat16 steps from the split path", silu_steps);

    // Residual, a BFloat16 block's in Float32 and an E4M3 block's in BFloat16
    if constexpr (e4m3_k) {
        std::vector<nk_bf16_t> const residual = [&] {
            std::vector<f32_t> drawn(tokens * hidden);
            for (f32_t& value : drawn) value = uniform(-4.0f, 4.0f);
            std::vector<nk_bf16_t> narrow(tokens * hidden);
            [[maybe_unused]] nk_status_t const cast = elementwise_t::cast(drawn.data(), nk_f32_k, narrow.data(),
                                                                          nk_bf16_k, drawn.size(), nullptr);
            return narrow;
        }();
        std::vector<nk_bf16_t> fused_out(tokens * hidden), split_out(tokens * hidden);
        bf16r2_view_t const residual_rows {residual.data(), tokens, hidden};
        bf16r2_span_t const fused_rows {fused_out.data(), tokens, hidden},
            split_rows {split_out.data(), tokens, hidden};
        strips(hidden, [&](std::size_t first, std::size_t count, f32r2_span_t tile) {
            return residual_product_tile<products_kit_type_, elementwise_t>(a_ffn, down_pack, first, count, tile,
                                                                            residual_rows, fused_rows,
                                                                            f32r1_span_t {std::span<f32_t> {wide}});
        });
        rescaled_rows(split_products(a_ffn, down_pack, hidden), residual_rows, split_rows);
        f64_t const steps = most_steps(fused_rows, split_rows, 0, hidden);
        expect_true(steps <= 1.0, "residual: {} BFloat16 steps from the split path", steps);
    }
    else {
        std::vector<f32_t> residual(tokens * hidden), fused_out(tokens * hidden);
        for (f32_t& value : residual) value = uniform(-4.0f, 4.0f);
        f32r2_view_t const residual_rows {residual.data(), tokens, hidden};
        f32r2_span_t const fused_rows {fused_out.data(), tokens, hidden};
        strips(hidden, [&](std::size_t first, std::size_t count, f32r2_span_t tile) {
            return residual_product_tile<products_kit_type_, elementwise_t>(a_ffn, down_pack, first, count, tile,
                                                                            residual_rows, fused_rows,
                                                                            f32r1_span_t {std::span<f32_t> {wide}});
        });
        f32r2_span_t const sums = split_products(a_ffn, down_pack, hidden);
        std::size_t mismatched = 0;
        for (std::size_t row = 0; row != tokens; ++row)
            for (std::size_t column = 0; column != hidden; ++column)
                mismatched += std::bit_cast<std::uint32_t>(sums[row, column] + residual_rows[row, column]) !=
                              std::bit_cast<std::uint32_t>(fused_rows[row, column]);
        expect_true(mismatched == 0, "residual: {} Float32 sums differ from the split path", mismatched);
    }

    // QK-norm and M-RoPE, the angle grids splitting the 64 pairs 16, 24 and 24
    std::vector<f32_t> grids_data(positions * pairs);
    for (f32_t& angle : grids_data) angle = uniform(0.0f, 8.0f);
    rope_grids_t const grids {{grids_data.data(), positions, 16},
                              {grids_data.data() + positions * 16, positions, 24},
                              {grids_data.data() + positions * 40, positions, 24}};
    std::vector<i16_t> coords_data(tokens * 3);
    for (i16_t& coordinate : coords_data) coordinate = static_cast<i16_t>(random.below(positions + 4)) - 2;
    i16r2_view_t const coords {coords_data.data(), tokens, 3};
    f32_t const epsilon = 1e-6f;
    std::vector<scalar_t> narrow_qkv(tokens * 3 * hidden);
    std::vector<nk_bf16_t> fused_qkv(tokens * 3 * hidden), split_qkv(tokens * 3 * hidden);
    bf16r2_span_t const fused_rows {fused_qkv.data(), tokens, 3 * hidden};
    bf16r2_span_t const split_rows {split_qkv.data(), tokens, 3 * hidden};
    strips(3 * hidden, [&](std::size_t first, std::size_t count, f32r2_span_t tile) {
        return qk_norm_rope_product_tile<products_kit_type_, elementwise_t>(
            a, qkv_pack, first, count, tile, grids, coords, head_width, epsilon,
            nk::tensor_span<scalar_t, 2> {narrow_qkv.data(), tokens, 3 * hidden},
            f32r1_span_t {std::span<f32_t> {wide}});
    });
    nk_status_t const unpacked = elementwise_t::cast(narrow_qkv.data(), dtype_k, fused_qkv.data(), nk_bf16_k,
                                                     tokens * 3 * hidden, nullptr);
    expect_true(unpacked == nk_success_k, "widening the fused Q|K|V failed: {}", nk_status_name(unpacked));
    f32r2_span_t const qkv_sums = split_products(a, qkv_pack, 3 * hidden);
    if constexpr (e4m3_k) {
        rescaled_rows(qkv_sums, {}, split_rows);
        [[maybe_unused]] nk_status_t const normalized = elementwise_t::rmsnorm_bf16(
            split_qkv.data(), nullptr, split_qkv.data(), tokens, 2 * heads, head_width, split_rows.stride_bytes(0),
            split_rows.stride_bytes(0), epsilon, nullptr);
    }
    else {
        [[maybe_unused]] nk_status_t const cast = elementwise_t::cast(qkv_sums.data(), nk_f32_k, split_qkv.data(),
                                                                      nk_bf16_k, tokens * 3 * hidden, nullptr);
        [[maybe_unused]] nk_status_t const normalized = elementwise_t::rmscast_bf16(
            qkv_sums.data(), nullptr, split_qkv.data(), tokens, 2 * heads, head_width, qkv_sums.stride_bytes(0),
            split_rows.stride_bytes(0), epsilon, nullptr);
    }
    for (std::size_t row = 0; row != tokens; ++row) [[maybe_unused]]
        nk_status_t const turned = mrope<elementwise_t>(split_rows, row, 0, 2 * heads, head_width, coords, grids,
                                                        f32r1_span_t {std::span<f32_t> {wide}});
    if constexpr (e4m3_k) {
        // The split path rounds its BFloat16 rows on to E4M3 before attention
        nk_status_t const rounded = elementwise_t::cast(split_qkv.data(), nk_bf16_k, narrow_qkv.data(), nk_e4m3_k,
                                                        tokens * 3 * hidden, nullptr);
        nk_status_t const restored = elementwise_t::cast(narrow_qkv.data(), nk_e4m3_k, split_qkv.data(), nk_bf16_k,
                                                         tokens * 3 * hidden, nullptr);
        expect_true(rounded == nk_success_k && restored == nk_success_k, "rounding the split Q|K|V failed");
    }
    int const fraction_bits = e4m3_k ? 3 : 7;
    char const* const format = e4m3_k ? "E4M3" : "BFloat16";
    f64_t const qk_steps = most_steps(fused_rows, split_rows, 0, 2 * hidden, fraction_bits);
    f64_t const v_steps = most_steps(fused_rows, split_rows, 2 * hidden, 3 * hidden, fraction_bits);
    expect_true(qk_steps <= (e4m3_k ? 1.0 : 3.0), "Q and K: {} {} steps from the split path", qk_steps, format);
    expect_true(v_steps <= 1.0, "V: {} {} steps from the split path", v_steps, format);
    return {};
}

/** The host rescale of E4M3 sums against a Float64 oracle at the edges of Float32: descales of
 *  2^120 against token scales of 2^-12, 2^20 and 2^-140, a product that leaves Float32 though the
 *  rescaled sums do not, and NaN and infinite token scales, which propagate. */
static case_result_t test_rescale_edges() {
    constexpr std::size_t columns = 8;
    f32_t const descale = 0x1p120f;
    for (f32_t const token_scale : {0x1p-12f, 0x1p20f, 0x1p-140f}) {
        f32_t sums[columns], addend[columns];
        for (std::size_t column = 0; column != columns; ++column)
            sums[column] = 0x1p-118f * static_cast<f32_t>(column + 1), addend[column] = 0.25f * column;
        f32_t added[columns];
        std::memcpy(added, sums, sizeof(sums));
        nk_status_t const scaled = rescale_row<serial_elementwise_kit_t>(sums, columns, {descale, token_scale, 0},
                                                                         nullptr);
        nk_status_t const blended = rescale_row<serial_elementwise_kit_t>(added, columns, {descale, token_scale, 0},
                                                                          addend);
        expect_true(scaled == nk_success_k && blended == nk_success_k, "the rescale failed at {}", token_scale);
        for (std::size_t column = 0; column != columns; ++column) {
            f64_t const oracle = 0x1p-118 * static_cast<f64_t>(column + 1) * 0x1p120 * token_scale;
            f64_t const tolerance = std::fabs(oracle) * 0x1p-22;
            expect_true(std::fabs(sums[column] - oracle) <= tolerance, "rescaled {} at {}: {} for {}", column,
                        token_scale, sums[column], oracle);
            expect_true(std::fabs(added[column] - (oracle + addend[column])) <= tolerance + 0x1p-22,
                        "blended {} at {}: {} for {}", column, token_scale, added[column], oracle + addend[column]);
        }
    }
    for (f32_t const token_scale : {std::numeric_limits<f32_t>::quiet_NaN(), std::numeric_limits<f32_t>::infinity()}) {
        f32_t sums[columns] = {1.0f, -1.0f, 2.0f, -2.0f, 0.5f, -0.5f, 4.0f, -4.0f};
        nk_status_t const scaled = rescale_row<serial_elementwise_kit_t>(sums, columns, {descale, token_scale, 0},
                                                                         nullptr);
        expect_true(scaled == nk_success_k, "the rescale failed at a non-finite scale");
        for (f32_t const sum : sums)
            expect_true(std::isnan(token_scale) ? std::isnan(sum) : std::isinf(sum), "a non-finite token scale gave {}",
                        sum);
    }
    return {};
}

/** A pool of four threads, two in each of two compute domains, run in turn on the caller. */
struct two_domain_pool_t {
    std::size_t threads_count() const noexcept { return 4; }

    template <typename task_type_>
    fu::status_t for_n(std::size_t tasks, task_type_&& task) noexcept {
        for (std::size_t index = 0; index != tasks; ++index)
            task(index, fu::thread_in_domain_t {index % 4, index % 4 / 2});
        return fu::status_t::success_k;
    }
};

/** A block product whose second copy packs doubled weights: each compute domain's threads multiply
 *  by the copy the table names, and one past the table by the first. */
static case_result_t test_threads_read_their_near_copy() {
    using products_t = bf16_serial_products_kit_t;
    using steps_t = ram_steps<products_t, bf16_serial_attention_kit_t, products_t, bf16_serial_attention_kit_t,
                              serial_elementwise_kit_t, fu::standard_atomic_ref, two_domain_pool_t>;
    constexpr std::size_t rows = 4 * product_tile_rows_k, width = 64;
    std::vector<nk_bf16_t> ones(rows * width, nk_bf16_t {0x3F80}), twos(width * width, nk_bf16_t {0x4000});
    auto const pack = [&](std::vector<nk_bf16_t> const& weights, packed_bytes_t& bytes) {
        nk_workspace_t sizes {};
        return products_t::pack_size(width, width, &sizes) == nk_success_k &&
               !st::failed(bytes.resize(st::assume_uninitialized, sizes.device.fastest_bytes)) &&
               products_t::pack(weights.data(), width, width, width * sizeof(nk_bf16_t), bytes.data(), 0, width,
                                nullptr) == nk_success_k;
    };
    nk_allocator_t heap {};
    packed_weight_t weight;
    if (!expect_true(nk_allocator_init_heap(&heap, nk_default_alignment_k) == nk_success_k, "no heap policy"))
        return {};
    weight.bytes = packed_bytes_t {nk::policy_allocator<b8_t> {heap, nullptr}};
    packed_bytes_t doubled {nk::policy_allocator<b8_t> {heap, nullptr}};
    if (!expect_true(
            pack(ones, weight.bytes) && pack(twos, doubled) && !st::failed(weight.copies.push_back(std::move(doubled))),
            "the copies failed to pack"))
        return {};

    std::vector<f32_t> workers(4 * width), tiles(rows * width), residual(rows * width), sums(rows * width);
    two_domain_pool_t pool;
    std::vector<u32_t> const tables[] = {{0, 1}, {1, 0}, {1}, {}};
    for (std::vector<u32_t> const& near_copies : tables) {
        steps_t steps {pool, {{workers.data(), 4, width}, {tiles.data(), rows, width}, {}}, near_copies};
        expected_t const ran = steps.residual_product(scaled_rows_view<nk_bf16_t> {{ones.data(), rows, width}, {}},
                                                      weight, f32r2_view_t {residual.data(), rows, width},
                                                      f32r2_span_t {sums.data(), rows, width});
        expect_true(ran, "residual product: {}", ran.description_);
        for (std::size_t row = 0; row != rows; ++row) {
            std::size_t const domain = row / product_tile_rows_k / 2;
            f32_t const wanted = domain < near_copies.size() && near_copies[domain] ? 2.0f * width : 1.0f * width;
            expect_true(sums[row * width] == wanted, "row {} of domain {} summed {} for {}", row, domain,
                        sums[row * width], wanted);
        }
    }
    return {};
}

/** Runs @ref test_class_parity under a ceiling naming each class of the ladder this build compiled,
 *  in both precisions, and requires WebAssembly's fixed-width SIMD to serve BFloat16 even where it
 *  is the floor itself. */
template <cpu_class_t... classes_>
static void run_class_parity(cpu_ladder<classes_...>, char const* path, encoded_t const& bf16_reference,
                             encoded_t const& e4m3_reference) {
    auto rung = [&]<cpu_class_t class_>() {
        if constexpr (cpu_class_compiled(class_)) {
            using tables_t = encoder_class_tables<vendored_residency_t::ram_k, class_>;
            auto [bf16, bf16_status] = tables_t::find(uform_dtype_bf16_k);
            if constexpr (class_ == cpu_class_t::wasm32_v128_k)
                if (precision_compiled(uform_dtype_bf16_k))
                    expect_true(bf16_status && bf16, "wasm32-v128 needs BFloat16 kernels");
            if constexpr (class_ == cpu_ladder_floor_k) return;
            uform_cpu_class_t const ceiling = static_cast<uform_cpu_class_t>(class_);
            std::string const label = fmt::format("test_class_parity({}, ", cpu_class_spelling(ceiling));
            run_test_case((label + "uform_dtype_bf16_k)").c_str(), test_class_parity, path, ceiling, uform_dtype_bf16_k,
                          bf16_status.status_.note, bf16_reference, 5e-2);
            char const* const e4m3_refusal = class_ == cpu_class_t::wasm32_v128_k
                                                 ? "The wasm32-v128 class has no kernels for e4m3 blocks"
                                                 : tables_t::find(uform_dtype_e4m3_k).status_.note;
            run_test_case((label + "uform_dtype_e4m3_k)").c_str(), test_class_parity, path, ceiling, uform_dtype_e4m3_k,
                          e4m3_refusal, e4m3_reference, 1e-1);
        }
    };
    (rung.template operator()<classes_>(), ...);
}

int main(int argc, char** argv) {
    char const* const path = setting_text(argc, argv, "UFORM_TEST_CHECKPOINT", "--checkpoint");
    if (!path) return fmt::println(stderr, "{} needs --checkpoint <tiny.safetensors>", argv[0]), 1;
    start_test_run(argc, argv);
    auto [checkpoint, make_checkpoint_status] = checkpoint_to_load_t::make({path, std::strlen(path)});
    if (!expect_true(make_checkpoint_status, "checkpoint: {}", make_checkpoint_status.description_))
        return finish_test_run();
    run_test_case("test_checkpoint_round_trip", test_checkpoint_round_trip, checkpoint,
                  std::string {path} + ".round_trip");
    run_test_case("test_checkpoint_rejects_malformed_headers", test_checkpoint_rejects_malformed_headers);
    run_test_case("test_checkpoint_bounds", test_checkpoint_bounds);
    run_test_case("test_large_file_offsets", test_large_file_offsets, std::string {path} + ".sparse");
    run_test_case("test_arena_reserves", test_arena_reserves);
    run_test_case("test_gpu_arena_reserved_once", test_gpu_arena_reserved_once);
    run_test_case("test_refused_unpin_keeps_pages", test_refused_unpin_keeps_pages);
    run_test_case("test_adopted_streams_stay_the_callers", test_adopted_streams_stay_the_callers);
    run_test_case("test_refused_records_let_go_of_streams", test_refused_records_let_go_of_streams);
    run_test_case("test_arenas_outlive_failed_drains", test_arenas_outlive_failed_drains);
    run_test_case("test_racing_closes_return_after_the_release", test_racing_closes_return_after_the_release);
    run_test_case("test_handler_frees_an_arena_under_a_close", test_handler_frees_an_arena_under_a_close);
    run_test_case("test_held_outputs_outlive_their_executor", test_held_outputs_outlive_their_executor);
    run_test_case("test_gpu_encode_refuses_unwritable_arenas", test_gpu_encode_refuses_unwritable_arenas);
    run_test_case("test_expected_value_and_status", test_expected_value_and_status);
    run_test_case("test_failed_step_leaves_no_stats", test_failed_step_leaves_no_stats);
    run_test_case("test_checkup", test_checkup, path, setting_text(argc, argv, "UFORM_TEST_CPU_CLASS", "--cpu-class"));
    run_test_case("test_tower_names_device_causes", test_tower_names_device_causes);
    run_test_case("test_fused_products(uform_dtype_bf16_k)", test_fused_products<bf16_serial_products_kit_t>);
    run_test_case("test_fused_products(uform_dtype_e4m3_k)", test_fused_products<e4m3_serial_products_kit_t>);
    run_test_case("test_rescale_edges", test_rescale_edges);
#if UFORM_WITH_CODECS
    run_test_case("test_broken_display_order_decodes_in_full", test_broken_display_order_decodes_in_full);
#endif
    run_test_case("test_threads_read_their_near_copy", test_threads_read_their_near_copy);
    auto [geometry, read_status] = geometry_t::from(checkpoint);
    if (!expect_true(read_status, "geometry: {}", read_status.description_)) return finish_test_run();

    fu::topology_t topology;
    if (!expect_true(!fu::failed(topology.harvest()), "topology discovery failed")) return finish_test_run();
    std::size_t const threads = fu::min_of(std::size_t {4},
                                           fu::max_of(std::size_t {1}, topology.logical_cores_count()));
    auto [pool, pool_status] = spawn_pool<fu::pool_t>(topology, threads, fu::caller_inclusive_k);
    if (!expect_true(pool_status, "the pool should spawn")) return finish_test_run();

    encoded_t bf16_reference, e4m3_reference;
    nk_allocator_t heap {};
    [[maybe_unused]] nk_status_t const heaped = nk_allocator_init_heap(&heap, nk_default_alignment_k);
    // A precision this build leaves out, or the floor has no kits for, leaves its reference empty
    auto const encode_on_floor = [&](checkpoint_to_load_t const& checkpoint, geometry_t const& geometry,
                                     uform_dtype_t quantization, encoded_t& encoded) {
        using floor_tables_t = encoder_class_tables<vendored_residency_t::ram_k, cpu_ladder_floor_k>;
        auto [floor, status] = floor_tables_t::find(quantization);
        if (!precision_compiled(quantization))
            return expect_true(status && !floor, "tower: a left-out precision has a variant")
                       ? case_result_t::skipped(left_out_k)
                       : case_result_t {};
        if (!status) return case_result_t::skipped(status.status_.note);
        if (!expect_true(floor != nullptr, "tower: the floor has no variant")) return case_result_t {};
        return encode(*floor, checkpoint, geometry, pool, nullptr, heap, [] { return true; }, encoded);
    };
    case_result_t const bf16_encoded = encode_on_floor(checkpoint, geometry, uform_dtype_bf16_k, bf16_reference);
    case_result_t const e4m3_encoded = encode_on_floor(checkpoint, geometry, uform_dtype_e4m3_k, e4m3_reference);
    if (!expect_true((bf16_encoded.skip_reason || !bf16_reference.states.empty()) &&
                         (e4m3_encoded.skip_reason || !e4m3_reference.states.empty()),
                     "the floor encodes in every precision it does not skip"))
        return finish_test_run();
    run_test_case("test_token_vectors_unit_length", test_token_vectors_unit_length, bf16_reference,
                  geometry.token_width);
    std::size_t const blocks_widest = fu::max_of<std::size_t>(3 * geometry.hidden, 2 * geometry.ffn());
    run_test_case("test_token_head_wider_than_blocks(uform_dtype_bf16_k)", [&] {
        return test_token_head_wider_than_blocks(checkpoint, std::string {path} + ".wide", uform_dtype_bf16_k,
                                                 blocks_widest, bf16_reference, encode_on_floor);
    });
    run_test_case("test_token_head_wider_than_blocks(uform_dtype_e4m3_k)", [&] {
        return test_token_head_wider_than_blocks(checkpoint, std::string {path} + ".wide", uform_dtype_e4m3_k,
                                                 blocks_widest, e4m3_reference, encode_on_floor);
    });
    run_class_parity(cpu_ladder_t {}, path, bf16_reference, e4m3_reference);
    per_gpu_array<uform_gpu_device_t> const listed = listed_gpu_devices();
    for (i32_t const device : test_run.settings.devices) {
        run_test_case(fmt::format("test_device_parity({}, uform_dtype_bf16_k)", device).c_str(), test_device_parity,
                      checkpoint, geometry, listed[device], uform_dtype_bf16_k, bf16_reference, 5e-2);
        if (e4m3_encoded.skip_reason)
            run_test_case(fmt::format("test_device_parity({}, uform_dtype_e4m3_k)", device).c_str(),
                          [&] { return case_result_t::skipped(e4m3_encoded.skip_reason); });
        else
            run_test_case(fmt::format("test_device_parity({}, uform_dtype_e4m3_k)", device).c_str(), test_device_parity,
                          checkpoint, geometry, listed[device], uform_dtype_e4m3_k, e4m3_reference, 1e-1);
    }
    if (test_run.settings.devices.size() == 0)
        run_test_case("test_device_parity", [] { return case_result_t::skipped(no_gpu_device_k); });
    run_test_case("test_rust_parity", test_rust_parity, setting_text(argc, argv, "UFORM_TEST_STATES", "--states"),
                  setting_text(argc, argv, "UFORM_TEST_EMBEDDINGS", "--embeddings"), bf16_reference, geometry.hidden);
    return finish_test_run();
}
