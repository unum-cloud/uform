/**
 *  @file cpp/test.cpp
 *  @author Ash Vardanian
 *  @date November 18, 2026
 *  @brief The test of the C++ SDK: every handle it owns, every encode verb's refusals, blocking,
 *      deferred and awaited calls, and the training refusals, against the engine and the stub.
 *
 *  The engine's run takes the seeded checkpoint through @c --checkpoint or
 *  @c UFORM_TEST_CHECKPOINT, else the model loads from arbitrary bytes that only the stub accepts.
 *  Every check reads the model's geometry from @c describe, so engine and stub pass alike.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath>   // `std::abs`, `std::pow`, `std::sqrt`
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint8_t`, `std::uint32_t`
#include <cstdlib> // `std::abort`, `std::getenv`, `EXIT_SUCCESS`, `EXIT_FAILURE`
#include <cstring> // `std::strcmp`, `std::strncmp`

#include <array>           // `std::array` - the test loop's ring
#include <coroutine>       // `std::suspend_never`
#include <source_location> // `std::source_location` - where a check failed
#include <span>            // `std::span`
#include <string>          // `std::string`
#include <string_view>     // `std::string_view`
#include <utility>         // `std::move`

#include <fmt/format.h> // `fmt::println`

#include "uform/arrow_abi.h" // `ARROW_DEVICE_CUDA` & kin
#include "uform/uform.hpp"

namespace uf = unum::uform;

/** Checks the run failed, counted rather than compiled out, so Release builds keep every oracle. */
static std::size_t failed_checks = 0;

/** Counts a failed check when @p is_satisfied is false, naming the line that checked it. */
static void expect_true(bool is_satisfied, std::source_location where = std::source_location::current()) noexcept {
    if (is_satisfied) return;
    ++failed_checks;
    fmt::println(stderr, "Failed the check at {}:{}", where.file_name(), where.line());
}

/** Everything a case needs: the executor, the model and where it came from, and its geometry. */
struct fixture_t {
    uf::executor_t executor;
    uf::model_t model;
    uform_model_description_t description {};

    /** The checkpoint a GPU loads too, or null on the stub, which loads arbitrary bytes. */
    char const* checkpoint = nullptr;
};

static void test_statuses() {
    auto [value, status] = uf::expected<std::size_t> {42};
    expect_true(!status.failed() && value == 42);

    auto [nothing, missing_status] = uf::expected<std::size_t> {{}, {uf::status_code_t::io_k, "The file is missing"}};
    expect_true(missing_status == uf::status_code_t::io_k && nothing == 0);
}

static void test_executors_and_arenas(fixture_t& fixture) {
    expect_true(!fixture.executor.drain(uform_mood_spinning_k).failed());
    expect_true(!fixture.executor.drain().failed());

    auto [arena, arena_status] = uf::arena_t::make(fixture.executor, uform_residency_ram_k);
    expect_true(!arena_status.failed() && arena.handle());
    expect_true(arena.residency() == uform_residency_ram_k);
    expect_true(fixture.executor.residency() == uform_residency_ram_k);
    expect_true(uf::executor_t {}.residency() == uform_residency_ram_k);

    // A moved arena leaves an empty owner behind, which frees nothing.
    uf::arena_t moved = std::move(arena);
    expect_true(moved.handle() && !arena.handle());

    // A refused close leaves the arena usable.
    uform_outcome_t held {};
    uform_arena_hold_outputs_t hold {.arena = moved.handle(), .outcome = &held};
    uform_arena_hold_outputs(&hold);
    expect_true(held.status == uform_status_success_k && moved.close() == uf::status_code_t::contended_k);
    uform_arena_release_outputs(moved.handle());
    uform_arena_hold_outputs(&hold);
    expect_true(held.status == uform_status_success_k);
    uform_arena_release_outputs(moved.handle());
    expect_true(!moved.close().failed());

    std::array<uform_gpu_device_t, 4> devices {};
    auto [count, devices_status] = uf::gpu_devices(devices);
    expect_true(!devices_status.failed());
    fmt::println("- GPUs: {}", count);
    expect_true(uf::device_from_name("cuda").status == uf::status_code_t::invalid_argument_k);
    expect_true(uf::device_from_name("cuda:4096").status == uf::status_code_t::device_k);

    auto [sided, sided_status] = uf::arena_t::make(fixture.executor, uform_residency_vram_k);
    expect_true(sided_status == uf::status_code_t::device_k && !sided.handle());
}

static void test_training_refusals(fixture_t& fixture) {
    uf::status_code_t const training_refusal = uf::training_compiled() ? uf::status_code_t::device_k
                                                                       : uf::status_code_t::unsupported_k;
    auto [mesh, mesh_status] = uf::mesh_t::bootstrap({.executor = fixture.executor.handle()});
    expect_true(mesh_status == training_refusal && !mesh.handle());
    auto [trainer, trainer_status] = uf::trainer_t::init_vram(
        {.executor = fixture.executor.handle(), .depth = 2, .hidden = 256, .schedule = {.steps = 1}});
    expect_true(trainer_status == training_refusal && !trainer.handle());

    uform_modality_t const modalities[] = {uform_modality_text_k};
    std::uint8_t const contents[] = {'h', 'i'};
    std::size_t const offsets[] = {0, 2};
    auto [embeddings, step_status] = trainer.on(fixture.executor).step(modalities, {contents, offsets});
    expect_true(step_status == uf::status_code_t::uninitialized_k && embeddings.written == 0);
    auto [unpaired, unpaired_status] = trainer.on(fixture.executor).step({}, {contents, offsets});
    expect_true(unpaired_status == uf::status_code_t::shape_mismatch_k);
    expect_true(trainer.on(fixture.executor).save(uf::bytes_view("checkpoint.safetensors")) ==
                uf::status_code_t::uninitialized_k);
    expect_true(mesh.describe().status == uf::status_code_t::uninitialized_k);

    // A run takes only its own executor and none of host pages, and the trainer itself runs on it
    std::int32_t const device = 0;
    auto [gpu, gpu_status] = uf::executor_t::for_vram({.vram = {&device, 1}});
    auto [second, second_status] = uf::executor_t::for_vram({.vram = {&device, 1}});
    if (!uf::training_compiled() || gpu_status.failed() || second_status.failed()) return;
    uform_trainer_init_vram_t init {
        .executor = gpu.handle(),
        .depth = 2,
        .hidden = 128,
        .batch = {.max_rows_per_device = 4, .max_segments_per_device = 8, .max_columns_per_row = 64},
        .objective = uform_objective_masked_k};
    uform_masking_defaults(&init.masking);
    uform_schedule_defaults(&init.schedule);
    init.schedule.steps = 10;
    auto [run, run_status] = uf::trainer_t::init_vram(init);
    expect_true(!run_status.failed());
    if (run_status.failed()) return;
    auto [host_arena, host_arena_status] = uf::arena_t::make(fixture.executor, uform_residency_ram_k);
    expect_true(!host_arena_status.failed());
    expect_true(run.on(second).step(modalities, {contents, offsets}).status == uf::status_code_t::invalid_argument_k);
    expect_true(run.step(modalities, {contents, offsets}, {.arena = &host_arena}).status ==
                uf::status_code_t::device_k);
    expect_true(!run.step(modalities, {contents, offsets}).status.failed());

    // A deferred step its stream finishes counts in the next one's report
    uf::deferred<uf::written_rows_t> call = run.deferred(gpu).step(modalities, {contents, offsets});
    expect_true(!call.wait().status.failed());
    uform_trainer_step_stats_t stats {};
    expect_true(!run.step(modalities, {contents, offsets}, {.stats = &stats}).status.failed() && stats.step == 3);
}

/** Counts the reports it hears and lets the call go on, or stops it at the first. */
struct counting_handler_t {
    std::size_t reports = 0;
    uform_continuation_t answer = uform_continue_k;

    uform_continuation_t operator()(std::size_t, std::size_t) noexcept {
        ++reports;
        return answer;
    }
};

static void test_model_lifecycle(fixture_t& fixture) {
    auto [missing, missing_status] = uf::model_t::load_ram(
        {.path = uf::bytes_view("/nonexistent/uform.safetensors"), .quantization = uform_dtype_bf16_k});
    expect_true(missing_status.failed() && !missing.handle());

    auto [unquantized,
          unquantized_status] = uf::model_t::load_ram({.path = uf::bytes_view("/nonexistent/uform.safetensors")});
    expect_true(unquantized_status.failed() && !unquantized.handle());

    auto [unplaced, unplaced_status] = uf::model_t::load_vram(
        {.path = uf::bytes_view("/nonexistent/uform.safetensors"), .quantization = uform_dtype_bf16_k});
    expect_true(unplaced_status == uf::status_code_t::invalid_argument_k && !unplaced.handle());

    // Without a parameter replacing it, the handler the struct names hears the load
    std::uint8_t const arbitrary[] = {'u', 'f', 'o', 'r', 'm'};
    counting_handler_t handler;
    uform_progress_t const progress = uf::progress_t {handler}.raw();
    auto [heard, heard_status] = fixture.checkpoint ? uf::model_t::load_ram({.path = uf::bytes_view(fixture.checkpoint),
                                                                             .quantization = uform_dtype_bf16_k,
                                                                             .progress = progress})
                                                    : uf::model_t::load_ram_buffer({.buffer = uf::bytes_view(arbitrary),
                                                                                    .quantization = uform_dtype_bf16_k,
                                                                                    .progress = progress});
    expect_true(!heard_status.failed() && handler.reports != 0);

    auto [description, describe_status] = fixture.model.on(fixture.executor).describe();
    expect_true(!describe_status.failed() && description.dimensions != 0);
    expect_true(description.cpu_class != uform_cpu_class_unknown_k);

    uf::deferred<uform_model_description_t> call = fixture.model.deferred(fixture.executor).describe();
    auto [deferred_description, deferred_status] = call.wait();
    expect_true(!deferred_status.failed() && deferred_description.dimensions == description.dimensions);

    uf::model_t closed;
    auto [closed_description, closed_status] = closed.on(fixture.executor).describe();
    expect_true(closed_status == uf::status_code_t::uninitialized_k && closed_description.dimensions == 0);
}

static std::string_view const captions[] = {"a cat on a mat", "a sunrise over the bay", "a dog in the fog"};

/** Encodes @p texts on a GPU, if there is one: into a RAM arena, whose rows match those the @p host
 *  tower wrote, and into a VRAM one, whose rows stay on the GPU. */
static void expect_vram_rows(fixture_t const& fixture, uf::tape_view<char> texts, uf::written_rows_t const& host) {
    std::int32_t const device = 0;
    auto [gpu, gpu_status] = uf::executor_t::for_vram({.vram = {&device, 1}});
    if (gpu_status.failed()) return;
    auto [model, model_status] = uf::model_t::load_vram(
        {.path = uf::bytes_view(fixture.checkpoint), .vram = {&device, 1}, .quantization = uform_dtype_bf16_k}, gpu);
    expect_true(!model_status.failed());
    for (uform_residency_t const residency : {uform_residency_ram_k, uform_residency_vram_k}) {
        auto [arena, arena_status] = uf::arena_t::make(gpu, residency);
        auto [encoded, status] = model.on(gpu).text_encode(texts, uf::encode_outputs_t::embeddings_k, arena);
        expect_true(!status.failed() && encoded.embeddings.written == texts.count());
        std::int32_t device_type = 0;
        std::int64_t device_id = -1;
        uform_arena_device(arena.handle(), &device_type, &device_id);
        bool const on_gpu = device_type == ARROW_DEVICE_CUDA || device_type == ARROW_DEVICE_ROCM ||
                            device_type == ARROW_DEVICE_METAL;
        expect_true(arena.residency() == residency && on_gpu == (residency == uform_residency_vram_k));
        if (status.failed() || on_gpu) continue;
        for (std::size_t item = 0; item != texts.count(); ++item) {
            std::span<float const> const expected = host.row<float>(item), landed = encoded.embeddings.row<float>(item);
            double difference = 0, norm = 0;
            for (std::size_t column = 0; column != expected.size(); ++column)
                difference += std::pow(landed[column] - expected[column], 2), norm += std::pow(expected[column], 2);
            expect_true(std::sqrt(difference / norm) <= 0.05);
        }
    }
}

static void test_text_encode(fixture_t& fixture) {
    std::size_t gathered_offsets[4];
    char gathered_elements[64];
    auto [texts, gather_status] = uf::gathered<char>(captions, gathered_offsets, gathered_elements);
    expect_true(!gather_status.failed());
    expect_true(texts.count() == 3 && texts.entry(1).size() == captions[1].size());
    char cramped_elements[8];
    expect_true(uf::gathered<char>(captions, gathered_offsets, cramped_elements).status ==
                uf::status_code_t::invalid_argument_k);
    expect_true(uf::gathered<char>(captions, std::span(gathered_offsets).first(3), gathered_elements).status ==
                uf::status_code_t::invalid_argument_k);

    auto [arena, arena_status] = uf::arena_t::make(fixture.executor, uform_residency_ram_k);
    expect_true(!arena_status.failed());
    uform_encode_stats_t stats {};
    counting_handler_t handler;
    auto [encoded, encode_status] = fixture.model.on(fixture.executor)
                                        .text_encode(
                                            texts, uf::encode_outputs_t::embeddings_k | uf::encode_outputs_t::states_k,
                                            arena, {uform_dtype_f32_k, {handler, 3}, &stats});
    expect_true(!encode_status.failed());
    expect_true(handler.reports != 0);

    std::size_t const dimensions = fixture.description.dimensions;
    expect_true(encoded.embeddings.written == 3 && encoded.embeddings.view.columns == dimensions);
    for (std::size_t item = 0; item != 3; ++item) expect_true(encoded.embeddings.row<float>(item).size() == dimensions);
    expect_true(encoded.embeddings.row<double>(0).empty());

    std::span<std::size_t const> const offsets = encoded.states.offsets();
    expect_true(encoded.states.written == 3 && offsets.size() == 4 && offsets.back() == stats.tokens);
    expect_true(encoded.states.item(2).written == offsets[3] - offsets[2]);
    expect_true(encoded.token_vectors.written == 0 && encoded.token_vectors.offsets().empty());
    expect_vram_rows(fixture, texts, encoded.embeddings);

    counting_handler_t stopper {.answer = uform_cancel_k};
    auto [cancelled, cancelled_status] = fixture.model.on(fixture.executor)
                                             .text_encode(texts, uf::encode_outputs_t::embeddings_k, arena,
                                                          {uform_dtype_f32_k, {stopper, 1}});
    expect_true(cancelled_status == uf::status_code_t::cancelled_k && cancelled.embeddings.view.data == nullptr);
}

static void test_refusals(fixture_t& fixture) {
    auto [arena, arena_status] = uf::arena_t::make(fixture.executor, uform_residency_ram_k);
    expect_true(!arena_status.failed());
    std::string_view const joined = "first documentthe second";
    std::size_t const joined_offsets[] = {0, 14, 24};

    std::size_t const overrun_offsets[] = {0, 14, 99};
    auto [overrun, overrun_status] = fixture.model.on(fixture.executor)
                                         .text_encode({joined, overrun_offsets}, uf::encode_outputs_t::embeddings_k,
                                                      arena);
    expect_true(overrun_status == uf::status_code_t::shape_mismatch_k && overrun.embeddings.written == 0);

    auto [empty, empty_status] =
        fixture.model.on(fixture.executor).text_encode({joined, {}}, uf::encode_outputs_t::embeddings_k, arena);
    expect_true(empty_status == uf::status_code_t::invalid_argument_k);

    // A refusal before the call crosses is final from the start, deferred or not.
    uf::deferred<uf::encoded_t> refused = fixture.model.deferred(fixture.executor)
                                              .text_encode({joined, overrun_offsets},
                                                           uf::encode_outputs_t::embeddings_k, arena);
    expect_true(refused.status() == uf::status_code_t::shape_mismatch_k);

    std::uint8_t const pixels[12] {};
    std::size_t const pixel_offsets[] = {0, 12};
    std::uint32_t const heights[] = {2}, widths[] = {2, 2};
    auto [misshapen, misshapen_status] = fixture.model.on(fixture.executor)
                                             .image_encode_pixels({pixels, pixel_offsets}, heights, widths,
                                                                  uf::encode_outputs_t::embeddings_k, arena);
    expect_true(misshapen_status == uf::status_code_t::shape_mismatch_k);

    std::string_view const choices = "yn";
    std::size_t const choice_offsets[] = {0, 2};
    auto [unpaired, unpaired_status] =
        fixture.model.on(fixture.executor).text_choose({joined, joined_offsets}, {choices, choice_offsets}, arena);
    expect_true(unpaired_status == uf::status_code_t::shape_mismatch_k);

    // C leaves foreign pairings undefined: a GPU arena serves its executor, host pages no GPU call
    std::int32_t const device = 0;
    auto [gpu, gpu_status] = uf::executor_t::for_vram({.vram = {&device, 1}});
    auto [second, second_status] = uf::executor_t::for_vram({.vram = {&device, 1}});
    if (gpu_status.failed() || second_status.failed()) return; // a build or machine without a GPU makes none
    expect_true(gpu.residency() == uform_residency_vram_k);
    auto const foreign = [&](auto const& receiver, uf::arena_t& pairing) {
        auto [encoded, status] = receiver.text_encode({joined, joined_offsets}, uf::encode_outputs_t::embeddings_k,
                                                      pairing);
        return status == uf::status_code_t::device_k && encoded.embeddings.written == 0;
    };
    for (uform_residency_t const residency : {uform_residency_ram_k, uform_residency_vram_k}) {
        auto [gpu_arena, gpu_arena_status] = uf::arena_t::make(gpu, residency);
        expect_true(!gpu_arena_status.failed());
        expect_true(foreign(fixture.model, gpu_arena));
        expect_true(foreign(fixture.model.on(second), gpu_arena));
    }
    expect_true(foreign(fixture.model.on(gpu), arena));
}

static void test_text_choose(fixture_t& fixture) {
    auto [arena, arena_status] = uf::arena_t::make(fixture.executor, uform_residency_ram_k);
    expect_true(!arena_status.failed());
    std::string_view const states = "keep this candidate?expand which neighbour?";
    std::size_t const state_offsets[] = {0, 20, 43};
    std::string_view const choices = "ynABCD";
    std::size_t const choice_offsets[] = {0, 2, 6};
    auto [probabilities, choose_status] =
        fixture.model.on(fixture.executor).text_choose({states, state_offsets}, {choices, choice_offsets}, arena);
    if (fixture.description.choice_temperature_groups == 0) {
        expect_true(choose_status == uf::status_code_t::unsupported_k);
        return;
    }
    expect_true(!choose_status.failed() && probabilities.count() == 2);
    float total = 0;
    for (float const probability : probabilities.entry(1)) total += probability;
    expect_true(std::abs(total - 1.0f) < 1e-3f);
}

static void test_deferred(fixture_t& fixture) {
    auto [arena, arena_status] = uf::arena_t::make(fixture.executor, uform_residency_ram_k);
    expect_true(!arena_status.failed());
    std::size_t gathered_offsets[4];
    char gathered_elements[64];
    auto [texts, gather_status] = uf::gathered<char>(captions, gathered_offsets, gathered_elements);
    expect_true(!gather_status.failed());

    uf::deferred<uf::encoded_t> call =
        fixture.model.deferred(fixture.executor).text_encode(texts, uf::encode_outputs_t::embeddings_k, arena);
    uf::status_code_t const polled = call.status();
    expect_true(polled == uf::status_code_t::deferred_k || polled == uf::status_code_t::success_k);
    auto [encoded, encode_status] = call.wait();
    expect_true(!encode_status.failed() && encoded.embeddings.written == 3);

    // Waiting again answers the same final call.
    auto [again, again_status] = call.wait();
    expect_true(!again_status.failed() && again.embeddings.view.data == encoded.embeddings.view.data);
}

/** The scheduler every awaited call posts its polls to: a fixed ring, allocating nothing. */
struct test_loop_t {
    struct posted_t {
        void (*poll)(void*) noexcept;
        void* poll_state;
    };
    std::array<posted_t, 64> ring {};
    std::size_t head = 0, tail = 0;

    void post(void (*poll)(void*) noexcept, void* state) noexcept {
        expect_true(tail - head < ring.size());
        ring[tail++ % ring.size()] = {poll, state};
    }
    void run() noexcept {
        while (head != tail) {
            posted_t const next = ring[head++ % ring.size()];
            next.poll(next.poll_state);
        }
    }
};

/** A coroutine started eagerly and finished by the loop; its frame is the test's own. */
struct test_task_t {
    struct promise_type {
        test_task_t get_return_object() noexcept { return {}; }
        std::suspend_never initial_suspend() noexcept { return {}; }
        std::suspend_never final_suspend() noexcept { return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { std::abort(); }
    };
};

/** Awaits a deferred encoding on @p loop, as a caller's own task would. */
static test_task_t await_encoding(fixture_t& fixture, uf::tape_view<char> texts, uf::arena_t& arena, test_loop_t& loop,
                                  std::size_t& awaited_rows) {
    uf::deferred<uf::encoded_t> call =
        fixture.model.deferred(fixture.executor).text_encode(texts, uf::encode_outputs_t::embeddings_k, arena);
    auto [encoded, status] = co_await call.wait(loop);
    expect_true(!status.failed());
    awaited_rows = encoded.embeddings.written;
}

/** Encodes on two executors at once on @p loop, as the README's fan-out does, writing the rows
 *  both answered into @p awaited_rows. */
static test_task_t await_fan_out(fixture_t& fixture, uf::executor_t const& other_executor, uf::tape_view<char> texts,
                                 test_loop_t& loop, std::size_t& awaited_rows) {
    auto [first_arena, first_arena_status] = uf::arena_t::make(fixture.executor, uform_residency_ram_k);
    auto [second_arena, second_arena_status] = uf::arena_t::make(other_executor, uform_residency_ram_k);
    expect_true(!first_arena_status.failed() && !second_arena_status.failed());
    uf::deferred<uf::encoded_t> first =
        fixture.model.deferred(fixture.executor).text_encode(texts, uf::encode_outputs_t::embeddings_k, first_arena);
    uf::deferred<uf::encoded_t> second =
        fixture.model.deferred(other_executor).text_encode(texts, uf::encode_outputs_t::embeddings_k, second_arena);
    auto [first_encoded, first_status] = co_await first.wait(loop); // both calls were already running
    auto [second_encoded, second_status] = co_await second.wait(loop);
    expect_true(!first_status.failed() && !second_status.failed());
    awaited_rows = first_encoded.embeddings.written + second_encoded.embeddings.written;
}

/** Awaits @p call on @p loop, writing what it answered into @p awaited. */
static test_task_t await_status(uf::deferred<void>& call, test_loop_t& loop, uf::status_t& awaited) {
    awaited = co_await call.wait(loop);
}

/** Finishes the outcome @p state points at, as a library thread would. */
static void finish_by_hand(void* state) noexcept {
    static_cast<uform_outcome_t*>(state)->status = uform_status_success_k;
}

static void test_awaiter(fixture_t& fixture) {
    test_loop_t loop;
    auto [arena, arena_status] = uf::arena_t::make(fixture.executor, uform_residency_ram_k);
    expect_true(!arena_status.failed());
    std::size_t gathered_offsets[4];
    char gathered_elements[64];
    auto [texts, gather_status] = uf::gathered<char>(captions, gathered_offsets, gathered_elements);
    expect_true(!gather_status.failed());

    std::size_t awaited_rows = 0;
    await_encoding(fixture, texts, arena, loop, awaited_rows);
    expect_true(loop.tail - loop.head <= loop.ring.size());
    loop.run();
    expect_true(awaited_rows == 3);

    auto [other_executor, other_executor_status] = uf::executor_t::for_ram({.threads = 1});
    expect_true(!other_executor_status.failed());
    std::size_t fanned_rows = 0;
    await_fan_out(fixture, other_executor, texts, loop, fanned_rows);
    loop.run();
    expect_true(fanned_rows == 6);

    // A call no library thread finishes yet suspends its awaiter, which re-polls until the hand
    // finishing it runs between two polls.
    uform_outcome_t* pending = nullptr;
    uf::deferred<void> call {[&](uform_outcome_t* outcome, uf::outputs<void>*) noexcept {
        outcome->status = uform_status_deferred_k;
        pending = outcome;
    }};
    uf::status_t awaited {uf::status_code_t::internal_k};
    await_status(call, loop, awaited);
    expect_true(loop.tail - loop.head == 1);
    loop.post(&finish_by_hand, pending);
    loop.run();
    expect_true(!awaited.failed() && loop.head == loop.tail);
}

/** The text of a setting: its @p flag when given, else its environment @p variable , else null. */
inline char const* setting_text(int argc, char** argv, char const* variable, std::string_view flag) noexcept {
    for (int index = 1; index < argc; ++index) {
        std::string_view const argument {argv[index]};
        if (argument == flag)
            return index + 1 < argc && std::strncmp(argv[index + 1], "--", 2) != 0 ? argv[index + 1] : "1";
        if (argument.size() > flag.size() && argument.starts_with(flag) && argument[flag.size()] == '=')
            return argv[index] + flag.size() + 1;
    }
    char const* text = std::getenv(variable);
    return text && *text ? text : nullptr;
}

/** A switch, @p fallback when unset: 0, false, off and no turn it off, anything else on. */
inline bool read_flag_setting(int argc, char** argv, char const* variable, std::string_view flag,
                              bool fallback = false) noexcept {
    char const* text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    for (char const* off : {"0", "false", "off", "no"})
        if (std::strcmp(text, off) == 0) return false;
    return true;
}

/** The list @p read writes, in text grown until it fits. */
static std::string read_names(std::size_t (*read)(std::span<char>) noexcept) noexcept {
    std::string names(64, '\0');
    std::size_t length = 0;
    while ((length = read(names)) + 1 >= names.size()) names.resize(2 * names.size());
    names.resize(length);
    return names;
}

int main(int argc, char* argv[]) {
    fmt::println("UForm {}", uf::version_name());
    fmt::println("- Compiled for: {}", read_names(uf::capabilities_compiled));
    fmt::println("- This machine: {}", read_names(uf::capabilities_available));

    test_statuses();

    fixture_t fixture;
    auto [executor, executor_status] = uf::executor_t::for_ram({.threads = 1}); // the most without OS threads
    expect_true(!executor_status.failed());
    fixture.executor = std::move(executor);
    test_executors_and_arenas(fixture);
    test_training_refusals(fixture);

    // `--no-skips` or `UFORM_NO_SKIPS` turns a skip into exit code 3, read as in the C suites.
    char const* const checkpoint = setting_text(argc, argv, "UFORM_TEST_CHECKPOINT", "--checkpoint");
    bool const refuse_skips = read_flag_setting(argc, argv, "UFORM_NO_SKIPS", "--no-skips");

    // The stub loads any bytes, while the engine reads only the seeded checkpoint it is handed.
    std::uint8_t const arbitrary[] = {'u', 'f', 'o', 'r', 'm'};
    counting_handler_t handler;
    auto [model, model_status] =
        checkpoint
            ? uf::model_t::load_ram({.path = uf::bytes_view(checkpoint), .quantization = uform_dtype_bf16_k},
                                    fixture.executor, handler)
            : uf::model_t::load_ram_buffer({.buffer = uf::bytes_view(arbitrary), .quantization = uform_dtype_bf16_k},
                                           fixture.executor, handler);
    bool const is_bf16_compiled = (uform_encoder_dtypes_compiled() >> uform_dtype_bf16_k) & 1u;
    if (!is_bf16_compiled) {
        expect_true(model_status == uf::status_code_t::unsupported_k && !model.handle());
        fmt::println("- Model cases ... skipped: needs bf16 in UFORM_ENCODER_DTYPES");
        fmt::println("{} failed checks", failed_checks);
        if (failed_checks != 0) return EXIT_FAILURE;
        return refuse_skips ? 3 : EXIT_SUCCESS;
    }
    if (model_status.failed()) {
        // A checkpoint named and refused fails the suite; with none named, the engine loads nothing
        expect_true(!checkpoint);
        fmt::println("- Model cases ... skipped: {}; name a checkpoint with --checkpoint or UFORM_TEST_CHECKPOINT",
                     model_status.note ? model_status.note : "the model failed to load");
        fmt::println("{} failed checks", failed_checks);
        if (failed_checks != 0) return EXIT_FAILURE;
        return refuse_skips ? 3 : EXIT_SUCCESS;
    }
    expect_true(handler.reports != 0);
    fixture.model = std::move(model), fixture.checkpoint = checkpoint;
    auto [description, describe_status] = fixture.model.describe(); // the calling thread
    expect_true(!describe_status.failed());
    fixture.description = description;
    fmt::println("- Model: {} dimensions, {} tokens of context", description.dimensions, description.context);

    test_model_lifecycle(fixture);
    test_text_encode(fixture);
    test_refusals(fixture);
    test_text_choose(fixture);
    test_deferred(fixture);
    test_awaiter(fixture);
    fmt::println("{} failed checks", failed_checks);
    return failed_checks == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
