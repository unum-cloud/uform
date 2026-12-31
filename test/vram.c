/**
 *  @file test/vram.c
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The C interface on one NVIDIA GPU against the same checkpoint on the host: text, pixels
 *      and samples, blocking, deferred and split into slices, each landing within the BFloat16
 *      floor of the RAM outputs.
 *
 *  The token head's vectors and the byte decoder's choices over the same texts land within it too.
 *  A one-process mesh over every visible GPU must report the class they dispatch as. The outputs
 *  land in page-locked host memory, read in place, and in device memory, which this test copies
 *  back with the CUDA driver API.
 *  The checkpoint comes from @c --checkpoint or @c UFORM_TEST_CHECKPOINT, as written by
 *  @c test/tiny_checkpoint.cpp.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#define _GNU_SOURCE // `sched_getaffinity` and `CPU_COUNT`

#include <stdio.h>  // `printf`, `snprintf`
#include <stdlib.h> // `abort`, `exit`, `getenv`, `setenv`, `strtod`, `strtoull`, `malloc`, `free`
#include <string.h> // `memset`, `strlen`
#include <time.h>   // `time` - the seed a random run draws, `timespec_get`

#include <float.h>    // `FLT_MAX`, `FLT_EPSILON`
#include <inttypes.h> // `PRIu64`
#include <math.h>     // `fabsf`, `isfinite`, `isinf`, `INFINITY`, `NAN`
#include <stdbool.h>  // `bool`
#include <stdint.h>   // `uint8_t`, `uint32_t`

#include <cuda.h> // `cuMemcpyDtoH`, the primary context the executor's streams ride

#include "uform/arrow_abi.h" // `ARROW_DEVICE_CUDA`, `ARROW_DEVICE_CUDA_HOST`
#include "uform/uform.h"

#if UFORM_OS_LINUX_
#include <pthread.h> // `pthread_create`
#include <sched.h>   // `sched_getaffinity`, `CPU_COUNT`
#endif
#if UFORM_OS_WINDOWS_
#include <io.h> // `_write`
#else
#include <unistd.h> // `write`, `STDERR_FILENO`
#endif

#define expect_(condition) expect_at((condition), __FILE__, __LINE__, #condition)

/*  region Shared C Checks  */
static size_t failed_checks = 0;
static size_t failed_checks_before_case = 0;
static size_t passed_cases = 0;
static size_t failed_cases = 0;
static size_t skipped_cases = 0;
static char const* current_case = NULL;
static char const* program_name = "";
static uint64_t test_seed = 42;
static double test_scale = 1.0;
static bool refuse_skips = false;

/** SplitMix64's finalizer, a bijection that spreads every input bit over all 64 output bits. */
static inline uint64_t split_mix_bits(uint64_t value) {
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

/** Writes @p text to the standard error through a raw @c write, which a signal handler may call. */
static void write_text(char const* text) {
#if UFORM_OS_WINDOWS_
    (void)!_write(2, text, (unsigned)strlen(text));
#else
    (void)!write(STDERR_FILENO, text, strlen(text));
#endif
}

/** Counts a failed check at @p file : @p line without stopping, so one run lists every mismatch. */
static inline bool expect_at(bool is_met, char const* file, int line, char const* what) {
    if (is_met) return true;
    fflush(stdout);
    char message[512];
    snprintf(message, sizeof message, "  check failed at %s:%d\n    %s\n", file, line, what);
    write_text(message);
    ++failed_checks;
    return false;
}

/** The text of a setting: its @p flag when given, else its environment @p variable , else NULL. */
static inline char const* setting_text(int argc, char** argv, char const* variable, char const* flag) {
    size_t const flag_length = strlen(flag);
    for (int index = 1; index < argc; ++index) {
        if (strcmp(argv[index], flag) == 0)
            return index + 1 < argc && strncmp(argv[index + 1], "--", 2) != 0 ? argv[index + 1] : "1";
        if (strncmp(argv[index], flag, flag_length) == 0 && argv[index][flag_length] == '=')
            return argv[index] + flag_length + 1;
    }
    char const* text = getenv(variable);
    return text && *text ? text : NULL;
}

/** Exits with one line naming a setting that does not parse, so a bad value never runs anything. */
static inline void exit_unparsed(char const* variable, char const* text, char const* expected) {
    char message[512];
    snprintf(message, sizeof message, "%s=\"%s\" does not parse, expected %s\n", variable, text, expected);
    write_text(message);
    exit(1);
}

/** The run's seed: 42 when unset, drawn afresh for @c random , else any unsigned 64-bit value. */
static inline uint64_t read_seed_setting(int argc, char** argv, char const* variable, char const* flag) {
    char const* text = setting_text(argc, argv, variable, flag);
    char* end = NULL;
    if (!text) return 42;
    if (strcmp(text, "random") == 0) return split_mix_bits((uint64_t)time(NULL));
    uint64_t const seed = (uint64_t)strtoull(text, &end, 10);
    if (*end != '\0' || *text == '-') exit_unparsed(variable, text, "an unsigned integer or random");
    return seed;
}

/** A positive real, @p fallback when unset. */
static inline double read_real_setting(int argc, char** argv, char const* variable, char const* flag, double fallback) {
    char const* text = setting_text(argc, argv, variable, flag);
    char* end = NULL;
    if (!text) return fallback;
    double const value = strtod(text, &end);
    if (*end != '\0' || !(value > 0)) exit_unparsed(variable, text, "a positive number like 0.1 or 10");
    return value;
}

/** A switch, @p fallback when unset: 0, false, off and no turn it off, anything else on. */
static inline bool read_flag_setting(int argc, char** argv, char const* variable, char const* flag, bool fallback) {
    char const* text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    return strcmp(text, "0") != 0 && strcmp(text, "false") != 0 && strcmp(text, "off") != 0 && strcmp(text, "no") != 0;
}

/** Fills the settings above from the environment and the command line. */
static void read_test_settings(int argc, char** argv) {
    test_seed = read_seed_setting(argc, argv, "UFORM_SEED", "--seed");
    test_scale = read_real_setting(argc, argv, "UFORM_SCALE", "--scale", 1.0);
    refuse_skips = read_flag_setting(argc, argv, "UFORM_NO_SKIPS", "--no-skips", false);
}

/** Reads the settings and prints the settings line, before the first case. */
static inline void start_test_run(int argc, char** argv) {
    program_name = argc != 0 ? argv[0] : "";
    read_test_settings(argc, argv);
    printf("- Seed: %" PRIu64 ", scale: %g\n", test_seed, test_scale);
}

/** Starts the case @p label. */
static inline void start_test_case(char const* label) {
    current_case = label;
    failed_checks_before_case = failed_checks;
}

/** Ends the case @ref start_test_case began: @p skip_reason when it skipped, NULL when it ran. */
static inline void finish_test_case(char const* skip_reason) {
    size_t const failed = failed_checks - failed_checks_before_case;
    if (skip_reason) {
        ++skipped_cases;
        printf("- %s ... skipped: %s\n", current_case, skip_reason);
    }
    else if (failed == 0) {
        ++passed_cases;
        printf("- %s ... ok\n", current_case);
    }
    else {
        ++failed_cases;
        fflush(stdout);
        char message[512];
        snprintf(message, sizeof message, "- %s ... FAILED: %zu failed check(s)\n", current_case, failed);
        write_text(message);
        snprintf(message, sizeof message, "  rerun: %s --seed %" PRIu64 "\n", program_name, test_seed);
        write_text(message);
    }
    current_case = NULL;
}

/** The exit code: 1 when a case or a check outside any case failed, or nothing ran; 3 when
 *  skips are refused and one happened; else 0. */
static inline int finish_test_run(void) {
    printf("%zu passed, %zu failed, %zu skipped, seed %" PRIu64 "\n", passed_cases, failed_cases, skipped_cases,
           test_seed);
    if (failed_cases != 0 || failed_checks != 0 || passed_cases + skipped_cases == 0) return 1;
    if (skipped_cases != 0 && refuse_skips) return 3;
    return 0;
}
/*  endregion Shared C Checks  */

/** Counts a failed check at @p file : @p line unless @p outcome succeeded, naming why not. */
static bool expect_success_at(uform_outcome_t const* outcome, char const* file, int line) {
    return expect_at(outcome->status == uform_status_success_k, file, line,
                     outcome->message ? outcome->message : uform_status_name(outcome->status));
}

enum { items_count = 4, image_bytes = 17 * 9 * 3 + 40 * 24 * 3 + 64 * 64 * 3 + 5 * 3 * 3 };
enum { samples_count = 1000 + 3000 + 256 + 7 };

/** Every verb's four items, laid as the tapes take them. */
typedef struct inputs_t {
    char texts[700];
    size_t text_offsets[items_count + 1];
    uint8_t pixels[image_bytes];
    size_t pixel_offsets[items_count + 1];
    uint32_t heights[items_count], widths[items_count];
    float samples[samples_count];
    size_t sample_offsets[items_count + 1];
} inputs_t;

static void fill_inputs(inputs_t* inputs) {
    char const* const texts[items_count] = {"hello", "", NULL, "the quick brown fox jumps over the lazy dog"};
    size_t cursor = 0;
    for (size_t item = 0; item != items_count; ++item) {
        inputs->text_offsets[item] = cursor;
        if (texts[item])
            memcpy(inputs->texts + cursor, texts[item], strlen(texts[item])), cursor += strlen(texts[item]);
        else memset(inputs->texts + cursor, 'a', 600), cursor += 600;
    }
    inputs->text_offsets[items_count] = cursor;

    uint32_t const heights[items_count] = {9, 24, 64, 3}, widths[items_count] = {17, 40, 64, 5};
    cursor = 0;
    for (size_t item = 0; item != items_count; ++item) {
        inputs->heights[item] = heights[item], inputs->widths[item] = widths[item];
        inputs->pixel_offsets[item] = cursor;
        cursor += (size_t)heights[item] * widths[item] * 3;
    }
    inputs->pixel_offsets[items_count] = cursor;
    for (size_t byte = 0; byte != image_bytes; ++byte) inputs->pixels[byte] = (uint8_t)(byte * 31 + byte / 97);

    size_t const lengths[items_count] = {1000, 3000, 256, 7};
    cursor = 0;
    for (size_t item = 0; item != items_count; ++item) inputs->sample_offsets[item] = cursor, cursor += lengths[item];
    inputs->sample_offsets[items_count] = cursor;
    for (size_t sample = 0; sample != samples_count; ++sample)
        inputs->samples[sample] = (float)((sample * 37) % 101) / 101.0f - 0.5f;
}

/** The cores the calling thread may run on, or zero where the OS keeps no per-thread mask. */
static int caller_cores(void) {
#if UFORM_OS_LINUX_
    cpu_set_t cores;
    return sched_getaffinity(0, sizeof(cores), &cores) == 0 ? CPU_COUNT(&cores) : 0;
#else
    return 0;
#endif
}

static void test_executor_leaves_its_creator_cores(void) {
    int32_t const device = 0;
    uform_outcome_t outcome = {0};
    uform_executor_t executor = NULL;
    int const cores = caller_cores();
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &executor, .outcome = &outcome, .vram = {&device, 1}});
    expect_success_at(&outcome, __FILE__, __LINE__);
    expect_(caller_cores() == cores);
    uform_executor_free(executor);
}

/** Closes @p trainer , whose GPUs finished with it. */
static void close_trainer(uform_trainer_t trainer) {
    uform_outcome_t outcome = {0};
    uform_trainer_close(&(uform_trainer_close_t) {.trainer = trainer, .outcome = &outcome});
    expect_success_at(&outcome, __FILE__, __LINE__);
}

#if UFORM_OS_LINUX_

/** A mesh closed while a call names it, and what a trainer over it answered last. */
typedef struct {
    uform_mesh_t mesh;
    pthread_t closer;
    bool started;
    size_t completed, total;
    uform_status_t refusal;
} mesh_closing_t;

static void* close_mesh(void* mesh) {
    uform_outcome_t outcome = {0};
    uform_mesh_close(&(uform_mesh_close_t) {.mesh = (uform_mesh_t)mesh, .outcome = &outcome});
    expect_success_at(&outcome, __FILE__, __LINE__);
    return NULL;
}

/** Closes the mesh of the resume reporting here from another thread, which waits for the resume,
 *  and asks for trainers over it until the close is seen or ten seconds pass. */
static uform_continuation_t close_mesh_midway(size_t completed, size_t total, void* state) {
    mesh_closing_t* const closing = (mesh_closing_t*)state;
    closing->completed = completed, closing->total = total;
    if (closing->started) return uform_cancel_k;
    closing->started = pthread_create(&closing->closer, NULL, close_mesh, closing->mesh) == 0;
    uform_trainer_t trainer = NULL;
    uform_outcome_t outcome = {0};
    time_t const deadline = time(NULL) + 10;
    // Without an executor an open mesh answers "device" before any GPU work
    do
        uform_trainer_init_vram(
            &(uform_trainer_init_vram_t) {.trainer = &trainer, .outcome = &outcome, .mesh = closing->mesh});
    while (closing->started && outcome.status == uform_status_device_k && time(NULL) < deadline);
    closing->refusal = outcome.status;
    return uform_cancel_k;
}
#endif

/** A mesh spans every visible GPU, so it gets an executor of its own over all of them; a build
 *  without the trainer has no mesh and refuses one as unsupported. */
static char const* test_mesh_dispatches_as_a_known_class(void) {
    uform_outcome_t outcome = {0};
    int visible = 0;
    int32_t members[64];
    expect_(cuDeviceGetCount(&visible) == CUDA_SUCCESS && visible <= 64);
    for (int member = 0; member != visible; ++member) members[member] = member;
    uform_executor_t box = NULL;
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &box, .outcome = &outcome, .vram = {members, (size_t)visible}});
    expect_success_at(&outcome, __FILE__, __LINE__);
    uform_mesh_t mesh = NULL;
    uform_mesh_bootstrap(&(uform_mesh_bootstrap_t) {.mesh = &mesh, .executor = box, .outcome = &outcome});
    bool const trains = outcome.status != uform_status_unsupported_k;
    if (trains) {
        expect_success_at(&outcome, __FILE__, __LINE__);
        uform_mesh_description_t layout = {0};
        uform_mesh_describe(&(uform_mesh_describe_t) {.mesh = mesh, .outcome = &outcome, .description = &layout});
        expect_success_at(&outcome, __FILE__, __LINE__);
        expect_(layout.gpu_class != uform_gpu_class_unknown_k);
        printf("- Mesh: %zu GPUs dispatching as %s\n", layout.gpus_per_host_domain,
               uform_gpu_class_name(layout.gpu_class));
        // One step trains on two texts, then a closed trainer refuses every later step and a second
        // close does nothing
        char const texts[] = "The quick brown fox jumps over the lazy dogPack my box with five dozen liquor jugs";
        size_t const offsets[] = {0, 43, sizeof(texts) - 1};
        uform_modality_t const modalities[] = {uform_modality_text_k, uform_modality_text_k};
        uform_trainer_step_stats_t stats = {0};
        uform_trainer_t trainer = NULL;
        uform_trainer_init_vram_t init = {
            .trainer = &trainer,
            .executor = box,
            .outcome = &outcome,
            .depth = 2,
            .hidden = 128,
            .batch = {.max_rows_per_device = 2, .max_segments_per_device = 4, .max_columns_per_row = 64},
            .objective = (uform_objective_t)-1,
            .mesh = mesh};
        uform_masking_defaults(&init.masking);
        uform_contrastive_defaults(uform_pair_loss_form_derived_k, &init.contrastive);
        uform_schedule_defaults(&init.schedule);
        init.schedule.steps = 1;
        float const learning_rate = init.schedule.learning_rate;
        uform_trainer_init_vram(&init);
        expect_(outcome.status == uform_status_invalid_argument_k && trainer == NULL);
        init.objective = uform_objective_joint_k;
        // Zero is no request for the default, so a rate that cannot train is refused
        init.schedule.learning_rate = 0.0f;
        uform_trainer_init_vram(&init);
        expect_(outcome.status == uform_status_invalid_argument_k && trainer == NULL);
        init.schedule.learning_rate = learning_rate;
        uform_trainer_init_vram(&init);
        if (expect_success_at(&outcome, __FILE__, __LINE__)) {
            size_t const attract_offsets[] = {0, 1, 2};
            uint32_t const attract_ids[] = {1, 0};
            uform_rows_view_t embeddings = {0};
            uform_trainer_step_t step = {.trainer = trainer,
                                         .executor = box,
                                         .outcome = &outcome,
                                         .count = 2,
                                         .modalities = modalities,
                                         .contents = {texts, offsets, uform_dtype_u8_k},
                                         .relations = {.attract = {attract_offsets, attract_ids}},
                                         .embeddings = &embeddings,
                                         .outputs_dtype = uform_dtype_f32_k,
                                         .stats = &stats};
            // Embeddings land in no missing arena, nor in one of pages the GPU cannot write
            uform_trainer_step(&step);
            expect_(outcome.status == uform_status_uninitialized_k);
            uform_outcome_t made = {0};
            uform_arena_init(&(uform_arena_init_t) {.arena = &step.arena, .outcome = &made});
            expect_success_at(&made, __FILE__, __LINE__);
            uform_trainer_step(&step);
            expect_(outcome.status == uform_status_device_k && !embeddings.data);
            uform_arena_free(step.arena);
            step.embeddings = NULL, step.arena = NULL;
            uform_trainer_step(&step);
            expect_success_at(&outcome, __FILE__, __LINE__);
            expect_(stats.step == 1 && isfinite(stats.loss) && stats.loss > 0.0f);
            printf("- Trained: step %zu, loss %.3f\n", stats.step, stats.loss);
            // Without a GPU executor neither verb runs
            uform_executor_t host = NULL;
            uform_executor_for_ram(&(uform_executor_for_ram_t) {.executor = &host, .outcome = &made, .threads = 1});
            expect_success_at(&made, __FILE__, __LINE__);
            uform_executor_t const misplaced[] = {NULL, host};
            for (size_t index = 0; index != 2; ++index) {
                step.executor = misplaced[index], step.embeddings = &embeddings;
                embeddings.data = texts, stats.step = 1; // left by an earlier step, and cleared by a refusal
                uform_trainer_step(&step);
                expect_(outcome.status == uform_status_device_k && !embeddings.data && !stats.step);
                uform_trainer_save(&(uform_trainer_save_t) {.trainer = trainer,
                                                            .executor = misplaced[index],
                                                            .outcome = &outcome,
                                                            .path = {(uform_byte_t const*)"unwritten", 9}});
                expect_(outcome.status == uform_status_device_k);
            }
            uform_executor_free(host);
            // A closed arena is refused even by a step landing nothing there
            step.executor = box, step.embeddings = NULL;
            uform_arena_init(&(uform_arena_init_t) {.arena = &step.arena,
                                                    .executor = box,
                                                    .residency = uform_residency_ram_k,
                                                    .outcome = &made});
            expect_success_at(&made, __FILE__, __LINE__);
            uform_arena_close(&(uform_arena_close_t) {.arena = step.arena, .outcome = &made});
            expect_success_at(&made, __FILE__, __LINE__);
            uform_trainer_step(&step);
            expect_(outcome.status == uform_status_uninitialized_k);
            uform_arena_free(step.arena);
            char const saved[] = "uform_test_vram_mesh.safetensors";
            init.resume = (uform_bytes_view_t) {(uform_byte_t const*)saved, sizeof(saved) - 1};
            uform_trainer_save(
                &(uform_trainer_save_t) {.trainer = trainer, .executor = box, .outcome = &made, .path = init.resume});
            expect_success_at(&made, __FILE__, __LINE__);
            close_trainer(trainer);
            uform_trainer_step(&(uform_trainer_step_t) {.trainer = trainer, .executor = box, .outcome = &outcome});
            expect_(outcome.status == uform_status_uninitialized_k);
            close_trainer(trainer);
            uform_trainer_free(trainer);
#if UFORM_OS_LINUX_
            // A closed mesh is refused by name rather than replaced by a mesh of the trainer's own
            mesh_closing_t closing = {.mesh = mesh};
            init.progress = (uform_progress_t) {close_mesh_midway, &closing, 1};
            uform_trainer_init_vram(&init);
            expect_(outcome.status == uform_status_cancelled_k && trainer == NULL);
            expect_(closing.started && closing.completed == closing.total);
            expect_(closing.refusal == uform_status_uninitialized_k);
            if (closing.started) pthread_join(closing.closer, NULL);
            close_mesh(mesh);
            layout.gpus_per_host_domain = 7; // cleared by the refusal
            uform_mesh_describe(&(uform_mesh_describe_t) {.mesh = mesh, .outcome = &outcome, .description = &layout});
            expect_(outcome.status == uform_status_uninitialized_k && !layout.gpus_per_host_domain);
#endif
            remove(saved);
        }
        uform_mesh_free(mesh);
    }
    uform_executor_free(box);
    return trains ? NULL : "built without UFORM_BUILD_TRAIN";
}

/** On one GPU a deferred step naming no output returns while its device works, holding the executor
 *  until its stream finishes it, whatever context the caller left current; a blocking step leaves
 *  the stream idle, a step reporting stats is final on return, and a close waits a step out. */
static char const* test_deferred_step_returns_before_its_gpu(void) {
    int32_t const device = 0;
    uform_outcome_t outcome = {0}, refused = {0};
    uform_executor_t executor = NULL;
    uform_trainer_t trainer = NULL;
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &executor, .outcome = &outcome, .vram = {&device, 1}});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return NULL;
    // Wide enough that the device still works long after the host queued a step
    uform_trainer_init_vram_t init = {
        .trainer = &trainer,
        .executor = executor,
        .outcome = &outcome,
        .depth = 4,
        .hidden = 512,
        .batch = {.max_rows_per_device = 32, .max_segments_per_device = 64, .max_columns_per_row = 1024},
        .objective = uform_objective_joint_k};
    uform_masking_defaults(&init.masking);
    uform_contrastive_defaults(uform_pair_loss_form_derived_k, &init.contrastive);
    uform_schedule_defaults(&init.schedule);
    init.schedule.steps = 8;
    uform_trainer_init_vram(&init);
    if (outcome.status == uform_status_unsupported_k)
        return uform_executor_free(executor), "built without UFORM_BUILD_TRAIN";
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return uform_executor_free(executor), NULL;

    char const texts[] = "The quick brown fox jumps over the lazy dogPack my box with five dozen liquor jugs";
    size_t const offsets[] = {0, 43, sizeof(texts) - 1}, attract_offsets[] = {0, 1, 2};
    uint32_t const attract_ids[] = {1, 0};
    uform_modality_t const modalities[] = {uform_modality_text_k, uform_modality_text_k};
    uform_trainer_step_stats_t stats = {0};
    void* stream = NULL;
    uform_executor_stream(&(uform_executor_stream_t) {.executor = executor, .outcome = &outcome, .stream = &stream});
    expect_success_at(&outcome, __FILE__, __LINE__);
    uform_trainer_step_t step = {.trainer = trainer,
                                 .executor = executor,
                                 .outcome = &outcome,
                                 .count = 2,
                                 .modalities = modalities,
                                 .contents = {texts, offsets, uform_dtype_u8_k},
                                 .relations = {.attract = {attract_offsets, attract_ids, NULL}}};
    uform_trainer_step(&step);
    expect_(cuStreamQuery((CUstream)stream) == CUDA_SUCCESS);
    expect_success_at(&outcome, __FILE__, __LINE__);

    CUcontext context = NULL, left = NULL;
    expect_(cuCtxGetCurrent(&context) == CUDA_SUCCESS && cuCtxSetCurrent(NULL) == CUDA_SUCCESS);
    step.completion = uform_completion_deferred_k;
    uform_trainer_step(&step);
    expect_(uform_outcome_status(&outcome) == uform_status_deferred_k);
    expect_(cuCtxGetCurrent(&left) == CUDA_SUCCESS && left == NULL && cuCtxSetCurrent(context) == CUDA_SUCCESS);
    uform_trainer_step_t second = step;
    second.outcome = &refused;
    uform_trainer_step(&second);
    expect_(refused.status == uform_status_contended_k);
    uform_trainer_save_t save = {.trainer = trainer,
                                 .executor = executor,
                                 .outcome = &refused,
                                 .path = {(uform_byte_t const*)"unwritten", 9}};
    uform_trainer_save(&save);
    expect_(refused.status == uform_status_contended_k);
    expect_(cuStreamQuery((CUstream)stream) == CUDA_ERROR_NOT_READY);
    expect_(uform_outcome_wait(&outcome) == uform_status_success_k);

    // Embeddings in a dtype none land as are refused before the weights move, so the count holds
    uform_arena_t arena = NULL;
    uform_arena_init(&(uform_arena_init_t) {.arena = &arena,
                                            .executor = executor,
                                            .residency = uform_residency_vram_k,
                                            .outcome = &refused});
    expect_success_at(&refused, __FILE__, __LINE__);
    uform_rows_view_t embeddings = {.data = &refused};
    uform_trainer_step_t unlandable = step;
    unlandable.outcome = &refused, unlandable.completion = uform_completion_blocking_k;
    unlandable.arena = arena, unlandable.embeddings = &embeddings, unlandable.outputs_dtype = uform_dtype_i8_k;
    uform_trainer_step(&unlandable);
    expect_(refused.status == uform_status_unsupported_k && embeddings.data == NULL);
    expect_(uform_arena_generation(arena) == 0);
    uform_arena_free(arena);

    step.stats = &stats;
    uform_trainer_step(&step);
    expect_(uform_outcome_status(&outcome) == uform_status_success_k && stats.step == 3 && isfinite(stats.loss));

    step.stats = NULL;
    uform_trainer_step(&step);
    close_trainer(trainer);
    expect_(uform_outcome_status(&outcome) == uform_status_success_k);
    uform_trainer_free(trainer);
    uform_executor_free(executor);
    return NULL;
}

/** The choices loss of the first step of a run whose Brier term weighs @p brier_weight. */
static float choices_loss_of(uform_executor_t executor, float brier_weight, uform_outcome_t* outcome) {
    char const state[] = "Is the sky blue?";
    size_t const offsets[] = {0, sizeof(state) - 1}, answers_offsets[] = {0, 2};
    float const targets[] = {0.9f, 0.1f};
    uform_modality_t const modality = uform_modality_text_k;
    uform_trainer_step_stats_t stats = {0};
    uform_trainer_t trainer = NULL;
    uform_trainer_init_vram_t init = {.trainer = &trainer,
                                      .executor = executor,
                                      .outcome = outcome,
                                      .depth = 2,
                                      .hidden = 128,
                                      .batch = {.max_rows_per_device = 2, // choices need as many tokens as the width
                                                .max_segments_per_device = 2,
                                                .max_columns_per_row = 64,
                                                .max_choices_per_item = 2},
                                      .objective = uform_objective_masked_k,
                                      .choices = {.weight = 1.0f, .brier_weight = brier_weight}};
    uform_masking_defaults(&init.masking);
    uform_schedule_defaults(&init.schedule);
    init.schedule.steps = 1;
    uform_trainer_init_vram(&init);
    if (outcome->status != uform_status_success_k) return 0.0f;
    uform_trainer_step(&(uform_trainer_step_t) {.trainer = trainer,
                                                .executor = executor,
                                                .outcome = outcome,
                                                .count = 1,
                                                .modalities = &modality,
                                                .contents = {state, offsets, uform_dtype_u8_k},
                                                .choices = {"yn", answers_offsets, uform_dtype_u8_k},
                                                .choice_targets = {targets, answers_offsets, uform_dtype_f32_k},
                                                .stats = &stats});
    uform_trainer_free(trainer);
    return stats.choices_loss;
}

/** A Brier weight of zero trains the soft cross-entropy alone, never the default. */
static char const* test_zero_brier_weight_drops_its_term(void) {
    if (!uform_training_compiled()) return "built without UFORM_BUILD_TRAIN";
    int32_t const device = 0;
    uform_outcome_t outcome = {0};
    uform_executor_t executor = NULL;
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &executor, .outcome = &outcome, .vram = {&device, 1}});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return NULL;
    float const alone = choices_loss_of(executor, 0.0f, &outcome);
    expect_success_at(&outcome, __FILE__, __LINE__);
    float const both = choices_loss_of(executor, 0.5f, &outcome);
    expect_success_at(&outcome, __FILE__, __LINE__);
    expect_(alone > 0.0f && both > alone);
    printf("- Choices loss: %.4f with a Brier weight of 0, %.4f with 0.5\n", alone, both);
    uform_executor_free(executor);
    return NULL;
}

/** The contrastive loss under @p form of a step whose GPU holds repel edges and no attract: two
 *  texts repel each other, and the one attract edge names an empty text, which no GPU holds. */
static float repels_loss_of(uform_executor_t executor, uform_pair_loss_form_t form, uform_outcome_t* outcome) {
    char const texts[] = "The quick brown fox jumps over the lazy dogPack my box with five dozen liquor jugs";
    size_t const offsets[] = {0, 43, sizeof(texts) - 1, sizeof(texts) - 1};
    uform_modality_t const modalities[] = {uform_modality_text_k, uform_modality_text_k, uform_modality_text_k};
    size_t const attract_offsets[] = {0, 1, 1, 1}, repel_offsets[] = {0, 1, 2, 2};
    uint32_t const attract_ids[] = {2}, repel_ids[] = {1, 0};
    uform_trainer_step_stats_t stats = {0};
    uform_trainer_t trainer = NULL;
    uform_trainer_init_vram_t init = {
        .trainer = &trainer,
        .executor = executor,
        .outcome = outcome,
        .depth = 2,
        .hidden = 128,
        .batch = {.max_rows_per_device = 2, .max_segments_per_device = 4, .max_columns_per_row = 64},
        .objective = uform_objective_contrastive_k};
    uform_contrastive_defaults(form, &init.contrastive);
    init.contrastive.negatives = uform_negatives_named_k;
    uform_schedule_defaults(&init.schedule);
    init.schedule.steps = 1;
    uform_trainer_init_vram(&init);
    if (outcome->status != uform_status_success_k) return NAN;
    uform_trainer_step(&(uform_trainer_step_t) {
        .trainer = trainer,
        .executor = executor,
        .outcome = outcome,
        .count = 3,
        .modalities = modalities,
        .contents = {texts, offsets, uform_dtype_u8_k},
        .relations = {.attract = {attract_offsets, attract_ids}, .repel = {repel_offsets, repel_ids}},
        .stats = &stats});
    uform_trainer_free(trainer);
    return stats.contrastive_loss;
}

/** A GPU left with repel edges alone pushes them apart under the balanced form, trains nothing
 *  under the others, and pulls no text to its own copy under any. */
static char const* test_repels_hold_without_an_attract(void) {
    if (!uform_training_compiled()) return "built without UFORM_BUILD_TRAIN";
    int32_t const device = 0;
    uform_outcome_t outcome = {0};
    uform_executor_t executor = NULL;
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &executor, .outcome = &outcome, .vram = {&device, 1}});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return NULL;
    // A text pulled to its own copy costs log(1 + 1/e) = 0.313, the least a repelled pair can cost
    float const balanced = repels_loss_of(executor, uform_pair_loss_form_balanced_k, &outcome);
    expect_success_at(&outcome, __FILE__, __LINE__);
    expect_(balanced > 0.32f);
    uform_pair_loss_form_t const relative[] = {uform_pair_loss_form_ranked_k, uform_pair_loss_form_sigmoid_k};
    for (size_t index = 0; index != 2; ++index) {
        float const loss = repels_loss_of(executor, relative[index], &outcome);
        expect_success_at(&outcome, __FILE__, __LINE__);
        expect_(loss == 0.0f);
    }
    uform_executor_free(executor);
    return NULL;
}

/** A load names its device by its position in the listing, which the name CUDA gives it reads. */
static void test_model_loads_on_every_listed_position(uform_bytes_view_t path) {
    uform_outcome_t outcome = {0};
    uform_gpu_device_t listed[64];
    size_t listed_count = 0;
    uform_gpu_devices(&(uform_gpu_devices_t) {.outcome = &outcome,
                                              .devices = listed,
                                              .devices_capacity = 64,
                                              .devices_count = &listed_count});
    expect_success_at(&outcome, __FILE__, __LINE__);
    for (size_t position = 0; position != listed_count && position != 64; ++position) {
        char name[32];
        int32_t device = -1;
        snprintf(name, sizeof name, "%s:%u", listed[position].vendor == uform_gpu_vendor_nvidia_k ? "cuda" : "rocm",
                 listed[position].vendor_ordinal);
        expect_(uform_device_from_name((uform_bytes_view_t) {(uform_byte_t const*)name, strlen(name)}, &device) ==
                    uform_status_success_k &&
                device == (int32_t)position);
        uform_executor_t single = NULL;
        uform_model_t replica = NULL;
        uform_executor_for_vram(
            &(uform_executor_for_vram_t) {.executor = &single, .outcome = &outcome, .vram = {&device, 1}});
        expect_success_at(&outcome, __FILE__, __LINE__);
        uform_model_load_vram_t load = {.model = &replica,
                                        .executor = single,
                                        .outcome = &outcome,
                                        .path = path,
                                        .vram = {&device, 1},
                                        .gpu_class_ceiling = (uform_gpu_class_t)-1,
                                        .quantization = uform_dtype_bf16_k};
        uform_model_load_vram(&load);
        expect_(outcome.status == uform_status_invalid_argument_k && replica == NULL);
        load.gpu_class_ceiling = uform_gpu_class_unknown_k;
        uform_model_load_vram(&load);
        expect_success_at(&outcome, __FILE__, __LINE__);
        uform_model_free(replica);
        uform_executor_free(single);
    }
}

/** A model with the executor and arena that run it. */
typedef struct {
    uform_model_t model;
    uform_executor_t executor;
    uform_arena_t arena;
} loaded_model_t;

/** A load without an executor returns final, even deferred, and its model encodes on @p gpu 's
 *  executor what @p gpu 's model does. */
static void test_model_loads_without_an_executor(loaded_model_t gpu, uform_bytes_view_t path, int32_t device) {
    static inputs_t inputs;
    fill_inputs(&inputs);
    uform_outcome_t outcome = {0};
    uform_model_t alone = NULL;
    uform_model_load_vram(&(uform_model_load_vram_t) {.model = &alone,
                                                      .outcome = &outcome,
                                                      .completion = uform_completion_deferred_k,
                                                      .path = path,
                                                      .vram = {&device, 1},
                                                      .quantization = uform_dtype_bf16_k});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return;
    uform_model_t const models[2] = {gpu.model, alone};
    uform_arena_t arenas[2] = {NULL, NULL};
    uform_rows_view_t rows[2] = {{0}, {0}};
    for (size_t side = 0; side != 2; ++side) {
        uform_arena_init(&(uform_arena_init_t) {.arena = &arenas[side],
                                                .executor = gpu.executor,
                                                .residency = uform_residency_ram_k,
                                                .outcome = &outcome});
        expect_success_at(&outcome, __FILE__, __LINE__);
        uform_text_encode(&(uform_text_encode_t) {.model = models[side],
                                                  .executor = gpu.executor,
                                                  .outcome = &outcome,
                                                  .count = items_count,
                                                  .texts = {inputs.texts, inputs.text_offsets, uform_dtype_u8_k},
                                                  .embeddings = &rows[side],
                                                  .arena = arenas[side],
                                                  .outputs_dtype = uform_dtype_f32_k});
        expect_success_at(&outcome, __FILE__, __LINE__);
    }
    if (expect_(rows[0].data && rows[1].data))
        expect_(memcmp(rows[0].data, rows[1].data, rows[0].columns * sizeof(float)) == 0);
    uform_arena_free(arenas[0]), uform_arena_free(arenas[1]);
    uform_model_free(alone);
}

/** Whether the calling thread still has no context current, which every call below must leave. */
static bool no_context_is_current(void) {
    CUcontext current = NULL;
    return cuCtxGetCurrent(&current) == CUDA_SUCCESS && !current;
}

/** Calls that open, use or free the device leave the caller's context current, here none. */
static void test_calls_leave_the_callers_context(uform_bytes_view_t path) {
    static inputs_t inputs;
    fill_inputs(&inputs);
    CUcontext context = NULL;
    int32_t const device = 0;
    uform_outcome_t outcome = {0};
    uform_rows_view_t embeddings = {0};
    loaded_model_t gpu = {0};
    expect_(cuCtxGetCurrent(&context) == CUDA_SUCCESS && cuCtxSetCurrent(NULL) == CUDA_SUCCESS);
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &gpu.executor, .outcome = &outcome, .vram = {&device, 1}});
    expect_(expect_success_at(&outcome, __FILE__, __LINE__) && no_context_is_current());
    uform_model_load_vram(&(uform_model_load_vram_t) {.model = &gpu.model,
                                                      .executor = gpu.executor,
                                                      .outcome = &outcome,
                                                      .path = path,
                                                      .vram = {&device, 1},
                                                      .quantization = uform_dtype_bf16_k});
    expect_(expect_success_at(&outcome, __FILE__, __LINE__) && no_context_is_current());
    uform_arena_init(&(uform_arena_init_t) {.arena = &gpu.arena,
                                            .executor = gpu.executor,
                                            .residency = uform_residency_ram_k,
                                            .outcome = &outcome});
    uform_text_encode(&(uform_text_encode_t) {.model = gpu.model,
                                              .executor = gpu.executor,
                                              .outcome = &outcome,
                                              .count = items_count,
                                              .texts = {inputs.texts, inputs.text_offsets, uform_dtype_u8_k},
                                              .embeddings = &embeddings,
                                              .arena = gpu.arena,
                                              .outputs_dtype = uform_dtype_f32_k});
    expect_(expect_success_at(&outcome, __FILE__, __LINE__) && no_context_is_current());
    uform_executor_drain(&(uform_executor_drain_t) {.executor = gpu.executor, .outcome = &outcome});
    expect_(no_context_is_current());
    uform_arena_free(gpu.arena), expect_(no_context_is_current());
    uform_model_free(gpu.model), expect_(no_context_is_current());
    uform_executor_free(gpu.executor), expect_(no_context_is_current());
    expect_(cuCtxSetCurrent(context) == CUDA_SUCCESS);
}

/** The largest relative difference a GPU output may show against the host's, from
 *  BFloat16 rounding alone. */
static float const tolerance = 0.05f;

/** The verbs this test drives, all over decoded inputs. */
typedef enum verb_t { verb_text_k, verb_pixels_k, verb_samples_k } verb_t;

static char const* const verb_names[] = {"text", "pixels", "samples"};

/** One call's outputs as it lands them, in host or device memory. */
typedef struct landed_t {
    uform_outcome_t outcome;
    uform_rows_view_t embeddings;
    uform_rows_tape_view_t states;
    size_t tokens;
} landed_t;

/** Runs @p verb over @p inputs into @p landed and returns with the call final: a blocking call runs
 *  inline, and a deferred one on one GPU, finished by the stream, is waited on before its stats,
 *  which live in this frame, go out of scope. */
static void encode(verb_t verb, inputs_t const* inputs, uform_model_t model, uform_executor_t executor,
                   uform_arena_t arena, uform_completion_t completion, uform_progress_t progress, landed_t* landed) {
    memset(landed, 0, sizeof(*landed));
    uform_encode_stats_t stats = {0};
    switch (verb) {
    case verb_text_k:
        uform_text_encode(&(uform_text_encode_t) {.model = model,
                                                  .executor = executor,
                                                  .outcome = &landed->outcome,
                                                  .completion = completion,
                                                  .count = items_count,
                                                  .texts = {inputs->texts, inputs->text_offsets, uform_dtype_u8_k},
                                                  .embeddings = &landed->embeddings,
                                                  .states = &landed->states,
                                                  .arena = arena,
                                                  .outputs_dtype = uform_dtype_f32_k,
                                                  .progress = progress,
                                                  .stats = &stats});
        break;
    case verb_pixels_k:
        uform_image_encode_pixels(
            &(uform_image_encode_pixels_t) {.model = model,
                                            .executor = executor,
                                            .outcome = &landed->outcome,
                                            .completion = completion,
                                            .count = items_count,
                                            .pixels = {inputs->pixels, inputs->pixel_offsets, uform_dtype_u8_k},
                                            .heights = inputs->heights,
                                            .widths = inputs->widths,
                                            .embeddings = &landed->embeddings,
                                            .states = &landed->states,
                                            .arena = arena,
                                            .outputs_dtype = uform_dtype_f32_k,
                                            .progress = progress,
                                            .stats = &stats});
        break;
    case verb_samples_k:
        uform_audio_encode_samples(
            &(uform_audio_encode_samples_t) {.model = model,
                                             .executor = executor,
                                             .outcome = &landed->outcome,
                                             .completion = completion,
                                             .count = items_count,
                                             .samples = {inputs->samples, inputs->sample_offsets, uform_dtype_f32_k},
                                             .sample_rate = 16000,
                                             .embeddings = &landed->embeddings,
                                             .states = &landed->states,
                                             .arena = arena,
                                             .outputs_dtype = uform_dtype_f32_k,
                                             .progress = progress,
                                             .stats = &stats});
        break;
    }
    // A deferred encode may still read deferred until its stream finishes it
    if (completion == uform_completion_deferred_k) {
        uform_status_t const submitted = uform_outcome_status(&landed->outcome);
        expect_(submitted == uform_status_deferred_k || submitted == uform_status_success_k);
        uform_outcome_wait(&landed->outcome);
    }
    expect_(landed->outcome.status != uform_status_deferred_k);
    landed->tokens = stats.tokens;
}

/** One call's outputs copied into host memory. */
typedef struct fetched_t {
    float* embeddings;
    float* states;
    size_t offsets[items_count + 1];
    size_t tokens;
} fetched_t;

/** Copies @p bytes to the host, false and a failed check on a null pointer or a failed copy. */
static bool copy_out(void* target, void const* source, size_t bytes, bool is_on_device) {
    if (!bytes) return true;
    if (!expect_(target != NULL && source != NULL)) return false;
    if (!is_on_device) {
        memcpy(target, source, bytes);
        return true;
    }
    return expect_(cuMemcpyDtoH(target, (CUdeviceptr)source, bytes) == CUDA_SUCCESS);
}

/** The landed outputs on the host, or all null when any read failed. */
static fetched_t fetch(landed_t const* landed, size_t dimensions, bool is_on_device) {
    fetched_t fetched = {0};
    if (!expect_(landed->tokens != 0)) return fetched;
    fetched.tokens = landed->tokens;
    fetched.embeddings = malloc(items_count * dimensions * sizeof(float));
    fetched.states = malloc(landed->tokens * dimensions * sizeof(float));
    size_t const row_bytes = dimensions * sizeof(float);
    uform_rows_view_t const embeddings = landed->embeddings, states = landed->states.rows;
    bool const is_read = expect_(embeddings.stride == row_bytes && embeddings.columns == dimensions &&
                                 embeddings.dtype == uform_dtype_f32_k) &&
                         expect_(states.stride == row_bytes && states.columns == dimensions &&
                                 states.dtype == uform_dtype_f32_k) &&
                         copy_out(fetched.offsets, landed->states.offsets, sizeof(fetched.offsets), is_on_device) &&
                         expect_(fetched.offsets[items_count] == landed->tokens) &&
                         copy_out(fetched.embeddings, landed->embeddings.data, items_count * row_bytes, is_on_device) &&
                         copy_out(fetched.states, landed->states.rows.data, landed->tokens * row_bytes, is_on_device);
    if (is_read) return fetched;
    free(fetched.embeddings), free(fetched.states);
    return (fetched_t) {0};
}

/** The largest over rows of the row's largest absolute difference relative to the reference
 *  row's largest value. */
static float relative_error(float const* rows, float const* reference, size_t count, size_t dimensions) {
    float worst = 0.0f;
    for (size_t row = 0; row != count; ++row) {
        float difference = 0.0f, scale = 0.0f;
        for (size_t column = 0; column != dimensions; ++column) {
            float const actual = rows[row * dimensions + column], expected = reference[row * dimensions + column];
            if (!isfinite(actual) || !isfinite(expected)) return INFINITY;
            float const delta = fabsf(actual - expected);
            difference = delta > difference ? delta : difference;
            scale = fabsf(expected) > scale ? fabsf(expected) : scale;
        }
        // Halving rows and scale keeps the ratio and brings a difference past FLT_MAX back in range
        if (isinf(difference)) {
            difference = 0.0f;
            for (size_t column = 0; column != dimensions; ++column) {
                size_t const index = row * dimensions + column;
                float const delta = fabsf(0.5f * rows[index] - 0.5f * reference[index]);
                difference = delta > difference ? delta : difference;
            }
            scale *= 0.5f;
        }
        float const relative = scale > 0.0f ? difference / scale : difference;
        worst = relative > worst ? relative : worst;
    }
    return worst;
}

enum { choices_count = 2 + 3 + 4 + 2 };
static uint8_t const choice_bytes[choices_count] = {'y', 'n', 'A', 'B', 'C', '0', '1', '2', '3', 's', 't'};
static size_t const choice_offsets[items_count + 1] = {0, 2, 5, 9, 11};

/** The token head's vectors and the byte decoder's choices over the texts, copied to the host. */
typedef struct heads_t {
    float* token_vectors;
    size_t token_offsets[items_count + 1];
    float probabilities[choices_count];
} heads_t;

static heads_t read_heads(inputs_t const* inputs, uform_model_t model, uform_executor_t executor, uform_arena_t arena,
                          size_t token_width, bool is_on_device) {
    heads_t heads = {0};
    uform_outcome_t outcome = {0};
    uform_tape_view_t const texts = {inputs->texts, inputs->text_offsets, uform_dtype_u8_k};
    uform_rows_tape_view_t token_vectors = {0};
    uform_encode_stats_t stats = {0};
    uform_text_encode(&(uform_text_encode_t) {.model = model,
                                              .executor = executor,
                                              .outcome = &outcome,
                                              .count = items_count,
                                              .texts = texts,
                                              .token_vectors = &token_vectors,
                                              .arena = arena,
                                              .outputs_dtype = uform_dtype_f32_k,
                                              .stats = &stats});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return heads;
    bool is_read = expect_(token_vectors.rows.stride == token_width * sizeof(float) &&
                           token_vectors.rows.columns == token_width &&
                           token_vectors.rows.dtype == uform_dtype_f32_k) &&
                   copy_out(heads.token_offsets, token_vectors.offsets, sizeof(heads.token_offsets), is_on_device) &&
                   expect_(stats.tokens != 0 && heads.token_offsets[items_count] == stats.tokens);
    if (is_read) {
        size_t const tokens = stats.tokens;
        heads.token_vectors = malloc(tokens * token_width * sizeof(float));
        is_read = expect_(heads.token_vectors != NULL) && copy_out(heads.token_vectors, token_vectors.rows.data,
                                                                   tokens * token_width * sizeof(float), is_on_device);
    }
    if (!is_read) {
        free(heads.token_vectors);
        return (heads_t) {0};
    }

    uform_tape_view_t probabilities = {0};
    uform_text_choose(&(uform_text_choose_t) {.model = model,
                                              .executor = executor,
                                              .outcome = &outcome,
                                              .count = items_count,
                                              .texts = texts,
                                              .choices = {choice_bytes, choice_offsets, uform_dtype_u8_k},
                                              .probabilities = &probabilities,
                                              .arena = arena});
    size_t probability_offsets[items_count + 1];
    if (!expect_success_at(&outcome, __FILE__, __LINE__) || !expect_(probabilities.dtype == uform_dtype_f32_k) ||
        !copy_out(probability_offsets, probabilities.offsets, sizeof(probability_offsets), is_on_device) ||
        !expect_(memcmp(probability_offsets, choice_offsets, sizeof(choice_offsets)) == 0) ||
        !copy_out(heads.probabilities, probabilities.data, sizeof(heads.probabilities), is_on_device)) {
        free(heads.token_vectors);
        return (heads_t) {0};
    }
    return heads;
}

static uform_continuation_t carry_on(size_t completed, size_t total, void* state) {
    expect_(completed <= total);
    ++*(size_t*)state;
    return uform_continue_k;
}

/** The GPU model's outputs in an arena of @p residency , against the host model's. */
static void test_vram_matches_ram_within_the_bfloat16_floor(loaded_model_t host, loaded_model_t gpu,
                                                            uform_residency_t residency,
                                                            uform_model_description_t const* description) {
    bool const is_on_device = residency == uform_residency_vram_k;
    int32_t device_type = 0;
    int64_t device_id = -1;
    uform_arena_device(gpu.arena, &device_type, &device_id);
    expect_(uform_arena_residency(gpu.arena) == residency && device_id == 0 &&
            device_type == (is_on_device ? ARROW_DEVICE_CUDA : ARROW_DEVICE_CUDA_HOST));
    float const finite = 1.0f, not_a_number = NAN, infinity = INFINITY, negative_infinity = -INFINITY;
    expect_(relative_error(&not_a_number, &finite, 1, 1) == INFINITY);
    expect_(relative_error(&finite, &infinity, 1, 1) == INFINITY);
    expect_(relative_error(&negative_infinity, &negative_infinity, 1, 1) == INFINITY);
    float const extreme_row[] = {FLT_MAX, 0.0f}, extreme_reference[] = {-FLT_MAX / 2.0f, FLT_MAX};
    expect_(fabsf(relative_error(extreme_row, extreme_reference, 1, 2) - 1.5f) <= FLT_EPSILON);

    static inputs_t inputs;
    fill_inputs(&inputs);
    size_t const dimensions = description->dimensions;
    float worst = 0.0f;
    for (verb_t verb = verb_text_k; verb <= verb_samples_k; ++verb) {
        landed_t landed;
        uform_progress_t const quiet = {0};
        encode(verb, &inputs, host.model, host.executor, host.arena, uform_completion_blocking_k, quiet, &landed);
        if (!expect_success_at(&landed.outcome, __FILE__, __LINE__)) return;
        fetched_t const reference = fetch(&landed, dimensions, false);
        if (!reference.embeddings) return;

        char const* const runs[] = {"blocking", "deferred", "two slices"};
        for (size_t run = 0; run != 3; ++run) {
            size_t reports = 0;
            uform_progress_t const progress = {run == 2 ? carry_on : NULL, &reports, 2};
            uform_completion_t const completion = run == 1 ? uform_completion_deferred_k : uform_completion_blocking_k;
            encode(verb, &inputs, gpu.model, gpu.executor, gpu.arena, completion, progress, &landed);
            // A shorter device output would be read past its end below
            if (!expect_success_at(&landed.outcome, __FILE__, __LINE__) ||
                !expect_(landed.tokens == reference.tokens)) {
                free(reference.embeddings), free(reference.states);
                return;
            }
            fetched_t const fetched = fetch(&landed, dimensions, is_on_device);
            if (!fetched.embeddings) {
                free(reference.embeddings), free(reference.states);
                return;
            }
            expect_(memcmp(fetched.offsets, reference.offsets, sizeof(fetched.offsets)) == 0);
            expect_(run != 2 || reports == 2);
            float const embeddings = relative_error(fetched.embeddings, reference.embeddings, items_count, dimensions);
            float const states = relative_error(fetched.states, reference.states, reference.tokens, dimensions);
            printf("%-8s %-10s tokens %4zu: max relative error embeddings %.5f, states %.5f\n", verb_names[verb],
                   runs[run], fetched.tokens, embeddings, states);
            worst = embeddings > worst ? embeddings : worst;
            worst = states > worst ? states : worst;
            free(fetched.embeddings), free(fetched.states);
        }
        free(reference.embeddings), free(reference.states);
    }

    size_t const token_width = description->token_width;
    heads_t const reference = read_heads(&inputs, host.model, host.executor, host.arena, token_width, false);
    if (!reference.token_vectors) return;
    heads_t const fetched = read_heads(&inputs, gpu.model, gpu.executor, gpu.arena, token_width, is_on_device);
    if (!fetched.token_vectors ||
        !expect_(memcmp(fetched.token_offsets, reference.token_offsets, sizeof(fetched.token_offsets)) == 0)) {
        free(fetched.token_vectors), free(reference.token_vectors);
        return;
    }
    float const token_vectors = relative_error(fetched.token_vectors, reference.token_vectors,
                                               reference.token_offsets[items_count], token_width);
    float probabilities = 0.0f;
    for (size_t item = 0; item != items_count; ++item) {
        float fetched_sum = 0.0f, reference_sum = 0.0f;
        for (size_t choice = choice_offsets[item]; choice != choice_offsets[item + 1]; ++choice) {
            float const delta = fabsf(fetched.probabilities[choice] - reference.probabilities[choice]);
            probabilities = delta > probabilities ? delta : probabilities;
            fetched_sum += fetched.probabilities[choice], reference_sum += reference.probabilities[choice];
        }
        expect_(fabsf(fetched_sum - 1.0f) < 1e-3f && fabsf(reference_sum - 1.0f) < 1e-3f);
    }
    printf("heads    blocking   tokens %4zu: max relative error token vectors %.5f, probabilities %.5f\n",
           reference.token_offsets[items_count], token_vectors, probabilities);
    worst = token_vectors > worst ? token_vectors : worst;
    worst = probabilities > worst ? probabilities : worst;
    free(fetched.token_vectors), free(reference.token_vectors);
    expect_(worst <= tolerance);
}

/** With the executor's stream held behind a value this test writes last, a deferred encode into an
 *  arena of @p residency returns before its device work ran, and work queued behind the encode on
 *  that stream reads its outputs where they landed; a deferred choice returns the same way. */
static void test_deferred_encode_returns_while_the_stream_waits(loaded_model_t gpu, uform_residency_t residency,
                                                                size_t dimensions) {
    static inputs_t inputs;
    fill_inputs(&inputs);
    uform_outcome_t outcome = {0};
    uform_rows_view_t embeddings = {0};
    uform_rows_tape_view_t states = {0}; // whose offsets the host lands
    uform_text_encode_t arguments = {.model = gpu.model,
                                     .executor = gpu.executor,
                                     .outcome = &outcome,
                                     .count = items_count,
                                     .texts = {inputs.texts, inputs.text_offsets, uform_dtype_u8_k},
                                     .embeddings = &embeddings,
                                     .states = &states,
                                     .arena = gpu.arena,
                                     .outputs_dtype = uform_dtype_f32_k};
    // The first call grows every buffer, which waits for the device
    uform_text_encode(&arguments);
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return;
    size_t const bytes = items_count * dimensions * sizeof(float);
    float *const expected = malloc(bytes), *const read = malloc(bytes);
    copy_out(expected, embeddings.data, bytes, residency == uform_residency_vram_k);

    void* stream = NULL;
    uform_executor_stream(
        &(uform_executor_stream_t) {.executor = gpu.executor, .outcome = &outcome, .stream = &stream});
    expect_success_at(&outcome, __FILE__, __LINE__);
    uint32_t volatile* gate = NULL;
    CUdeviceptr copied = 0;
    expect_(cuMemHostAlloc((void**)&gate, sizeof(*gate), CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS);
    expect_(cuMemAlloc(&copied, bytes) == CUDA_SUCCESS);
    *gate = 0;
    expect_(cuStreamWaitValue32((CUstream)stream, (CUdeviceptr)gate, 1, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS);
    arguments.completion = uform_completion_deferred_k;
    uform_text_encode(&arguments);
    expect_(uform_outcome_status(&outcome) == uform_status_deferred_k);
    expect_(cuMemcpyAsync(copied, (CUdeviceptr)embeddings.data, bytes, (CUstream)stream) == CUDA_SUCCESS);
    *gate = 1;
    expect_(uform_outcome_wait(&outcome) == uform_status_success_k);
    expect_(cuStreamSynchronize((CUstream)stream) == CUDA_SUCCESS);
    expect_(cuMemcpyDtoH(read, copied, bytes) == CUDA_SUCCESS);
    expect_(relative_error(read, expected, items_count, dimensions) <= tolerance);

    uform_tape_view_t probabilities = {0};
    uform_text_choose_t choice = {.model = gpu.model,
                                  .executor = gpu.executor,
                                  .outcome = &outcome,
                                  .count = items_count,
                                  .texts = arguments.texts,
                                  .choices = {choice_bytes, choice_offsets, uform_dtype_u8_k},
                                  .probabilities = &probabilities,
                                  .arena = gpu.arena};
    uform_text_choose(&choice);
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return;
    float blocking[sizeof(choice_bytes)], deferred[sizeof(choice_bytes)];
    size_t const choices_size = choice_offsets[items_count] * sizeof(float);
    copy_out(blocking, probabilities.data, choices_size, residency == uform_residency_vram_k);
    *gate = 0;
    expect_(cuStreamWaitValue32((CUstream)stream, (CUdeviceptr)gate, 1, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS);
    choice.completion = uform_completion_deferred_k;
    uform_text_choose(&choice);
    expect_(uform_outcome_status(&outcome) == uform_status_deferred_k);
    *gate = 1;
    expect_(uform_outcome_wait(&outcome) == uform_status_success_k);
    copy_out(deferred, probabilities.data, choices_size, residency == uform_residency_vram_k);
    expect_(memcmp(deferred, blocking, choices_size) == 0);
    cuMemFree(copied), cuMemFreeHost((void*)gate);
    free(expected), free(read);
}

/** Holds a stream for @p milliseconds , a @c long , so work queued behind it runs late. */
static void CUDA_CB hold_stream(void* milliseconds) {
    long const* const limit = milliseconds;
    struct timespec begin, now;
    timespec_get(&begin, TIME_UTC);
    do timespec_get(&now, TIME_UTC);
    while ((now.tv_sec - begin.tv_sec) * 1000 + (now.tv_nsec - begin.tv_nsec) / 1000000 < *limit);
}

/** A copy still queued on the executor's stream reads a page-locked arena as its call left it,
 *  though the next call rewinds the arena, and outgrows it where the first call left out one of
 *  the texts, as @p skipped counts. */
static void test_page_locked_arena_rewinds_behind_queued_readers(loaded_model_t gpu, size_t skipped) {
    static inputs_t inputs;
    fill_inputs(&inputs);
    uform_outcome_t outcome = {0};
    uform_arena_t arena = NULL;
    uform_arena_init(&(uform_arena_init_t) {.arena = &arena,
                                            .executor = gpu.executor,
                                            .residency = uform_residency_ram_k,
                                            .outcome = &outcome});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return;
    void* stream = NULL;
    uform_executor_stream(
        &(uform_executor_stream_t) {.executor = gpu.executor, .outcome = &outcome, .stream = &stream});
    expect_success_at(&outcome, __FILE__, __LINE__);
    size_t expected[items_count], read[items_count];
    long milliseconds = 50;
    CUdeviceptr copied = 0;
    expect_(cuMemAlloc(&copied, sizeof(read)) == CUDA_SUCCESS);
    for (size_t round = 0; round != 2; ++round) {
        uform_rows_tape_view_t states = {0};
        // One of the calls leaves out the first text, so their offsets differ
        size_t const first = round ? 1 - skipped : skipped;
        uform_text_encode(
            &(uform_text_encode_t) {.model = gpu.model,
                                    .executor = gpu.executor,
                                    .outcome = &outcome,
                                    .count = items_count - first,
                                    .texts = {inputs.texts, inputs.text_offsets + first, uform_dtype_u8_k},
                                    .states = &states,
                                    .arena = arena,
                                    .outputs_dtype = uform_dtype_f32_k});
        if (!expect_success_at(&outcome, __FILE__, __LINE__)) break;
        CUmemorytype kind = 0;
        expect_(cuPointerGetAttribute(&kind, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (CUdeviceptr)states.offsets) ==
                    CUDA_SUCCESS &&
                kind == CU_MEMORYTYPE_HOST);
        if (round) {
            expect_(cuStreamQuery(stream) == CUDA_SUCCESS && cuMemcpyDtoH(read, copied, sizeof(read)) == CUDA_SUCCESS &&
                    memcmp(read, expected, sizeof(read)) == 0);
            break;
        }
        memcpy(expected, states.offsets, sizeof(expected));
        expect_(cuLaunchHostFunc(stream, hold_stream, &milliseconds) == CUDA_SUCCESS &&
                cuMemcpyAsync(copied, (CUdeviceptr)states.offsets, sizeof(read), stream) == CUDA_SUCCESS);
    }
    uform_arena_free(arena);
    cuMemFree(copied);
}

/** An executor over a stream of the caller's on each of up to two GPUs is done with them once
 *  closed, though arenas are open: the caller destroys both, then reads the outputs. */
static void test_closed_executor_leaves_the_callers_streams(uform_bytes_view_t path, size_t dimensions) {
    static inputs_t inputs;
    fill_inputs(&inputs);
    int32_t const devices[] = {0, 1};
    CUcontext previous = NULL, contexts[2] = {NULL, NULL};
    CUstream streams[2] = {NULL, NULL};
    int visible = 0;
    if (!expect_(cuDeviceGetCount(&visible) == CUDA_SUCCESS && cuCtxGetCurrent(&previous) == CUDA_SUCCESS)) return;
    size_t const count = visible > 1 ? 2 : 1;
    for (size_t index = 0; index != count; ++index)
        if (!expect_(cuDevicePrimaryCtxRetain(&contexts[index], devices[index]) == CUDA_SUCCESS &&
                     cuCtxSetCurrent(contexts[index]) == CUDA_SUCCESS &&
                     cuStreamCreate(&streams[index], CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS))
            return;

    uform_outcome_t outcome = {0};
    uform_executor_t executor = NULL;
    uform_model_t model = NULL;
    uform_executor_for_vram(&(uform_executor_for_vram_t) {.executor = &executor,
                                                          .outcome = &outcome,
                                                          .vram = {devices, count},
                                                          .streams = (void* const*)streams});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return;
    uform_model_load_vram(&(uform_model_load_vram_t) {.model = &model,
                                                      .executor = executor,
                                                      .outcome = &outcome,
                                                      .path = path,
                                                      .vram = {devices, count},
                                                      .quantization = uform_dtype_bf16_k});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return;
    uform_residency_t const residencies[] = {uform_residency_vram_k, uform_residency_ram_k};
    uform_arena_t arenas[2] = {NULL, NULL};
    uform_rows_view_t embeddings[2] = {{0}, {0}};
    long milliseconds = 50;
    for (size_t side = 0; side != 2; ++side) {
        uform_arena_init(&(uform_arena_init_t) {.arena = &arenas[side],
                                                .executor = executor,
                                                .residency = residencies[side],
                                                .outcome = &outcome});
        expect_success_at(&outcome, __FILE__, __LINE__);
        // The last call is still queued behind slow streams as the executor closes
        for (size_t index = 0; side && index != count; ++index)
            expect_(cuLaunchHostFunc(streams[index], hold_stream, &milliseconds) == CUDA_SUCCESS);
        uform_text_encode(
            &(uform_text_encode_t) {.model = model,
                                    .executor = executor,
                                    .outcome = &outcome,
                                    .completion = side ? uform_completion_deferred_k : uform_completion_blocking_k,
                                    .count = items_count,
                                    .texts = {inputs.texts, inputs.text_offsets, uform_dtype_u8_k},
                                    .embeddings = &embeddings[side],
                                    .arena = arenas[side],
                                    .outputs_dtype = uform_dtype_f32_k});
    }
    uform_outcome_t closed = {0};
    uform_executor_close(&(uform_executor_close_t) {.executor = executor, .outcome = &closed});
    expect_success_at(&closed, __FILE__, __LINE__);
    for (size_t index = 0; index != count; ++index)
        expect_(cuStreamQuery(streams[index]) == CUDA_SUCCESS && cuStreamDestroy(streams[index]) == CUDA_SUCCESS);
    expect_(uform_outcome_wait(&outcome) == uform_status_success_k);
    int32_t const kinds[] = {ARROW_DEVICE_CUDA, ARROW_DEVICE_CUDA_HOST};
    size_t const bytes = items_count * dimensions * sizeof(float);
    float* const fetched[2] = {malloc(bytes), malloc(bytes)};
    for (size_t side = 0; side != 2; ++side) {
        int32_t kind = 0;
        int64_t ordinal = -1;
        uform_arena_device(arenas[side], &kind, &ordinal);
        expect_(kind == kinds[side] && ordinal == devices[0]);
        if (expect_(embeddings[side].data)) copy_out(fetched[side], embeddings[side].data, bytes, !side);
        uform_arena_close(&(uform_arena_close_t) {.arena = arenas[side], .outcome = &closed});
        expect_success_at(&closed, __FILE__, __LINE__);
        uform_arena_free(arenas[side]);
    }
    if (embeddings[0].data && embeddings[1].data)
        expect_(relative_error(fetched[1], fetched[0], items_count, dimensions) <= tolerance);
    printf("- Streams of the caller's on %zu GPUs\n", count);
    free(fetched[0]), free(fetched[1]);
    uform_model_free(model), uform_executor_free(executor);
    for (size_t index = 0; index != count; ++index) cuDevicePrimaryCtxRelease(devices[index]);
    expect_(cuCtxSetCurrent(previous) == CUDA_SUCCESS);
}

/** The list @p read writes, whole, for the caller to free. */
static char* read_names_(size_t (*read)(char*, size_t)) {
    for (size_t capacity = 8;; capacity *= 2) {
        char* const names = (char*)malloc(capacity);
        if (!names) abort();
        if (read(names, capacity) + 1 < capacity) return names;
        free(names);
    }
}

int main(int argc, char* argv[]) {
    // Read at the first `cuInit`, and a mesh of several GPUs refuses the lazy default
#if UFORM_OS_WINDOWS_
    _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
#endif
    char* const compiled = read_names_(uform_capabilities_compiled);
    char* const available = read_names_(uform_capabilities_available);
    printf("UForm %s\n- Compiled for: %s\n- This machine: %s\n", uform_version_name(), compiled, available);
    free(compiled), free(available);
    start_test_run(argc, argv);
    char const* const checkpoint = setting_text(argc, argv, "UFORM_TEST_CHECKPOINT", "--checkpoint");
    if (!expect_(checkpoint != NULL)) return finish_test_run();
    uform_bytes_view_t const path = {(uform_byte_t const*)checkpoint, strlen(checkpoint)};
    int32_t const device = 0;
    uform_outcome_t outcome = {0};

    // The two arenas of the one GPU executor, in host memory and in the device's
    uform_residency_t const residencies[] = {uform_residency_ram_k, uform_residency_vram_k};
    loaded_model_t host = {0}, gpu = {0};
    uform_arena_t arenas[2] = {NULL, NULL};
    uform_executor_for_ram(&(uform_executor_for_ram_t) {.executor = &host.executor, .outcome = &outcome, .threads = 2});
    expect_success_at(&outcome, __FILE__, __LINE__);
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &gpu.executor, .outcome = &outcome, .vram = {&device, 1}});
    expect_success_at(&outcome, __FILE__, __LINE__);

    CUcontext context = NULL;
    CUdevice handle = 0;
    expect_(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&handle, device) == CUDA_SUCCESS);
    expect_(cuDevicePrimaryCtxRetain(&context, handle) == CUDA_SUCCESS);
    expect_(cuCtxSetCurrent(context) == CUDA_SUCCESS);
    // Every case below needs the executors and context; a failed setup ends the run.
    if (failed_checks != 0) return finish_test_run();

    // These cases need no model, so they run whichever encoder dtypes the build keeps
    start_test_case("test_executor_leaves_its_creator_cores"), test_executor_leaves_its_creator_cores(),
        finish_test_case(NULL);
    start_test_case("test_mesh_dispatches_as_a_known_class"), finish_test_case(test_mesh_dispatches_as_a_known_class());
    start_test_case("test_deferred_step_returns_before_its_gpu"),
        finish_test_case(test_deferred_step_returns_before_its_gpu());
    start_test_case("test_zero_brier_weight_drops_its_term"), finish_test_case(test_zero_brier_weight_drops_its_term());
    start_test_case("test_repels_hold_without_an_attract"), finish_test_case(test_repels_hold_without_an_attract());

    // A build without BFloat16 blocks refuses the BFloat16 model, and the cases needing it skip
    int const is_bf16_compiled = (int)((uform_encoder_dtypes_compiled() >> uform_dtype_bf16_k) & 1u);
    start_test_case("test_model_loads_where_bfloat16_compiled");
    uform_model_load_ram(&(uform_model_load_ram_t) {.model = &host.model,
                                                    .executor = host.executor,
                                                    .outcome = &outcome,
                                                    .path = path,
                                                    .quantization = uform_dtype_bf16_k});
    if (is_bf16_compiled) expect_success_at(&outcome, __FILE__, __LINE__);
    else expect_(outcome.status == uform_status_unsupported_k && !host.model);
    uform_model_load_vram(&(uform_model_load_vram_t) {.model = &gpu.model,
                                                      .executor = gpu.executor,
                                                      .outcome = &outcome,
                                                      .path = path,
                                                      .vram = {&device, 1},
                                                      .quantization = uform_dtype_bf16_k});
    if (is_bf16_compiled) expect_success_at(&outcome, __FILE__, __LINE__);
    else expect_(outcome.status == uform_status_unsupported_k && !gpu.model);
    finish_test_case(NULL);

    uform_model_description_t description = {0};
    if (host.model && gpu.model) {
        uform_model_describe(&(uform_model_describe_t) {.model = gpu.model,
                                                        .executor = gpu.executor,
                                                        .outcome = &outcome,
                                                        .description = &description});
        expect_success_at(&outcome, __FILE__, __LINE__);
        printf("- VRAM model: %zu dimensions, %zu context, %s\n", description.dimensions, description.context,
               uform_gpu_class_name(description.gpu_class));
        uform_arena_init(&(uform_arena_init_t) {.arena = &host.arena,
                                                .executor = host.executor,
                                                .residency = uform_residency_ram_k,
                                                .outcome = &outcome});
        expect_success_at(&outcome, __FILE__, __LINE__);
        for (size_t side = 0; side != 2; ++side) {
            uform_arena_init(&(uform_arena_init_t) {.arena = &arenas[side],
                                                    .executor = gpu.executor,
                                                    .residency = residencies[side],
                                                    .outcome = &outcome});
            expect_success_at(&outcome, __FILE__, __LINE__);
        }
    }

    char const* const model_skip = is_bf16_compiled ? NULL : "needs bf16 in UFORM_ENCODER_DTYPES";
    start_test_case("test_model_loads_on_every_listed_position");
    if (!model_skip) test_model_loads_on_every_listed_position(path);
    finish_test_case(model_skip);
    start_test_case("test_model_loads_without_an_executor");
    if (!model_skip) test_model_loads_without_an_executor(gpu, path, device);
    finish_test_case(model_skip);
    start_test_case("test_calls_leave_the_callers_context");
    if (!model_skip) test_calls_leave_the_callers_context(path);
    finish_test_case(model_skip);
    for (size_t side = 0; side != 2; ++side) {
        gpu.arena = arenas[side];
        printf("- Outputs in %s\n", uform_residency_name(residencies[side]));
        start_test_case("test_vram_matches_ram_within_the_bfloat16_floor");
        if (!model_skip && expect_(host.arena && gpu.arena && description.dimensions != 0))
            test_vram_matches_ram_within_the_bfloat16_floor(host, gpu, residencies[side], &description);
        finish_test_case(model_skip);
        start_test_case("test_deferred_encode_returns_while_the_stream_waits");
        if (!model_skip && expect_(gpu.arena && description.dimensions != 0))
            test_deferred_encode_returns_while_the_stream_waits(gpu, residencies[side], description.dimensions);
        finish_test_case(model_skip);
    }

    start_test_case("test_page_locked_arena_rewinds_behind_queued_readers");
    if (!model_skip) test_page_locked_arena_rewinds_behind_queued_readers(gpu, 0);
    finish_test_case(model_skip);
    start_test_case("test_page_locked_arena_grows_behind_queued_readers");
    if (!model_skip) test_page_locked_arena_rewinds_behind_queued_readers(gpu, 1);
    finish_test_case(model_skip);
    start_test_case("test_closed_executor_leaves_the_callers_streams");
    if (!model_skip) test_closed_executor_leaves_the_callers_streams(path, description.dimensions);
    finish_test_case(model_skip);

    uform_arena_free(arenas[0]);
    uform_arena_free(arenas[1]);
    uform_arena_free(host.arena);
    uform_model_free(gpu.model);
    uform_model_free(host.model);
    uform_executor_free(gpu.executor);
    uform_executor_free(host.executor);
    cuDevicePrimaryCtxRelease(handle);
    return finish_test_run();
}

#undef expect_
