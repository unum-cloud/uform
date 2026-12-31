/**
 *  @file c/uform/types.h
 *  @author Ash Vardanian
 *  @date October 8, 2026
 *  @brief Shared vocabulary of the UForm C interface: dtypes, shapes, outcomes, executors,
 *      arenas, and library introspection.
 *
 *  Everything @c model.h, @c encode.h and @c train.h have in common, and nothing they don't.
 *  Include @c uform.h for all of them, or one alone, since each pulls this one in. Statuses,
 *  dtypes, rows, tapes, progress, arenas and the executor contract equal USearch's @c types.h
 *  value for value, so embeddings and failures cross between the two libraries unchanged.
 *
 *  @section types_verbs Verbs
 *
 *  Every verb that takes options, outputs, or callbacks takes one argument structure named after
 *  it - @c uform_text_encode takes a @c uform_text_encode_t - so optional arguments are skipped
 *  by name and their order never matters. Name lookups and the @c _free family stay positional.
 *  Every structure opens in the same order: the handle, @c executor, @c outcome, then
 *  @c completion. Inputs follow, then outputs and the @c arena they land in, then knobs, and last
 *  @c progress and @c stats.
 *
 *  Each closed set's @c _name lookup answers the canonical lowercase, dash-separated spelling of an
 *  enumerator, in static storage that is never deallocated, or "unrecognized" for a value the set
 *  doesn't hold, and its @c _from_name inverse reads one back.
 *
 *  Structures have no size or version field, so they grow source-compatibly only: initialize them
 *  by designator, which zeroes every field left out, and expect the major version to change
 *  whenever one does. The library never logs.
 *
 *  @section types_asynchrony Asynchrony
 *
 *  Every call names its @c completion, and blocking and deferred calls share one shape. A blocking
 *  call, the default, returns with its final status stored and every output readable.
 *
 *  A @c NULL executor runs the call on the calling thread. It creates no pool, thread, ring, SPDK
 *  queue pair or stream and probes no topology; its scratch and blocking queues live for that call
 *  only. Name an executor for calls that allocate nothing once warm. Such a call is final on
 *  return, whatever its completion.
 *
 *  An executor runs one call at a time. A call that finds another one holding its executor, from
 *  any thread, finishes @c uform_status_contended_k without running.
 *
 *  A call that runs inline runs its sequential host steps on the submitting thread, joins its
 *  parallel host steps, waits for any device work, and returns with the call final; the submitting
 *  thread contributes its own slice when the pool is caller-inclusive. A deferred call on a RAM
 *  executor is handed to the pool, whose first worker runs the sequential steps and forks and joins
 *  each parallel step. A deferred call may return before its outcome is final. A call without an
 *  executor, or any call in a build without OS threads, runs inline: the submitting thread runs
 *  every step and returns with the call final.
 *
 *  On a VRAM executor the submitting thread runs the sequential host steps and submits the device
 *  work; for a verb whose documentation says its stream finishes it, a completion callback
 *  publishes the final outcome, and every other VRAM verb waits for its device and returns with the
 *  call final. Read the outcome through @c uform_outcome_status or @c uform_outcome_wait before
 *  using any output. Input bytes the structure points to stay allocated and unchanged until the
 *  call is final, and output storage stays allocated until then and is read only once the final
 *  outcome is acquired.
 *
 *  A call lets go of its arena, then of its executor, then stores the message and the final status
 *  with release ordering, and lets go of the handles it names last. A caller that reads the status
 *  final with acquire ordering may reuse the arena, submit the next call or free any handle at
 *  once, as a free waits for the calls still naming it. Waits, drains and frees only wait: the
 *  executor's threads, or a stream's callback, finish every call. A free issued from a callback of
 *  a call naming its handle waits on itself, while an executor's drain issued from one answers
 *  @c uform_status_contended_k. Only a progress handler that returns @c uform_cancel_k stops a call
 *  before its last step.
 *
 *  One thread keeps several executors busy by giving each a deferred call and polling the statuses:
 *
 *  @code{.c}
 *  uform_outcome_t text_outcome = {0}, image_outcome = {0};
 *  text_encode.outcome = &text_outcome, text_encode.completion = uform_completion_deferred_k;
 *  image_encode.outcome = &image_outcome, image_encode.completion = uform_completion_deferred_k;
 *  uform_text_encode(&text_encode);   // on a RAM executor
 *  uform_image_encode(&image_encode); // on a VRAM executor
 *  while (uform_outcome_status(&text_outcome) == uform_status_deferred_k ||
 *         uform_outcome_status(&image_outcome) == uform_status_deferred_k)
 *      prepare_next_batch();
 *  @endcode
 *
 *  @section types_memory Memory
 *
 *  Every byte has one owner, and each owner picks where its bytes live once, when it is created:
 *
 *  - The caller allocates every buffer a call reads or writes, and frees it after the call is
 *    final; no allocator callback crosses the interface. Every pointer a caller passes is an
 *    input, classified through the driver once per call.
 *  - Weights and their packed copies belong to the model, placed by its load's residency, as @c
 *    uform_model_load_vram places them on the named devices. Weights, gradients and optimizer
 *    moments under training belong to the trainer, placed on its executor's devices.
 *  - Activations, scratch and staging belong to the executor, placed at its creation and grown to a
 *    high-water mark.
 *  - Every output whose length scales with the call lands in an arena: pooled embeddings, per-token states
 *    and their offsets alike. Only fixed-size reports, such as stats and descriptions, stay caller fields.
 *  - Executors make arenas. @c uform_arena_init places one in the @c residency it must name, host
 *    pages for a RAM executor, or a VRAM executor's GPU memory or page-locked host pages, decided
 *    once.
 *  - A call rewinds the arena it is given, invalidating the previous call's outputs, and writes views into
 *    it. Any verb may reuse any arena of its residency, one call at a time.
 *  - A call holds its arena from its start until final.
 *
 *  Outputs are views the call writes, so none has a capacity or a stride for the caller to pick,
 *  and an arena keeps its high-water mark, so a steady loop allocates once. On a VRAM executor an
 *  arena of @c uform_residency_vram_k holds device memory, which the caller hands to a USearch VRAM
 *  index as it is, and one of @c uform_residency_ram_k has the call's own stream copy the outputs
 *  to the host.
 *
 *  @code{.c}
 *  uform_arena_t arena = NULL;
 *  uform_arena_init(&(uform_arena_init_t){
 *      .arena = &arena, .executor = executor, .residency = uform_residency_ram_k, .outcome = &outcome});
 *  for (size_t batch = 0; batch != batches_count; ++batch) {
 *      encode.texts = texts[batch], encode.arena = arena, encode.embeddings = &embeddings;
 *      uform_text_encode(&encode);
 *      if (encode.outcome->status != uform_status_success_k) break; // blocking, so already final
 *      consume(embeddings, encode.count);                           // valid until the next call given `arena`
 *  }
 *  uform_arena_free(arena);
 *  @endcode
 *
 *  @section types_shapes Shapes
 *
 *  A verb's @c count is its batch axis and nothing else. Inputs are views, where a zero stride
 *  repeats the first element as BLAS does; outputs are views too, written packed into the arena, so
 *  none has a capacity. Ragged inputs and outputs are tapes with Apache Arrow offsets: one more of
 *  them than entries, around the elements laid end to end.
 */
#ifndef UNUM_UFORM_TYPES_H
#define UNUM_UFORM_TYPES_H

#include <stddef.h> // `size_t`
#include <stdint.h> // `uint8_t`, `int32_t`

#pragma region Platform Identity

/*  Derived once from the OS predefines, which no other file reads and no build sets. */
#if defined(UFORM_OS_LINUX_) || defined(UFORM_OS_APPLE_) || defined(UFORM_OS_WINDOWS_) || \
    defined(UFORM_OS_FREEBSD_) || defined(UFORM_OS_WASI_) || defined(UFORM_OS_POSIX_)
#error "UFORM_OS_*_ are identity, derived from the compiler; set a UFORM_WITH_* facility instead"
#endif

/** Whether the kernel is Linux, Android included, as 1 or 0. */
#if defined(__linux__)
#define UFORM_OS_LINUX_ 1
#else
#define UFORM_OS_LINUX_ 0
#endif

/** Whether the kernel is Darwin: macOS, iOS, tvOS, watchOS or visionOS, as 1 or 0. */
#if defined(__APPLE__)
#define UFORM_OS_APPLE_ 1
#else
#define UFORM_OS_APPLE_ 0
#endif

/** Whether the target is Windows, MinGW included and Cygwin not, as 1 or 0. */
#if defined(_WIN32)
#define UFORM_OS_WINDOWS_ 1
#else
#define UFORM_OS_WINDOWS_ 0
#endif

/** Whether the kernel is FreeBSD, as 1 or 0. */
#if defined(__FreeBSD__)
#define UFORM_OS_FREEBSD_ 1
#else
#define UFORM_OS_FREEBSD_ 0
#endif

/** Whether the target is WebAssembly under WASI, which has files but no mappings, as 1 or 0. */
#if defined(__wasi__)
#define UFORM_OS_WASI_ 1
#else
#define UFORM_OS_WASI_ 0
#endif

/** Whether the POSIX interfaces exist: Linux, Darwin, FreeBSD or Cygwin, as 1 or 0. */
#if UFORM_OS_LINUX_ || UFORM_OS_APPLE_ || UFORM_OS_FREEBSD_ || defined(__CYGWIN__)
#define UFORM_OS_POSIX_ 1
#else
#define UFORM_OS_POSIX_ 0
#endif

#if UFORM_OS_LINUX_ + UFORM_OS_APPLE_ + UFORM_OS_WINDOWS_ + UFORM_OS_FREEBSD_ + UFORM_OS_WASI_ > 1
#error "Two operating-system identities hold at once"
#endif
#if UFORM_OS_POSIX_ && UFORM_OS_WINDOWS_
#error "POSIX and Windows identities hold at once"
#endif

#pragma endregion Platform Identity

#pragma region Facilities

/** Whether the InfiniBand transport is linked, as 1 or 0, which the training target passes on. */
#if !defined(UFORM_WITH_INFINIBAND)
#define UFORM_WITH_INFINIBAND 0
#endif
#if UFORM_WITH_INFINIBAND && !UFORM_OS_LINUX_
#error "UFORM_WITH_INFINIBAND needs Linux"
#endif

/** Whether this unit builds the shared library, as 1 or 0. */
#if !defined(UFORM_EXPORTING)
#define UFORM_EXPORTING 0
#endif

/** Whether this unit links the shared library rather than the archive, as 1 or 0. */
#if !defined(UFORM_SHARED)
#define UFORM_SHARED 0
#endif

/**
 *  @brief Marks every function the library exports, and nothing else.
 *
 *  On Windows it exports from the shared library, which builds with @c UFORM_EXPORTING, imports
 *  where a consumer of that library sets @c UFORM_SHARED, as linking @c uform::shared does, and
 *  expands to nothing for the archive. GCC and Clang give the function default visibility, so it
 *  survives @c -fvisibility=hidden. Define it to override.
 */
#if !defined(UFORM_EXPORT)
#if UFORM_OS_WINDOWS_ && UFORM_EXPORTING
#define UFORM_EXPORT __declspec(dllexport)
#elif UFORM_OS_WINDOWS_ && UFORM_SHARED
#define UFORM_EXPORT __declspec(dllimport)
#elif UFORM_OS_WINDOWS_
#define UFORM_EXPORT
#elif defined(__GNUC__) || defined(__clang__)
#define UFORM_EXPORT __attribute__((visibility("default")))
#else
#define UFORM_EXPORT
#endif
#endif // !defined(UFORM_EXPORT)

#pragma endregion Facilities

#ifdef __cplusplus
extern "C" {
#endif

/** The library's version, which the release tooling rewrites in place. */
#define UFORM_VERSION_MAJOR 4
#define UFORM_VERSION_MINOR 0
#define UFORM_VERSION_PATCH 0

/** One byte of raw storage, read or written without interpretation: a path's, a name's, or a
 *  checkpoint buffer's. */
typedef uint8_t uform_byte_t;

/** A run of bytes the caller owns, with its length, never null-terminated by contract - the shape
 *  every path, checkpoint buffer and name arrives in. */
typedef struct uform_bytes_view_t {

    /** First byte of the run. */
    uform_byte_t const* data;

    /** Bytes the run spans, with no terminator assumed or written. */
    size_t length;
} uform_bytes_view_t;

/**
 *  @brief What went wrong, numbered as USearch numbers it, so one failure has one identity
 *      across the two libraries and every binding that validates before calling them.
 *
 *  Value 6, which USearch spends on a read-only handle UForm has no counterpart for, stays unused
 *  here rather than renumbered.
 *
 *  Statuses fall into five categories: resources, for memory, I/O and devices; input, for shapes,
 *  layouts, kinds, malformed data and invalid arguments; state, for missing handles, frozen
 *  configurations, held executors and arenas, and unsupported verbs; interruptions, for
 *  cancellation and deferral; and defects. Any verb that allocates, binds a device or touches a
 *  file may also return a resources status, and any verb taking a progress callback may be
 *  cancelled. A verb's own block lists only what its contract adds.
 */
typedef enum uform_status_t {

    /** The call completed; @c message holds nothing. */
    uform_status_success_k = 0,

    /** The call was submitted deferred and is not final yet; the one non-final status. */
    uform_status_deferred_k = 1,

    /** Device, pinned, or host memory could not be allocated, or the executor's scratch ceiling
     *  is too low. */
    uform_status_out_of_memory_k = 2,

    /** Item counts, a pixel shape, or a batch envelope disagree with the call or the model. */
    uform_status_shape_mismatch_k = 3,

    /** A stride or packing the model cannot read. */
    uform_status_unsupported_layout_k = 4,

    /** A dtype, modality, or name this build does not know. */
    uform_status_unknown_kind_k = 5,

    /** A checkpoint file could not be opened, read, or written. */
    uform_status_io_k = 7,

    /** The driver refused or the device faulted; after a fault the executor refuses
     *  every later call. */
    uform_status_device_k = 8,

    /** Supplied bytes could not be decoded: a checkpoint, an image, a clip, or a recording. */
    uform_status_malformed_k = 9,

    /** The library reported neither success nor a failure - a contract violation, so it
     *  names a defect. */
    uform_status_internal_k = 10,

    /** A count would pass the largest value its type holds. */
    uform_status_overflow_k = 11,

    /** The handle the call operates on is @c NULL, refused before any other check. */
    uform_status_uninitialized_k = 12,

    /** The request contradicts a frozen configuration, like resuming a checkpoint
     *  of another geometry. */
    uform_status_config_mismatch_k = 13,

    /** The call was refused rather than waited for: another call or a drain holds its executor,
     *  another call its arena, a callback serving the call drains or closes its executor, or an
     *  arena's outputs are held. */
    uform_status_contended_k = 14,

    /** A progress handler asked the call to stop; it unwound and published nothing. */
    uform_status_cancelled_k = 15,

    /** The verb is declared for every residency or model, but this one does not implement it, like
     *  a modality the model was not trained on; no retry or smaller request can help. */
    uform_status_unsupported_k = 16,

    /** An argument breaks the verb's contract - a required pointer left @c NULL, inputs inside the
     *  arena the call rewinds, a name no table spells. The outcome itself is never @c NULL: it is
     *  where this status lands. */
    uform_status_invalid_argument_k = 17,
} uform_status_t;

/** The canonical lowercase spelling of a status, such as "out-of-memory", in static storage, or
 *  "unrecognized" for a value no status holds. */
UFORM_EXPORT char const* uform_status_name(uform_status_t status);

/** Reads a status back from its spelling into @p status, or fails with
 *  @c uform_status_invalid_argument_k. */
UFORM_EXPORT uform_status_t uform_status_from_name(uform_bytes_view_t name, uform_status_t* status);

/** Outcome of one call: the status word a deferred call completes through and every binding
 *  branches on, and a static message naming what broke, a library invariant or a rule of this
 *  call, else the status's own @ref uform_status_name. Messages are never freed, and are
 *  @c NULL exactly when the status is @c uform_status_success_k. */
typedef struct uform_outcome_t {

    /** The status bindings branch on; @c uform_status_deferred_k until a deferred call settles. */
    uform_status_t status;

    /** The static detail, @c NULL exactly when @c status is @c uform_status_success_k. */
    char const* message;
} uform_outcome_t;

/**
 *  @brief Blocks on an atomic wait until @p outcome is final, with acquire ordering.
 *  @param[in] outcome An outcome passed to a call, read until its status
 *      leaves @c uform_status_deferred_k.
 *  @return The final status.
 *
 *  Never wait on a call's own outcome from inside its progress handler: the call finishes only
 *  after it returns.
 */
UFORM_EXPORT uform_status_t uform_outcome_wait(uform_outcome_t* outcome);

/**
 *  @brief Reads the status of @p outcome without waiting, with the acquire ordering its final store
 *      pairs with, so a final status also publishes every output of the call.
 *  @param[in] outcome An outcome passed to a call.
 *  @return @c uform_status_deferred_k while the call is not final, then its final status.
 *
 *  The one way to poll: the status word is atomic only by this contract, so a caller reading the
 *  field directly needs an atomic load its language may not offer on foreign memory.
 */
UFORM_EXPORT uform_status_t uform_outcome_status(uform_outcome_t* outcome);

/** Dtypes a model computes in and its outputs land as, numbered as USearch's
 *  @c usearch_dtype_t, so a run of embeddings is a run USearch indexes without conversion.
 *  Sub-byte types pack several dimensions per byte, as their @c xN suffixes spell. */
typedef enum uform_dtype_t {

    /** No dtype named - an unset field, refused rather than written at the wrong width. */
    uform_dtype_unknown_k = 0,

    /** IEEE-754 binary64. */
    uform_dtype_f64_k = 1,

    /** IEEE-754 binary32. */
    uform_dtype_f32_k = 2,

    /** Truncated f32 with an 8-bit exponent and a 7-bit mantissa. */
    uform_dtype_bf16_k = 3,

    /** IEEE-754 binary16. */
    uform_dtype_f16_k = 4,

    /** FP8 with a 5-bit exponent: ±57344, with infinities and NaNs. */
    uform_dtype_e5m2_k = 5,

    /** FP8 with a 4-bit exponent: ±448, no infinities, and two NaN codes. */
    uform_dtype_e4m3_k = 6,

    /** FP6 with a 3-bit exponent, byte-aligned with two padding bits. */
    uform_dtype_e3m2_k = 7,

    /** FP6 with a 2-bit exponent, byte-aligned with two padding bits. */
    uform_dtype_e2m3_k = 8,

    /** 8-bit signed integer. */
    uform_dtype_i8_k = 10,

    /** Two signed nibbles per byte, even dimensions in the low nibble. */
    uform_dtype_i4x2_k = 11,

    /** 32-bit signed integer. */
    uform_dtype_i32_k = 12,

    /** 8-bit unsigned integer - the element of UTF-8 text and of encoded files. */
    uform_dtype_u8_k = 20,

    /** Two unsigned nibbles per byte, even dimensions in the low nibble. */
    uform_dtype_u4x2_k = 21,

    /** Eight single-bit dimensions per byte, the sign of each embedding dimension - the form
     *  USearch's Hamming and Jaccard metrics score. */
    uform_dtype_u1x8_k = 22,
} uform_dtype_t;

/** The canonical spelling of a dtype, as @c uform_dtype_f32_k spells "f32". */
UFORM_EXPORT char const* uform_dtype_name(uform_dtype_t dtype);

/** Reads a dtype back from its spelling into @p dtype, or fails with
 *  @c uform_status_invalid_argument_k. */
UFORM_EXPORT uform_status_t uform_dtype_from_name(uform_bytes_view_t name, uform_dtype_t* dtype);

/**
 *  @brief A run of rows along a call's batch axis - written packed into an arena as an output, one
 *      row per item, field for field USearch's @c usearch_rows_view_t, so pooled embeddings feed an
 *      index as they are.
 *
 *  The call writes one row's bytes as @c stride, and @c columns and @c dtype as it wrote them.
 */
typedef struct uform_rows_view_t {

    /** Base pointer of the first row. */
    void const* data;

    /** Bytes between the starts of consecutive rows. */
    size_t stride;

    /** Values per row, the model's embedding @c dimensions. */
    size_t columns;

    /** The dtype the rows hold. */
    uform_dtype_t dtype;
} uform_rows_view_t;

/**
 *  @brief A ragged batch the caller owns as Apache Arrow lays one out: elements end to end, and
 *      @c count + 1 offsets around them.
 *
 *  Entry @c i spans elements @c offsets[i] up to @c offsets[i+1]. What an element is belongs to the
 *  verb: a byte of an encoded file or of UTF-8 text, a byte of an RGB pixel row, a sample of a
 *  recording. The data may live on the executor's device or in host memory; the offsets always live
 *  in host memory, since they drive host-side dispatch.
 */
typedef struct uform_tape_view_t {

    /** First element of the tape, which every offset counts from. */
    void const* data;

    /** The call's @c count + 1 non-decreasing offsets, in elements: the caller's contract, asserted
     *  in debug builds. */
    size_t const* offsets;

    /** The dtype the elements hold: @c u8 for text and encoded files, @c f32
     *  for decoded samples. */
    uform_dtype_t dtype;
} uform_tape_view_t;

/**
 *  @brief A ragged run of rows a call wrote into its arena, for outputs with as many rows per
 *      item as the item had tokens left after truncation: rows end to end, and one more
 *      offset than items.
 *
 *  Item @c i spans rows @c offsets[i] up to @c offsets[i+1], so the last offset is the total.
 */
typedef struct uform_rows_tape_view_t {

    /** Every item's rows, end to end, packed. */
    uform_rows_view_t rows;

    /** The call's @c count + 1 non-decreasing offsets into @c rows, in rows. */
    size_t const* offsets;
} uform_rows_tape_view_t;

/** Whether the call a handler is watching continues or unwinds. */
typedef enum uform_continuation_t {

    /** Continue to the next unit of work. */
    uform_continue_k = 0,

    /** Stop and report @c uform_status_cancelled_k. */
    uform_cancel_k = 1,
} uform_continuation_t;

/**
 *  @brief Periodic report of a long call's advance, and the caller's chance to stop it. Counts are
 *      in the units the verb consumes - items for an encoding, GPUs for a VRAM load, the one model
 *      for a RAM load, tensors for a resumed or saved run.
 *
 *  Never invoked concurrently, and never after the call it was passed to stores its final status.
 *
 *  Arguments, in order:
 *  - @c completed: units finished so far, never decreasing across one call's reports.
 *  - @c total: units the call will finish if it runs to completion.
 *  - @c state: the opaque pointer registered alongside the handler, forwarded verbatim.
 */
typedef uform_continuation_t (*uform_progress_callback_t)( //
    size_t completed, size_t total, void* state);

/**
 *  @brief How a long call reports its advance: a handler, its state, and how many reports it hears.
 *
 *  A batch verb splits its items into @c steps nearly equal slices, hands each to its engine
 *  whole and reports after each; a load forwards only the ticks that cross into the next slice.
 *  Without a handler the call runs as one slice and reports nothing.
 */
typedef struct uform_progress_t {

    /** The @b optional handler; @c NULL skips every report. */
    uform_progress_callback_t callback;

    /** Opaque pointer forwarded into every @c callback call. */
    void* state;

    /** Reports a call makes at most, the last at completion; zero derives to ten. */
    size_t steps;
} uform_progress_t;

/** Whether a call returns with its final status, or once submitted to its executor. */
typedef enum uform_completion_t {

    /** Return with the final status stored and every output readable; the default. */
    uform_completion_blocking_k = 0,

    /** Return once submitted, the status deferred until final; the caller waits or polls. */
    uform_completion_deferred_k = 1,
} uform_completion_t;

/** The CPU families UForm ships tuned variants for - dispatch reports its pick in this vocabulary,
 *  and callers may pin one. The enumerators and their values are USearch's, fixed per family. */
typedef enum uform_cpu_class_t {

    /** Picks the newest class this machine runs. */
    uform_cpu_class_unknown_k = 0,

    // Portable

    /** The portable floor: no SIMD assumptions. */
    uform_cpu_class_serial_k = 1,

    /** The one class of a monoversioned build: every capability its floor implies or its preset
     *  vouches for, as the kernel libraries compiled them. */
    uform_cpu_class_monoversioned_k = 2,

    // x86

    /** Haswell-class x86: AVX2 & FMA, the 256-bit floor. */
    uform_cpu_class_intel_haswell_k = 3,

    /** Sierra Forest-class x86 - the E-core Xeons: AVX-VNNI and its successors without AVX-512. */
    uform_cpu_class_intel_sierra_k = 4,

    /** Skylake-class x86: the AVX-512 foundation tier. */
    uform_cpu_class_intel_skylake_k = 5,

    /** Icelake-class x86: AVX-512 VNNI & VPOPCNT. */
    uform_cpu_class_intel_icelake_k = 6,

    /** Genoa-class x86 - Zen 4 and newer: native bf16 dot products over AVX-512. */
    uform_cpu_class_amd_genoa_k = 7,

    /** Sapphire Rapids-class x86: the Genoa bundle plus AVX-512 FP16 and the AMX-BF16
     *  & AMX-INT8 tiles. */
    uform_cpu_class_intel_sapphire_k = 8,

    /** Granite Rapids-class x86: the Sapphire Rapids bundle plus the AMX-FP16 tiles. */
    uform_cpu_class_intel_granite_k = 9,

    /** Diamond Rapids-class x86: the Granite Rapids bundle plus AVX10.2's FP8 conversions and the
     *  AMX-FP8 tiles. */
    uform_cpu_class_intel_diamond_k = 10,

    // Arm

    /** Graviton2-class Arm - Neoverse N1, the bare NEON floor; phones predating Armv8.6
     *  land here too. */
    uform_cpu_class_aws_g2_k = 12,

    /** Armv8.6+ NEON: dot products, bf16 & f16 fused multiplies - Apple M2, Cortex-A710 &
     *  X2 class silicon. */
    uform_cpu_class_apple_m2_k = 13,

    /** Apple M4-class Arm: the Armv8.6 NEON bundle plus the SME outer-product tiles. */
    uform_cpu_class_apple_m4_k = 14,

    /** Graviton5-class Arm - Neoverse V3, Armv9.2; reserved, as its kits equal @c apple_m2's. */
    uform_cpu_class_aws_g5_k = 15,

    /** Vera-class Arm - NVIDIA's Armv9.2-generation cores with FP8 dot products. */
    uform_cpu_class_nvidia_vera_k = 16,

    // RISC-V

    /** Alibaba C930-class RISC-V - T-Head's XuanTie core, RVA23 vectors. */
    uform_cpu_class_alibaba_c930_k = 17,

    // Power

    /** IBM POWER10-class Power, ISA 3.1: VSX vectors, the MMA outer-product accumulators and
     *  pause_short waits. */
    uform_cpu_class_ibm_power10_k = 18,

    // WebAssembly

    /** WebAssembly every engine loads: 32-bit, single-threaded, the fixed-width simd128 tier. */
    uform_cpu_class_wasm32_v128_k = 19,

    /** WebAssembly with relaxed SIMD, shared memory for real thread pools,
     *  and 64-bit addressing. */
    uform_cpu_class_wasm64_extended_k = 20,

    // LoongArch

    /** Loongson 3A6000 and other LA664 cores, with LSX and the 256-bit LASX. */
    uform_cpu_class_loongson_3a6000_k = 21,
} uform_cpu_class_t;

/** The canonical spelling of a CPU class, as @c uform_cpu_class_intel_haswell_k spells
 *  "intel-haswell" and @c uform_cpu_class_unknown_k spells "unknown". */
UFORM_EXPORT char const* uform_cpu_class_name(uform_cpu_class_t cpu_class);

/** Reads a CPU class back from its spelling into @p cpu_class, or fails with
 *  @c uform_status_invalid_argument_k. */
UFORM_EXPORT uform_status_t uform_cpu_class_from_name(uform_bytes_view_t name, uform_cpu_class_t* cpu_class);

/** The GPU families UForm ships tuned variants for, the device twin of @c uform_cpu_class_t:
 *  one class per generation of kernel kits. The enumerators and their values are USearch's. */
typedef enum uform_gpu_class_t {

    /** No class: in options, dispatch picks one; in a listing, the device runs no class of this
     *  build, only its vendor's generic kernels where this build's code runs on it. */
    uform_gpu_class_unknown_k = 0,

    // NVIDIA

    /** Ampere-class NVIDIA - A100, A10 & RTX 30, and newer GPUs whose driver compiles its PTX. */
    uform_gpu_class_nvidia_ampere_k = 1,

    /** Ada-class NVIDIA - L4, L40S & RTX 40: the fp8 conversions. */
    uform_gpu_class_nvidia_ada_k = 2,

    /** Hopper-class NVIDIA - H100 & H200. */
    uform_gpu_class_nvidia_hopper_k = 3,

    /** Blackwell-class NVIDIA - B200, B300 & GB300. */
    uform_gpu_class_nvidia_blackwell_k = 4,

    /** Consumer Blackwell NVIDIA - RTX 50, RTX PRO 6000 & DGX Spark. */
    uform_gpu_class_nvidia_blackwellrtx_k = 5,

    /** Rubin-class NVIDIA - the Vera-Rubin platform's device half. */
    uform_gpu_class_nvidia_rubin_k = 6,

    // AMD

    /** CDNA3 AMD - MI300X & MI325X: gfx942, FNUZ fp8. */
    uform_gpu_class_amd_cdna3_k = 7,

    /** CDNA4 AMD - MI350X & MI355X: gfx950, OCP fp8. */
    uform_gpu_class_amd_cdna4_k = 8,

    /** CDNA5 AMD - MI400: gfx1250. */
    uform_gpu_class_amd_cdna5_k = 9,

    // Apple

    /** Apple7-family GPUs and every Apple GPU without a class of its own - M1 & M2. */
    uform_gpu_class_apple_metal7_k = 10,

    /** Apple9-family GPUs - M3 & M4. */
    uform_gpu_class_apple_metal9_k = 11,

    /** Apple10-family GPUs - M5. */
    uform_gpu_class_apple_metal10_k = 12,
} uform_gpu_class_t;

/** The canonical spelling of a GPU class, as
 *  @c uform_gpu_class_nvidia_hopper_k spells "nvidia-hopper". */
UFORM_EXPORT char const* uform_gpu_class_name(uform_gpu_class_t gpu_class);

/** Reads a GPU class back from its spelling into @p gpu_class, or fails with
 *  @c uform_status_invalid_argument_k. */
UFORM_EXPORT uform_status_t uform_gpu_class_from_name(uform_bytes_view_t name, uform_gpu_class_t* gpu_class);

/** The GPU vendors one binary drives at once. */
typedef enum uform_gpu_vendor_t {
    uform_gpu_vendor_unknown_k = 0,

    /** NVIDIA, through the CUDA driver. */
    uform_gpu_vendor_nvidia_k,

    /** AMD, through the HIP runtime. */
    uform_gpu_vendor_amd_k,

    /** Apple, through Metal. */
    uform_gpu_vendor_apple_k,
} uform_gpu_vendor_t;

/** The canonical spelling of a GPU vendor, as @c uform_gpu_vendor_nvidia_k spells "nvidia". */
UFORM_EXPORT char const* uform_gpu_vendor_name(uform_gpu_vendor_t vendor);

/** One GPU as @c uform_gpu_devices lists it: every VRAM call names it by its position there, which
 *  @c uform_device_from_name reads from a name like "cuda:0". */
typedef struct uform_gpu_device_t {

    /** The vendor whose runtime drives the device. */
    uform_gpu_vendor_t vendor;

    /** The device's ordinal in its vendor's runtime, as @c nvidia-smi or @c rocm-smi list it. */
    uint32_t vendor_ordinal;

    /** The newest class whose code runs on it, or @c uform_gpu_class_unknown_k where none does. */
    uform_gpu_class_t gpu_class;

    /** Streaming multiprocessors or compute units. */
    uint32_t compute_units;

    /** Device memory in bytes. */
    uint64_t memory_bytes;

    /** The vendor's own name for the device, NUL-terminated and truncated to fit. */
    char name[64];
} uform_gpu_device_t;

/** The arguments of @c uform_gpu_devices. */
typedef struct uform_gpu_devices_t {

    /** Output for the outcome, final when the call returns. */
    uform_outcome_t* outcome;

    /** Output for up to @c devices_capacity devices, in listing order; may be @c NULL. */
    uform_gpu_device_t* devices;

    /** Entries @c devices holds. */
    size_t devices_capacity;

    /** Output for every device this process can drive, which may exceed @c devices_capacity. */
    size_t* devices_count;
} uform_gpu_devices_t;

/**
 *  @brief Lists every GPU this process can drive, NVIDIA devices first, then AMD, then Apple, so
 *      @c uform_vram_options_t names each device by its position.
 *
 *  A vendor this build does not compile, or whose runtime is absent, lists no devices, so the call
 *  succeeds with a zero count on a machine without GPUs. Filling in the list opens every GPU in it,
 *  while counting them alone opens none. A program using one GPU names it, such as "cuda:1", in
 *  @c uform_device_from_name , which opens none, and an executor for it opens that one alone.
 */
UFORM_EXPORT void uform_gpu_devices(uform_gpu_devices_t* arguments);

/**
 *  @brief Reads a GPU's position in @c uform_gpu_devices from its vendor's name for it: @c cuda:N ,
 *      @c rocm:N or @c metal:N , where the decimal @c N is its ordinal in that vendor's runtime.
 *  @param[in] name The name, whose number is required.
 *  @param[out] device Receives the position, untouched on failure.
 *  @return @c uform_status_success_k ; @c uform_status_invalid_argument_k for any other spelling or
 *      a @c NULL output; or @c uform_status_device_k for a device this process cannot drive.
 */
UFORM_EXPORT uform_status_t uform_device_from_name(uform_bytes_view_t name, int32_t* device);

/** The host memory domains a RAM-resident model and executor place their bytes in - one
 *  NUMA node each. */
typedef struct uform_ram_options_t {

    /** NUMA node IDs, read only during the call. @c NULL places a model in one copy wherever the
     *  calling thread allocates, while an executor takes every node the process may allocate on. */
    int32_t const* memory_domains;

    /** Number of entries in @c memory_domains; zero names none, as @c NULL does. */
    size_t memory_domains_count;
} uform_ram_options_t;

/** The devices a VRAM-resident model, trainer and executor place their bytes in. */
typedef struct uform_vram_options_t {

    /** Positions in the listing @c uform_gpu_devices reports, read only during the call. @c NULL
     *  is refused by a model's load, while an executor takes every listed device of a known class
     *  from the first vendor that has one. */
    int32_t const* devices;

    /** Number of entries in @c devices; zero names none, as @c NULL does. */
    size_t devices_count;
} uform_vram_options_t;

/**
 *  @brief Everything a call needs to run but a model does not own: the host threads or device
 *      streams that advance the work, the activation scratch, and the pinned bounce buffer
 *      staging passes through.
 *
 *  One executor serves any number of models of its residency, so several models share one machine's
 *  cores or devices instead of each claiming a private set; a mismatch reports
 *  @c uform_status_device_k. Scratch grows to the largest batch asked of it, is rewound per call,
 *  and is kept between calls.
 *
 *  An executor runs one call at a time, holding nothing for later, so submitting never allocates.
 *
 *  Every verb accepts a @c NULL executor and then runs on the calling thread, blocking whatever its
 *  @c completion says: RAM work runs single-threaded, a VRAM load runs on each device's null legacy
 *  stream and synchronizes before returning, and every other VRAM verb answers
 *  @c uform_status_device_k. Its outputs land in an arena made without an executor.
 *
 *  Every executor field names what it is there for, unless the verb acts on the executor itself:
 *
 *  @verbatim
 *  Kind            It is there for                         When busy  When closed
 *  Allocation      the memory the new object hands out     works      uninitialized
 *  Scheduled       running the call, now or deferred       contended  uninitialized
 *  Required        the GPUs the new object keeps for life  contended  uninitialized
 *  @endverbatim
 *
 *  The library stages only to change layout on the side that computes, or to make pageable memory DMA-able:
 *
 *  @verbatim
 *      Case                                          Action
 *      Device inputs on the executor's device        read in place
 *      Pinned or managed host inputs                 a direct asynchronous upload
 *      Pageable host inputs                          the pinned bounce buffer, then an upload
 *      Encoded media needing a host decoder          decoded on the executor's host threads, then uploaded
 *      Outputs in an arena on the executor's device  the kernel writes them directly
 *      Outputs in a page-locked arena                the call's stream copies them there
 *  @endverbatim
 */
typedef struct uform_executor_handle_t* uform_executor_t;

/** The arguments of @c uform_executor_for_ram. */
typedef struct uform_executor_for_ram_t {

    /** Output for the new executor. */
    uform_executor_t* executor;

    /** Output for the outcome, final once its status leaves @c uform_status_deferred_k. */
    uform_outcome_t* outcome;

    /** The memory domains to spawn its threads near; copied at creation, so the caller may free it
     *  once the call returns. A model's load names its own. */
    uform_ram_options_t ram;

    /** The newest class whose instructions its threads wait with, intersected with what this CPU
     *  runs, so a ceiling above this CPU runs as the CPU's own; @c uform_cpu_class_unknown_k sets
     *  no ceiling. It never limits a model, whose load names its own ceiling. A value no class
     *  takes reports @c uform_status_invalid_argument_k, and a ceiling no compiled class fits, like
     *  one below a monoversioned build's class, @c uform_status_unsupported_k. */
    uform_cpu_class_t cpu_class_ceiling;

    /** Threads to spawn; zero takes seven eighths of the cores near the one memory domain @c ram
     *  names, or of the whole machine for none or several. More than one is
     *  @c uform_status_unsupported_k in a build without threads. */
    size_t threads;

    /** The @b optional ceiling on each thread's scratch, past which a call answers
     *  @c uform_status_out_of_memory_k; zero lets scratch grow to the largest batch. */
    size_t scratch_limit;
} uform_executor_for_ram_t;

/** Creates an executor of host threads for RAM-resident models, spawned near the one memory domain
 *  @c ram names, or interleaved across the machine for none or several; where the build has
 *  threads, they run deferred calls on their own, and sleep until the first call. */
UFORM_EXPORT void uform_executor_for_ram(uform_executor_for_ram_t* arguments);

/** The arguments of @c uform_executor_for_vram. */
typedef struct uform_executor_for_vram_t {

    /** Output for the new executor. */
    uform_executor_t* executor;

    /** Output for the outcome, final once its status leaves @c uform_status_deferred_k. */
    uform_outcome_t* outcome;

    /** The devices it will drive; copied at creation, so the caller may free it once the call
     *  returns. */
    uform_vram_options_t vram;

    /** Limits which devices it accepts, all of which must load one compiled class at or under it,
     *  and the class training runs as, the best such class; @c uform_gpu_class_unknown_k sets no
     *  ceiling. It never limits a model, whose load names its own ceiling. Devices of different
     *  vendors report @c uform_status_config_mismatch_k, and devices sharing no compiled class at
     *  or under the ceiling @c uform_status_unsupported_k. */
    uform_gpu_class_t gpu_class_ceiling;

    /** The @b optional streams to adopt, one per entry of @c vram.devices and on that device, an
     *  @c id<MTLCommandQueue> on Apple. The stream stays yours: the executor waits for it when it
     *  closes, and you destroy it after. Default streams are refused, and @c NULL has the executor
     *  open streams of its own. */
    void* const* streams;

    /** The memory domains of its host decoders; copied at creation, so the caller may free it once
     *  the call returns. */
    uform_ram_options_t ram;

    /** The newest class whose instructions its host decoders wait with, as
     *  @c uform_executor_for_ram_t reads it. */
    uform_cpu_class_t cpu_class_ceiling;

    /** Host decoder threads, the caller included; zero takes the default for their placement. */
    size_t threads;

    /** The @b optional ceiling on scratch bytes per device, so N devices hold N × scratch_limit at
     *  most; zero lets scratch grow as batches ask. A call whose activations would pass the
     *  ceiling answers @c uform_status_out_of_memory_k . */
    size_t scratch_limit;
} uform_executor_for_vram_t;

/**
 *  @brief Opens or adopts one submission stream on every named device, all driven by the host
 *      thread running the call.
 *
 *  The executor makes each device it drives current on the calling thread, and every call gives
 *  the thread back the CUDA context or HIP device it had, except a HIP device not in use yet.
 *  Pitfalls of adopted streams:
 *  - A CUDA stream must sit on its device's primary context, which the runtime API creates
 *    streams on.
 *  - A stream under CUDA graph capture can't be waited on from the host, so a call on it fails with
 *    @c uform_status_device_k.
 *
 *  @c uform_status_config_mismatch_k Devices of more than one vendor, or a stream on another device
 *  than its entry names. @c uform_status_invalid_argument_k A @c gpu_class_ceiling no class takes,
 *  a null or default stream, a device named twice beside @c streams, or @c streams beside no named
 *  device at all.
 *
 *  Encoding decodes every image, clip and recording on host threads the executor spawns beside its
 *  streams, @c threads of them near the one memory domain @c ram names, which sleep until the first
 *  call and wait under its @c cpu_class_ceiling . The submitting thread joins them as their first,
 *  and a GPU executor never changes any device flag that spans the process.
 */
UFORM_EXPORT void uform_executor_for_vram(uform_executor_for_vram_t* arguments);

/** What an executor's threads do between a drain and its next call. */
typedef enum uform_mood_t {

    /** Sleep in the kernel until the next call, freeing the cores. */
    uform_mood_parked_k = 0,

    /** Keep polling, trading the cores for the lowest wake-up latency. */
    uform_mood_spinning_k = 1,
} uform_mood_t;

/** The canonical spelling of a mood, as @c uform_mood_parked_k spells "parked". */
UFORM_EXPORT char const* uform_mood_name(uform_mood_t mood);

/** Reads a mood back from its spelling into @p mood, or fails with
 *  @c uform_status_invalid_argument_k. */
UFORM_EXPORT uform_status_t uform_mood_from_name(uform_bytes_view_t name, uform_mood_t* mood);

/** The arguments of @c uform_executor_drain. */
typedef struct uform_executor_drain_t {

    /** The executor whose call is awaited. */
    uform_executor_t executor;

    /** Output for an executor-level failure, such as a device fault; never one of
     *  a drained call. */
    uform_outcome_t* outcome;

    /** What the executor's threads do until its next call. */
    uform_mood_t mood;
} uform_executor_drain_t;

/** Waits until no call holds the executor, then holds it as a call would while its devices go idle
 *  and it applies the mood. Reports only executor-level failures, and @c uform_status_contended_k
 *  from a callback on the thread serving the call it would wait on; from any other callback of that
 *  call it waits forever. */
UFORM_EXPORT void uform_executor_drain(uform_executor_drain_t* arguments);

/** The arguments of @c uform_executor_stream. */
typedef struct uform_executor_stream_t {

    /** The GPU executor whose stream to name. */
    uform_executor_t executor;

    /** The stream's position in the executor, in the order its devices were named. */
    size_t position;

    /** Output for the outcome, final once its status leaves @c uform_status_deferred_k. */
    uform_outcome_t* outcome;

    /** Output for the native handle: a @c CUstream, @c hipStream_t or @c id<MTLCommandQueue>, or
     *  @c NULL for the null legacy stream. */
    void** stream;
} uform_executor_stream_t;

/**
 *  @brief Names the native stream at @c position, so a foreign producer or consumer orders its
 *      work against the calls the executor runs there.
 *
 *  @par Statuses:
 *  - @c uform_status_unsupported_k A RAM executor.
 *  - @c uform_status_uninitialized_k A @c NULL or closed executor.
 *  - @c uform_status_invalid_argument_k A @c NULL output, or a position
 *    past every stream the executor drives.
 */
UFORM_EXPORT void uform_executor_stream(uform_executor_stream_t* arguments);

/** The arguments of @c uform_executor_follow. */
typedef struct uform_executor_follow_t {

    /** The GPU executor whose stream waits. */
    uform_executor_t executor;

    /** The waiting stream's position in the executor. */
    size_t position;

    /** A pointer to a foreign @c CUevent or @c hipEvent_t, exactly as an Arrow device array's
     *  @c sync_event holds it, or @c NULL when @c stream is set. */
    void* event;

    /** A foreign @c CUstream or @c hipStream_t whose queued work to wait for, as the CUDA Array
     *  Interface names it, or @c NULL when @c event is set. */
    void* stream;

    /** Output for the outcome, final once its status leaves @c uform_status_deferred_k. */
    uform_outcome_t* outcome;
} uform_executor_follow_t;

/**
 *  @brief Queues on the stream at @c position a wait for a foreign producer, so the next call
 *      reads its memory only once it is written; the host never waits.
 *
 *  Takes the executor's claim for its duration, as a call does. A foreign event may come from any
 *  device; a foreign stream must sit on the waiting stream's device, since the wait marks it with
 *  that stream's own event.
 *
 *  @par Statuses:
 *  - @c uform_status_contended_k A call holds the executor.
 *  - @c uform_status_config_mismatch_k A foreign stream on another device.
 *  - @c uform_status_unsupported_k A RAM or Metal executor.
 *  - @c uform_status_uninitialized_k A @c NULL or closed executor.
 *  - @c uform_status_invalid_argument_k Neither or both of @c event and @c stream, or a position
 *    past the executor's streams.
 *  - @c uform_status_device_k The driver refused the wait.
 */
UFORM_EXPORT void uform_executor_follow(uform_executor_follow_t* arguments);

/** The arguments of @c uform_executor_accepts. */
typedef struct uform_executor_accepts_t {

    /** The GPU executor whose stream to compare against. */
    uform_executor_t executor;

    /** The compared stream's position in the executor. */
    size_t position;

    /** The foreign @c CUstream or @c hipStream_t a consumer names. */
    void* stream;

    /** Output for the outcome, final once its status leaves @c uform_status_deferred_k. */
    uform_outcome_t* outcome;
} uform_executor_accepts_t;

/**
 *  @brief Checks that a foreign stream sits on the same device as the stream at @c position, as a
 *      DLPack export checks the @c stream its consumer passes.
 *
 *  The null, legacy and per-thread handles, 0, 1 and 2, name the default streams of the current
 *  device, which a consumer means as this one's, so they are accepted.
 *
 *  @par Statuses:
 *  - @c uform_status_config_mismatch_k The foreign stream sits on another device.
 *  - @c uform_status_unsupported_k A RAM or Metal executor.
 *  - @c uform_status_uninitialized_k A @c NULL or closed executor.
 *  - @c uform_status_invalid_argument_k A position past the executor's streams.
 *  - @c uform_status_device_k The driver could not name the foreign stream's device.
 */
UFORM_EXPORT void uform_executor_accepts(uform_executor_accepts_t* arguments);

/** The arguments of @c uform_executor_close. */
typedef struct uform_executor_close_t {

    /** The executor to be closed; @c NULL and one already closed succeed. */
    uform_executor_t executor;

    /** Output for the outcome, final on return. */
    uform_outcome_t* outcome;
} uform_executor_close_t;

/**
 *  @brief Closes an executor: refuses every later call on it and every new arena made with it with
 *      @c uform_status_uninitialized_k, waits until no call holds it and its devices finished, then
 *      joins its threads and releases its devices and streams at once, keeping a shell. @c NULL and
 *      a second close do nothing.
 *
 *  Arenas made with it may still be open, and their outputs stay readable. A caller may destroy an
 *  adopted stream as soon as this returns, and of several threads closing one executor, none
 *  returns while another still releases it. It may return just before the last call's outcome is
 *  final, so wait on an outcome before freeing it.
 *  For bindings whose references are shared, where the last reference may die long after the caller
 *  is done; C, C++ and Rust may call @c uform_executor_free alone. Never call it from a callback of
 *  a call it holds, as the close waits for that call: the thread serving it is refused, while any
 *  other waits forever.
 *
 *  @par Statuses:
 *  - @c uform_status_contended_k The calling thread serves the call the executor holds; nothing is
 *    closed.
 *  - @c uform_status_device_k A device could not finish what was queued on it. The executor closes
 *    all the same, and the memory that device may still write stays allocated for good.
 */
UFORM_EXPORT void uform_executor_close(uform_executor_close_t* arguments);

/** Frees an executor, closing it first if no close did; @c NULL is safe, and it cannot fail, so
 *  takes no outcome. Free every arena, trainer and mesh made with it first; a thread must not free
 *  an executor another thread still submits to. Never call it from a callback of a call it holds:
 *  it would wait on that call forever. */
UFORM_EXPORT void uform_executor_free(uform_executor_t executor);

/**
 *  @brief Memory the library allocates for the outputs only a call can size, reused across
 *      calls. @ref types_memory
 *
 *  Made by @c uform_arena_init in host pages for a RAM executor, or on a VRAM executor in its GPU's
 *  memory or page-locked host pages its results are copied to; a GPU that runs out reports
 *  @c uform_status_out_of_memory_k rather than falling back to the host. Each call given the arena
 *  rewinds it, which invalidates every output of the previous call, and refills it, growing only
 *  when the new outputs outsize everything it held, so a steady loop allocates once. To keep one
 *  call's outputs alive past the next call, pass the next call another arena.
 *
 *  - A @c NULL arena is refused with @c uform_status_uninitialized_k.
 *  - A call whose inputs point into the arena it is about to rewind reports
 *    @c uform_status_invalid_argument_k.
 *  - An arena serves one call at a time; a second call naming it finishes @c uform_status_contended_k, and a
 *    deferred one does so at submission.
 *  - C refuses an arena in memory the call cannot write, such as a VRAM executor's for a host
 *    encode, or plain host pages or another vendor's memory for a GPU call, with
 *    @c uform_status_device_k.
 *  - The SDKs check which arena belongs to which executor, as C detects no such mismatch: a call on
 *    another executor than the arena's is undefined behavior.
 *  - A blocking call uses the caller's arena until it returns, and a deferred one until it is
 *    final.
 *  - An output structure belongs to its call until that call is final, as another call naming it
 *    clears it even when refused.
 *  - A call that fails, is cancelled, or has nothing to report leaves its outputs @c NULL.
 *
 *  @note An arena of a VRAM executor grows and frees through its first device, page-locked pages
 *      included, so it serves no other GPU executor.
 *
 *  A VRAM executor's arena frees memory once every stream of that executor drains, at its close or
 *  when a call outgrows it, so copies of your own on other streams must finish before either. A
 *  device that fails may still be writing the arena, so the call gives the memory up, never freeing
 *  it, and both the call and the close report @c uform_status_device_k .
 */
typedef struct uform_arena_handle_t* uform_arena_t;

/** Where an arena's outputs live. */
typedef enum uform_residency_t {

    /** No residency named, which makes host pages without an executor and is refused with one. */
    uform_residency_unknown_k = 0,

    /** Host pages, which the host reads directly, page-locked for a VRAM executor's device. For an
     *  Apple GPU they are storage it shares with the host, so its outputs land with no copy. */
    uform_residency_ram_k = 1,

    /** One GPU's memory, which only device code reads. */
    uform_residency_vram_k = 2,
} uform_residency_t;

/** The canonical spelling of a residency, as @c uform_residency_ram_k spells "ram". */
UFORM_EXPORT char const* uform_residency_name(uform_residency_t residency);

/** The arguments of @c uform_arena_init. */
typedef struct uform_arena_init_t {

    /** Output for the new arena. */
    uform_arena_t* arena;

    /** Allocation: the executor whose calls the arena serves, where @c NULL serves calls on the
     *  calling thread from host pages. */
    uform_executor_t executor;

    /** Where the outputs land, named whenever @ref executor is. @c uform_residency_ram_k is host
     *  pages, and for a VRAM executor page-locked memory of its first device, which each device
     *  copies its outputs into before the call is final, a deferred call returning as early as
     *  without the copy. @c uform_residency_vram_k is that device's memory. */
    uform_residency_t residency;

    /** Output for the outcome, final once its status leaves @c uform_status_deferred_k. */
    uform_outcome_t* outcome;
} uform_arena_init_t;

/**
 *  @brief Creates an empty arena in the @c residency named, or in host pages without an executor,
 *      so its placement is decided once.
 *
 *  Nothing is allocated until a call writes into it. An arena may outlive the close of the executor
 *  that made it, but not its free: free every arena before its executor. An arena made with a
 *  @c NULL executor has none, and lives until it is freed.
 *
 *  @par Statuses:
 *  - @c uform_status_uninitialized_k A closed executor.
 *  - @c uform_status_invalid_argument_k A @c NULL arena output, a residency that names no value, or
 *    @c uform_residency_unknown_k with an executor.
 *  - @c uform_status_device_k A VRAM residency on a RAM executor or a @c NULL one.
 */
UFORM_EXPORT void uform_arena_init(uform_arena_init_t* arguments);

/** The arguments of @c uform_arena_close. */
typedef struct uform_arena_close_t {

    /** The arena to be closed; @c NULL and one already closed succeed. */
    uform_arena_t arena;

    /** Output for the outcome, final on return. */
    uform_outcome_t* outcome;
} uform_arena_close_t;

/**
 *  @brief Closes an arena: waits until every deferred call naming it is final, then frees every
 *      output in it, keeping a shell that refuses every later call naming it with
 *      @c uform_status_uninitialized_k . @c NULL and a second close do nothing.
 *
 *  Of several threads closing one arena, none returns while another still frees its memory.
 *  For bindings whose references are shared, where the last reference may die long after the
 *  caller is done; C, C++ and Rust may call @c uform_arena_free alone. Never call it from a
 *  callback of a call it holds, as the close waits for that call. While its executor is closing, it
 *  waits for that close too, so a callback closes or frees only arenas of the executor running it,
 *  and none that another thread is closing.
 *
 *  @par Statuses:
 *  - @c uform_status_contended_k Its outputs are held, which leaves the arena open and serving
 *    calls once the last hold is released.
 *  - @c uform_status_device_k A device could not drain, a failed call gave the memory up, or the
 *    driver refused to free some of it, even an older block a successful call outgrew. The arena is
 *    closed all the same, and that memory stays allocated until the process ends.
 */
UFORM_EXPORT void uform_arena_close(uform_arena_close_t* arguments);

/**
 *  @brief Frees the arena and every output in it, closing it first if no close did; @c NULL is
 *      safe, and it cannot fail, so takes no outcome and never refuses while its outputs are held:
 *      release every hold first.
 *  @param[in,out] arena The arena to be freed; invalid afterwards.
 *
 *  Waits until every deferred call naming the handle is final.
 */
UFORM_EXPORT void uform_arena_free(uform_arena_t arena);

/** The arguments of @c uform_arena_hold_outputs. */
typedef struct uform_arena_hold_outputs_t {

    /** The arena whose outputs to hold. */
    uform_arena_t arena;

    /** Output for the outcome, final on return. */
    uform_outcome_t* outcome;
} uform_arena_hold_outputs_t;

/**
 *  @brief Counts one more hold on the arena's outputs, for a view a consumer reads in place, so no
 *      call rewinds them and no close frees them until @c uform_arena_release_outputs ; a free
 *      never refuses, so it comes after.
 *
 *  While the outputs are held, every call naming the arena and its close answer
 *  @c uform_status_contended_k .
 *
 *  @par Statuses:
 *  - @c uform_status_uninitialized_k A @c NULL or closed arena.
 *  - @c uform_status_contended_k A call or a close holds the arena.
 *  - @c uform_status_overflow_k The outputs are held @c UINT32_MAX times already.
 */
UFORM_EXPORT void uform_arena_hold_outputs(uform_arena_hold_outputs_t* arguments);

/** Releases one hold @c uform_arena_hold_outputs counted, once the consumer is done, on any thread;
 *  a @c NULL arena or one whose outputs nobody holds is left as it is. */
UFORM_EXPORT void uform_arena_release_outputs(uform_arena_t arena);

/** The arena's generation: every call landing outputs in the arena advances it exactly once, as it
 *  rewinds the arena and before it writes, and a call refused before that leaves it. An output made
 *  under @c g is current while this answers @c g. @c NULL answers 0. */
UFORM_EXPORT uint64_t uform_arena_generation(uform_arena_t arena);

/** The residency @p arena was made with, also while a call holds it and once it is closed, or
 *  @c uform_residency_unknown_k for @c NULL. */
UFORM_EXPORT uform_residency_t uform_arena_residency(uform_arena_t arena);

/** Where the calls of @p executor compute: @c uform_residency_vram_k when it drives GPUs, or
 *  @c uform_residency_ram_k for a RAM executor and for @c NULL, the calling thread. Fixed at
 *  creation, so it also answers while a call holds the executor and once it is closed. */
UFORM_EXPORT uform_residency_t uform_executor_residency(uform_executor_t executor);

/**
 *  @brief Where the outputs of @p arena are, as Arrow and DLPack name it: Arrow's device type and
 *      the vendor's ordinal, with -1 for plain host pages and Apple's RAM.
 *  @param[in] arena The arena, whose @c NULL reads as plain host pages.
 *  @param[out] device_type Receives one of the @c ARROW_DEVICE_* numbers, which DLPack shares: CPU,
 *      CUDA, CUDA_HOST, ROCM, ROCM_HOST or METAL. The host may read all but CUDA and ROCM ones.
 *  @param[out] device_id Receives the GPU's ordinal in its vendor's runtime, or -1.
 *
 *  Page-locked pages name the GPU they are locked for, and an Apple GPU's RAM arena reads as CPU.
 *  The answer never changes, also while a call holds the arena and once it is closed.
 */
UFORM_EXPORT void uform_arena_device(uform_arena_t arena, int32_t* device_type, int64_t* device_id);

/**
 *  @brief Reports the version of the library this process linked, which may differ from the
 *      @c UFORM_VERSION_MAJOR family of macros it was compiled against.
 *  @param[out] major The major version, which changes whenever an argument structure does.
 *  @param[out] minor The minor version.
 *  @param[out] patch The patch version, where none of the three outputs may be @c NULL.
 */
UFORM_EXPORT void uform_version(int* major, int* minor, int* patch);

/** The version of the library as a static null-terminated string. */
UFORM_EXPORT char const* uform_version_name(void);

/**
 *  @brief Writes the hardware capabilities this binary was compiled with, like
 *      "serial,haswell,skylake".
 *  @param[out] names Destination, always null-terminated; the list is cut to fit.
 *  @param[in] capacity Bytes in @p names; zero writes nothing.
 *  @return Bytes written, excluding the null terminator. At @c capacity - 1 the list may be cut, so
 *      grow @p names and call again.
 */
UFORM_EXPORT size_t uform_capabilities_compiled(char* names, size_t capacity);

/** The block-product dtypes the encoder compiles, bit @c n standing for the @c uform_dtype_t
 *  valued @c n ; a model load in any other answers @c uform_status_unsupported_k . */
UFORM_EXPORT uint64_t uform_encoder_dtypes_compiled(void);

/**
 *  @brief Writes the hardware capabilities the current machine offers at runtime, as
 *      @c uform_capabilities_compiled does. The first call opens every GPU to read them.
 *  @param[out] names Destination, always null-terminated; the list is cut to fit.
 *  @param[in] capacity Bytes in @p names; zero writes nothing.
 *  @return Bytes written, excluding the null terminator.
 */
UFORM_EXPORT size_t uform_capabilities_available(char* names, size_t capacity);

#ifdef __cplusplus
}
#endif

#endif // UNUM_UFORM_TYPES_H
