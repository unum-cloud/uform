/**
 *  @file src_stub/types.cpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief The vocabulary verbs that belong to no modality: outcomes, the running calls, executors,
 *      arenas, names, version and capabilities.
 *
 *  A stand-in dispatches to no kernels, so it reports @c serial wherever a binding asks for
 *  capabilities. Only the RAM executor constructor succeeds, as VRAM needs a GPU backend this
 *  library never includes.
 */
#include <algorithm>   // `std::find`, `std::any_of`
#include <limits>      // `std::numeric_limits` - the cap on an arena's holds
#include <mutex>       // `std::mutex`, `std::lock_guard`, `std::unique_lock`
#include <string_view> // `std::string_view`
#include <variant>     // `std::visit`
#include <vector>      // `std::vector`

#include "uform/arrow_abi.h" // `ARROW_DEVICE_CPU`
#include "lib.hpp"

namespace uf = unum::uform;
using namespace unum::uform;

/** Every call running on some caller's thread, so a wait or a free finds the calls naming its
 *  handle without asking each executor. */
struct calls_t {
    std::mutex guard;

    /** Bumped under @ref guard whenever a running call becomes final, and waited on outside it. */
    std::uint64_t finished = 0;

    /** Calls running on some caller's thread right now, each owned by the frame that runs it. */
    std::vector<call_t const*> running;
};

static calls_t calls;

void uf::release_arena(uform_arena_t arena, uform_outcome_t const* call) {
    if (!arena) return;
    std::lock_guard<std::mutex> lock(calls.guard);
    if (arena->holder == call) arena->holder = nullptr;
}

char const* uf::cpu_class_name(uform_cpu_class_t const& cpu_class) {
    switch (stored_enum_value(cpu_class)) {
    case uform_cpu_class_unknown_k: return "unknown";
    case uform_cpu_class_serial_k: return "serial";
    case uform_cpu_class_intel_haswell_k: return "intel-haswell";
    case uform_cpu_class_intel_sierra_k: return "intel-sierra";
    case uform_cpu_class_intel_skylake_k: return "intel-skylake";
    case uform_cpu_class_intel_icelake_k: return "intel-icelake";
    case uform_cpu_class_amd_genoa_k: return "amd-genoa";
    case uform_cpu_class_intel_sapphire_k: return "intel-sapphire";
    case uform_cpu_class_intel_granite_k: return "intel-granite";
    case uform_cpu_class_intel_diamond_k: return "intel-diamond";
    case uform_cpu_class_aws_g2_k: return "aws-g2";
    case uform_cpu_class_apple_m2_k: return "apple-m2";
    case uform_cpu_class_apple_m4_k: return "apple-m4";
    case uform_cpu_class_aws_g5_k: return "aws-g5";
    case uform_cpu_class_nvidia_vera_k: return "nvidia-vera";
    case uform_cpu_class_alibaba_c930_k: return "alibaba-c930";
    case uform_cpu_class_ibm_power10_k: return "ibm-power10";
    case uform_cpu_class_wasm32_v128_k: return "wasm32-v128";
    case uform_cpu_class_wasm64_extended_k: return "wasm64-extended";
    case uform_cpu_class_loongson_3a6000_k: return "loongson-3a6000";
    case uform_cpu_class_monoversioned_k: return "monoversioned";
    }
    return "unrecognized";
}

/** Runs @p call, which the caller already listed as running, then delists it and
 *  wakes every waiter. */
static void run_listed(call_t& call) {
    std::visit([&](auto& arguments) { call.verb(&arguments); }, call.arguments);
    std::lock_guard<std::mutex> lock(calls.guard);
    calls.running.erase(std::find(calls.running.begin(), calls.running.end(), &call));
    serial_atomic_ref<std::uint64_t> {calls.finished}.fetch_add(1, std::memory_order_release);
}

void uf::run_holding(call_t call, uform_outcome_t* outcome) {
    {
        std::lock_guard<std::mutex> lock(calls.guard);
        if (std::any_of(calls.running.begin(), calls.running.end(), [&](call_t const* running) {
                return call.held_executor && running->held_executor == call.held_executor;
            }))
            return propagate_error(uform_status_contended_k, outcome, "Another call holds the executor"), void();
        calls.running.push_back(&call);
    }
    run_listed(call);
}

std::size_t uf::scratch_limit_of(uform_outcome_t const* call) {
    std::lock_guard<std::mutex> lock(calls.guard);
    for (call_t const* const running : calls.running)
        if (running->handles.front() == call && running->held_executor) return running->held_executor->scratch_limit;
    return 0;
}

bool uf::is_running(uform_outcome_t const* call) {
    std::lock_guard<std::mutex> lock(calls.guard);
    return std::any_of(calls.running.begin(), calls.running.end(),
                       [=](call_t const* running) { return running->handles.front() == call; });
}

void uf::wait_for_calls_using(void const* handle) {
    if (!handle) return;
    auto const names_handle = [=](call_t const& call) {
        return std::find(call.handles.begin(), call.handles.end(), handle) != call.handles.end();
    };
    std::unique_lock<std::mutex> lock(calls.guard);
    for (;;) {
        if (std::any_of(calls.running.begin(), calls.running.end(),
                        [&](call_t const* running) { return names_handle(*running); })) {
            serial_atomic_ref<std::uint64_t> const finished {calls.finished};
            std::uint64_t const seen = finished.load(std::memory_order_relaxed);
            lock.unlock(); // the running call delists itself under this lock
            while (finished.load(std::memory_order_acquire) == seen)
                serial_waiter_t {}(&calls.finished, seen, std::size_t {0}, fu::wait_capped_k);
            lock.lock();
        }
        else return;
    }
}

bool uf::hold_arena(uform_arena_t arena, uform_outcome_t const* call) {
    if (!arena) return true;
    std::lock_guard<std::mutex> lock(calls.guard);
    if (arena->holds || (arena->holder && arena->holder != call)) return false;
    arena->holder = call;
    return true;
}

/** Whether the calling thread runs the call holding @p executor, as its progress handlers do. */
static bool runs_holding_call(uform_executor_t executor) {
    std::lock_guard<std::mutex> lock(calls.guard);
    return std::any_of(calls.running.begin(), calls.running.end(), [=](call_t const* running) {
        return running->held_executor == executor && running->thread == fu::current_thread_id();
    });
}

extern "C" {

char const* uform_status_name(uform_status_t status) {
    switch (stored_enum_value(status)) {
    case uform_status_success_k: return "success";
    case uform_status_deferred_k: return "deferred";
    case uform_status_out_of_memory_k: return "out-of-memory";
    case uform_status_shape_mismatch_k: return "shape-mismatch";
    case uform_status_unsupported_layout_k: return "unsupported-layout";
    case uform_status_unknown_kind_k: return "unknown-kind";
    case uform_status_io_k: return "io";
    case uform_status_device_k: return "device";
    case uform_status_malformed_k: return "malformed";
    case uform_status_internal_k: return "internal";
    case uform_status_overflow_k: return "overflow";
    case uform_status_uninitialized_k: return "uninitialized";
    case uform_status_config_mismatch_k: return "config-mismatch";
    case uform_status_contended_k: return "contended";
    case uform_status_cancelled_k: return "cancelled";
    case uform_status_unsupported_k: return "unsupported";
    case uform_status_invalid_argument_k: return "invalid-argument";
    }
    return "unrecognized";
}

uform_status_t uform_status_from_name(uform_bytes_view_t name, uform_status_t* status) {
    return read_name<uform_status_t>(
        name,
        {uform_status_success_k, uform_status_deferred_k, uform_status_out_of_memory_k, uform_status_shape_mismatch_k,
         uform_status_unsupported_layout_k, uform_status_unknown_kind_k, uform_status_io_k, uform_status_device_k,
         uform_status_malformed_k, uform_status_internal_k, uform_status_overflow_k, uform_status_uninitialized_k,
         uform_status_config_mismatch_k, uform_status_contended_k, uform_status_cancelled_k, uform_status_unsupported_k,
         uform_status_invalid_argument_k},
        uform_status_name, status);
}

uform_status_t uform_outcome_wait(uform_outcome_t* outcome) {
    if (!outcome) return uform_status_invalid_argument_k;
    wait_for_calls_using(outcome);
    serial_atomic_ref<uform_status_t> status {outcome->status};
    uform_status_t current = status.load(std::memory_order_acquire);
    for (; current == uform_status_deferred_k; current = status.load(std::memory_order_acquire))
        serial_waiter_t {}(&outcome->status, current, std::size_t {0}, fu::wait_capped_k);
    return current;
}

uform_status_t uform_outcome_status(uform_outcome_t* outcome) {
    if (!outcome) return uform_status_invalid_argument_k;
    return serial_atomic_ref<uform_status_t> {outcome->status}.load(std::memory_order_acquire);
}

char const* uform_dtype_name(uform_dtype_t dtype) {
    switch (stored_enum_value(dtype)) {
    case uform_dtype_unknown_k: return "unknown";
    case uform_dtype_f64_k: return "f64";
    case uform_dtype_f32_k: return "f32";
    case uform_dtype_bf16_k: return "bf16";
    case uform_dtype_f16_k: return "f16";
    case uform_dtype_e5m2_k: return "e5m2";
    case uform_dtype_e4m3_k: return "e4m3";
    case uform_dtype_e3m2_k: return "e3m2";
    case uform_dtype_e2m3_k: return "e2m3";
    case uform_dtype_i8_k: return "i8";
    case uform_dtype_i4x2_k: return "i4x2";
    case uform_dtype_i32_k: return "i32";
    case uform_dtype_u8_k: return "u8";
    case uform_dtype_u4x2_k: return "u4x2";
    case uform_dtype_u1x8_k: return "u1x8";
    }
    return "unrecognized";
}

uform_status_t uform_dtype_from_name(uform_bytes_view_t name, uform_dtype_t* dtype) {
    return read_name<uform_dtype_t>(
        name,
        {uform_dtype_unknown_k, uform_dtype_f64_k, uform_dtype_f32_k, uform_dtype_bf16_k, uform_dtype_f16_k,
         uform_dtype_e5m2_k, uform_dtype_e4m3_k, uform_dtype_e3m2_k, uform_dtype_e2m3_k, uform_dtype_i8_k,
         uform_dtype_i4x2_k, uform_dtype_i32_k, uform_dtype_u8_k, uform_dtype_u4x2_k, uform_dtype_u1x8_k},
        uform_dtype_name, dtype);
}

char const* uform_cpu_class_name(uform_cpu_class_t cpu_class) { return cpu_class_name(cpu_class); }

uform_status_t uform_cpu_class_from_name(uform_bytes_view_t name, uform_cpu_class_t* cpu_class) {
    return read_name<uform_cpu_class_t>(
        name, {uform_cpu_class_unknown_k,       uform_cpu_class_serial_k,          uform_cpu_class_monoversioned_k,
               uform_cpu_class_intel_haswell_k, uform_cpu_class_intel_sierra_k,    uform_cpu_class_intel_skylake_k,
               uform_cpu_class_intel_icelake_k, uform_cpu_class_amd_genoa_k,       uform_cpu_class_intel_sapphire_k,
               uform_cpu_class_intel_granite_k, uform_cpu_class_intel_diamond_k,   uform_cpu_class_aws_g2_k,
               uform_cpu_class_apple_m2_k,      uform_cpu_class_apple_m4_k,        uform_cpu_class_aws_g5_k,
               uform_cpu_class_nvidia_vera_k,   uform_cpu_class_alibaba_c930_k,    uform_cpu_class_ibm_power10_k,
               uform_cpu_class_wasm32_v128_k,   uform_cpu_class_wasm64_extended_k, uform_cpu_class_loongson_3a6000_k},
        uform_cpu_class_name, cpu_class);
}

char const* uform_gpu_class_name(uform_gpu_class_t gpu_class) {
    switch (stored_enum_value(gpu_class)) {
    case uform_gpu_class_unknown_k: return "unknown";
    case uform_gpu_class_nvidia_ampere_k: return "nvidia-ampere";
    case uform_gpu_class_nvidia_ada_k: return "nvidia-ada";
    case uform_gpu_class_nvidia_hopper_k: return "nvidia-hopper";
    case uform_gpu_class_nvidia_blackwell_k: return "nvidia-blackwell";
    case uform_gpu_class_nvidia_blackwellrtx_k: return "nvidia-blackwellrtx";
    case uform_gpu_class_nvidia_rubin_k: return "nvidia-rubin";
    case uform_gpu_class_amd_cdna3_k: return "amd-cdna3";
    case uform_gpu_class_amd_cdna4_k: return "amd-cdna4";
    case uform_gpu_class_amd_cdna5_k: return "amd-cdna5";
    case uform_gpu_class_apple_metal7_k: return "apple-metal7";
    case uform_gpu_class_apple_metal9_k: return "apple-metal9";
    case uform_gpu_class_apple_metal10_k: return "apple-metal10";
    }
    return "unrecognized";
}

uform_status_t uform_gpu_class_from_name(uform_bytes_view_t name, uform_gpu_class_t* gpu_class) {
    return read_name<uform_gpu_class_t>(
        name,
        {uform_gpu_class_unknown_k, uform_gpu_class_nvidia_ampere_k, uform_gpu_class_nvidia_ada_k,
         uform_gpu_class_nvidia_hopper_k, uform_gpu_class_nvidia_blackwell_k, uform_gpu_class_nvidia_blackwellrtx_k,
         uform_gpu_class_nvidia_rubin_k, uform_gpu_class_amd_cdna3_k, uform_gpu_class_amd_cdna4_k,
         uform_gpu_class_amd_cdna5_k, uform_gpu_class_apple_metal7_k, uform_gpu_class_apple_metal9_k,
         uform_gpu_class_apple_metal10_k},
        uform_gpu_class_name, gpu_class);
}

char const* uform_gpu_vendor_name(uform_gpu_vendor_t vendor) {
    switch (stored_enum_value(vendor)) {
    case uform_gpu_vendor_unknown_k: return "unknown";
    case uform_gpu_vendor_nvidia_k: return "nvidia";
    case uform_gpu_vendor_amd_k: return "amd";
    case uform_gpu_vendor_apple_k: return "apple";
    }
    return "unrecognized";
}

void uform_gpu_devices(uform_gpu_devices_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->devices_count, uform_status_invalid_argument_k, "The count output must not be null",
                  outcome))
        return;
    *arguments->devices_count = 0;
}

/** Refuses what no vendor's runtime spells, then any device, as the stand-in drives none. */
uform_status_t uform_device_from_name(uform_bytes_view_t name, std::int32_t* device) {
    if (!device) return uform_status_invalid_argument_k;
    std::string_view const text = as_text(name);
    std::size_t const colon = text.find(':');
    if (colon == std::string_view::npos) return uform_status_invalid_argument_k;
    std::string_view const runtime = text.substr(0, colon), digits = text.substr(colon + 1);
    if ((runtime != "cuda" && runtime != "rocm" && runtime != "metal") || digits.empty() ||
        digits.find_first_not_of("0123456789") != std::string_view::npos)
        return uform_status_invalid_argument_k;
    return uform_status_device_k;
}

void uform_executor_for_ram(uform_executor_for_ram_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, uform_status_invalid_argument_k, "The executor output must not be null",
                  outcome))
        return;
    *arguments->executor = nullptr;
    uform_executor_handle_t* const executor = new (std::nothrow) uform_executor_handle_t {};
    if (reject_if(!executor, uform_status_out_of_memory_k, "Failed to allocate the executor", outcome)) return;
    executor->scratch_limit = arguments->scratch_limit;
    *arguments->executor = executor;
}

void uform_executor_for_vram(uform_executor_for_vram_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, uform_status_invalid_argument_k, "The executor output must not be null",
                  outcome))
        return;
    *arguments->executor = nullptr;
    uform_vram_options_t const& requested = arguments->vram;
    if (reject_if(arguments->streams && !requested.devices_count, uform_status_invalid_argument_k,
                  "Streams pair with the devices named beside them", outcome))
        return;
    if (reject_if(requested.devices_count && !requested.devices, uform_status_invalid_argument_k,
                  "The devices must not be null", outcome))
        return;
    for (std::size_t index = 0; arguments->streams && index != requested.devices_count; ++index)
        for (std::size_t earlier = 0; earlier != index; ++earlier)
            if (reject_if(requested.devices[earlier] == requested.devices[index], uform_status_invalid_argument_k,
                          "Each adopted stream needs its own device", outcome))
                return;
    propagate_error(uform_status_device_k, outcome, "This build has no GPU backends");
}

char const* uform_mood_name(uform_mood_t mood) {
    switch (stored_enum_value(mood)) {
    case uform_mood_parked_k: return "parked";
    case uform_mood_spinning_k: return "spinning";
    }
    return "unrecognized";
}

uform_status_t uform_mood_from_name(uform_bytes_view_t name, uform_mood_t* mood) {
    return read_name<uform_mood_t>(name, {uform_mood_parked_k, uform_mood_spinning_k}, uform_mood_name, mood);
}

void uform_executor_drain(uform_executor_drain_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    auto const mood = stored_enum_value(arguments->mood);
    if (reject_if(mood != uform_mood_parked_k && mood != uform_mood_spinning_k, uform_status_invalid_argument_k,
                  "The mood names no value", outcome))
        return;
    if (reject_if(arguments->executor && arguments->executor->lifetime.closed<serial_atomic_ref>(),
                  uform_status_uninitialized_k, "The executor was closed", outcome))
        return;
    if (!arguments->executor) return;
    if (reject_if(runs_holding_call(arguments->executor), uform_status_contended_k,
                  "A callback cannot drain the executor running it", outcome))
        return;
    wait_for_calls_using(arguments->executor);
}

/* Every stand-in executor computes on the host, so each stream verb refuses it as a RAM one. */
void uform_executor_stream(uform_executor_stream_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, uform_status_uninitialized_k, "The executor must not be null", outcome)) return;
    if (reject_if(arguments->executor->lifetime.closed<serial_atomic_ref>(), uform_status_uninitialized_k,
                  "The executor was closed", outcome))
        return;
    if (reject_if(!arguments->stream, uform_status_invalid_argument_k, "The stream output must not be null", outcome))
        return;
    *arguments->stream = nullptr;
    propagate_error(uform_status_unsupported_k, outcome, "A RAM executor drives no stream");
}

void uform_executor_follow(uform_executor_follow_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, uform_status_uninitialized_k, "The executor must not be null", outcome)) return;
    if (reject_if(arguments->executor->lifetime.closed<serial_atomic_ref>(), uform_status_uninitialized_k,
                  "The executor was closed", outcome))
        return;
    if (reject_if(!arguments->event == !arguments->stream, uform_status_invalid_argument_k,
                  "Exactly one of an event and a stream", outcome))
        return;
    propagate_error(uform_status_unsupported_k, outcome, "A RAM executor drives no stream");
}

void uform_executor_accepts(uform_executor_accepts_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, uform_status_uninitialized_k, "The executor must not be null", outcome)) return;
    if (reject_if(arguments->executor->lifetime.closed<serial_atomic_ref>(), uform_status_uninitialized_k,
                  "The executor was closed", outcome))
        return;
    propagate_error(uform_status_unsupported_k, outcome, "A RAM executor drives no stream");
}

/** Refuses later calls on the executor and waits out the one running; the stand-in holds nothing
 *  more to release. */
void uform_executor_close(uform_executor_close_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    uform_executor_t const executor = arguments->executor;
    if (!executor) return;
    if (reject_if(runs_holding_call(executor), uform_status_contended_k,
                  "A callback cannot close the executor running it", outcome))
        return;
    if (executor->lifetime.close<serial_waiter_t, serial_atomic_ref>())
        executor->lifetime.settle<serial_waiter_t, serial_atomic_ref>();
    wait_for_calls_using(executor);
}

void uform_executor_free(uform_executor_t executor) {
    wait_for_calls_using(executor);
    delete executor;
}

char const* uform_residency_name(uform_residency_t residency) {
    switch (stored_enum_value(residency)) {
    case uform_residency_unknown_k: return "unknown";
    case uform_residency_ram_k: return "ram";
    case uform_residency_vram_k: return "vram";
    }
    return "unrecognized";
}

void uform_arena_init(uform_arena_init_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->arena, uform_status_invalid_argument_k, "The arena output must not be null", outcome))
        return;
    *arguments->arena = nullptr;
    auto const residency = stored_enum_value(arguments->residency);
    if (reject_if(residency != uform_residency_unknown_k && residency != uform_residency_ram_k &&
                      residency != uform_residency_vram_k,
                  uform_status_invalid_argument_k, "The residency names no value", outcome))
        return;
    if (reject_if(arguments->executor && residency == uform_residency_unknown_k, uform_status_invalid_argument_k,
                  "An executor's arena must name its residency, RAM or VRAM", outcome))
        return;
    if (reject_if(arguments->executor && arguments->executor->lifetime.closed<serial_atomic_ref>(),
                  uform_status_uninitialized_k, "The executor was closed", outcome))
        return;
    if (reject_if(residency == uform_residency_vram_k, uform_status_device_k, "Only a VRAM executor makes a VRAM arena",
                  outcome))
        return;
    uform_arena_handle_t* const arena = new (std::nothrow) uform_arena_handle_t {};
    if (reject_if(!arena, uform_status_out_of_memory_k, "Failed to allocate the arena", outcome)) return;
    *arguments->arena = arena;
}

/** Refuses later calls naming the arena, waits out those running, then frees its buffer, unless its
 *  outputs are held, which refuses the close instead. */
void uform_arena_close(uform_arena_close_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    uform_arena_t const arena = arguments->arena;
    if (!arena) return;
    {
        std::lock_guard<std::mutex> lock(calls.guard);
        if (reject_if(arena->holds, uform_status_contended_k, "The arena's outputs are held", outcome)) return;
        if (arena->lifetime.close<serial_waiter_t, serial_atomic_ref>())
            arena->lifetime.settle<serial_waiter_t, serial_atomic_ref>();
    }
    wait_for_calls_using(arena);
    std::lock_guard<std::mutex> lock(calls.guard);
    arena->memory.reset();
    arena->capacity = 0;
}

void uform_arena_free(uform_arena_t arena) {
    wait_for_calls_using(arena);
    delete arena;
}

void uform_arena_hold_outputs(uform_arena_hold_outputs_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    uform_arena_t const arena = arguments->arena;
    if (reject_if(!arena, uform_status_uninitialized_k, "The arena must not be null", outcome)) return;
    std::lock_guard<std::mutex> lock(calls.guard);
    if (reject_if(arena->lifetime.closed<serial_atomic_ref>(), uform_status_uninitialized_k, "The arena was closed",
                  outcome))
        return;
    if (reject_if(arena->holder, uform_status_contended_k, "A call or a close holds the arena", outcome)) return;
    if (reject_if(arena->holds == (std::numeric_limits<std::uint32_t>::max)(), uform_status_overflow_k,
                  "The arena's outputs are held too many times", outcome))
        return;
    ++arena->holds;
}

void uform_arena_release_outputs(uform_arena_t arena) {
    if (!arena) return;
    std::lock_guard<std::mutex> lock(calls.guard);
    if (arena->holds) --arena->holds;
}

uint64_t uform_arena_generation(uform_arena_t arena) {
    return arena ? serial_atomic_ref<std::uint64_t> {arena->generation}.load(std::memory_order_relaxed) : 0;
}

uform_residency_t uform_arena_residency(uform_arena_t arena) {
    return arena ? uform_residency_ram_k : uform_residency_unknown_k;
}

uform_residency_t uform_executor_residency(uform_executor_t) { return uform_residency_ram_k; }

void uform_arena_device(uform_arena_t, int32_t* device_type, int64_t* device_id) {
    *device_type = ARROW_DEVICE_CPU, *device_id = -1;
}

void uform_version(int* major, int* minor, int* patch) {
    if (major) *major = UFORM_VERSION_MAJOR;
    if (minor) *minor = UFORM_VERSION_MINOR;
    if (patch) *patch = UFORM_VERSION_PATCH;
}

char const* uform_version_name(void) { return UFORM_VERSION_NAME; }

std::size_t uform_capabilities_compiled(char* names, std::size_t capacity) {
    if (!capacity) return 0;
    std::size_t const length = std::string_view {"serial"}.copy(names, capacity - 1);
    names[length] = '\0';
    return length;
}

std::uint64_t uform_encoder_dtypes_compiled(void) { return encoder_dtypes_compiled_k; }

std::size_t uform_capabilities_available(char* names, std::size_t capacity) {
    return uform_capabilities_compiled(names, capacity);
}

} // extern "C"
