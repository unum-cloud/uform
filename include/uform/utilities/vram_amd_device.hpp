/**
 *  @file include/uform/utilities/vram_amd_device.hpp
 *  @author Ash Vardanian
 *  @date October 28, 2026
 *  @brief The HIP runtime's entry points, resolved into one table from a library opened at first
 *      use, and the stream, event and module owners every AMD executor queues through.
 *
 *  The inference library never links @c libamdhip64 , so it loads on a machine without ROCm:
 *  @c hip_api_t::load opens it, and a machine without it keeps an empty table. Plain C++ needing
 *  no SDK: the types, constants and prototypes the table calls are spelled here, copied from the
 *  runtime's stable ABI, so any host compiler builds the launches. Every sibling engine also has
 *  the @c Shared @c VRAM regions, and @c selftest @c --siblings lists where they differ.
 */
#pragma once

#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uintptr_t` - the runtime's default stream handles

#include <array>   // `std::array` - the legacy streams of a call without an executor
#include <limits>  // `std::numeric_limits` - no ceiling on activations
#include <span>    // `std::span` - the devices an executor opens over, a code object's bytes
#include <utility> // `std::exchange`, `std::swap`, `std::move`

#include <forkunion/atomics.hpp> // `fu::standard_atomic_ref` - the executor's claim word

#include "uform/utilities/blocking_files.hpp" // `shared_library_t` - the runtime opened at first use
#include "uform/utilities/ram_device.hpp"     // `growing_arena`, `forkunion_allocator` - pinned placement
#include "uform/utilities/types.hpp"          // `status_t`, `byte_t`, `gpu_vendor_t`, `gpu_devices_capacity_k`

namespace unum::uform::utilities {

#pragma region Runtime ABI

/** The runtime's status word, @c hipError_t , naming the values UForm tells apart; any other
 *  is a failure. */
enum hip_result_t : int {
    hip_success_k = 0,
    hip_error_not_initialized_k = 3,
    hip_error_invalid_device_k = 101,
    hip_error_no_binary_for_gpu_k = 209,
    hip_error_not_ready_k = 600,
};

/** The runtime's opaque handles: @c hipStream_t , @c hipEvent_t , @c hipModule_t and
 *  @c hipFunction_t . */
using hip_stream_handle_t = struct hip_stream_opaque_t*;
using hip_event_handle_t = struct hip_event_opaque_t*;
using hip_module_handle_t = struct hip_module_opaque_t*;
using hip_function_handle_t = struct hip_function_opaque_t*;

/** The @c hipMemcpyKind values; UForm copies with the default, which unified addressing
 *  resolves. */
enum hip_copy_kind_t : int {
    hip_copy_host_to_device_k = 1,
    hip_copy_device_to_host_k = 2,
    hip_copy_device_to_device_k = 3,
    hip_copy_default_k = 4,
};

/** The @c hipDeviceAttribute_t values UForm queries; on AMD the compute capability is the @c gfx
 *  processor's major and minor version. */
enum hip_device_attribute_t : int {
    hip_attribute_compute_capability_major_k = 23,
    hip_attribute_compute_capability_minor_k = 61,
    hip_attribute_multiprocessor_count_k = 63,
    hip_attribute_warp_size_k = 87,
};

/** The @c hipMemoryAdvise values the table's managed memory takes. */
enum hip_memory_advice_t : int {
    hip_advise_preferred_location_k = 3,
    hip_advise_accessed_by_k = 5,
};

/** The flags UForm passes: @c hipStreamNonBlocking , @c hipEventBlockingSync ,
 *  @c hipEventDisableTiming and @c hipHostMallocPortable . */
inline constexpr unsigned hip_stream_non_blocking_k = 1;
inline constexpr unsigned hip_event_blocking_sync_k = 1;
inline constexpr unsigned hip_event_disable_timing_k = 2;
inline constexpr unsigned hip_host_portable_k = 1;

/** The runtime's legacy and per-thread default streams, which no executor adopts. */
inline hip_stream_handle_t const hip_stream_legacy_handle_k = reinterpret_cast<hip_stream_handle_t>(
    std::uintptr_t {0x1});
inline hip_stream_handle_t const hip_stream_per_thread_handle_k = reinterpret_cast<hip_stream_handle_t>(
    std::uintptr_t {0x2});

#pragma endregion Runtime ABI

#pragma region Shared VRAM Driver

/** What the runtime calls in stream order once the work queued before it finished, with that
 *  work's status and the pointer given beside it; it must make no runtime call. */
using hip_stream_callback_t = void (*)(hip_stream_handle_t, hip_result_t, void*);

/**
 *  @brief The HIP entry points every engine calls, resolved from @c libamdhip64 once per process.
 *
 *  Every entry is null when the library is absent or lacks any of them, which leaves AMD with no
 *  devices; each spells the C prototype of the exported symbol it is resolved by. An engine's
 *  optional entries resolve apart from these, so a runtime lacking one keeps this table whole.
 */
struct hip_api_t {
    hip_result_t (*get_device_count)(int*) = nullptr;
    hip_result_t (*get_device)(int*, int) = nullptr;
    hip_result_t (*get_device_attribute)(int*, hip_device_attribute_t, int) = nullptr;
    hip_result_t (*get_device_name)(char*, int, int) = nullptr;
    hip_result_t (*get_pci_bus_id)(char*, int, int) = nullptr;
    hip_result_t (*get_device_memory)(std::size_t*, int) = nullptr;
    hip_result_t (*can_access_peer)(int*, int, int) = nullptr;
    hip_result_t (*get_current_device)(int*) = nullptr;
    hip_result_t (*get_primary_context_state)(int, unsigned*, int*) = nullptr;
    hip_result_t (*set_device)(int) = nullptr;
    hip_result_t (*pointer_attribute)(void*, int, void const*) = nullptr;
    hip_result_t (*malloc_async)(void**, std::size_t, hip_stream_handle_t) = nullptr;
    hip_result_t (*free_async)(void*, hip_stream_handle_t) = nullptr;
    hip_result_t (*malloc_managed)(void**, std::size_t, unsigned) = nullptr;
    hip_result_t (*malloc)(void**, std::size_t) = nullptr;
    hip_result_t (*memory_advise)(void const*, std::size_t, hip_memory_advice_t, int) = nullptr;
    hip_result_t (*free)(void*) = nullptr;
    hip_result_t (*host_malloc)(void**, std::size_t, unsigned) = nullptr;
    hip_result_t (*host_free)(void*) = nullptr;
    hip_result_t (*host_register)(void*, std::size_t, unsigned) = nullptr;
    hip_result_t (*host_unregister)(void*) = nullptr;
    hip_result_t (*copy)(void*, void const*, std::size_t, hip_copy_kind_t) = nullptr;
    hip_result_t (*copy_async)(void*, void const*, std::size_t, hip_copy_kind_t, hip_stream_handle_t) = nullptr;
    hip_result_t (*copy_2d_async)(void*, std::size_t, void const*, std::size_t, std::size_t, std::size_t,
                                  hip_copy_kind_t, hip_stream_handle_t) = nullptr;
    hip_result_t (*fill)(void*, int, std::size_t) = nullptr;
    hip_result_t (*fill_async)(void*, int, std::size_t, hip_stream_handle_t) = nullptr;
    hip_result_t (*fill_words_async)(void*, int, std::size_t, hip_stream_handle_t) = nullptr;
    hip_result_t (*stream_create_with_flags)(hip_stream_handle_t*, unsigned) = nullptr;
    hip_result_t (*stream_destroy)(hip_stream_handle_t) = nullptr;
    hip_result_t (*stream_synchronize)(hip_stream_handle_t) = nullptr;
    hip_result_t (*stream_query)(hip_stream_handle_t) = nullptr;
    hip_result_t (*stream_get_device)(hip_stream_handle_t, int*) = nullptr;
    hip_result_t (*stream_wait_event)(hip_stream_handle_t, hip_event_handle_t, unsigned) = nullptr;
    hip_result_t (*stream_add_callback)(hip_stream_handle_t, hip_stream_callback_t, void*, unsigned) = nullptr;
    hip_result_t (*event_create_with_flags)(hip_event_handle_t*, unsigned) = nullptr;
    hip_result_t (*event_record)(hip_event_handle_t, hip_stream_handle_t) = nullptr;
    hip_result_t (*event_query)(hip_event_handle_t) = nullptr;
    hip_result_t (*event_synchronize)(hip_event_handle_t) = nullptr;
    hip_result_t (*event_destroy)(hip_event_handle_t) = nullptr;
    hip_result_t (*module_load_data)(hip_module_handle_t*, void const*) = nullptr;
    hip_result_t (*module_unload)(hip_module_handle_t) = nullptr;
    hip_result_t (*module_get_function)(hip_function_handle_t*, hip_module_handle_t,
                                        char const*) = nullptr; // vendor-boundary
    hip_result_t (*function_get_attribute)(int*, int, hip_function_handle_t) = nullptr;
    hip_result_t (*function_set_attribute)(void const*, int, int) = nullptr;
    hip_result_t (*module_launch_kernel)(hip_function_handle_t, unsigned, unsigned, unsigned, unsigned, unsigned,
                                         unsigned, unsigned, hip_stream_handle_t, void**, void**) = nullptr;

    /** The memory domain nearest each device, where its pinned host bytes go, or
     *  @c no_memory_domain_k where none is known. */
    fu_memory_domain_id_t memory_domains[gpu_devices_capacity_k] = {};

    /** Whether the runtime loaded with every entry resolved. */
    explicit operator bool() const noexcept { return module_launch_kernel != nullptr; }

    /** Opens the runtime and resolves every entry, or answers the empty table. The library stays
     *  open for the life of the process, as the table points into it. */
    static hip_api_t load() noexcept {
        // Each system names the runtime its own way, and opening another's name merely fails.
        shared_library_t library;
        for (char const* name : // vendor-boundary
             {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "amdhip64_7.dll", "amdhip64_6.dll"})
            if ((library = shared_library_t::open(name))) break;
        if (!library) return {};
        hip_api_t runtime;
        bool const resolved = //
            library.resolve("hipGetDeviceCount", runtime.get_device_count) &&
            library.resolve("hipDeviceGet", runtime.get_device) &&
            library.resolve("hipDeviceGetAttribute", runtime.get_device_attribute) &&
            library.resolve("hipDeviceGetName", runtime.get_device_name) &&
            library.resolve("hipDeviceGetPCIBusId", runtime.get_pci_bus_id) &&
            library.resolve("hipDeviceTotalMem", runtime.get_device_memory) &&
            library.resolve("hipDeviceCanAccessPeer", runtime.can_access_peer) &&
            library.resolve("hipGetDevice", runtime.get_current_device) &&
            library.resolve("hipDevicePrimaryCtxGetState", runtime.get_primary_context_state) &&
            library.resolve("hipSetDevice", runtime.set_device) &&
            library.resolve("hipPointerGetAttribute", runtime.pointer_attribute) &&
            library.resolve("hipMallocAsync", runtime.malloc_async) &&
            library.resolve("hipFreeAsync", runtime.free_async) &&
            library.resolve("hipMallocManaged", runtime.malloc_managed) &&
            library.resolve("hipMalloc", runtime.malloc) && library.resolve("hipMemAdvise", runtime.memory_advise) &&
            library.resolve("hipFree", runtime.free) && library.resolve("hipHostMalloc", runtime.host_malloc) &&
            library.resolve("hipHostFree", runtime.host_free) &&
            library.resolve("hipHostRegister", runtime.host_register) &&
            library.resolve("hipHostUnregister", runtime.host_unregister) &&
            library.resolve("hipMemcpy", runtime.copy) && library.resolve("hipMemcpyAsync", runtime.copy_async) &&
            library.resolve("hipMemcpy2DAsync", runtime.copy_2d_async) && library.resolve("hipMemset", runtime.fill) &&
            library.resolve("hipMemsetAsync", runtime.fill_async) &&
            library.resolve("hipMemsetD32Async", runtime.fill_words_async) &&
            library.resolve("hipStreamCreateWithFlags", runtime.stream_create_with_flags) &&
            library.resolve("hipStreamDestroy", runtime.stream_destroy) &&
            library.resolve("hipStreamSynchronize", runtime.stream_synchronize) &&
            library.resolve("hipStreamQuery", runtime.stream_query) &&
            library.resolve("hipStreamGetDevice", runtime.stream_get_device) &&
            library.resolve("hipStreamWaitEvent", runtime.stream_wait_event) &&
            library.resolve("hipStreamAddCallback", runtime.stream_add_callback) &&
            library.resolve("hipEventCreateWithFlags", runtime.event_create_with_flags) &&
            library.resolve("hipEventRecord", runtime.event_record) &&
            library.resolve("hipEventQuery", runtime.event_query) &&
            library.resolve("hipEventSynchronize", runtime.event_synchronize) &&
            library.resolve("hipEventDestroy", runtime.event_destroy) &&
            library.resolve("hipModuleLoadData", runtime.module_load_data) &&
            library.resolve("hipModuleUnload", runtime.module_unload) &&
            library.resolve("hipModuleGetFunction", runtime.module_get_function) &&
            library.resolve("hipFuncGetAttribute", runtime.function_get_attribute) &&
            library.resolve("hipFuncSetAttribute", runtime.function_set_attribute) &&
            library.resolve("hipModuleLaunchKernel", runtime.module_launch_kernel);
        if (!resolved) return {};
        // A bus that names no memory domain leaves the device's pinned bytes on the heap.
        for (int device = 0; static_cast<std::size_t>(device) != gpu_devices_capacity_k; ++device) {
            char bus_id[32] = {};
            [[maybe_unused]] hip_result_t const named = runtime.get_pci_bus_id(bus_id, sizeof(bus_id), device);
            runtime.memory_domains[device] = memory_domain_of_pci(bus_id);
        }
        return runtime;
    }
};

/** Makes HIP ordinal @p ordinal current on the calling thread, which every stream, allocation and
 *  launch after it runs on - the twin of @c cuda_set_device. Asked on every entry, so a caller
 *  switching devices between calls is rebound. */
inline hip_result_t hip_set_device(hip_api_t const& api, int ordinal) noexcept {
    if (!api) return hip_error_not_initialized_k;
    return api.set_device(ordinal);
}

/** The device the calling thread had current, which is current again once this dies, so a call may
 *  select its own devices without moving its caller off theirs - the twin of
 *  @c cuda_caller_context_t. A device not yet in use is left alone, as selecting it would open it,
 *  and a thread that never picked one reads as on device 0. */
class hip_caller_device_t {
  public:
    explicit hip_caller_device_t(hip_api_t const& api) noexcept {
        unsigned flags = 0;
        int active = 0;
        if (api && api.get_current_device(&device_) == hip_success_k &&
            api.get_primary_context_state(device_, &flags, &active) == hip_success_k && active)
            api_ = &api;
    }
    hip_caller_device_t(hip_caller_device_t const&) = delete;
    hip_caller_device_t& operator=(hip_caller_device_t const&) = delete;
    ~hip_caller_device_t() noexcept {
        if (api_) api_->set_device(device_);
    }

  private:
    int device_ = 0;
    hip_api_t const* api_ = nullptr;
};

/** One device's ordering identity: the name of a stream somebody else keeps alive, or of the
 *  device's null legacy stream. Copyable, as it owns nothing. */
struct hip_stream_t {

    /**
     *  @brief Checks that @p handle, a caller's stream, may be adopted as the stream of HIP ordinal
     *      @p ordinal, without taking it.
     *
     *  @par Statuses:
     *  - @c device_k There is no runtime.
     *  - @c invalid_argument_k The @p handle is null or a default stream.
     *  - @c config_mismatch_k The stream sits on another device than @p ordinal.
     */
    static status_t adoptable(hip_api_t const& api, std::size_t ordinal, void* handle) noexcept {
        if (!api) return {status_code_t::device_k, "No HIP runtime"};
        auto const stream = static_cast<hip_stream_handle_t>(handle);
        if (!stream || stream == hip_stream_legacy_handle_k || stream == hip_stream_per_thread_handle_k)
            return {status_code_t::invalid_argument_k, "A default stream cannot be adopted"};
        int device = -1;
        if (api.stream_get_device(stream, &device) != hip_success_k || device < 0 ||
            static_cast<std::size_t>(device) != ordinal)
            return {status_code_t::config_mismatch_k, "A stream sits on another device"};
        return {};
    }

    hip_stream_t() noexcept = default;
    explicit hip_stream_t(hip_api_t const& api, hip_stream_handle_t handle) noexcept : api_(&api), handle_(handle) {}

    /** The runtime table every call on this stream goes through. */
    hip_api_t const& api() const noexcept { return *api_; }

    operator hip_stream_handle_t() const noexcept { return handle_; }

  private:
    hip_api_t const* api_ = nullptr;
    hip_stream_handle_t handle_ = nullptr;
};

/** A non-blocking stream an executor opened, destroyed when it dies, after its record drained it;
 *  move-only, so that happens once. */
struct hip_opened_stream_t {

    /**
     *  @brief Opens a non-blocking stream on the current device.
     *
     *  @par Statuses:
     *  - @c device_k The runtime refused the stream.
     */
    static expected<hip_opened_stream_t> open(hip_api_t const& api) noexcept {
        hip_stream_handle_t handle = nullptr;
        if (!api || api.stream_create_with_flags(&handle, hip_stream_non_blocking_k) != hip_success_k)
            return {{}, {status_code_t::device_k, "Runtime refused a stream"}};
        hip_opened_stream_t opened;
        opened.stream_ = hip_stream_t {api, handle};
        return {std::move(opened), status_code_t::success_k};
    }

    hip_opened_stream_t() noexcept = default;
    hip_opened_stream_t(hip_opened_stream_t&& other) noexcept : stream_(std::exchange(other.stream_, {})) {}
    hip_opened_stream_t(hip_opened_stream_t const&) = delete;
    hip_opened_stream_t& operator=(hip_opened_stream_t const&) = delete;
    ~hip_opened_stream_t() noexcept {
        if (stream_) stream_.api().stream_destroy(stream_);
    }

    /** The name work is queued by, good while this owner lives. */
    explicit operator hip_stream_t() const noexcept { return stream_; }

  private:
    hip_stream_t stream_;
};

/** Owned event, born on the current device, marking a point on a stream that the host polls or
 *  awaits. It blocks on sync, so a drain sleeps instead of spinning a core, and destroying it
 *  never waits for the work it marked. */
struct hip_event_t {

    /** An empty event, which records nothing. */
    hip_event_t() noexcept = default;

    explicit hip_event_t(hip_api_t const& api) noexcept : api_(&api) {
        if (api) api.event_create_with_flags(&handle_, hip_event_blocking_sync_k | hip_event_disable_timing_k);
    }
    hip_event_t(hip_event_t&& other) noexcept : api_(other.api_), handle_(std::exchange(other.handle_, nullptr)) {}
    hip_event_t& operator=(hip_event_t&& other) noexcept {
        std::swap(api_, other.api_), std::swap(handle_, other.handle_);
        return *this;
    }
    hip_event_t(hip_event_t const&) = delete;
    hip_event_t& operator=(hip_event_t const&) = delete;
    ~hip_event_t() noexcept {
        if (handle_) api_->event_destroy(handle_);
    }

    operator hip_event_handle_t() const noexcept { return handle_; }

    /**
     *  @brief Marks everything queued on @p stream so far, which @ref finished and @ref wait
     *      then await in order.
     *
     *  @par Statuses:
     *  - @c device_k The event was never created.
     */
    status_t record(hip_stream_handle_t stream) noexcept {
        if (!handle_ || api_->event_record(handle_, stream) != hip_success_k)
            return {status_code_t::device_k, "The event recorded nothing"};
        return {};
    }

    /**
     *  @brief Polls the recorded work without blocking; nothing recorded has nothing to run.
     *
     *  @par Statuses:
     *  - @c deferred_k The recorded work still runs.
     *  - @c device_k The event was never created.
     */
    status_t finished() const noexcept {
        if (!handle_) return {status_code_t::device_k, "The event was never created"};
        hip_result_t const queried = api_->event_query(handle_);
        if (queried == hip_error_not_ready_k) return {status_code_t::deferred_k};
        if (queried != hip_success_k) return {status_code_t::device_k, "The device failed the recorded work"};
        return {};
    }

    /**
     *  @brief Sleeps until the recorded work finishes and answers whether the device finished it.
     *
     *  @par Statuses:
     *  - @c device_k The event was never created.
     */
    status_t wait() noexcept {
        if (!handle_ || api_->event_synchronize(handle_) != hip_success_k)
            return {status_code_t::device_k, "The device failed the recorded work"};
        return {};
    }

  private:
    hip_api_t const* api_ = nullptr;
    hip_event_handle_t handle_ = nullptr;
};

/** One code object loaded onto one GPU and unloaded with this owner; kernels are found by name. */
struct hip_module_t {
    using function_t = hip_function_handle_t;

    hip_module_t() noexcept = default;
    hip_module_t(hip_module_t&& other) noexcept : api_(other.api_), handle_(std::exchange(other.handle_, nullptr)) {}
    hip_module_t& operator=(hip_module_t&& other) noexcept {
        std::swap(api_, other.api_), std::swap(handle_, other.handle_);
        return *this;
    }
    hip_module_t(hip_module_t const&) = delete;
    hip_module_t& operator=(hip_module_t const&) = delete;
    ~hip_module_t() noexcept {
        if (handle_) api_->module_unload(handle_);
    }

    /**
     *  @brief Loads @p code_object onto HIP ordinal @p device, binding it first, since a module
     *      loads into the current device; an offload bundle loads its entry for that device.
     *
     *  @par Statuses:
     *  - @c device_k The @p code_object is empty, or the runtime refused it.
     */
    static expected<hip_module_t> load(hip_api_t const& api, int device, bytes_view_t code_object) noexcept {
        hip_module_t module;
        module.api_ = &api;
        hip_caller_device_t const caller {api};
        if (code_object.empty() || hip_set_device(api, device) != hip_success_k ||
            api.module_load_data(&module.handle_, code_object.data()) != hip_success_k)
            return {{}, {status_code_t::device_k, "The runtime refused a code object"}};
        return {std::move(module), status_code_t::success_k};
    }

    /** The runtime table the code object was loaded through, which launches of its kernels go
     *  through. */
    hip_api_t const& api() const noexcept { return *api_; }

    /** The kernel exported as @p name, or null when the code object has none. */
    function_t function(char const* name) const noexcept { // vendor-boundary
        function_t function = nullptr;
        return handle_ && api_->module_get_function(&function, handle_, name) == hip_success_k ? function : nullptr;
    }

  private:
    hip_api_t const* api_ = nullptr;
    hip_module_handle_t handle_ = nullptr;
};

#pragma endregion Shared VRAM Driver

#pragma region Listing and Scratch

/** Writes every HIP device @p api reports into @p into , up to its size, in the driver's order,
 *  and answers how many it wrote, skipping any device the runtime will not describe, and none for
 *  an empty table. */
inline std::size_t list_amd_gpu_devices(hip_api_t const& api, std::span<gpu_device_t> into) noexcept {
    std::size_t count = 0;
    int devices_count = 0;
    if (!api || api.get_device_count(&devices_count) != hip_success_k) return count;
    for (int ordinal = 0; ordinal != devices_count && count != into.size(); ++ordinal) {
        int device = 0, warp_lanes = 0, compute_units = 0, major = 0, minor = 0;
        std::size_t memory_bytes = 0;
        gpu_device_t listed {gpu_vendor_t::amd_k, static_cast<u32_t>(ordinal)};
        if (api.get_device(&device, ordinal) != hip_success_k ||
            api.get_device_name(listed.name, static_cast<int>(sizeof(listed.name)), device) != hip_success_k ||
            api.get_device_attribute(&warp_lanes, hip_attribute_warp_size_k, device) != hip_success_k ||
            api.get_device_attribute(&compute_units, hip_attribute_multiprocessor_count_k, device) != hip_success_k ||
            api.get_device_attribute(&major, hip_attribute_compute_capability_major_k, device) != hip_success_k ||
            api.get_device_attribute(&minor, hip_attribute_compute_capability_minor_k, device) != hip_success_k ||
            api.get_device_memory(&memory_bytes, device) != hip_success_k)
            continue;
        listed.architecture_major = static_cast<u32_t>(major), listed.architecture_minor = static_cast<u32_t>(minor);
        listed.warp_lanes = static_cast<u32_t>(warp_lanes), listed.compute_units = static_cast<u32_t>(compute_units);
        listed.memory_bytes = memory_bytes;
        into[count++] = listed;
    }
    return count;
}

/** Where a hip stream's launches find their functions: the process's one table of UForm's bundle
 *  per device, which the GPU runtime owns. */
using hip_kernels_t = kernel_tables<hip_module_t>*;

/** Allocates device memory in the order of one stream, whose device is bound. */
template <typename value_type_ = byte_t>
struct hip_device_allocator {
    using value_type = value_type_;

    /** The record's handle, which an adopted stream reaches only after the record opened. */
    hip_stream_t const* stream = nullptr;

    value_type_* allocate(std::size_t count) noexcept {
        void* address = {};
        if (!stream || stream->api().malloc_async(&address, count * sizeof(value_type_), *stream) != hip_success_k)
            return nullptr;
        return reinterpret_cast<value_type_*>(address);
    }

    void deallocate(value_type_* pointer, std::size_t) noexcept {
        stream->api().free_async(reinterpret_cast<void*>(pointer), *stream);
    }
};

/** Allocates device memory that belongs to no stream, so its chunks free after the executor closed,
 *  and which other devices may copy into where the pool behind @ref hip_device_allocator admits its
 *  own device alone. The owner frees nothing a device may still use. */
template <typename value_type_ = byte_t>
struct hip_driver_allocator {
    using value_type = value_type_;

    /** The process's driver, which outlives every executor, or null to refuse every request. */
    hip_api_t const* api = nullptr;

    /** The device's HIP ordinal, bound for each request and the caller's bound again after. */
    int device = 0;

    /** Where a refused free is reported; null for nowhere. */
    status_t* refused = nullptr;

    value_type_* allocate(std::size_t count) noexcept {
        if (!api) return nullptr;
        hip_caller_device_t const caller {*api};
        void* address = {};
        if (hip_set_device(*api, device) != hip_success_k ||
            api->malloc(&address, count * sizeof(value_type_)) != hip_success_k)
            return nullptr;
        return reinterpret_cast<value_type_*>(address);
    }

    void deallocate(value_type_* pointer, std::size_t) noexcept {
        hip_caller_device_t const caller {*api};
        if ((hip_set_device(*api, device) != hip_success_k ||
             api->free(reinterpret_cast<void*>(pointer)) != hip_success_k) &&
            refused)
            *refused = {status_code_t::device_k, "The driver refused to free a chunk"};
    }
};

/** Allocates page-locked host pages, which both the host and every device address. */
template <typename value_type_ = byte_t>
struct hip_pinned_allocator {
    using value_type = value_type_;

    /** The process's driver, which locks the pages and outlives every executor, or null to refuse
     *  every request. */
    hip_api_t const* api = nullptr;

    /** The device current as the pages are locked and freed, the caller's current again after. */
    int device = 0;

    /** Where a refused free is reported; null for nowhere. */
    status_t* refused = nullptr;

    /** The domain the pages are placed on before they are locked, or none for the driver to
     *  place them. */
    fu_memory_domain_id_t memory_domain = no_memory_domain_k;

    value_type_* allocate(std::size_t count) noexcept {
        if (!api) return nullptr;
        hip_caller_device_t const caller {*api};
        if (hip_set_device(*api, device) != hip_success_k) return nullptr;
        std::size_t const bytes = count * sizeof(value_type_);
        void* pages = nullptr;
        if (memory_domain == no_memory_domain_k) {
            if (api->host_malloc(&pages, bytes, hip_host_portable_k) != hip_success_k) return nullptr;
            return static_cast<value_type_*>(pages);
        }
        forkunion_allocator<value_type_> placed {memory_domain};
        value_type_* const pointer = placed.allocate(count);
        if (!pointer || api->host_register(pointer, bytes, hip_host_portable_k) == hip_success_k) return pointer;
        return placed.deallocate(pointer, count), nullptr;
    }

    void deallocate(value_type_* pointer, std::size_t count) noexcept {
        hip_caller_device_t const caller {*api};
        bool const placed = memory_domain != no_memory_domain_k;
        if (hip_set_device(*api, device) != hip_success_k ||
            (placed ? api->host_unregister(pointer) : api->host_free(pointer)) != hip_success_k) {
            if (refused) *refused = {status_code_t::device_k, "The driver refused to free a chunk"};
            return;
        }
        if (placed) forkunion_allocator<value_type_> {memory_domain}.deallocate(pointer, count);
    }
};

/**
 *  @brief UForm's queue-ordered memory on one HIP stream: the activations a call computes in, on
 *      the device, and the pinned transfers it packs what the device reads into.
 *
 *  Both only hand out what @ref reserve grew them by, with the stream's device bound, before a call
 *  allocates, and free their chunks as they die, after the stream drained.
 */
struct hip_scratch_t {
    using activations_t = growing_arena<hip_device_allocator<>>;
    using transfers_t = growing_arena<hip_pinned_allocator<>>;

    /** The memory of an arena whose outputs stay on the device. */
    using outputs_t = growing_arena<hip_driver_allocator<>>;

    /** Device memory the call's layers compute in, never past the executor's ceiling. */
    activations_t activations {hip_device_allocator<> {}};

    /** Pinned host pages on the memory domain nearest the device, where a call packs what the
     *  device reads. */
    transfers_t transfers {hip_pinned_allocator<> {}};

    /** Points @p record at the bundle table of @p runtime its launches find their functions in,
     *  and takes the executor's ceiling on activations, zero for none; the arenas start empty and
     *  grow at the first @ref reserve . */
    template <typename record_type_, typename runtime_type_>
    status_t open(record_type_& record, runtime_type_& runtime, std::size_t& scratch_limit) noexcept {
        record.kernels = &runtime.hip_kernels;
        std::size_t const limit = scratch_limit ? scratch_limit : (std::numeric_limits<std::size_t>::max)();
        activations = activations_t {hip_device_allocator<> {&record.handle}, limit};
        hip_api_t const& api = record.handle.api();
        transfers = transfers_t {hip_pinned_allocator<> {&api, static_cast<int>(record.ordinal), nullptr,
                                                         api.memory_domains[record.ordinal]}};
        return {};
    }

    /**
     *  @brief Rewinds both arenas and makes each hold a call's @p activation_bytes and
     *      @p transfer_bytes , as the allocations' @ref arena_footprint values sum.
     *
     *  After the rewind nothing either arena holds is live, so one that falls short frees its chunk
     *  before it takes one sized to the call. Once the nearest domain refuses the transfers, the
     *  driver places them from then on.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k The activations pass the executor's ceiling, or the device or the host
     *    refused a chunk.
     */
    template <typename stream_type_>
    status_t reserve(stream_type_& stream, std::size_t activation_bytes, std::size_t transfer_bytes = 0) noexcept {
        activations.clear(), transfers.clear();
        if (status_t const reserved = activations.reserve(activation_bytes); reserved.failed())
            return reserved.note ? reserved : status_t {reserved.code, "The device refused an allocation"};
        if (transfers.reserve(transfer_bytes).succeeded()) return {};
        transfers = transfers_t {hip_pinned_allocator<> {&stream.handle.api(), static_cast<int>(stream.ordinal)}};
        if (transfers.reserve(transfer_bytes).succeeded()) return {};
        return {status_code_t::out_of_memory_k, "The host refused pinned pages"};
    }

    /** Frees both arenas, the activations in the order of the drained @p stream , whose device is
     *  current. */
    template <typename stream_type_>
    void release([[maybe_unused]] stream_type_& stream) noexcept {
        activations.reset(), transfers.reset();
    }

    /** Leaves both arenas to the driver of a device that failed, whose work may still use them. */
    void abandon() noexcept { activations.abandon(), transfers.abandon(); }
};

#pragma endregion Listing and Scratch

#pragma region Shared VRAM Executor

/**
 *  @brief The streams a call queues on, one per entry of the devices it was spawned over, in the
 *      caller's order, each with the event its waits sleep on, its kernels and the engine's memory.
 *
 *  Work is queued, never waited on, so one host thread drives every device. Each stream record is
 *  built in place on the heap and never moves, so the memory may point at its stream owner; it
 *  dies draining its stream, then releasing its memory with its device bound, then closing its
 *  event and its stream.
 */
struct hip_executor_t {

    /** The engine's memory on one stream. */
    using scratch_t = hip_scratch_t;

    /** One call's hold on the executor: the word it set, which it clears when it dies. Move-only,
     *  so exactly one owner releases the hold. */
    class claim_t {
      public:
        claim_t() noexcept = default;
        explicit claim_t(u32_t& held_word) noexcept : held_word_(&held_word) {}
        claim_t(claim_t&& other) noexcept : held_word_(std::exchange(other.held_word_, nullptr)) {}
        claim_t& operator=(claim_t&& other) noexcept {
            std::swap(held_word_, other.held_word_);
            return *this;
        }
        claim_t(claim_t const&) = delete;
        claim_t& operator=(claim_t const&) = delete;
        ~claim_t() noexcept {
            if (held_word_) fu::standard_atomic_ref<u32_t>(*held_word_).store(0, std::memory_order_release);
        }

      private:
        u32_t* held_word_ = nullptr;
    };

    inline static constexpr gpu_vendor_t vendor_k = gpu_vendor_t::amd_k;

    /** One device's stream: what it queues on, the event its waits sleep on, the kernels it
     *  launches, and the engine's memory, declared last so it dies first. */
    struct stream_t {

        /** The HIP ordinal of the device this stream queues on, as the GPU runtime lists it. */
        std::size_t ordinal = 0;

        /** The stream this executor opened, destroyed after everything queued on it; empty for a
         *  caller's. */
        hip_opened_stream_t opened;

        /** What it queues on: the stream above, the caller's, or the device's null legacy
         *  stream. */
        hip_stream_t handle;

        /** What @ref wait records and sleeps on, so a wait frees its core. */
        hip_event_t event;

        /** The kernels this stream launches, as the engine resolves them when the record opens. */
        hip_kernels_t kernels = {};

        /** The engine's memory, safe to reuse only in this stream's queue order, opened once this
         *  record sits in the executor. */
        scratch_t memory;

        /** Queues on @p owned of device @p device, which is current, as the event is born there. */
        stream_t(std::size_t device, hip_opened_stream_t&& owned) noexcept
            : ordinal(device), opened(std::move(owned)), handle(opened), event(handle.api()) {}

        /** Queues on the caller's @p named or the device's legacy stream, neither of them owned. */
        stream_t(std::size_t device, hip_stream_t named) noexcept
            : ordinal(device), handle(named), event(handle.api()) {}
        stream_t(stream_t const&) = delete;
        stream_t& operator=(stream_t const&) = delete;

        /** Drains the stream, the caller's included, then releases the memory in its order with the
         *  device bound, or gives it up when the drain fails, and drains those frees too, so a
         *  caller may destroy theirs; the event and an opened stream close after. The device's
         *  legacy stream has nothing of this record's own to drain. */
        ~stream_t() noexcept {
            if (status_t const ready = handle ? wait() : bind(); ready.failed()) memory.abandon();
            else {
                memory.release(*this);
                if (handle) handle.api().stream_synchronize(handle);
            }
        }

        /**
         *  @brief Makes this stream's device current on the calling thread.
         *
         *  @par Statuses:
         *  - @c device_k The device could not be made current.
         */
        status_t bind() const noexcept {
            if (hip_set_device(handle.api(), static_cast<int>(ordinal)) != hip_success_k)
                return {status_code_t::device_k, "Device selection failed"};
            return {};
        }

        /**
         *  @brief Waits for everything queued on this stream so far, recording the event with the
         *      device bound and sleeping on it.
         *
         *  @par Statuses:
         *  - @c device_k The device could not be bound, or it failed the work.
         */
        status_t wait() noexcept {
            if (status_t const bound = bind(); bound.failed()) return bound;
            if (status_t const recorded = event.record(handle); recorded.failed()) return recorded;
            return event.wait();
        }

        /**
         *  @brief Queues on this stream a wait for everything @p other queued so far, marking it
         *      with its device bound, so work here follows work there without the host waiting;
         *      the two may sit on different devices.
         *
         *  @par Statuses:
         *  - @c device_k A device could not be bound, or the driver refused the mark or the wait.
         */
        status_t follow(stream_t& other) noexcept {
            if (status_t const bound = other.bind(); bound.failed()) return bound;
            if (status_t const recorded = other.event.record(other.handle); recorded.failed()) return recorded;
            if (status_t const bound = bind(); bound.failed()) return bound;
            if (handle.api().stream_wait_event(handle, other.event, 0) != hip_success_k)
                return {status_code_t::device_k, "The stream refused to wait on the mark"};
            return {};
        }

        /**
         *  @brief Queues an allocation of @p bytes in this stream's order, its device current,
         *      answering its address.
         *
         *  @par Statuses:
         *  - @c out_of_memory_k The device refused the allocation.
         */
        expected<std::uintptr_t> allocate_async(std::size_t bytes) noexcept {
            void* address = nullptr;
            if (handle.api().malloc_async(&address, bytes, handle) != hip_success_k)
                return {0, {status_code_t::out_of_memory_k, "The device refused an allocation"}};
            return {reinterpret_cast<std::uintptr_t>(address), status_code_t::success_k};
        }

        /** Queues freeing @p address, which @ref allocate_async answered, in this stream's
         *  order. */
        void free_async(std::uintptr_t address) noexcept {
            handle.api().free_async(reinterpret_cast<void*>(address), handle);
        }

        /**
         *  @brief Queues a copy of @p bytes from @p source to @p target, either side the host's
         *      or a device's, as unified addressing tells apart; the device is current.
         *
         *  @par Statuses:
         *  - @c device_k The runtime refused the copy.
         */
        status_t copy_async(std::uintptr_t target, std::uintptr_t source, std::size_t bytes) noexcept {
            if (handle.api().copy_async(reinterpret_cast<void*>(target), reinterpret_cast<void const*>(source), bytes,
                                        hip_copy_default_k, handle) != hip_success_k)
                return {status_code_t::device_k, "The runtime refused a copy"};
            return {};
        }

        /** Queues a copy of @p source into device memory at @p target, as @ref copy_async does. */
        status_t upload_async(std::uintptr_t target, bytes_view_t source) noexcept {
            return copy_async(target, reinterpret_cast<std::uintptr_t>(source.data()), source.size());
        }

        /** Queues a copy of device memory at @p source into @p target, as @ref copy_async does. */
        status_t download_async(bytes_span_t target, std::uintptr_t source) noexcept {
            return copy_async(reinterpret_cast<std::uintptr_t>(target.data()), source, target.size());
        }

        /**
         *  @brief Queues setting @p bytes at @p target to @p value; the device is current.
         *
         *  @par Statuses:
         *  - @c device_k The runtime refused the fill.
         */
        status_t fill_async(std::uintptr_t target, byte_t value, std::size_t bytes) noexcept {
            if (handle.api().fill_async(reinterpret_cast<void*>(target), static_cast<int>(value), bytes, handle) !=
                hip_success_k)
                return {status_code_t::device_k, "The runtime refused a fill"};
            return {};
        }
    };

    hip_executor_t() noexcept = default;
    hip_executor_t(hip_executor_t&& other) noexcept { swap(other); }
    hip_executor_t& operator=(hip_executor_t&& other) noexcept { return swap(other), *this; }
    hip_executor_t(hip_executor_t const&) = delete;
    hip_executor_t& operator=(hip_executor_t const&) = delete;
    ~hip_executor_t() noexcept {
        if (!streams_count_) return;
        hip_caller_device_t const caller {streams_[0]->handle.api()};
        for (auto& opened : streams_) opened.reset();
    }

    /** Exchanges the stream records, none of which moves in memory; the hold stays, since a move
     *  with a call in flight is misuse. */
    void swap(hip_executor_t& other) noexcept {
        std::swap(streams_, other.streams_);
        std::swap(streams_count_, other.streams_count_);
    }

    /**
     *  @brief Claims the executor for one call, answering the hold, which releases it when it dies.
     *
     *  @par Statuses:
     *  - @c contended_k Another call holds the executor.
     */
    expected<claim_t> claim() noexcept {
        if (fu::standard_atomic_ref<u32_t>(held_).exchange(1, std::memory_order_acquire))
            return {{}, {status_code_t::contended_k, "Another call holds the executor"}};
        return {claim_t {held_}, status_code_t::success_k};
    }

    /**
     *  @brief Spawns one non-blocking stream per entry of @p devices through @p api, or adopts
     *      @p streams, one per entry and on it.
     *
     *  Each stream's memory and kernels open with @p memory_arguments. An adopted stream stays the
     *  caller's: the executor waits for it when it dies, and the caller destroys it after.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k No device is named, more than a listing holds, the @p streams count
     *    differs from theirs, or a stream is null or a default one.
     *  - @c config_mismatch_k A stream sits on another device.
     *  - @c device_k There is no driver, or a device refused its stream or its event.
     *  - @c out_of_memory_k A stream record or its memory could not be allocated.
     */
    template <typename... memory_arguments_>
    static expected<hip_executor_t> spawn(hip_api_t const& api, std::span<int const> devices,
                                          std::span<void* const> streams,
                                          memory_arguments_&... memory_arguments) noexcept {
        if (!streams.empty() && streams.size() != devices.size())
            return {{}, {status_code_t::invalid_argument_k, "One stream per device"}};
        for (std::size_t index = 0; index != streams.size(); ++index)
            if (status_t const checked = hip_stream_t::adoptable(api, static_cast<std::size_t>(devices[index]),
                                                                 streams[index]);
                checked.failed())
                return {{}, checked};
        return build(api, devices, streams, memory_arguments...);
    }

    /** Waits for everything queued on every stream - the fleet's completion - keeping the first
     *  failure while every stream drains. */
    status_t wait() noexcept {
        if (!streams_count_) return {};
        hip_caller_device_t const caller {streams_[0]->handle.api()};
        status_t first;
        for (std::size_t index = 0; index != streams_count_; ++index)
            if (status_t const drained = streams_[index]->wait(); drained.failed() && first.succeeded())
                first = drained;
        return first;
    }

    /** The stream at @p index, in the order the devices were named. */
    stream_t& stream(std::size_t index) noexcept { return *streams_[index]; }
    stream_t const& stream(std::size_t index) const noexcept { return *streams_[index]; }

    /** Streams this executor drives, one per device. */
    std::size_t size() const noexcept { return streams_count_; }

    /** Builds one stream record per entry of @p devices, with that device current, over its entry
     *  of @p streams, null for the legacy one, or over a stream it opens when they are empty, and
     *  opens the record's memory and kernels in place. */
    template <typename... memory_arguments_>
    static expected<hip_executor_t> build(hip_api_t const& api, std::span<int const> devices,
                                          std::span<void* const> streams,
                                          memory_arguments_&... memory_arguments) noexcept {
        if (devices.empty() || devices.size() > gpu_devices_capacity_k)
            return {{}, {status_code_t::invalid_argument_k, "An executor names one to a listing's devices"}};
        hip_caller_device_t const caller {api};
        hip_executor_t executor;
        for (std::size_t index = 0; index != devices.size(); ++index) {
            int const device = devices[index];
            if (hip_set_device(api, device) != hip_success_k)
                return {{}, {status_code_t::device_k, "Device selection failed"}};
            allocated_pointer<stream_t, st::default_allocator_t>& record = executor.streams_[executor.streams_count_];
            std::size_t const ordinal = static_cast<std::size_t>(device);
            if (streams.empty()) {
                auto [opened, open_status] = hip_opened_stream_t::open(api);
                if (open_status.failed()) return {{}, open_status};
                record = allocate_unique<stream_t>(st::default_allocator_t {}, ordinal, std::move(opened));
            }
            else {
                hip_stream_t const named {api, static_cast<hip_stream_handle_t>(streams[index])};
                record = allocate_unique<stream_t>(st::default_allocator_t {}, ordinal, named);
            }
            if (!record) return {{}, {status_code_t::out_of_memory_k, "No room for a stream record"}};
            ++executor.streams_count_;
            if (!record->event) return {{}, {status_code_t::device_k, "Runtime refused a stream event"}};
            if (status_t const opened_memory = record->memory.open(*record, memory_arguments...);
                opened_memory.failed())
                return {{}, opened_memory};
        }
        return {std::move(executor), status_code_t::success_k};
    }

  private:
    /** One record per named entry, in the caller's order, each on the heap so it never moves. */
    allocated_pointer<stream_t, st::default_allocator_t> streams_[gpu_devices_capacity_k];
    std::size_t streams_count_ = 0;

    /** One while a caller drives the streams, set and cleared through the class's atomic
     *  reference; never swapped. */
    u32_t held_ = 0;
};

#pragma endregion Shared VRAM Executor

/**
 *  @brief Spawns an executor ordering a call without one on the null legacy stream of every
 *      entry of @p devices, opening none, so the call is final once its work drains.
 *
 *  Each stream's memory opens with @p memory_arguments.
 *
 *  @par Statuses:
 *  - @c invalid_argument_k No device is named, or more than a listing holds.
 *  - @c device_k A device could not be bound.
 *  - @c out_of_memory_k A stream record or its memory could not be allocated.
 */
template <typename... memory_arguments_>
expected<hip_executor_t> on_default_streams(hip_api_t const& api, std::span<int const> devices,
                                            memory_arguments_&... memory_arguments) noexcept {
    std::array<void*, gpu_devices_capacity_k> const legacy {};
    return hip_executor_t::build(api, devices, legacy, memory_arguments...);
}

} // namespace unum::uform::utilities
