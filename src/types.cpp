/**
 *  @file src/types.cpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief The verbs of @c types.h: outcomes, executors, arenas, the name tables and the
 *      library-wide probes, and the one call each executor holds at a time.
 *
 *  A deferred call on a caller-exclusive pool is handed to the pool: its first thread runs the
 *  sequential steps, forks each parallel step across the pool, and finishes the call. An encode on
 *  one device may be finished by its stream, and every other call runs on the submitting thread.
 *  Nothing waits in a table, so a wait, a drain or a free only waits.
 */
#include <cstring> // `std::memcpy` - a listed device's name

#include <algorithm> // `std::find` - a memory domain or a device already taken
#include <charconv>  // `std::from_chars` - the ordinal a device name carries
#include <concepts>  // `std::same_as` - the Metal stream an arming takes
#include <iterator>  // `std::size` - the GPU vendors
#include <span>      // `std::span` - the devices a VRAM executor names
#include <utility>   // `std::exchange` - the holds a call's end lets go of

#include <stringzilla/compare.hpp> // `sz::starts_with` - the runtime a device name opens with

#include "uform/arrow_abi.h"  // `ARROW_DEVICE_CPU` & kin - what an arena's exports name
#include "encoder_punned.hpp" // `entries_kit_of`, `vendor_of` - a listed device's description

namespace ue = unum::uform::encoder;
using namespace unum::uform;

#pragma region Executor Calls

uform_outcome_t uf::hold_arena(uform_arena_t arena) noexcept {
    if (!arena) return {uform_status_success_k, nullptr};
    // Sequentially consistent, as an export opening re-reads the holder after its own count
    if (fu::standard_atomic_ref<call_claim_t> {arena->holder}.exchange(call_claim_t::held_k) == call_claim_t::held_k)
        return {uform_status_contended_k, "The arena serves another call"};
    // An export opened since the router's check sees the hold and backs out, or this load sees it
    if (fu::standard_atomic_ref<util::u64_t> {arena->exports}.load())
        return release_arena(arena),
               uform_outcome_t {uform_status_contended_k, "An export of the arena's outputs is open"};
    return {uform_status_success_k, nullptr};
}

bool uf::exported(uform_arena_t arena) noexcept {
    return arena && fu::standard_atomic_ref<util::u64_t> {arena->exports}.load() != 0;
}

void uf::release_arena(uform_arena_t arena) noexcept {
    if (arena)
        fu::standard_atomic_ref<call_claim_t> {arena->holder}.store(call_claim_t::free_k, std::memory_order_release);
}

bool uf::take_call_claim(uform_executor_handle_t& executor) noexcept {
    fu::standard_atomic_ref<call_claim_t> claim {executor.holding_call.claim};
    return claim.exchange(call_claim_t::held_k, std::memory_order_acquire) == call_claim_t::free_k;
}

void uf::release_call_claim(uform_executor_handle_t& executor) noexcept {
    fu::standard_atomic_ref<call_claim_t> {executor.holding_call.claim}.store(call_claim_t::free_k,
                                                                              std::memory_order_release);
}

bool uf::delegates(uform_executor_handle_t& executor) noexcept {
    return executor.threads.caller_exclusivity() == fu::caller_exclusive_k;
}

void uf::end_call(uform_executor_handle_t& executor) noexcept {
    holding_call_t& call = executor.holding_call;
    uform_outcome_t* const outcome = call.outcome;
    uform_outcome_t const recorded = call.recorded;
    release_arena(std::exchange(call.arena, nullptr));
    std::array<fu::lifetime_t*, 4> const named = std::exchange(call.named_calls, {});
    fu::standard_atomic_ref<util::u64_t>(call.body_thread).store(0, std::memory_order_relaxed);
    call.delegated_arguments.emplace<std::monostate>();
    // ! Past this store a waiter may free the executor; only the outcome and named lifetimes follow
    release_call_claim(executor);
    propagate_error(recorded.status, outcome, recorded.message);
    // Last, so a close waiting on a named handle returns only once the outcome is final
    lower_named_calls(named);
}

/** Clears the outputs of the call holding @p call through its held copy, as a stream finishing it
 *  with a failure must, the caller's structure having died since. */
static void clear_held_outputs(holding_call_t& call) noexcept {
    std::visit(
        []<typename arguments_type_>(arguments_type_& arguments) noexcept {
            if constexpr (a_call_clearing_outputs<arguments_type_>) clear_outputs(arguments);
        },
        call.delegated_arguments);
}

/** Finishes the call holding the executor at @p context once its stream ran everything submitted,
 *  clearing the outputs when @p device failed; atomic stores alone, as a stream callback may make
 *  no driver call. */
static void finish_from_stream(void* context, util::status_t device) noexcept {
    uform_executor_handle_t& executor = *static_cast<uform_executor_handle_t*>(context);
    holding_call_t& call = executor.holding_call;
    if (device.failed()) {
        call.recorded = {uform_status_device_k, device.note ? device.note : "The device failed the call"};
        clear_held_outputs(call);
    }
    end_call(executor);
}

/** The CUDA and HIP callback finishing the call holding the executor at @p executor . */
template <typename handle_type_, typename result_type_, result_type_ success_>
static void stream_callback(handle_type_, result_type_ result, void* executor) noexcept {
    finish_from_stream(executor, result == success_
                                     ? util::status_t {}
                                     : util::status_t {util::status_code_t::device_k, "The device failed the call"});
}

/** Attaches the callback finishing the call holding @p executor to @p lead , answering whether the
 *  stream took it. */
static bool arm(util::cuda_executor_t::stream_t& lead, uform_executor_handle_t& executor) noexcept {
    auto const callback = &stream_callback<util::cuda_stream_handle_t, util::cuda_result_t, util::cuda_success_k>;
    return lead.handle.api().stream_add_callback(lead.handle, callback, &executor, 0) == util::cuda_success_k;
}
static bool arm(util::hip_executor_t::stream_t& lead, uform_executor_handle_t& executor) noexcept {
    auto const callback = &stream_callback<util::hip_stream_handle_t, util::hip_result_t, util::hip_success_k>;
    return lead.handle.api().stream_add_callback(lead.handle, callback, &executor, 0) == util::hip_success_k;
}

/** Commits the open command buffer of @p lead with the handler finishing the call; a build without
 *  Metal compiles no handler, and opens no Metal stream to arm. */
template <typename stream_type_>
    requires std::same_as<stream_type_, util::metal_executor_t::stream_t>
static bool arm(stream_type_& lead, uform_executor_handle_t& executor) noexcept {
    if constexpr (gpu_vendor_compiled(nk_cap_metal_k))
        return lead.handle.commit_finishing(&finish_from_stream, &executor);
    else return false;
}

/** Waits for everything queued on every stream of @p executor ; a RAM executor drives none. */
static util::status_t drain_streams(uform_executor_handle_t& executor) noexcept {
    return std::visit(
        []<typename executor_type_>(executor_type_& gpus) noexcept -> util::status_t {
            if constexpr (std::is_same_v<executor_type_, std::monostate>) return {};
            else return gpus.wait();
        },
        executor.device);
}

uform_outcome_t uf::hand_to_stream(prepared_call_t const& prepared, uform_executor_handle_t& executor) noexcept {
    return std::visit(
        [&]<typename lead_type_>(lead_type_ lead) noexcept -> uform_outcome_t {
            if constexpr (std::is_same_v<lead_type_, std::monostate>) return prepared.outcome;
            else {
                holding_call_t& call = executor.holding_call;
                call.recorded = prepared.outcome;
                fu::standard_atomic_ref<util::u64_t>(call.body_thread).store(0, std::memory_order_relaxed);
                if (arm(*lead, executor)) return handed_to_stream_k; // the last touch of the executor
                if (util::status_t const waited = drain_streams(executor); waited.failed()) {
                    clear_held_outputs(call);
                    return {uform_status_device_k, waited.note ? waited.note : "The device failed the call"};
                }
                return prepared.outcome;
            }
        },
        prepared.lead);
}

bool uf::runs_holding_call(uform_executor_handle_t& executor) noexcept {
    util::u64_t const current = fu::current_thread_id();
    return current != 0 && fu::standard_atomic_ref<util::u64_t> {executor.holding_call.body_thread}.load(
                               std::memory_order_relaxed) == current;
}

void uf::take_idle_claim(uform_executor_handle_t& executor) noexcept {
    while (!take_call_claim(executor)) host_verbs().wait_while_claimed(&executor.holding_call.claim);
    // The last call's first thread may still be leaving the slice it finished that call in
    if (delegates(executor)) executor.threads.unsafe_join(0);
}

host_verbs_t const& uf::host_verbs() noexcept {
    static host_verbs_t const* const picked = [] noexcept {
        auto [ceiling, status] = pick_cpu_ceiling(uform_cpu_class_unknown_k);
        return status ? pick_host_verbs(cpu_ladder_t {}, ceiling) : host_class_tables<cpu_ladder_floor_k>::find();
    }();
    return *picked;
}

/** Allocates @p bytes for an arena in @p residency on @p stream , whose device is bound: device
 *  memory in the stream's order, or host pages the driver allocates and page-locks. */
static util::expected<std::uintptr_t> allocate_chunk(util::cuda_executor_t::stream_t& stream,
                                                     uform_residency_t residency, std::size_t bytes) noexcept {
    if (residency == uform_residency_vram_k) return stream.allocate_async(bytes);
    void* pages = nullptr;
    if (stream.handle.api().allocate_host(&pages, bytes, util::cuda_host_portable_k) != util::cuda_success_k)
        return {0, {util::status_code_t::out_of_memory_k, "The host refused page-locked pages"}};
    return {reinterpret_cast<std::uintptr_t>(pages), util::status_code_t::success_k};
}
static util::expected<std::uintptr_t> allocate_chunk(util::hip_executor_t::stream_t& stream,
                                                     uform_residency_t residency, std::size_t bytes) noexcept {
    if (residency == uform_residency_vram_k) return stream.allocate_async(bytes);
    void* pages = nullptr;
    if (stream.handle.api().host_malloc(&pages, bytes, util::hip_host_portable_k) != util::hip_success_k)
        return {0, {util::status_code_t::out_of_memory_k, "The host refused page-locked pages"}};
    return {reinterpret_cast<std::uintptr_t>(pages), util::status_code_t::success_k};
}
static util::expected<std::uintptr_t> allocate_chunk(util::metal_executor_t::stream_t& stream, uform_residency_t,
                                                     std::size_t bytes) noexcept {
    return stream.allocate_async(bytes); // shared with the host in either residency
}

/** Frees @p chunk , which @ref allocate_chunk made on @p stream for an arena in @p residency :
 *  device memory in the stream's order, page-locked pages at once. False if the driver refuses. */
static bool free_chunk(util::cuda_executor_t::stream_t& stream, uform_residency_t residency,
                       util::bytes_span_t chunk) noexcept {
    util::cuda_api_t const& api = stream.handle.api();
    if (residency == uform_residency_ram_k) return api.free_host(chunk.data()) == util::cuda_success_k;
    return api.free_async(reinterpret_cast<std::uintptr_t>(chunk.data()), stream.handle) == util::cuda_success_k;
}
static bool free_chunk(util::hip_executor_t::stream_t& stream, uform_residency_t residency,
                       util::bytes_span_t chunk) noexcept {
    util::hip_api_t const& api = stream.handle.api();
    if (residency == uform_residency_ram_k) return api.host_free(chunk.data()) == util::hip_success_k;
    return api.free_async(chunk.data(), stream.handle) == util::hip_success_k;
}
static bool free_chunk(util::metal_executor_t::stream_t& stream, uform_residency_t, util::bytes_span_t chunk) noexcept {
    return stream.free_async(reinterpret_cast<std::uintptr_t>(chunk.data())), true;
}

uform_outcome_t uf::rewind_arena(uform_arena_handle_t& arena, std::initializer_list<void const*> inputs) noexcept {
    for (void const* input : inputs)
        if (input && arena.chunks.contains(input))
            return {uform_status_invalid_argument_k, "An input lies inside the arena it rewinds"};
    arena.chunks.rewind();
    // Relaxed, as the arena hold's release and the export handshake order it for readers
    fu::standard_atomic_ref<util::u64_t> {arena.generation}.fetch_add(1, std::memory_order_relaxed);
    return {uform_status_success_k, nullptr};
}

util::status_t uf::reserve_arena(uform_arena_handle_t& arena, std::size_t bytes) noexcept {
    chunked_arena_t& chunks = arena.chunks;
    if (chunks.room() >= bytes) return {};
    if (!arena.executor || std::holds_alternative<std::monostate>(arena.executor->device))
        return util::reserve_host_pages(chunks, bytes);
    std::size_t const held = chunks.held(), width = held > bytes ? held : bytes;
    return std::visit(
        [&]<typename executor_type_>(executor_type_& gpus) noexcept -> util::status_t {
            if constexpr (std::is_same_v<executor_type_, std::monostate>)
                return {util::status_code_t::device_k, "The arena's executor drives no GPU"};
            else {
                auto& first = gpus.stream(0);
                if (util::status_t const bound = first.bind(); bound.failed()) return bound;
                auto [address, allocate_status] = allocate_chunk(first, arena.residency, width);
                if (allocate_status.failed()) return allocate_status;
                util::bytes_span_t const chunk {reinterpret_cast<util::b8_t*>(address), width};
                if (util::status_t const appended = chunks.append(chunk); appended.failed())
                    return free_chunk(first, arena.residency, chunk)
                               ? appended
                               : util::status_t {util::status_code_t::device_k, "The driver refused to free a chunk"};
                if (arena.residency == uform_residency_ram_k) return {};
                // Other streams copy into the arena and the trainer writes it synchronously, so the
                // rare growth completes on the first stream before the memory leaves it
                return first.wait();
            }
        },
        arena.executor->device);
}

#pragma endregion Executor Calls

#pragma region Executors

/** Whether the OS numbers a NUMA node of @p topology @p id. */
static bool has_memory_domain(fu::topology_t const& topology, util::i32_t id) noexcept {
    for (std::size_t index = 0; index != topology.memory_domains_count(); ++index)
        if (topology.memory_domain(index) == id) return true;
    return false;
}

/** Copies the NUMA nodes @p ram names into @p domains, every node of @p topology when it names
 *  none. False once @p outcome records why not. */
static bool adopt_memory_domains(st::basic_vector<util::i32_t>& domains, uform_ram_options_t const& ram,
                                 fu::topology_t const& topology, uform_outcome_t* outcome) noexcept {
    if (ram.memory_domains_count && !ram.memory_domains)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The memory domains must not be null");
    std::size_t const count = ram.memory_domains_count ? ram.memory_domains_count : topology.memory_domains_count();
    if (st::failed(domains.resize(count)))
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to list the memory domains");
    for (std::size_t index = 0; index != count; ++index) {
        domains[index] = ram.memory_domains_count ? ram.memory_domains[index] : topology.memory_domain(index);
        if (!has_memory_domain(topology, domains[index]))
            return propagate_error(uform_status_invalid_argument_k, outcome,
                                   "A memory domain names no NUMA node of this machine");
    }
    return true;
}

failure_t uf::place_in_ram(uform_ram_options_t const& ram, uform_executor_t executor,
                           ue::ram_placement_t& placement) noexcept {
    if (!ram.memory_domains_count && (!executor || executor->memory_domains.empty())) return {};
    uform_ram_options_t const named = ram.memory_domains_count ? ram
                                                               : uform_ram_options_t {executor->memory_domains.data(),
                                                                                      executor->memory_domains.size()};
    fu::topology_t topology;
    if (fu::status_t const harvested = topology.harvest(); fu::failed(harvested))
        return failure_of(util::status_from_(harvested), "Topology discovery failed");
    uform_outcome_t refused {};
    st::basic_vector<util::i32_t> adopted;
    if (!adopt_memory_domains(adopted, named, topology, &refused)) return {refused.status, refused.message};
    failure_t const unlisted {uform_status_out_of_memory_k, "Failed to list the memory domains"};
    st::basic_vector<fu_memory_domain_id_t>& domains = placement.memory_domains;
    for (util::i32_t const domain : adopted)
        if (std::find(domains.begin(), domains.end(), domain) == domains.end() &&
            st::failed(domains.push_back(fu_memory_domain_id_t {domain})))
            return unlisted;
    if (st::failed(placement.near_copies.resize(topology.compute_domains_count()))) return unlisted;
    for (std::size_t compute = 0; compute != placement.near_copies.size(); ++compute) {
        auto const nearest = std::find(domains.begin(), domains.end(), topology.memory_domain_near(compute));
        placement.near_copies[compute] = nearest == domains.end() ? 0
                                                                  : static_cast<util::u32_t>(nearest - domains.begin());
    }
    return {};
}

/** The threads a pool spawned near @p memory_domains takes when its caller names none: seven
 *  eighths of the cores of the compute domains nearest one of them, leaving the rest to the
 *  system, or of the whole machine when none is listed, and one in a build without OS threads. */
static std::size_t default_threads(fu::topology_t const& topology,
                                   st::basic_vector<util::i32_t> const& memory_domains) noexcept {
    if (!(fu::comptime_capabilities() & fu::capability_os_threads_k)) return 1;
    if (memory_domains.empty()) return fu::default_threads_count(topology.logical_cores_count());
    std::size_t cores = 0;
    for (std::size_t compute = 0; compute != topology.compute_domains_count(); ++compute)
        if (std::find(memory_domains.begin(), memory_domains.end(), topology.memory_domain_near(compute)) !=
            memory_domains.end())
            cores += topology.cores_in(compute);
    return fu::default_threads_count(cores);
}

/** The NumKong vendor bit of @p vendor , which picks its residency, its ladder and its kit. */
static nk_capability_t numkong_vendor_of(util::gpu_vendor_t vendor) noexcept {
    switch (vendor) {
    case util::gpu_vendor_t::nvidia_k: return nk_cap_cuda_k;
    case util::gpu_vendor_t::amd_k: return nk_cap_rocm_k;
    case util::gpu_vendor_t::apple_k: return nk_cap_metal_k;
    case util::gpu_vendor_t::unknown_k: return 0;
    }
    return 0;
}

uf::gpu_runtime_t::gpu_runtime_t() noexcept { devices_count = util::list_gpu_devices(drivers, devices); }

/** The classes whose bundles load on the device at listing @p position , by what its vendor's
 *  loader runs there, probed until one does, so the process opens a context only on devices
 *  something asks about. */
static gpu_class_mask_t gpu_classes_loaded(std::size_t position) noexcept {
    gpu_runtime_t& runtime = gpu_runtime();
    fu::standard_atomic_ref<gpu_class_mask_t> const loaded(runtime.loaded[position]);
    if (gpu_class_mask_t const kept = loaded.load(std::memory_order_acquire)) return kept;
    util::gpu_device_t const& device = runtime.devices[position];
    gpu_class_mask_t found = 0;
    visit_vram_residency(numkong_vendor_of(device.vendor),
                         [&]<vendored_residency_t residency_, typename ladder_type_>() noexcept {
                             if constexpr (gpu_vendor_compiled(vendor_of(residency_)))
                                 found = gpu_classes_loading(ladder_type_ {}, gpu_vendor_of(residency_),
                                                             entries_kit_of<residency_>::capabilities_compiled(device));
                             return true;
                         });
    // Racing first asks probe the same device alike, so either store stands
    loaded.store(found, std::memory_order_release);
    return found;
}

/** The newest class device @p index of the listing loads under @p ceiling , over its vendor's
 *  ladder, or @c unknown_k where it loads none. */
static gpu_class_t best_gpu_class(std::size_t index, gpu_class_mask_t loaded, uform_gpu_class_t ceiling) noexcept {
    gpu_class_t picked = gpu_class_t::unknown_k;
    std::span<util::gpu_device_t const> const listed = gpu_devices();
    visit_vram_residency(numkong_vendor_of(listed[index].vendor),
                         [&]<vendored_residency_t, typename ladder_type_>() noexcept {
                             picked = pick_gpu_class(ladder_type_ {}, loaded, ceiling);
                             return true;
                         });
    return picked;
}

/** What an executor naming no devices drives, by position in the listing, into @p every : the first
 *  listed device loading a class under @p ceiling , then every device of its vendor that still
 *  shares one under it with all taken before, so the devices taken always share a class. */
static void every_known_gpu(util::per_gpu_array<util::i32_t>& every, uform_gpu_class_t ceiling) noexcept {
    gpu_runtime_t const& runtime = gpu_runtime();
    gpu_class_mask_t shared = ~gpu_class_mask_t {0};
    for (std::size_t index = 0; index != runtime.devices_count; ++index) {
        // Neither another vendor's device nor one with no rung under the ceiling is opened
        if (every.size() && runtime.devices[index].vendor != runtime.devices[every[0]].vendor) continue;
        if (best_gpu_class(index, shared, ceiling) == gpu_class_t::unknown_k) continue;
        gpu_class_mask_t const together = shared & gpu_classes_loaded(index);
        if (best_gpu_class(index, together, ceiling) == gpu_class_t::unknown_k) continue;
        if (every.push_back(static_cast<util::i32_t>(index)) != util::status_code_t::success_k) return;
        shared = together;
    }
}

/** The devices @p vram names by position in the listing, or when it names none those
 *  @ref every_known_gpu puts into @p every . */
static std::span<util::i32_t const> named_gpus(uform_vram_options_t const& vram, uform_gpu_class_t ceiling,
                                               util::per_gpu_array<util::i32_t>& every) noexcept {
    if (vram.devices_count) return {vram.devices, vram.devices_count};
    every_known_gpu(every, ceiling);
    return every.view();
}

/** Whether @p vram names one device twice, which adopted streams refuse, one stream per device. */
static bool names_a_device_twice(uform_vram_options_t const& vram) noexcept {
    for (std::size_t index = 0; index != vram.devices_count; ++index)
        for (std::size_t earlier = 0; earlier != index; ++earlier)
            if (vram.devices[earlier] == vram.devices[index]) return true;
    return false;
}

/** Whether the caller's @p stream may become an executor's on @p device , which this leaves closed
 *  if it was. */
static util::status_t adoptable(util::gpu_drivers_t& drivers, util::gpu_device_t const& device, void* stream) noexcept {
    switch (device.vendor) {
    case util::gpu_vendor_t::nvidia_k:
        return util::cuda_stream_t::adoptable(drivers.cuda, device.vendor_ordinal, stream);
    case util::gpu_vendor_t::amd_k: return util::hip_stream_t::adoptable(drivers.hip, device.vendor_ordinal, stream);
    case util::gpu_vendor_t::apple_k:
        return util::metal_stream_t::adoptable(drivers.metal_contexts.contexts[device.vendor_ordinal], stream);
    case util::gpu_vendor_t::unknown_k: break;
    }
    return {util::status_code_t::device_k, "The build drives no executor of the vendor"};
}

/** The listing rows the positions @p listed name into @p rows , and into @p picked the best class
 *  all of them load, never above @p ceiling , as one model's replicas run one class. A device opens
 *  only once every position, the vendors, the ceiling and every one of @p streams hold, unless
 *  those are empty. False once @p outcome records why not. */
static bool resolve_placement(std::span<util::i32_t const> listed, std::span<void* const> streams,
                              uform_gpu_class_t ceiling, util::gpu_device_t (&rows)[util::gpu_devices_capacity_k],
                              gpu_class_t& picked, uform_outcome_t* outcome) noexcept {
    if (listed.size() > util::gpu_devices_capacity_k)
        return propagate_error(uform_status_invalid_argument_k, outcome, "More devices than one process drives");
    gpu_runtime_t& runtime = gpu_runtime();
    for (std::size_t index = 0; index != listed.size(); ++index) {
        if (listed[index] < 0 || static_cast<std::size_t>(listed[index]) >= runtime.devices_count)
            return propagate_error(uform_status_device_k, outcome, "A device position names no GPU this build drives");
        rows[index] = runtime.devices[listed[index]];
        if (rows[index].vendor != rows[0].vendor)
            return propagate_error(uform_status_config_mismatch_k, outcome, "The devices span vendors");
    }
    for (std::size_t index = 0; index != streams.size(); ++index)
        if (util::status_t const checked = adoptable(runtime.drivers, rows[index], streams[index]); checked.failed())
            return propagate_error(checked, outcome, "The devices refused their streams");
    gpu_class_mask_t shared = ~gpu_class_mask_t {0};
    for (std::size_t index = 0;; ++index) {
        picked = best_gpu_class(static_cast<std::size_t>(listed[0]), shared, ceiling);
        if (picked == gpu_class_t::unknown_k)
            return propagate_error(uform_status_unsupported_k, outcome,
                                   "The GPUs share no compiled class under the ceiling");
        if (index == listed.size()) return true;
        if (rows[index].vendor == util::gpu_vendor_t::nvidia_k && // whose contexts alone open here
            runtime.drivers.cuda.retain_device(static_cast<int>(rows[index].vendor_ordinal)) != util::cuda_success_k)
            return propagate_error(uform_status_device_k, outcome, "A named GPU could not be opened");
        shared &= gpu_classes_loaded(static_cast<std::size_t>(listed[index]));
    }
}

failure_t uf::on_default_streams(uform_vram_options_t const& vram, uform_gpu_class_t const& ceiling,
                                 uform_executor_handle_t& executor) noexcept {
    if (!gpu_runtime().devices_count) return {uform_status_device_k, "No GPU this build drives answers"};
    util::per_gpu_array<util::i32_t> every;
    std::span<util::i32_t const> const listed = named_gpus(vram, ceiling, every);
    if (listed.empty()) return {uform_status_unsupported_k, "No GPU runs a class this build compiled"};
    util::gpu_device_t rows[util::gpu_devices_capacity_k];
    uform_outcome_t refused {};
    if (!resolve_placement(listed, {}, ceiling, rows, executor.gpu_class, &refused))
        return {refused.status, refused.message};
    int ordinals[util::gpu_devices_capacity_k] = {};
    std::size_t count = 0;
    for (std::size_t index = 0; index != listed.size(); ++index) {
        int const ordinal = static_cast<int>(rows[index].vendor_ordinal);
        if (std::find(ordinals, ordinals + count, ordinal) == ordinals + count) ordinals[count++] = ordinal;
    }
    util::status_t opening {util::status_code_t::device_k, "The build drives no executor of the vendor"};
    visit_vram_residency(numkong_vendor_of(rows[0].vendor), [&]<vendored_residency_t residency_, typename>() noexcept {
        if constexpr (gpu_vendor_compiled(vendor_of(residency_))) {
            using executor_t = executor_of<residency_>;
            std::size_t no_limit = 0;
            auto [opened, status] = util::on_default_streams(
                util::driver_of(gpu_drivers(), std::type_identity<executor_t> {}),
                std::span<int const> {ordinals, count}, gpu_runtime(), no_limit);
            if (status.succeeded()) executor.device.template emplace<executor_t>(std::move(opened));
            opening = status;
        }
        return true;
    });
    return opening.failed() ? failure_of(opening, "The devices refused their null streams") : failure_t {};
}

#pragma endregion Executors

/** Whether @p name spells @p spelling exactly, with no terminator assumed on either side. */
static bool named(uform_bytes_view_t name, sz::string_view_t spelling) noexcept { return text_of(name) == spelling; }

/** Writes to @p output the one of @p values that @p spell spells as @p name, or fails with
 *  @c uform_status_invalid_argument_k and writes nothing. */
template <typename value_type_, std::size_t count_>
static uform_status_t read_name(uform_bytes_view_t name, value_type_ const (&values)[count_],
                                char const* (*spell)(value_type_), value_type_* output) noexcept {
    if (!output) return uform_status_invalid_argument_k;
    for (value_type_ const value : values)
        if (named(name, spell(value))) return *output = value, uform_status_success_k;
    return uform_status_invalid_argument_k;
}

/** Frees every chunk of @p arena , which @p gpus made, through their first stream with that device
 *  bound. False when the driver refuses the device or a chunk, which it then leaks. */
template <typename executor_type_>
static bool release_device_chunks(executor_type_& gpus, uform_arena_handle_t& arena) noexcept {
    bool released = true;
    if constexpr (!std::is_same_v<executor_type_, std::monostate>) {
        if (arena.chunks.chunks().empty()) return true;
        [[maybe_unused]] auto const caller = util::caller_of(gpu_drivers(), gpus);
        auto& first = gpus.stream(0);
        if (first.bind().failed()) return false;
        for (util::bytes_span_t const chunk : arena.chunks.chunks())
            released &= free_chunk(first, arena.residency, chunk);
    }
    return released;
}

/** Lets go of an arena of @p executor , releasing the executor under its claim, as a close does, if
 *  it was the last arena of a closed one. */
static void leave_executor(uform_executor_handle_t& executor) noexcept {
    if (!executor.lifetime.leave_child<floor_waiter_t, floor_atomic_ref>()) return;
    take_idle_claim(executor);
    executor.release();
    release_call_claim(executor);
    executor.lifetime.settle<floor_waiter_t, floor_atomic_ref>();
}

/** Frees the memory of @p arena , host pages or what its executor's devices made, leaving the
 *  shell. False when a driver refused. */
static bool release_arena_memory(uform_arena_handle_t& arena) noexcept {
    uform_executor_t const executor = arena.executor;
    bool released = true;
    if (!executor || std::holds_alternative<std::monostate>(executor->device)) util::release_host_pages(arena.chunks);
    else
        released = std::visit([&](auto& gpus) noexcept { return release_device_chunks(gpus, arena); },
                              executor->device);
    arena.chunks.forget();
    return released;
}

extern "C" {

#pragma region Outcomes Executors and Arenas

UFORM_EXPORT uform_status_t uform_outcome_wait(uform_outcome_t* outcome) { return host_verbs().wait(outcome); }

UFORM_EXPORT uform_status_t uform_outcome_status(uform_outcome_t* outcome) {
    return fu::standard_atomic_ref<uform_status_t> {outcome->status}.load(std::memory_order_acquire);
}

UFORM_EXPORT void uform_gpu_devices(uform_gpu_devices_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->devices_count)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The count output must not be null"), void();
    if (arguments->devices_capacity && !arguments->devices)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The devices must not be null"), void();
    gpu_runtime_t const& runtime = gpu_runtime(); // a vendor this build or machine lacks lists nothing
    std::size_t const listed = runtime.devices_count;
    for (std::size_t index = 0; index != listed && index != arguments->devices_capacity; ++index) {
        util::gpu_device_t const& device = runtime.devices[index];
        uform_gpu_device_t& entry = arguments->devices[index];
        entry = {};
        entry.vendor = static_cast<uform_gpu_vendor_t>(device.vendor);
        entry.vendor_ordinal = device.vendor_ordinal;
        entry.gpu_class = static_cast<uform_gpu_class_t>(
            best_gpu_class(index, gpu_classes_loaded(index), uform_gpu_class_unknown_k));
        entry.compute_units = device.compute_units;
        entry.memory_bytes = device.memory_bytes;
        std::memcpy(entry.name, device.name, sizeof(entry.name));
    }
    *arguments->devices_count = listed;
    propagate_error(uform_status_success_k, outcome, nullptr);
}

UFORM_EXPORT void uform_executor_for_ram(uform_executor_for_ram_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->executor)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The executor output must not be null"),
               void();
    *arguments->executor = nullptr;
    auto [ceiling, pick_status] = pick_cpu_ceiling(arguments->cpu_class_ceiling);
    if (!pick_status)
        return propagate_error(pick_status.status_, outcome, "No compiled class fits the ceiling"), void();
    fu::topology_t topology;
    if (fu::status_t const harvested = topology.harvest(); fu::failed(harvested))
        return propagate_error(util::status_from_(harvested), outcome, "Topology discovery failed"), void();
    util::allocated_pointer<uform_executor_handle_t, st::default_allocator_t> executor =
        util::allocate_unique<uform_executor_handle_t>(st::default_allocator_t {});
    if (!executor)
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the executor"), void();
    executor->cpu_ceiling = ceiling;
    st::basic_vector<util::i32_t>& memory_domains = executor->memory_domains;
    if (!adopt_memory_domains(memory_domains, arguments->ram, topology, outcome)) return;
    // Deferred calls are handed to the pool's own threads, the submitting thread only coordinating
    fu_memory_domain_id_t const near_domain = memory_domains.size() == 1 ? memory_domains[0] : util::no_memory_domain_k;
    std::size_t const threads = arguments->threads ? arguments->threads : default_threads(topology, memory_domains);
    auto [pool, pool_status] = util::spawn_pool<fu::pool_t>(topology, threads, fu::caller_exclusive_k,
                                                            forkunion_allowed_of(ceiling), near_domain);
    if (!pool_status) return propagate_error(pool_status.status_, outcome, "Failed to spawn the threads"), void();
    executor->threads = std::move(pool);
    executor->scratch_limit = arguments->scratch_limit;
    *arguments->executor = executor.release();
    propagate_error(uform_status_success_k, outcome, nullptr);
}

UFORM_EXPORT void uform_executor_for_vram(uform_executor_for_vram_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->executor)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The executor output must not be null"),
               void();
    *arguments->executor = nullptr;
    uform_vram_options_t const& requested = arguments->vram;
    if (arguments->streams && !requested.devices_count)
        return propagate_error(uform_status_invalid_argument_k, outcome,
                               "Streams pair with the devices named beside them"),
               void();
    if (requested.devices_count && !requested.devices)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The devices must not be null"), void();
    if (arguments->streams && names_a_device_twice(requested))
        return propagate_error(uform_status_invalid_argument_k, outcome, "Each adopted stream needs its own device"),
               void();
    auto [ceiling, pick_status] = pick_cpu_ceiling(arguments->cpu_class_ceiling);
    if (!pick_status)
        return propagate_error(pick_status.status_, outcome, "No compiled class fits the ceiling"), void();
    if (!gpu_runtime().devices_count)
        return propagate_error(uform_status_device_k, outcome, "No GPU this build drives answers"), void();
    uform_gpu_class_t const& gpu_class_ceiling = arguments->gpu_class_ceiling;
    if (util::stored_enum_value(gpu_class_ceiling) != uform_gpu_class_unknown_k &&
        !listed_in(gpu_classes_k, gpu_class_ceiling))
        return propagate_error(uform_status_invalid_argument_k, outcome, "No GPU class has that value"), void();
    fu::topology_t topology;
    if (fu::status_t const harvested = topology.harvest(); fu::failed(harvested))
        return propagate_error(util::status_from_(harvested), outcome, "Topology discovery failed"), void();
    st::basic_vector<util::i32_t> memory_domains;
    if (!adopt_memory_domains(memory_domains, arguments->ram, topology, outcome)) return;
    util::per_gpu_array<util::i32_t> every;
    std::span<util::i32_t const> const listed = named_gpus(requested, gpu_class_ceiling, every);
    if (listed.empty())
        return propagate_error(uform_status_unsupported_k, outcome, "No GPU runs a class this build compiled"), void();
    util::gpu_device_t rows[util::gpu_devices_capacity_k];
    gpu_class_t picked = gpu_class_t::unknown_k;
    std::span<void* const> const streams {arguments->streams, arguments->streams ? listed.size() : 0};
    if (!resolve_placement(listed, streams, gpu_class_ceiling, rows, picked, outcome)) return;
    util::allocated_pointer<uform_executor_handle_t, st::default_allocator_t> executor =
        util::allocate_unique<uform_executor_handle_t>(st::default_allocator_t {});
    if (!executor)
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the executor"), void();
    executor->cpu_ceiling = ceiling;
    executor->gpu_class = picked;
    // The caller is decoder 0: it stages and feeds the devices beside its pool
    fu_memory_domain_id_t const near_domain = memory_domains.size() == 1 ? memory_domains[0] : util::no_memory_domain_k;
    std::size_t const decoders = arguments->threads ? arguments->threads : default_threads(topology, memory_domains);
    auto [pool, pool_status] = util::spawn_pool<fu::pool_t>(topology, decoders, fu::caller_inclusive_k,
                                                            forkunion_allowed_of(ceiling), near_domain);
    if (!pool_status) return propagate_error(pool_status.status_, outcome, "Failed to spawn the decoders"), void();
    executor->threads = std::move(pool);
    // Last, as it adopts the caller's streams only once every fallible step is behind
    std::size_t scratch_limit = arguments->scratch_limit;
    gpu_runtime_t& runtime = gpu_runtime();
    auto [device, spawn_status] = util::spawn_gpu_executor(
        runtime.drivers, std::span<util::gpu_device_t const> {rows, listed.size()}, streams, runtime, scratch_limit);
    if (spawn_status.failed())
        return propagate_error(spawn_status, outcome, "The devices refused their streams"), void();
    executor->device = std::move(device);
    *arguments->executor = executor.release();
    propagate_error(uform_status_success_k, outcome, nullptr);
}

UFORM_EXPORT void uform_executor_drain(uform_executor_drain_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (util::past_last_enumerator(arguments->mood, uform_mood_spinning_k))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The mood names no value"), void();
    // A null executor runs every call inline, so nothing waits behind it
    if (!arguments->executor) return propagate_error(uform_status_success_k, outcome, nullptr), void();
    uform_executor_handle_t& executor = *arguments->executor;
    lifetime_call_t const call {executor.lifetime};
    if (!call.entered())
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor was closed"), void();
    if (runs_holding_call(executor))
        return propagate_error(uform_status_contended_k, outcome, "A callback cannot drain the executor running it"),
               void();
    take_idle_claim(executor);
    util::status_t const drained = drain_streams(executor);
    // Only the claim holder parks the pool, so no submitter's dispatch races the sleep
    if (drained.succeeded() && arguments->mood == uform_mood_parked_k) executor.threads.sleep();
    release_call_claim(executor);
    if (drained.failed()) return propagate_error(drained, outcome, "A device failed the work queued on it"), void();
    propagate_error(uform_status_success_k, outcome, nullptr);
}

UFORM_EXPORT void uform_executor_close(uform_executor_t executor) {
    if (!executor) return;
    bool const releases = executor->lifetime.close<floor_waiter_t, floor_atomic_ref>();
    // Later calls take the claim, read the executor closed and give it back
    take_idle_claim(*executor);
    if (releases) {
        executor->release();
        executor->lifetime.settle<floor_waiter_t, floor_atomic_ref>();
    }
    release_call_claim(*executor);
}

UFORM_EXPORT void uform_executor_free(uform_executor_t executor) {
    if (!executor) return;
    uform_executor_close(executor);
    util::allocated_pointer<uform_executor_handle_t, st::default_allocator_t> {executor}.reset();
}

/* Overloads need C++ linkage, which GCC enforces even on static functions inside `extern "C"`. */
extern "C++" {

/** The native handle of @p stream : the CUDA or HIP stream it queues on, or the Metal queue it
 *  commits to. */
static void* native_stream_(util::cuda_executor_t::stream_t const& stream) noexcept {
    return static_cast<util::cuda_stream_handle_t>(stream.handle);
}
static void* native_stream_(util::hip_executor_t::stream_t const& stream) noexcept {
    return static_cast<util::hip_stream_handle_t>(stream.handle);
}
static void* native_stream_(util::metal_executor_t::stream_t const& stream) noexcept { return stream.handle.queue(); }

/** Whether the foreign @p foreign stream sits on @p stream 's device: @c config_mismatch_k when it
 *  sits on another, @c device_k when the driver cannot name it; Metal names no foreign stream. */
static uform_status_t foreign_stream_on_device(util::cuda_executor_t::stream_t& stream, void* foreign) noexcept {
    // Handles 0, 1 and 2 name the current device's default streams, meant as this one's
    if (reinterpret_cast<std::uintptr_t>(foreign) <= 2) return uform_status_success_k;
    auto const& api = stream.handle.api();
    util::cuda_context_handle_t context = nullptr;
    if (api.stream_get_context(static_cast<util::cuda_stream_handle_t>(foreign), &context) != util::cuda_success_k)
        return uform_status_device_k;
    return context == util::cuda_primary_context(api, stream.ordinal) ? uform_status_success_k
                                                                      : uform_status_config_mismatch_k;
}
static uform_status_t foreign_stream_on_device(util::hip_executor_t::stream_t& stream, void* foreign) noexcept {
    // Handles 0, 1 and 2 name the current device's default streams, meant as this one's
    if (reinterpret_cast<std::uintptr_t>(foreign) <= 2) return uform_status_success_k;
    int device = -1;
    if (stream.handle.api().stream_get_device(static_cast<util::hip_stream_handle_t>(foreign), &device) !=
        util::hip_success_k)
        return uform_status_device_k;
    return device == static_cast<int>(stream.ordinal) ? uform_status_success_k : uform_status_config_mismatch_k;
}
static uform_status_t foreign_stream_on_device(util::metal_executor_t::stream_t&, void*) noexcept {
    return uform_status_unsupported_k;
}

/** Queues on @p stream a wait for the foreign event @p event points at, or, when null, for all
 *  queued so far on the @p foreign stream, which must sit on @p stream 's device, as its own event
 *  marks it; a null event behind @p event leaves nothing to wait for, and Metal has none. */
static uform_status_t follow_foreign_(util::cuda_executor_t::stream_t& stream, void* event, void* foreign) noexcept {
    if (stream.bind().failed()) return uform_status_device_k;
    if (uform_status_t const placed = foreign_stream_on_device(stream, foreign); placed != uform_status_success_k)
        return placed;
    auto const& api = stream.handle.api();
    util::cuda_event_handle_t const awaited = event ? *static_cast<util::cuda_event_handle_t const*>(event)
                                                    : stream.event;
    if (!awaited) return uform_status_success_k; // Arrow's producer had nothing left to wait for
    if (!event && api.event_record(awaited, static_cast<util::cuda_stream_handle_t>(foreign)) != util::cuda_success_k)
        return uform_status_device_k;
    return api.stream_wait_event(stream.handle, awaited, 0) == util::cuda_success_k ? uform_status_success_k
                                                                                    : uform_status_device_k;
}
static uform_status_t follow_foreign_(util::hip_executor_t::stream_t& stream, void* event, void* foreign) noexcept {
    if (stream.bind().failed()) return uform_status_device_k;
    if (uform_status_t const placed = foreign_stream_on_device(stream, foreign); placed != uform_status_success_k)
        return placed;
    auto const& api = stream.handle.api();
    util::hip_event_handle_t const awaited = event ? *static_cast<util::hip_event_handle_t const*>(event)
                                                   : stream.event;
    if (!awaited) return uform_status_success_k; // Arrow's producer had nothing left to wait for
    if (!event && api.event_record(awaited, static_cast<util::hip_stream_handle_t>(foreign)) != util::hip_success_k)
        return uform_status_device_k;
    return api.stream_wait_event(stream.handle, awaited, 0) == util::hip_success_k ? uform_status_success_k
                                                                                   : uform_status_device_k;
}
static uform_status_t follow_foreign_(util::metal_executor_t::stream_t&, void*, void*) noexcept {
    return uform_status_unsupported_k;
}

} // extern "C++"

UFORM_EXPORT void uform_executor_stream(uform_executor_stream_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->executor)
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor must not be null"), void();
    if (!arguments->stream)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The stream output must not be null"), void();
    *arguments->stream = nullptr;
    lifetime_call_t const call {arguments->executor->lifetime};
    if (!call.entered())
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor was closed"), void();
    std::visit(
        [&]<typename executor_type_>(executor_type_& gpus) noexcept {
            if constexpr (std::is_same_v<executor_type_, std::monostate>)
                propagate_error(uform_status_unsupported_k, outcome, "A RAM executor drives no stream");
            else if (arguments->position >= gpus.size())
                propagate_error(uform_status_invalid_argument_k, outcome, "The position is past the streams");
            else
                *arguments->stream = native_stream_(gpus.stream(arguments->position)),
                propagate_error(uform_status_success_k, outcome, nullptr);
        },
        arguments->executor->device);
}

UFORM_EXPORT void uform_executor_follow(uform_executor_follow_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->executor)
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor must not be null"), void();
    if (!arguments->event == !arguments->stream)
        return propagate_error(uform_status_invalid_argument_k, outcome, "Exactly one of an event and a stream"),
               void();
    uform_executor_handle_t& executor = *arguments->executor;
    lifetime_call_t const call {executor.lifetime};
    if (!call.entered())
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor was closed"), void();
    // The wait queues on a stream a call may drive, so it holds the executor as a call does
    if (!take_call_claim(executor))
        return propagate_error(uform_status_contended_k, outcome, "Another call holds the executor"), void();
    uform_status_t const followed = std::visit(
        [&]<typename executor_type_>(executor_type_& gpus) noexcept {
            if constexpr (std::is_same_v<executor_type_, std::monostate>) return uform_status_unsupported_k;
            else {
                if (arguments->position >= gpus.size()) return uform_status_invalid_argument_k;
                [[maybe_unused]] auto const caller = util::caller_of(gpu_drivers(), gpus);
                return follow_foreign_(gpus.stream(arguments->position), arguments->event, arguments->stream);
            }
        },
        executor.device);
    release_call_claim(executor);
    propagate_error(followed, outcome, followed == uform_status_success_k ? nullptr : "The stream could not follow");
}

UFORM_EXPORT void uform_executor_accepts(uform_executor_accepts_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->executor)
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor must not be null"), void();
    lifetime_call_t const call {arguments->executor->lifetime};
    if (!call.entered())
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor was closed"), void();
    uform_status_t const accepted = std::visit(
        [&]<typename executor_type_>(executor_type_& gpus) noexcept {
            if constexpr (std::is_same_v<executor_type_, std::monostate>) return uform_status_unsupported_k;
            else if (arguments->position >= gpus.size()) return uform_status_invalid_argument_k;
            else return foreign_stream_on_device(gpus.stream(arguments->position), arguments->stream);
        },
        arguments->executor->device);
    propagate_error(accepted, outcome, accepted == uform_status_success_k ? nullptr : "The stream is not accepted");
}

UFORM_EXPORT void uform_arena_init(uform_arena_init_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->arena)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The arena output must not be null"), void();
    *arguments->arena = nullptr;
    if (util::past_last_enumerator(arguments->residency, uform_residency_vram_k))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The residency names no value"), void();
    uform_executor_t const executor = arguments->executor;
    if (executor && arguments->residency == uform_residency_unknown_k)
        return propagate_error(uform_status_invalid_argument_k, outcome,
                               "An executor's arena must name its residency, RAM or VRAM"),
               void();
    // The executor counts the arena, so its release waits for the arena's free
    if (executor && !executor->lifetime.enter_child<floor_waiter_t, floor_atomic_ref>()) {
        bool const was_closed = closed(executor->lifetime);
        return propagate_error(was_closed ? uform_status_uninitialized_k : uform_status_overflow_k, outcome,
                               was_closed ? "The executor was closed" : "The executor holds the most arenas"),
               void();
    }
    bool const on_gpu = executor && !std::holds_alternative<std::monostate>(executor->device);
    if (arguments->residency == uform_residency_vram_k && !on_gpu) {
        if (executor) leave_executor(*executor);
        return propagate_error(uform_status_device_k, outcome, "Only a VRAM executor makes a VRAM arena"), void();
    }
    util::allocated_pointer<uform_arena_handle_t, st::default_allocator_t> arena =
        util::allocate_unique<uform_arena_handle_t>(st::default_allocator_t {});
    if (!arena) {
        if (executor) leave_executor(*executor);
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the arena"), void();
    }
    arena->executor = executor;
    if (on_gpu) arena->residency = arguments->residency;
    *arguments->arena = arena.release();
    propagate_error(uform_status_success_k, outcome, nullptr);
}

UFORM_EXPORT uform_status_t uform_arena_close(uform_arena_t arena) {
    if (!arena || !arena->lifetime.close<floor_waiter_t, floor_atomic_ref>()) return uform_status_success_k;
    bool const released = release_arena_memory(*arena);
    arena->lifetime.settle<floor_waiter_t, floor_atomic_ref>();
    return released ? uform_status_success_k : uform_status_device_k;
}

UFORM_EXPORT void uform_arena_free(uform_arena_t arena) {
    if (!arena) return;
    if (arena->lifetime.close<floor_waiter_t, floor_atomic_ref>()) release_arena_memory(*arena);
    if (arena->executor) leave_executor(*arena->executor);
    util::allocated_pointer<uform_arena_handle_t, st::default_allocator_t> {arena}.reset();
}

UFORM_EXPORT uform_status_t uform_arena_export_open(uform_arena_t arena) {
    if (!arena || closed(arena->lifetime)) return uform_status_uninitialized_k;
    fu::standard_atomic_ref<util::u64_t> exports {arena->exports};
    // Counted wider than the limit, so the add backed out past it never wraps to zero
    if (exports.fetch_add(1) >= (std::numeric_limits<util::u32_t>::max)())
        return exports.fetch_sub(1), uform_status_overflow_k;
    // A call holding the arena may rewind it at any moment, so the count backs out
    if (fu::standard_atomic_ref<call_claim_t> {arena->holder}.load() == call_claim_t::held_k)
        return exports.fetch_sub(1), uform_status_contended_k;
    return uform_status_success_k;
}

UFORM_EXPORT void uform_arena_export_close(uform_arena_t arena) {
    if (!arena) return;
    fu::standard_atomic_ref<util::u64_t> exports {arena->exports};
    exports.fetch_sub_if_at_least(1, 0, std::memory_order_release);
}

UFORM_EXPORT uint64_t uform_arena_generation(uform_arena_t arena) {
    if (!arena) return 0;
    return fu::standard_atomic_ref<util::u64_t> {arena->generation}.load(std::memory_order_relaxed);
}

UFORM_EXPORT uform_residency_t uform_arena_residency(uform_arena_t arena) {
    return arena ? arena->residency : uform_residency_unknown_k;
}

UFORM_EXPORT uform_residency_t uform_executor_residency(uform_executor_t executor) {
    // The class, unlike the streams, outlives a close
    return executor && executor->gpu_class != gpu_class_t::unknown_k ? uform_residency_vram_k : uform_residency_ram_k;
}

UFORM_EXPORT void uform_arena_export_device(uform_arena_t arena, int32_t* device_type, int64_t* device_id) {
    *device_type = ARROW_DEVICE_CPU, *device_id = -1;
    if (!arena || !arena->executor) return;
    bool const in_ram = arena->residency == uform_residency_ram_k;
    std::visit(
        [&]<typename executor_type_>(executor_type_ const& gpus) noexcept {
            if constexpr (!std::is_same_v<executor_type_, std::monostate>) {
                switch (executor_type_::vendor_k) {
                case util::gpu_vendor_t::nvidia_k:
                    *device_type = in_ram ? ARROW_DEVICE_CUDA_HOST : ARROW_DEVICE_CUDA;
                    break;
                case util::gpu_vendor_t::amd_k:
                    *device_type = in_ram ? ARROW_DEVICE_ROCM_HOST : ARROW_DEVICE_ROCM;
                    break;
                default:
                    if (in_ram) return; // an Apple GPU shares its RAM arenas with the host
                    *device_type = ARROW_DEVICE_METAL;
                }
                *device_id = static_cast<int64_t>(gpus.stream(0).ordinal);
            }
        },
        arena->executor->device);
}

#pragma endregion Outcomes Executors and Arenas

#pragma region Names

UFORM_EXPORT char const* uform_status_name(uform_status_t status) {
    switch (util::stored_enum_value(status)) {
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

UFORM_EXPORT uform_status_t uform_status_from_name(uform_bytes_view_t name, uform_status_t* status) {
    return read_name<uform_status_t>(
        name,
        {uform_status_success_k, uform_status_deferred_k, uform_status_out_of_memory_k, uform_status_shape_mismatch_k,
         uform_status_unsupported_layout_k, uform_status_unknown_kind_k, uform_status_io_k, uform_status_device_k,
         uform_status_malformed_k, uform_status_internal_k, uform_status_overflow_k, uform_status_uninitialized_k,
         uform_status_config_mismatch_k, uform_status_contended_k, uform_status_cancelled_k, uform_status_unsupported_k,
         uform_status_invalid_argument_k},
        uform_status_name, status);
}

UFORM_EXPORT char const* uform_scalar_name(uform_scalar_t scalar) { return scalar_name(scalar); }

UFORM_EXPORT uform_status_t uform_scalar_from_name(uform_bytes_view_t name, uform_scalar_t* scalar) {
    return read_name<uform_scalar_t>(
        name,
        {uform_scalar_unknown_k, uform_scalar_f64_k, uform_scalar_f32_k, uform_scalar_bf16_k, uform_scalar_f16_k,
         uform_scalar_e5m2_k, uform_scalar_e4m3_k, uform_scalar_e3m2_k, uform_scalar_e2m3_k, uform_scalar_i8_k,
         uform_scalar_i4x2_k, uform_scalar_i32_k, uform_scalar_u8_k, uform_scalar_u4x2_k, uform_scalar_u1x8_k},
        uform_scalar_name, scalar);
}

UFORM_EXPORT char const* uform_mood_name(uform_mood_t mood) {
    switch (util::stored_enum_value(mood)) {
    case uform_mood_parked_k: return "parked";
    case uform_mood_spinning_k: return "spinning";
    }
    return "unrecognized";
}

UFORM_EXPORT uform_status_t uform_mood_from_name(uform_bytes_view_t name, uform_mood_t* mood) {
    return read_name<uform_mood_t>(name, {uform_mood_parked_k, uform_mood_spinning_k}, uform_mood_name, mood);
}

UFORM_EXPORT char const* uform_cpu_class_name(uform_cpu_class_t cpu_class) { return cpu_class_name(cpu_class); }

UFORM_EXPORT uform_status_t uform_cpu_class_from_name(uform_bytes_view_t name, uform_cpu_class_t* cpu_class) {
    if (cpu_class && named(name, uform_cpu_class_name(uform_cpu_class_unknown_k)))
        return *cpu_class = uform_cpu_class_unknown_k, uform_status_success_k;
    return read_name<uform_cpu_class_t>(name, cpu_classes_k, uform_cpu_class_name, cpu_class);
}

UFORM_EXPORT char const* uform_gpu_class_name(uform_gpu_class_t gpu_class) { return gpu_class_name(gpu_class); }

UFORM_EXPORT uform_status_t uform_gpu_class_from_name(uform_bytes_view_t name, uform_gpu_class_t* gpu_class) {
    if (gpu_class && named(name, uform_gpu_class_name(uform_gpu_class_unknown_k)))
        return *gpu_class = uform_gpu_class_unknown_k, uform_status_success_k;
    return read_name<uform_gpu_class_t>(name, gpu_classes_k, uform_gpu_class_name, gpu_class);
}

UFORM_EXPORT char const* uform_gpu_vendor_name(uform_gpu_vendor_t vendor) {
    switch (util::stored_enum_value(vendor)) {
    case uform_gpu_vendor_unknown_k: return "unknown";
    case uform_gpu_vendor_nvidia_k: return "nvidia";
    case uform_gpu_vendor_amd_k: return "amd";
    case uform_gpu_vendor_apple_k: return "apple";
    }
    return "unrecognized";
}

UFORM_EXPORT char const* uform_residency_name(uform_residency_t residency) {
    switch (util::stored_enum_value(residency)) {
    case uform_residency_unknown_k: return "unknown";
    case uform_residency_ram_k: return "ram";
    case uform_residency_vram_k: return "vram";
    }
    return "unrecognized";
}

UFORM_EXPORT uform_status_t uform_device_from_name(uform_bytes_view_t name, int32_t* device) {
    if (!device) return uform_status_invalid_argument_k;
    sz::string_view_t const text = text_of(name);
    struct runtime_t {
        sz::string_view_t prefix;
        util::gpu_vendor_t vendor;
    } const runtimes[] = {
        {"cuda:", util::gpu_vendor_t::nvidia_k},
        {"rocm:", util::gpu_vendor_t::amd_k},
        {"metal:", util::gpu_vendor_t::apple_k},
    };
    for (auto const& [prefix, vendor] : runtimes) {
        if (!sz::starts_with(text, prefix)) continue;
        char const *const digits = text.data() + prefix.size(), *const end = text.data() + text.size();
        std::uint32_t vendor_ordinal = 0;
        auto const [stopped, error] = std::from_chars(digits, end, vendor_ordinal);
        if (digits == end || stopped != end) return uform_status_invalid_argument_k;
        util::i32_t const position = error == std::errc {} ? listed_ordinal(vendor, vendor_ordinal) : -1;
        if (position < 0) return uform_status_device_k;
        return *device = position, uform_status_success_k;
    }
    return uform_status_invalid_argument_k;
}

UFORM_EXPORT char const* uform_modality_name(uform_modality_t modality) {
    switch (util::stored_enum_value(modality)) {
    case uform_modality_text_k: return "text";
    case uform_modality_image_k: return "image";
    case uform_modality_video_k: return "video";
    case uform_modality_audio_k: return "audio";
    }
    return "unrecognized";
}

UFORM_EXPORT uform_status_t uform_modality_from_name(uform_bytes_view_t name, uform_modality_t* modality) {
    return read_name<uform_modality_t>(
        name, {uform_modality_text_k, uform_modality_image_k, uform_modality_video_k, uform_modality_audio_k},
        uform_modality_name, modality);
}

UFORM_EXPORT char const* uform_objective_name(uform_objective_t objective) {
    switch (util::stored_enum_value(objective)) {
    case uform_objective_masked_k: return "masked";
    case uform_objective_contrastive_k: return "contrastive";
    case uform_objective_joint_k: return "joint";
    }
    return "unrecognized";
}

UFORM_EXPORT uform_status_t uform_objective_from_name(uform_bytes_view_t name, uform_objective_t* objective) {
    return read_name<uform_objective_t>(
        name, {uform_objective_masked_k, uform_objective_contrastive_k, uform_objective_joint_k}, uform_objective_name,
        objective);
}

UFORM_EXPORT char const* uform_negatives_name(uform_negatives_t negatives) {
    switch (util::stored_enum_value(negatives)) {
    case uform_negatives_ambient_k: return "ambient";
    case uform_negatives_named_k: return "named";
    }
    return "unrecognized";
}

UFORM_EXPORT uform_status_t uform_negatives_from_name(uform_bytes_view_t name, uform_negatives_t* negatives) {
    return read_name<uform_negatives_t>(name, {uform_negatives_ambient_k, uform_negatives_named_k},
                                        uform_negatives_name, negatives);
}

UFORM_EXPORT char const* uform_multimem_tier_name(uform_multimem_tier_t tier) {
    switch (util::stored_enum_value(tier)) {
    case uform_multimem_tier_switch_reduced_k: return "switch-reduced";
    case uform_multimem_tier_peer_read_k: return "peer-read";
    }
    return "unrecognized";
}

UFORM_EXPORT uform_status_t uform_multimem_tier_from_name(uform_bytes_view_t name, uform_multimem_tier_t* tier) {
    return read_name<uform_multimem_tier_t>(
        name, {uform_multimem_tier_switch_reduced_k, uform_multimem_tier_peer_read_k}, uform_multimem_tier_name, tier);
}

UFORM_EXPORT char const* uform_pair_loss_form_name(uform_pair_loss_form_t form) {
    switch (util::stored_enum_value(form)) {
    case uform_pair_loss_form_derived_k: return "derived";
    case uform_pair_loss_form_balanced_k: return "balanced";
    case uform_pair_loss_form_ranked_k: return "ranked";
    case uform_pair_loss_form_sigmoid_k: return "sigmoid";
    }
    return "unrecognized";
}

UFORM_EXPORT uform_status_t uform_pair_loss_form_from_name(uform_bytes_view_t name, uform_pair_loss_form_t* form) {
    return read_name<uform_pair_loss_form_t>(name,
                                             {uform_pair_loss_form_derived_k, uform_pair_loss_form_balanced_k,
                                              uform_pair_loss_form_ranked_k, uform_pair_loss_form_sigmoid_k},
                                             uform_pair_loss_form_name, form);
}

UFORM_EXPORT char const* uform_late_interaction_side_name(uform_late_interaction_side_t side) {
    switch (util::stored_enum_value(side)) {
    case uform_late_interaction_side_none_k: return "none";
    case uform_late_interaction_side_query_k: return "query";
    case uform_late_interaction_side_document_k: return "document";
    case uform_late_interaction_side_query_and_document_k: return "query-and-document";
    }
    return "unrecognized";
}

UFORM_EXPORT uform_status_t uform_late_interaction_side_from_name(uform_bytes_view_t name,
                                                                  uform_late_interaction_side_t* side) {
    return read_name<uform_late_interaction_side_t>(
        name,
        {uform_late_interaction_side_none_k, uform_late_interaction_side_query_k,
         uform_late_interaction_side_document_k, uform_late_interaction_side_query_and_document_k},
        uform_late_interaction_side_name, side);
}

#pragma endregion Names

#pragma region Probes

UFORM_EXPORT void uform_version(int* major, int* minor, int* patch) {
    *major = UFORM_VERSION_MAJOR, *minor = UFORM_VERSION_MINOR, *patch = UFORM_VERSION_PATCH;
}

/** The build reads @c VERSION whole, pre-release suffix included, which the macros cannot spell. */
UFORM_EXPORT char const* uform_version_name(void) { return UFORM_VERSION_NAME; }

UFORM_EXPORT char const* uform_capabilities_compiled(void) {
    static char const* const rendered = [] {
        static char text[NUMKONG_CAPABILITIES_NAME_CAPACITY] = {};
        nk_capability_t compiled = 0;
        [[maybe_unused]] nk_status_t const cpu_status = nk_capabilities_compiled_cpu(&compiled);
        for (nk_capability_t const vendor : {nk_cap_cuda_k, nk_cap_rocm_k, nk_cap_metal_k})
            if (gpu_vendor_compiled(vendor)) compiled |= vendor;
        for (uform_gpu_class_t const gpu_class : gpu_classes_k)
            if (gpu_class_compiled(static_cast<gpu_class_t>(gpu_class)))
                compiled |= numkong_capabilities_of(static_cast<gpu_class_t>(gpu_class));
        nk_capabilities_name(compiled, text, sizeof(text));
        return text;
    }();
    return rendered;
}

UFORM_EXPORT std::uint64_t uform_encoder_dtypes_compiled(void) { return encoder_dtypes_compiled_k; }

UFORM_EXPORT char const* uform_capabilities_available(void) {
    static char const* const rendered = [] {
        static char text[NUMKONG_CAPABILITIES_NAME_CAPACITY] = {};
        auto [ceiling, status] = pick_cpu_ceiling(uform_cpu_class_unknown_k);
        nk_capability_t available = status ? ceiling.compute : nk_cap_serial_k;
        gpu_runtime_t const& runtime = gpu_runtime();
        for (std::size_t index = 0; index != runtime.devices_count; ++index)
            available |= numkong_capabilities_of(
                best_gpu_class(index, gpu_classes_loaded(index), uform_gpu_class_unknown_k));
        nk_capabilities_name(available, text, sizeof(text));
        return text;
    }();
    return rendered;
}

#pragma endregion Probes

} // extern "C"
