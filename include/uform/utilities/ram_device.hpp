/**
 *  @file include/uform/utilities/ram_device.hpp
 *  @author Ash Vardanian
 *  @date October 27, 2026
 *  @brief Host memory domains, pool dispatch and statuses, over ForkUnion's C ABI.
 *
 *  Engines, loaders, tools and tests dispatch on a ForkUnion pool the library spawns, or on an
 *  empty one, which runs every dispatch on the calling thread.
 */
#pragma once

#include <cstddef> // `std::size_t`
#include <cstdint> // `std::intptr_t` - a memory domain as an allocator's handle

#include <new>         // `std::align_val_t`, `std::nothrow` - host pages
#include <type_traits> // `std::remove_reference_t`

#include <forkunion/types.hpp> // `fu::status_t`, `fu::dispatched_status`

#include "uform/utilities/ram_buffers.hpp" // `growing_arena`
#include "uform/utilities/types.hpp"       // `status_t`, `expected`, `bytes_span_t`

namespace unum::uform::utilities {

#pragma region Executor

/** Translates a ForkUnion failure into the code every UForm call reports. */
constexpr status_code_t status_from_(fu_status_t status) noexcept {
    switch (status) {
    case fu_success_k: return status_code_t::success_k;
    case fu_bad_alloc_k: return status_code_t::out_of_memory_k;
    case fu_invalid_argument_k: return status_code_t::invalid_argument_k;
    case fu_unsupported_k: return status_code_t::unsupported_k;
    case fu_contended_k: return status_code_t::contended_k;
    default: return status_code_t::internal_k;
    }
}

/** Translates a failure of a pool dispatch, which spells the same codes. */
constexpr status_code_t status_from_(fu::status_t status) noexcept {
    return status_from_(static_cast<fu_status_t>(status));
}

/** Runs @p task on each of @p n similar-cost tasks across @p pool , blocking until all finish; an
 *  empty pool runs them on the calling thread. */
template <typename task_type_>
fu::status_t for_n(fu_pool_t pool, std::size_t n, task_type_&& task) noexcept {
    using task_t = std::remove_reference_t<task_type_>;
    if (!pool) {
        for (std::size_t index = 0; index != n; ++index) task(index, std::size_t {0});
        return fu::status_t::success_k;
    }
    auto const run = [](fu_lambda_context_t context, std::size_t index, std::size_t thread, std::size_t) noexcept {
        (*static_cast<task_t*>(context))(index, thread);
    };
    return static_cast<fu::status_t>(fu_pool_for_n(pool, n, run, static_cast<void*>(&task)));
}

/** The memory domain naming none, where an allocation takes the plain heap. */
inline constexpr fu_memory_domain_id_t no_memory_domain_k = -1;

/** The label the threads of every UForm pool have in the OS. */
inline constexpr char const pool_name_k[] = "uform";

/**
 *  @brief Spawns a pool across the topology's compute domains or those local to one memory domain.
 *  @param[in] topology The topology whose compute domains supply threads.
 *  @param[in] threads Number of threads the pool runs.
 *  @param[in] exclusivity Whether the caller is one of the threads or only coordinates them.
 *  @param[in] allowed The ForkUnion facilities the pool may use.
 *  @param[in] memory_domain Placement domain, or @c no_memory_domain_k for all domains.
 *
 *  A build without OS threads, such as WebAssembly's, runs one thread on the caller and refuses
 *  more as unsupported.
 */
template <typename threads_type_, typename topology_type_>
[[nodiscard]] expected<threads_type_> spawn_pool(topology_type_ const& topology, std::size_t threads,
                                                 fu::caller_exclusivity_t exclusivity,
                                                 fu_capabilities_t allowed = fu_capabilities_all_k,
                                                 fu_memory_domain_id_t memory_domain = no_memory_domain_k) noexcept {
    threads_type_ pool;
    fu::status_t const status = memory_domain < 0 ? pool.spawn(topology, threads, exclusivity, allowed, pool_name_k)
                                                  : pool.spawn_near(topology, memory_domain, threads, exclusivity,
                                                                    allowed, pool_name_k);
    if (fu::failed(status))
        return expected<threads_type_>::fail(status_from_(status), "spawning {} threads failed", threads);
    return pool;
}

/** The memory domain nearest the PCI function at @p bus_id, or @c no_memory_domain_k where the
 *  topology names none. */
inline fu_memory_domain_id_t memory_domain_of_pci(char const* bus_id) noexcept { // vendor-boundary: a C string
    fu_memory_domain_id_t domain = no_memory_domain_k;
    return fu_memory_domain_id_of_pci(bus_id, &domain) == fu_success_k ? domain : no_memory_domain_k;
}

/** Allocates @p bytes on the memory domain @p domain , answering an empty span on failure. */
[[nodiscard]] inline bytes_span_t allocate_on_memory_domain(fu_memory_domain_id_t domain, std::size_t bytes) noexcept {
    void* memory = nullptr;
    if (fu_allocate_on_domain_id(domain, bytes, &memory) != fu_success_k) return {};
    return {static_cast<b8_t*>(memory), bytes};
}

/** Frees @p memory , which @ref allocate_on_memory_domain placed on @p domain . */
inline void free_on_memory_domain(fu_memory_domain_id_t domain, bytes_span_t memory) noexcept {
    fu_free_on_domain_id(domain, memory.data(), memory.size());
}

/** NumKong's allocation policy for pages of the memory domain @p domain . */
[[nodiscard]] inline nk_allocator_t memory_domain_policy(fu_memory_domain_id_t domain) noexcept {
    nk_allocator_t policy {};
    policy.handle = reinterpret_cast<void*>(static_cast<std::intptr_t>(domain)); // the ID itself, owning nothing
    policy.allocate = [](nk_size_t bytes, void* handle, nk_stream_t) noexcept -> void* {
        auto const named = static_cast<fu_memory_domain_id_t>(reinterpret_cast<std::intptr_t>(handle));
        return allocate_on_memory_domain(named, bytes).data();
    };
    policy.free = [](void* memory, nk_size_t bytes, void* handle, nk_stream_t) noexcept {
        auto const named = static_cast<fu_memory_domain_id_t>(reinterpret_cast<std::intptr_t>(handle));
        free_on_memory_domain(named, {static_cast<b8_t*>(memory), bytes});
    };
    return policy;
}

/** Allocates host pages on one ForkUnion memory domain, or from the heap where it names none, on
 *  the boundary every kernel's operands accept. */
template <typename value_type_ = byte_t>
struct forkunion_allocator {
    using value_type = value_type_;

    /** The domain the pages are claimed on, and freed from by whatever they move into. */
    fu_memory_domain_id_t memory_domain = no_memory_domain_k;

    value_type_* allocate(std::size_t count) noexcept {
        std::size_t const bytes = count * sizeof(value_type_);
        if (memory_domain != no_memory_domain_k)
            return reinterpret_cast<value_type_*>(allocate_on_memory_domain(memory_domain, bytes).data());
        return static_cast<value_type_*>(
            ::operator new(bytes, std::align_val_t {nk_default_alignment_k}, std::nothrow));
    }

    void deallocate(value_type_* pointer, std::size_t count) noexcept {
        if (memory_domain == no_memory_domain_k)
            return ::operator delete(pointer, std::align_val_t {nk_default_alignment_k});
        free_on_memory_domain(memory_domain, {reinterpret_cast<b8_t*>(pointer), count * sizeof(value_type_)});
    }
};

/** Host pages one call at a time rewinds and allocates from. */
using host_arena_t = growing_arena<forkunion_allocator<>>;

#pragma endregion Executor

} // namespace unum::uform::utilities
