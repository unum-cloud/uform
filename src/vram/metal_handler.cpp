/**
 *  @file src/vram/metal_handler.cpp
 *  @author Ash Vardanian
 *  @date December 6, 2026
 *  @brief The completion handler a Metal stream commits its open command buffer with: a block
 *      literal, which only Clang's blocks extension spells, so Apple builds alone compile this
 *      unit, with @c -fblocks .
 */
#include <cstddef> // `std::size_t`

#include "uform/utilities/vram_apple_device.hpp" // `commit_with_handler`, `metal_send`, `metal_completed_k`

namespace util = unum::uform::utilities;
using namespace unum::uform::utilities;

/** Calls @p finish with @p context and the verdict on @p finished , a buffer the device ran. */
static void finish_with_verdict(metal_api_t const& runtime, void* finished, void (*finish)(void*, status_t) noexcept,
                                void* context) noexcept {
    std::size_t const state = metal_send<std::size_t>(runtime, finished, "status");
    finish(context,
           state == metal_completed_k ? status_t {} : status_t {status_code_t::device_k, "The device failed the call"});
}

void util::commit_with_handler(metal_api_t const& api, void* commands, void (*finish)(void*, status_t) noexcept,
                               void* context) noexcept {
    // The GPU runtime keeps the table for the whole process, so the driver's thread may read it
    metal_api_t const* const runtime = &api;
    void (^handler)(void*) = ^(void* finished) { // vendor-boundary: a block literal takes no noexcept
      finish_with_verdict(*runtime, finished, finish, context);
    };
    using add_handler_t = void (*)(void*, metal_selector_t, void (^)(void*));
    reinterpret_cast<add_handler_t>(runtime->send)(commands, runtime->register_selector("addCompletedHandler:"),
                                                   handler);
    metal_send<void>(*runtime, commands, "commit");
    metal_send<void>(*runtime, commands, "release");
}
