/**
 *  @file include/uform/utilities/sanitizers.hpp
 *  @author Ash Vardanian
 *  @date December 27, 2026
 *  @brief The address sanitizer's container annotation, which does nothing in other builds.
 *
 *  A flat container marks the room past its size, so a read there reports as an overflow instead of
 *  passing through owned memory.
 */
#pragma once

/** Defined under the address sanitizer. GCC names it by a macro of its own and Clang by a feature
 *  test that GCC 13 lacks, so the test stays nested, where a conjunction would still parse it. */
#if defined(__SANITIZE_ADDRESS__)
#define UFORM_SANITIZE_ADDRESS 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define UFORM_SANITIZE_ADDRESS 1
#endif
#endif // defined(__SANITIZE_ADDRESS__) || defined(__has_feature)
#if !defined(UFORM_SANITIZE_ADDRESS)
#define UFORM_SANITIZE_ADDRESS 0
#endif

#if UFORM_SANITIZE_ADDRESS
#include <sanitizer/common_interface_defs.h> // `__sanitizer_annotate_contiguous_container`
#endif

namespace unum::uform::utilities {

/** Marks the unused room of a flat container: @p storage_begin and @p storage_end span one owned
 *  allocation, whose used prefix ends at @p old_used_end and moves to @p new_used_end . Open the
 *  room before constructing into it, and all of it before its allocator frees the storage. */
inline void annotate_container([[maybe_unused]] void const* storage_begin, [[maybe_unused]] void const* storage_end,
                               [[maybe_unused]] void const* old_used_end,
                               [[maybe_unused]] void const* new_used_end) noexcept {
#if UFORM_SANITIZE_ADDRESS
    if (storage_begin == storage_end) return;
    __sanitizer_annotate_contiguous_container(storage_begin, storage_end, old_used_end, new_used_end);
#endif
}

} // namespace unum::uform::utilities
