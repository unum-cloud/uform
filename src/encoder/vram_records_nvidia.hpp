/**
 *  @file src/encoder/vram_records_nvidia.hpp
 *  @author Ash Vardanian
 *  @date December 23, 2026
 *  @brief The launch record of datacenter Blackwell's fused products, which the host builds with
 *      the tensor maps of A and the pack, as @c vram_records_nvidia.cu fills NumKong's own record.
 */
#pragma once
#include <cstddef> // `std::size_t`

#include <numkong/types.h> // `nk_status_t`

namespace unum::uform::encoder {

/** NumKong's @c nk_cross_tile_arguments_blackwell_t , opaque to the host compiler's units, passed
 *  whole as a kernel's grid constant. */
struct alignas(128) blackwell_record_t {
    unsigned char bytes[896];
};

/** Threads of a datacenter Blackwell product's block, and the dynamic shared memory it takes. */
inline constexpr unsigned blackwell_threads_k = 320, blackwell_shared_bytes_k = 231128;

/** Fills @p record for @c a · Bᵀ over all of its depth in unpaired @b [128,128] tiles: @p a ,
 *  @p rows of @p depth values of @p value_bytes each, @p a_stride bytes apart, against the
 *  @p columns rows of @p pack , NumKong's pack with its header, both on the device. */
nk_status_t blackwell_record(blackwell_record_t& record, void const* a, std::size_t rows, std::size_t a_stride,
                             void const* pack, std::size_t columns, std::size_t depth,
                             std::size_t value_bytes) noexcept;

} // namespace unum::uform::encoder
