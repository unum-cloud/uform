/**
 *  @file src/encoder/vram_records_nvidia.cu
 *  @author Ash Vardanian
 *  @date December 23, 2026
 *  @brief Builds datacenter Blackwell's launch records on the host through NumKong's own record and
 *      tensor-map encoder, which only CUDA host units see, as @c vram_records_nvidia.hpp declares.
 */
#include <cstring> // `std::memcpy`

#include <numkong/types.h> // `nk_status_t`, `nk_size_divide_round_up_`

/*  NumKong's entries ship in its own units; this one takes its record and host helpers alone. */
#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0
#undef NUMKONG_TARGET_AMPERE
#define NUMKONG_TARGET_AMPERE 0
#undef NUMKONG_TARGET_ADA
#define NUMKONG_TARGET_ADA 0
#undef NUMKONG_TARGET_HOPPER
#define NUMKONG_TARGET_HOPPER 0
#undef NUMKONG_TARGET_BLACKWELL
#define NUMKONG_TARGET_BLACKWELL 0

#include <numkong/dots/blackwell.cuh> // `nk_cross_tile_arguments_blackwell_t`, `nk_cross_map_blackwell_`
#include <numkong/dots/serial.h>      // `nk_cross_packed_buffer_header_t`

#include "encoder/vram_records_nvidia.hpp"

namespace ue = unum::uform::encoder;

static_assert(sizeof(ue::blackwell_record_t) == sizeof(nk_cross_tile_arguments_blackwell_t) &&
                  alignof(ue::blackwell_record_t) == alignof(nk_cross_tile_arguments_blackwell_t),
              "The record travels as NumKong's kernels read it");
static_assert(ue::blackwell_threads_k == nk_cross_threads_blackwell_k &&
                  ue::blackwell_shared_bytes_k == nk_cross_shared_bytes_blackwell_k,
              "Every launch takes NumKong's block and shared memory");

nk_status_t ue::blackwell_record(blackwell_record_t& record, void const* a, std::size_t rows, std::size_t a_stride,
                                 void const* pack, std::size_t columns, std::size_t depth,
                                 std::size_t value_bytes) noexcept {
    constexpr unsigned box_bytes_k = nk_cross_slab_bytes_blackwell_k, side_k = nk_cross_rows_blackwell_k;
    nk_cross_tile_arguments_blackwell_t arguments {};
    // Each pack row pads to 8 BFloat16 or 16 E4M3 values, as NumKong's Blackwell products read it
    nk_size_t const row_bytes = nk_cross_padded_values_simt_(depth, value_bytes == 2 ? 8 : 16, 1, value_bytes) *
                                value_bytes;
    nk_size_t const depth_bytes = depth * value_bytes;
    unsigned char const* const b = static_cast<unsigned char const*>(pack) + sizeof(nk_cross_packed_buffer_header_t);
    if (!nk_cross_map_blackwell_(&arguments.a_map, a, rows, depth_bytes, a_stride, box_bytes_k, side_k) ||
        !nk_cross_map_blackwell_(&arguments.b_map, b, columns, depth_bytes, row_bytes, box_bytes_k, side_k))
        return nk_device_memory_mismatch_k;
    nk_cross_tile_arguments_t& tile = arguments.tile;
    tile.a = static_cast<nk_byte_t const*>(a), tile.b = b;
    tile.rows_begin = 0, tile.rows_end = rows, tile.column_count = columns;
    tile.depth = depth, tile.depth_bytes = depth_bytes, tile.a_stride = a_stride, tile.b_stride = row_bytes;
    tile.column_tiles = nk_size_divide_round_up_(columns, side_k);
    tile.tile_rows = side_k, tile.tile_columns = side_k, tile.group_rows = 1;
    tile.tiles = nk_size_divide_round_up_(rows, side_k) * tile.column_tiles, tile.whole_tiles = tile.tiles;
    tile.depth_slabs = nk_size_divide_round_up_(depth_bytes, box_bytes_k);
    std::memcpy(record.bytes, &arguments, sizeof(arguments));
    return nk_success_k;
}
