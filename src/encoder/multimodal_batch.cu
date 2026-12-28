/**
 *  @file src/encoder/multimodal_batch.cu
 *  @author Ash Vardanian
 *  @date July 3, 2026
 *  @brief The batch's implementation: the single segment-driven coordinate adapter (
 *      @ref fill_coords ) and the batch mixer's routing bijection and two exchange kernels —
 *      compiled once into the @c uform_train library.
 *
 *  Everything stays on the GPU: peer addresses travel as kernel arguments, and every kernel
 *  re-derives its routes in-register from the keyed bijection, so the mixer owns no memory at all;
 *  the coordinate adapter is equally a pure enqueue.
 */
#include <concepts> // `std::convertible_to`

#include <cuda/atomic> // `cuda::atomic_ref` — the clique cells and first segments every thread folds into

#include "uform/encoder/multimodal_batch.cuh"

namespace ue = unum::uform::encoder;
using namespace ue;
using namespace unum::uform::utilities;

/**
 *  @brief Write one segment's shared coordinate @c (t,h,w) : CTA @c s owns segment @c s , reads its
 *      @c (offset,length,modality) , and threads stripe @c [0,length) .
 *
 *  The @b (t,h,w) each cell gets is a pure function of its in-segment index @c k and, for the 2-D /
 *  3-D modalities, the segment's shape descriptor — text and audio are both 1-D @c (k,0,0) (a raw
 *  audio frame walks the same position axis as a token), image the 2-D @c (0,row,col) , video the
 *  3-D sampled-frame <tt>(tg · tube_frames,r,c)</tt> . PAD segments ( @c length==0 ) and a zero-width
 *  descriptor write nothing, so uncovered positions stay whatever the caller pre-zeroed.
 *
 *  __grid_size__ @c [segments,1,1] , threads stripe the segment's length; no dynamic shared memory.
 */
static __global__ void fill_coords_kernel_(u32r1_view_t segment_offsets, u32r1_view_t segment_lengths,
                                           modality_view_t segment_modality, image_shape_view_t image_shapes,
                                           video_shape_view_t video_shapes, u32_t tube_frames, i16r2_span_t coords) {
    u32_t const segment = blockIdx.x;
    u32_t const length = segment_lengths[segment];
    if (length == 0u) return;
    u32_t const offset = segment_offsets[segment];
    modality_t const modality = segment_modality[segment];
    for (u32_t k = threadIdx.x; k < length; k += blockDim.x) {
        i16_t coord_t = 0, coord_h = 0, coord_w = 0;
        switch (modality) {
        // Text and audio are both 1-D sequences — a frame walks the same position axis as a token.
        case modality_t::text_k:
        case modality_t::audio_k: coord_t = static_cast<i16_t>(k); break;
        case modality_t::image_k: {
            u32_t const patch_cols = image_shapes[segment, 1];
            if (patch_cols == 0u) continue;
            coord_h = static_cast<i16_t>(k / patch_cols);
            coord_w = static_cast<i16_t>(k % patch_cols);
            break;
        }
        case modality_t::video_k: {
            u32_t const patch_cols = video_shapes[segment, 2];
            u32_t const groups_per_frame = static_cast<u32_t>(video_shapes[segment, 1]) * patch_cols;
            if (groups_per_frame == 0u) continue;
            u32_t const time_group = k / groups_per_frame, planar = k % groups_per_frame;
            coord_t = static_cast<i16_t>(time_group * tube_frames);
            coord_h = static_cast<i16_t>(planar / patch_cols);
            coord_w = static_cast<i16_t>(planar % patch_cols);
            break;
        }
        }
        coords[offset + k, 0] = coord_t;
        coords[offset + k, 1] = coord_h;
        coords[offset + k, 2] = coord_w;
    }
}

expected_t ue::fill_coords(u32r1_view_t segment_offsets, u32r1_view_t segment_lengths, modality_view_t segment_modality,
                           image_shape_view_t image_shapes, video_shape_view_t video_shapes, u32_t tube_frames,
                           i16r2_span_t coords, executor_stream_t& stream) noexcept {
    if (coords.extent(1) != 3)
        return expected_t::fail(status_code_t::unsupported_k, "coordinate table must be [{},3]", coords.extent(0));
    std::size_t const segments = segment_lengths.extent(0);
    if (segment_offsets.extent(0) < segments || segment_modality.extent(0) != segments)
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "offsets ({}), lengths ({}), and modality ({}) must span the segment count",
                                segment_offsets.extent(0), segments, segment_modality.extent(0));
    if ((image_shapes.extent(0) != 0 && image_shapes.extent(1) != 2) ||
        (video_shapes.extent(0) != 0 && video_shapes.extent(1) != 3))
        return expected_t::fail(status_code_t::unsupported_k, "shape descriptors must be image [{},2], video [{},3]",
                                image_shapes.extent(0), video_shapes.extent(0));
    if (segments == 0) return {};
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    dim3 const grid {static_cast<unsigned>(segments), 1u, 1u};
    return launch_kernel(&fill_coords_kernel_, grid, block_shape, stream, segment_offsets, segment_lengths,
                         segment_modality, image_shapes, video_shapes, tube_frames, coords);
}

expected_t ue::pad_choices(multimodal_batch_on_gpu_t& batch, executor_stream_t& stream) noexcept {
    if (batch.segment_choices.empty()) return {};
    if (CUresult result = cuMemsetD16Async(device_address(batch.segment_choices.data()), byte_pad_k,
                                           batch.segment_choices.numel(), native_stream(stream));
        result != CUDA_SUCCESS)
        return cuda_failure(result, "choice padding failed");
    return zero_async(batch.segment_choice_targets.span().flatten<1>(), stream);
}

expected_t ue::clear_optional_columns(multimodal_batch_on_gpu_t& batch, executor_stream_t& stream) noexcept {
    expected_t cleared = zero_async(batch.segment_clique.span(), stream);
    if (cleared) cleared = zero_async(batch.segment_role.span(), stream);
    if (cleared) cleared = zero_async(batch.segment_identity.span(), stream);
    if (cleared) cleared = zero_async(batch.segment_prefix_length.span(), stream);
    if (cleared) cleared = zero_async(batch.segment_side.span(), stream);
    if (cleared) cleared = zero_async(batch.dropped.span(), stream);
    if (cleared) cleared = pad_choices(batch, stream);
    return cleared;
}

void ue::pad_segment(multimodal_batch_on_cpu_t& batch, std::size_t segment, u32_t offset, u32_t clique) noexcept {
    batch.segment_offsets[segment] = offset;
    batch.segment_lengths[segment] = 0u;
    batch.segment_modality[segment] = modality_t::text_k;
    batch.segment_clique[segment] = clique;
    batch.segment_role[segment] = segment_role_t::positive_anchor_k;
    batch.segment_prefix_length[segment] = 0u;
    batch.segment_identity[segment] = {};
    batch.segment_side[segment] = late_interaction_side_t::none_k;
    for (std::size_t choice = 0; choice != batch.segment_choices.extent(1); ++choice) {
        batch.segment_choices[segment, choice] = byte_pad_k;
        batch.segment_choice_targets[segment, choice] = 0.0f;
    }
}

expected_t ue::upload(multimodal_batch_on_cpu_t const& staged, multimodal_batch_on_gpu_t& loaded,
                      executor_stream_t& stream) noexcept {
    expected_t copied;
    auto copy = [&](auto const& from, auto& into) noexcept {
        if (copied)
            copied = copy_host_to_device(from.view().template flatten<1>(), into.span().template flatten<1>(), stream);
    };
    copy(staged.segment_offsets, loaded.segment_offsets);
    copy(staged.segment_lengths, loaded.segment_lengths);
    copy(staged.segment_modality, loaded.segment_modality);
    copy(staged.segment_clique, loaded.segment_clique);
    copy(staged.segment_role, loaded.segment_role);
    copy(staged.segment_prefix_length, loaded.segment_prefix_length);
    copy(staged.segment_identity, loaded.segment_identity);
    copy(staged.segment_side, loaded.segment_side);
    if (staged.segment_choices.extent(1) != 0) {
        copy(staged.segment_choices, loaded.segment_choices);
        copy(staged.segment_choice_targets, loaded.segment_choice_targets);
    }
    copy(staged.tokens, loaded.tokens);
    copy(staged.image_shapes, loaded.image_shapes);
    copy(staged.video_shapes, loaded.video_shapes);
    copy(staged.images, loaded.images);
    copy(staged.videos, loaded.videos);
    copy(staged.audio_samples, loaded.audio_samples);
    if (copied) copied = zero_async(loaded.dropped.span(), stream);
    return copied;
}

/** One member's batch, the gather kernels' read view of a peer. Holds every per-segment descriptor
 *  and every modality's content as @b [cells,scalars] rows, so a routed segment's media survives
 *  the cross-GPU shuffle, not just its tokens. Positions index the flat @c tokens run. A modality
 *  absent from the batch leaves its view empty. */
struct batch_source_t_ {
    tokens_view_t tokens {};
    u32r1_view_t segment_offsets {}, segment_lengths {}, segment_clique {};
    modality_view_t segment_modality {};
    nk::tensor_view<segment_role_t, 1> segment_role {};
    u32r1_view_t segment_prefix_length {};
    nk::tensor_view<segment_identity_t, 1> segment_identity {};
    nk::tensor_view<late_interaction_side_t, 1> segment_side {};
    nk::tensor_view<u16_t, 2> image_shapes {}, video_shapes {};
    nk::tensor_view<pixel_t, 2> images {}, videos {};
    f32r2_view_t audio_samples {};
    nk::tensor_view<token_id_t, 2> segment_choices {};
    f32r2_view_t segment_choice_targets {};
};

/** This member's mixed batch, the gather kernel's scatter target. Mirrors the routed descriptors
 *  and content from @ref batch_source_t_ ; a modality absent here leaves its span empty and its
 *  copy is skipped. */
struct batch_dest_t_ {
    tokens_span_t tokens {};
    modality_span_t segment_modality {};
    nk::tensor_span<segment_role_t, 1> segment_role {};
    u32r1_span_t segment_prefix_length {};
    nk::tensor_span<segment_identity_t, 1> segment_identity {};
    nk::tensor_span<late_interaction_side_t, 1> segment_side {};
    nk::tensor_span<u16_t, 2> image_shapes {}, video_shapes {};
    nk::tensor_span<pixel_t, 2> images {}, videos {};
    f32r2_span_t audio_samples {};
    nk::tensor_span<token_id_t, 2> segment_choices {};
    f32r2_span_t segment_choice_targets {};
};

/** The sentinel the mixer's routing scratch holds for a mixed PAD segment that has no world
 *  source — a dropped clique's segments and the unclaimed tail both read as this. */
static constexpr u32_t mixed_source_absent_k = ~u32_t {0};

/** The cursor a run of @p columns of @p modality starts at: a media item at its next half or whole
 *  row, as @ref media_cells places it, and text jumped to the next row when it would otherwise
 *  cross a row boundary, so a segment never spans two rows. */
[[nodiscard]] static __device__ u32_t row_aligned_cursor_(u32_t cursor, u32_t columns, modality_t modality,
                                                          u32_t columns_per_row) noexcept {
    u32_t const cells = media_cells(modality, columns_per_row);
    if (cells != 0u) return round_up_to_multiple(cursor, cells);
    u32_t const room_in_row = columns_per_row - cursor % columns_per_row;
    return columns > room_in_row ? cursor + room_in_row : cursor;
}

/** Place a text of @p columns in the first of the @p opened rows of @p room that holds it, or in a
 *  new one, and answer its position from the first text row. A warp reads the rows as
 *  @ref first_row_with_room does, 32 per step; lane @c l alone keeps rows @c l+32k . */
static __device__ u32_t place_text_(u32r1_span_t room, u32_t& opened, u32_t columns, u32_t columns_per_row) noexcept {
    u32_t const lane = threadIdx.x % warp_size_k;
    u32_t row = opened;
    for (u32_t base = 0; base < opened && row == opened; base += warp_size_k) {
        bool const holds = base + lane < opened && room[base + lane] >= columns;
        if (u32_t const matches = __ballot_sync(0xFFFFFFFFu, holds); matches != 0u)
            row = base + cuda_warp_t::first(matches);
    }
    u32_t const owner = row % warp_size_k;
    u32_t left = 0;
    if (lane == owner) left = (row == opened ? columns_per_row : room[row]) - columns, room[row] = left;
    if (row == opened) ++opened;
    return (row + 1u) * columns_per_row - __shfl_sync(0xFFFFFFFFu, left, owner) - columns;
}

/** Every member's addresses, passed by value as a kernel argument — @ref max_gpus_per_host_k
 *  bounds the table, so no device-resident copy and no staging exist. Kernels take it as
 *  @c __grid_constant__ and copy the entry they read, so no callee sees a param-space address. */
struct batch_sources_t_ {
    batch_source_t_ entries[max_gpus_per_host_k] {};
    u32_t count = 0;

    // Inlined, since cicc -O1 hands a callee this parameter's address without cvta.param
    [[nodiscard]] __device__ __forceinline__ batch_source_t_ const& operator[](u32_t gpu) const noexcept {
        return entries[gpu];
    }
};

/** Every world GPU's loaded batch by its index: views of the members' own batches, or of the blocks
 *  they packed for the exchange. */
template <typename sources_type_>
concept a_batch_source_table = requires(sources_type_ const& sources, u32_t gpu) {
    { sources.count } -> std::convertible_to<u32_t>;
    { sources[gpu] } -> std::convertible_to<batch_source_t_>;
};

/** The end of the run of @p clique that starts at @p from , whose empty segments end nothing: a
 *  warp tests 32 segments per step and every lane returns the same end. */
[[nodiscard]] static __device__ u32_t find_run_end_(batch_source_t_ const& peer, u32_t clique, u32_t from,
                                                    u32_t end) noexcept {
    u32_t const lane = threadIdx.x % warp_size_k;
    for (u32_t base = from; base < end; base += warp_size_k) {
        u32_t const segment = base + lane;
        u32_t const matches = __ballot_sync(0xFFFFFFFFu, segment < end && peer.segment_clique[segment] != clique);
        if (matches != 0u) return base + cuda_warp_t::first(matches);
    }
    return end;
}

/** How a mix numbers its segments: clique by clique, as another mix reads them, or by ascending
 *  offset, as attention does. */
enum class segment_order_t_ : u8_t { by_clique_k, by_offset_k };

/** What a mix dropped: segments, the cliques they formed, and the cells those
 *  cliques would take. */
struct routing_drops_t_ {
    u32_t segments = 0, cliques = 0, cells = 0;
};

/**
 *  @brief Every source clique's cells, its media at their row-aligned cells and its texts at their
 *      length, and its first segment, from one pass over each source's segments.
 *
 *  __grid_size__ @c [sources,1,1] ; CTA @c g reads source @c g ; no dynamic shared memory.
 */
template <a_batch_source_table sources_type_>
static __global__ void batch_clique_cells_kernel_(__grid_constant__ sources_type_ const sources,
                                                  u32r2_span_t clique_cells, u32r2_span_t clique_first,
                                                  u32_t segments_per_gpu, u32_t columns_per_row) {
    u32_t const gpu = blockIdx.x;
    if (gpu >= sources.count) return;
    batch_source_t_ const peer = sources[gpu];
    for (u32_t clique = threadIdx.x; clique < clique_cells.extent(1); clique += blockDim.x)
        clique_cells[gpu, clique] = 0u, clique_first[gpu, clique] = segments_per_gpu;
    __syncthreads();
    for (u32_t segment = threadIdx.x; segment < segments_per_gpu; segment += blockDim.x) {
        u32_t const length = peer.segment_lengths[segment], clique = peer.segment_clique[segment];
        if (length == 0u || clique >= clique_cells.extent(1)) continue;
        u32_t const media = media_cells(peer.segment_modality[segment], columns_per_row);
        cuda::atomic_ref<u32_t, cuda::thread_scope_device> {clique_cells[gpu, clique]}.fetch_add(
            media != 0u ? media : length, cuda::std::memory_order_relaxed);
        cuda::atomic_ref<u32_t, cuda::thread_scope_device> {clique_first[gpu, clique]}.fetch_min(
            segment, cuda::std::memory_order_relaxed);
    }
}

/**
 *  @brief Write the mixed batch's geometry: one warp walks the destinations serially, as the repack
 *      cursor is a strict scan, and searches each source clique's run 32 segments at a time.
 *
 *  It derives each destination's world source through the shared @ref epoch_permutation (read
 *  gather-wise: a destination looks up its source, equivalent to scattering by the inverse
 *  permutation, and identical on every GPU so routing needs no exchange), records every mixed
 *  segment's world source into @p mixed_sources for the gather pass, and lets no segment cross a
 *  row. The routing granularity is the segment when @p max_cliques_per_gpu is zero and the
 *  @b clique otherwise, over a world axis of every source's cliques, of whose cells every
 *  destination takes an even share from @p clique_cells : a source clique's live segments (the run
 *  tagged with its index and starting at its @p clique_first ) land together, clips on the first
 *  rows, stills on the next, so no still strands a clip's row, its texts in a trailing band, each
 *  in the first row with room, and @p mixed_cliques renumbers the landed cliques densely in walk
 *  order. @p order numbers the segments: by offset, the texts of a clique may stand apart. A clique
 *  that would overflow the destination rectangle or the segment table is dropped @b whole — never
 *  split — so a surviving clique is always intact. Answers what found no room, every lane alike.
 *
 *  @p text_rows holds, per row the texts opened, its free cells, their trial copy, and the next
 *  segment its texts number.
 *
 *  Empty @p mixed_offsets and @p mixed_cliques route a destination for its lengths and sources
 *  alone, the way @ref batch_world_geometry_kernel_ derives every other GPU's mix, which lands
 *  nowhere and reports no drop.
 */
template <a_batch_source_table sources_type_>
static __device__ __forceinline__ routing_drops_t_ route_destination_( //
    sources_type_ const& sources, u32r2_view_t clique_cells, u32r2_view_t clique_first, u32r1_span_t mixed_offsets,
    u32r1_span_t mixed_lengths, u32r1_span_t mixed_sources, u32r1_span_t mixed_cliques, u32r2_span_t text_rows,
    segment_order_t_ order, u32_t member_index, data_step_t data_step, u64_t seed, u32_t segments_per_gpu,
    u32_t rows_per_gpu, u32_t columns_per_row, u32_t max_cliques_per_gpu) noexcept {
    bool const lands = !mixed_offsets.empty();
    bool const leader = threadIdx.x % warp_size_k == 0u; // every lane walks the same cursor, one stores it
    u32_t const capacity = rows_per_gpu * columns_per_row;
    u32_t cursor = 0;
    routing_drops_t_ dropped;

    if (max_cliques_per_gpu == 0u) {
        // Per-segment routing — the masked pipeline's degenerate case: one segment per clique, the
        // world axis is the segment axis, and every destination claims exactly one source.
        std::size_t const world_segments = static_cast<std::size_t>(segments_per_gpu) * sources.count;
        for (u32_t segment = 0; segment != segments_per_gpu; ++segment) {
            std::size_t const destination = static_cast<std::size_t>(member_index) * segments_per_gpu + segment;
            std::size_t const source = epoch_permutation(seed, data_step, destination, world_segments);
            batch_source_t_ const peer = sources[static_cast<u32_t>(source / segments_per_gpu)];
            u32_t columns = peer.segment_lengths[source % segments_per_gpu];
            cursor = row_aligned_cursor_(cursor, columns, peer.segment_modality[source % segments_per_gpu],
                                         columns_per_row);
            if (!lands && cursor + columns > capacity) columns = 0; // the world pass drops silently
            if (cursor + columns > capacity)
                ++dropped.segments, ++dropped.cliques, dropped.cells += columns, columns = 0;
            if (leader) {
                if (lands) mixed_offsets[segment] = cursor;
                mixed_lengths[segment] = columns;
                mixed_sources[segment] = static_cast<u32_t>(source);
            }
            cursor += columns;
        }
        if (lands && leader) mixed_offsets[segments_per_gpu] = cursor;
        return dropped;
    }

    // Clique-cohesive routing: the destination walks its clique budget, each drawing one world
    // clique; the source clique's live segments are the contiguous run tagged with its index in the
    // peer's clique column. Texts land in a trailing band after the media, so no caption or text
    // pair strands a row between media items. The walk runs twice with the same decisions: the
    // first sizes the leading band and counts each text row's segments, the second writes both.
    // Each destination takes an even share of the world's cells, so empty cliques and whole-row
    // media move no window.
    u64_t total_cells = 0;
    for (u32_t gpu = 0; gpu != sources.count; ++gpu) {
        u64_t lane_cells = 0;
        for (u32_t clique = threadIdx.x % warp_size_k; clique < max_cliques_per_gpu; clique += warp_size_k)
            lane_cells += clique_cells[gpu, clique];
        for (u32_t offset = warp_size_k / 2u; offset != 0u; offset /= 2u)
            lane_cells += __shfl_xor_sync(0xFFFFFFFFu, lane_cells, offset);
        total_cells += lane_cells;
    }
    std::size_t const world_cliques = std::size_t {max_cliques_per_gpu} * sources.count;
    u64_t const window_begin = total_cells * member_index / sources.count;
    u64_t const window_end = total_cells * (member_index + 1u) / sources.count;
    u32_t const lane = threadIdx.x % warp_size_k;
    u32r1_span_t const room = text_rows[0, nk::slice], trial_room = text_rows[1, nk::slice];
    u32r1_span_t const row_segments = text_rows[2, nk::slice];
    for (u32_t row = lane; row < row_segments.extent(0); row += warp_size_k) row_segments[row] = 0u;
    struct media_band_t {
        u32_t cursor = 0, segments = 0;
    };
    media_band_t clips, stills;
    u32_t stills_begin = 0, stills_first = 0, landed_segments = 0, opened_rows = 0, trail_begin = 0;
    auto const media_rows = [&](u32_t clips_end, u32_t stills_end) noexcept {
        return divide_round_up(clips_end, columns_per_row) + divide_round_up(stills_end, columns_per_row);
    };
    auto const walk = [&](u32_t pass) {
        bool const writes = pass == 1u;
        u32_t landed_cliques = 0;
        u64_t walked_cells = 0;
        clips = stills = {}, landed_segments = opened_rows = 0;
        for (std::size_t world_rank = 0; world_rank != world_cliques && walked_cells < window_end; ++world_rank) {
            std::size_t const source_clique_world = epoch_permutation(seed, data_step, world_rank, world_cliques);
            u32_t const source_gpu = static_cast<u32_t>(source_clique_world / max_cliques_per_gpu);
            u32_t const source_clique = static_cast<u32_t>(source_clique_world % max_cliques_per_gpu);
            batch_source_t_ const peer = sources[source_gpu];
            u32_t const source_gpu_base = source_gpu * segments_per_gpu;
            u32_t const cells = clique_cells[source_gpu, source_clique];
            u64_t const clique_begin = walked_cells;
            walked_cells += cells;
            if (clique_begin < window_begin || cells == 0u) continue;

            u32_t const run_begin = clique_first[source_gpu, source_clique];
            u32_t const run_end = find_run_end_(peer, source_clique, run_begin, segments_per_gpu);

            // Trial placement first, then commit — a clique that cannot land whole lands
            // not at all.
            u32_t clips_trial = clips.cursor, stills_trial = stills.cursor;
            u32_t opened_trial = opened_rows, segments_trial = landed_segments;
            for (u32_t row = lane; row < opened_rows; row += warp_size_k) trial_room[row] = room[row];
            bool fits = true;
            for (u32_t segment = run_begin; segment != run_end && fits; ++segment) {
                u32_t const columns = peer.segment_lengths[segment];
                if (columns == 0u) continue;
                modality_t const modality = peer.segment_modality[segment];
                if (modality == modality_t::text_k) place_text_(trial_room, opened_trial, columns, columns_per_row);
                else {
                    u32_t& cursor = modality == modality_t::video_k ? clips_trial : stills_trial;
                    cursor = row_aligned_cursor_(cursor, columns, modality, columns_per_row) + columns;
                }
                fits = ++segments_trial <= segments_per_gpu &&
                       media_rows(clips_trial, stills_trial) + opened_trial <= rows_per_gpu;
            }
            if (!fits && writes && lands) {
                ++dropped.cliques, dropped.cells += cells;
                for (u32_t segment = run_begin; segment != run_end; ++segment)
                    dropped.segments += peer.segment_lengths[segment] != 0u;
            }
            if (!fits) continue;
            for (u32_t segment = run_begin; segment != run_end; ++segment) {
                u32_t const columns = peer.segment_lengths[segment];
                if (columns == 0u) continue;
                modality_t const modality = peer.segment_modality[segment];
                u32_t offset = 0, ordinal = 0;
                if (modality == modality_t::text_k) {
                    u32_t const position = place_text_(room, opened_rows, columns, columns_per_row);
                    u32_t const row = position / columns_per_row, owner = row % warp_size_k;
                    ordinal = __shfl_sync(0xFFFFFFFFu, lane == owner ? row_segments[row]++ : 0u, owner);
                    offset = trail_begin + position;
                }
                else {
                    bool const clip = modality == modality_t::video_k;
                    media_band_t& band = clip ? clips : stills;
                    u32_t const position = row_aligned_cursor_(band.cursor, columns, modality, columns_per_row);
                    offset = (clip ? 0u : stills_begin) + position;
                    ordinal = (clip ? 0u : stills_first) + band.segments++;
                    band.cursor = position + columns;
                }
                u32_t const destination = order == segment_order_t_::by_offset_k ? ordinal : landed_segments;
                ++landed_segments;
                if (!writes || !leader) continue;
                if (lands) mixed_offsets[destination] = offset, mixed_cliques[destination] = landed_cliques;
                mixed_lengths[destination] = columns;
                mixed_sources[destination] = source_gpu_base + segment;
            }
            ++landed_cliques;
        }
    };
    walk(0u);
    stills_begin = media_rows(clips.cursor, 0u) * columns_per_row, stills_first = clips.segments;
    trail_begin = media_rows(clips.cursor, stills.cursor) * columns_per_row;
    // A row's texts number after the media and every earlier row's.
    for (u32_t row = 0, first = clips.segments + stills.segments; row != opened_rows; ++row) {
        u32_t const owner = row % warp_size_k;
        u32_t const count = __shfl_sync(0xFFFFFFFFu, lane == owner ? row_segments[row] : 0u, owner);
        if (lane == owner) row_segments[row] = first;
        first += count;
    }
    walk(1u);
    u32_t end = stills.segments != 0u ? stills_begin + stills.cursor : clips.cursor;
    if (opened_rows != 0u) {
        u32_t const last = opened_rows - 1u, owner = last % warp_size_k;
        end = trail_begin + opened_rows * columns_per_row -
              __shfl_sync(0xFFFFFFFFu, lane == owner ? room[last] : 0u, owner);
    }
    if (!leader) return dropped;
    // The unclaimed tail is PAD: zero length, no source, and the
    // one-past-the-last-clique `end` sentinel.
    for (u32_t segment = landed_segments; segment != segments_per_gpu; ++segment) {
        if (lands) mixed_offsets[segment] = end, mixed_cliques[segment] = max_cliques_per_gpu;
        mixed_lengths[segment] = 0u;
        mixed_sources[segment] = mixed_source_absent_k;
    }
    if (lands) mixed_offsets[segments_per_gpu] = end;
    return dropped;
}

/**
 *  @brief Write the mixed batch's geometry through @ref route_destination_ for world GPU
 *      @p member_index , and the member's loaded drops plus the routing's own into
 *      @p mixed_dropped .
 *
 *  __grid_size__ @c [1,1,1] of one warp; no dynamic shared memory.
 */
template <a_batch_source_table sources_type_>
static __global__ void batch_geometry_kernel_(__grid_constant__ sources_type_ const sources, u32r2_view_t clique_cells,
                                              u32r2_view_t clique_first, u32r1_span_t mixed_offsets,
                                              u32r1_span_t mixed_lengths, u32r1_span_t mixed_sources,
                                              u32r1_span_t mixed_cliques, u32r2_span_t text_rows,
                                              segment_order_t_ order, u32r1_view_t loaded_dropped,
                                              u32r1_span_t mixed_dropped, u32_t member_index, data_step_t data_step,
                                              u64_t seed, u32_t segments_per_gpu, u32_t rows_per_gpu,
                                              u32_t columns_per_row, u32_t max_cliques_per_gpu) {
    if (blockIdx.x != 0u) return;
    routing_drops_t_ const dropped = route_destination_(
        sources, clique_cells, clique_first, mixed_offsets, mixed_lengths, mixed_sources, mixed_cliques, text_rows,
        order, member_index, data_step, seed, segments_per_gpu, rows_per_gpu, columns_per_row, max_cliques_per_gpu);
    if (threadIdx.x != 0u) return;
    mixed_dropped[0] = loaded_dropped[0] + dropped.segments;
    mixed_dropped[1] = loaded_dropped[1] + dropped.cliques;
    mixed_dropped[2] = loaded_dropped[2] + dropped.cells;
}

/**
 *  @brief Derive every world GPU's mixed lengths and world sources, both
 *      @b [world_gpus,segments_per_gpu] , since every GPU routes from the same loaded batches
 *      through the same keyed bijection.
 *
 *  __grid_size__ @c [world_gpus,1,1] of one warp each; CTA @c g routes world GPU @c g ; no
 *  dynamic shared memory.
 */
template <a_batch_source_table sources_type_>
static __global__ void batch_world_geometry_kernel_(__grid_constant__ sources_type_ const sources,
                                                    u32r2_view_t clique_cells, u32r2_view_t clique_first,
                                                    u32r2_span_t world_lengths, u32r2_span_t world_sources,
                                                    nk::tensor_span<u32_t, 3> text_rows, data_step_t data_step,
                                                    u64_t seed, u32_t segments_per_gpu, u32_t rows_per_gpu,
                                                    u32_t columns_per_row, u32_t max_cliques_per_gpu) {
    u32_t const gpu = blockIdx.x;
    if (gpu >= sources.count) return;
    route_destination_(sources, clique_cells, clique_first, u32r1_span_t {}, world_lengths[gpu, nk::slice],
                       world_sources[gpu, nk::slice], u32r1_span_t {}, text_rows[gpu, nk::slice],
                       segment_order_t_::by_offset_k, gpu, data_step, seed, segments_per_gpu, rows_per_gpu,
                       columns_per_row, max_cliques_per_gpu);
}

/**
 *  @brief Gather one routed segment: CTA @c s reads route @c s 's world source from the geometry
 *      pass's @p mixed_sources table (with variable-degree cliques a destination's source is not
 *      derivable per segment).
 *
 *  It copies the peer's per-segment descriptors ( @ref batch_source_t_::segment_modality , the
 *  role, prefix, identity and side, the choice and target rows, and the image / video @c *_shapes
 *  rows — thread 0, so the mixed batch is fully typed) and then, dispatching on the segment's
 *  modality, copies its content ( @c tokens , or the @c [begin,begin+columns) rows of patch, tube
 *  or frame cells) from the peer's loaded batch into this member's mixed batch, threads striding
 *  the run. A sourceless PAD (a dropped clique or the unclaimed tail) is a @c text_k positive
 *  anchor outside late interaction that makes no choice and holds nothing, and every PAD names
 *  nothing. The destination geometry is what @ref batch_geometry_kernel_ wrote.
 *
 *  __grid_size__ @c [segments_per_gpu,1,1] , threads stripe the content run; no
 *  dynamic shared memory.
 */
template <a_batch_source_table sources_type_>
static __global__ void batch_gather_kernel_(__grid_constant__ sources_type_ const sources, batch_dest_t_ dest,
                                            u32r1_view_t mixed_offsets, u32r1_view_t mixed_lengths,
                                            u32r1_view_t mixed_sources, u32_t segments_per_gpu) {
    u32_t const segment = blockIdx.x;
    u32_t const source = mixed_sources[segment];
    if (source == mixed_source_absent_k) {
        if (threadIdx.x != 0u) return;
        if (!dest.segment_modality.empty()) dest.segment_modality[segment] = modality_t::text_k;
        if (!dest.segment_role.empty()) dest.segment_role[segment] = segment_role_t::positive_anchor_k;
        if (!dest.segment_prefix_length.empty()) dest.segment_prefix_length[segment] = 0u;
        if (!dest.segment_identity.empty()) dest.segment_identity[segment] = {};
        if (!dest.segment_side.empty()) dest.segment_side[segment] = late_interaction_side_t::none_k;
        for (std::size_t choice = 0; choice != dest.segment_choices.extent(1); ++choice) {
            dest.segment_choices[segment, choice] = byte_pad_k;
            dest.segment_choice_targets[segment, choice] = 0.0f;
        }
        return;
    }
    batch_source_t_ const peer = sources[source / segments_per_gpu];
    u32_t const source_segment = source % segments_per_gpu;

    // Descriptors travel for every routed segment, PAD included, so the mixed batch
    // stays fully typed.
    if (threadIdx.x == 0u) {
        if (!dest.segment_modality.empty() && !peer.segment_modality.empty())
            dest.segment_modality[segment] = peer.segment_modality[source_segment];
        if (!dest.segment_role.empty() && !peer.segment_role.empty())
            dest.segment_role[segment] = peer.segment_role[source_segment];
        if (!dest.segment_prefix_length.empty() && !peer.segment_prefix_length.empty())
            dest.segment_prefix_length[segment] = peer.segment_prefix_length[source_segment];
        if (!dest.segment_identity.empty() && !peer.segment_identity.empty())
            dest.segment_identity[segment] = mixed_lengths[segment] != 0u ? peer.segment_identity[source_segment]
                                                                          : segment_identity_t {};
        if (!dest.segment_side.empty() && !peer.segment_side.empty())
            dest.segment_side[segment] = peer.segment_side[source_segment];
        if (!dest.image_shapes.empty() && !peer.image_shapes.empty())
            for (u32_t i = 0; i != 2u; ++i) dest.image_shapes[segment, i] = peer.image_shapes[source_segment, i];
        if (!dest.video_shapes.empty() && !peer.video_shapes.empty())
            for (u32_t i = 0; i != 3u; ++i) dest.video_shapes[segment, i] = peer.video_shapes[source_segment, i];
        for (std::size_t choice = 0; choice != dest.segment_choices.extent(1); ++choice) {
            dest.segment_choices[segment, choice] = peer.segment_choices[source_segment, choice];
            dest.segment_choice_targets[segment, choice] = peer.segment_choice_targets[source_segment, choice];
        }
    }

    u32_t const columns = mixed_lengths[segment];
    if (columns == 0u) return;
    std::size_t const source_begin = peer.segment_offsets[source_segment];
    std::size_t const destination_begin = mixed_offsets[segment];
    auto const copy_cells = [&](auto const& from, auto const& to) noexcept {
        if (from.empty() || to.empty()) return;
        auto const source_run = from[nk::range(source_begin, source_begin + columns), nk::slice].template flatten<1>();
        auto const destination_run =
            to[nk::range(destination_begin, destination_begin + columns), nk::slice].template flatten<1>();
        for (std::size_t i = threadIdx.x; i < source_run.extent(0); i += blockDim.x) destination_run[i] = source_run[i];
    };
    modality_t const modality = !peer.segment_modality.empty() ? peer.segment_modality[source_segment]
                                                               : modality_t::text_k;
    switch (modality) {
    case modality_t::text_k:
        for (u32_t column = threadIdx.x; column < columns; column += blockDim.x)
            dest.tokens[destination_begin + column] = peer.tokens[source_begin + column];
        break;
    case modality_t::image_k: copy_cells(peer.images, dest.images); break;
    case modality_t::video_k: copy_cells(peer.videos, dest.videos); break;
    case modality_t::audio_k: copy_cells(peer.audio_samples, dest.audio_samples); break;
    }
}

/**
 *  @brief The identity and modality of every world GPU's mixed segment, read from its source batch
 *      once the world pass completed @p world_sources ; a PAD or sourceless segment reads as a
 *      text segment that names nothing.
 *
 *  __grid_size__ @c [world_gpus,1,1] , threads stripe the segments; no dynamic shared memory.
 */
template <a_batch_source_table sources_type_>
static __global__ void batch_world_identities_kernel_(__grid_constant__ sources_type_ const sources,
                                                      u32r2_view_t world_lengths, u32r2_view_t world_sources,
                                                      nk::tensor_span<segment_identity_t, 2> world_identities,
                                                      nk::tensor_span<modality_t, 2> world_modalities,
                                                      u32_t segments_per_gpu) {
    u32_t const gpu = blockIdx.x;
    if (gpu >= sources.count) return;
    for (u32_t segment = threadIdx.x; segment < segments_per_gpu; segment += blockDim.x) {
        u32_t const source = world_sources[gpu, segment];
        segment_identity_t identity;
        modality_t modality = modality_t::text_k;
        if (source != mixed_source_absent_k && world_lengths[gpu, segment] != 0u) {
            batch_source_t_ const peer = sources[source / segments_per_gpu];
            if (!peer.segment_identity.empty()) identity = peer.segment_identity[source % segments_per_gpu];
            if (!peer.segment_modality.empty()) modality = peer.segment_modality[source % segments_per_gpu];
        }
        world_identities[gpu, segment] = identity;
        world_modalities[gpu, segment] = modality;
    }
}

/** The sixteen batch tensors, in their fixed block-serialization order — the index into a
 *  @ref batch_block_layout_t_ . A fixed family, so it is an enum, not a run of constants;
 *  every GPU shares one shape, so the order (and thus every landing's byte layout) is
 *  identical across multimem_domains. */
enum batch_block_tensor_t_ : u32_t {
    block_segment_offsets_k = 0,
    block_segment_lengths_k = 1,
    block_segment_modality_k = 2,
    block_segment_clique_k = 3,
    block_segment_role_k = 4,
    block_segment_prefix_length_k = 5,
    block_segment_identity_k = 6,
    block_segment_side_k = 7,
    block_tokens_k = 8,
    block_image_shapes_k = 9,
    block_video_shapes_k = 10,
    block_images_k = 11,
    block_videos_k = 12,
    block_audio_samples_k = 13,
    block_segment_choices_k = 14,
    block_segment_choice_targets_k = 15,
};

/** How many tensors one exchanged block serializes — the extent of @ref batch_block_tensor_t_ . */
static constexpr u32_t block_tensor_count_k = block_segment_choice_targets_k + 1u;

/**
 *  @brief The serialization map of one @ref multimodal_batch_on_gpu_t inside an exchanged block: a
 *      cache-line-aligned byte offset and a byte count per tensor, packed back to back in
 *      @ref batch_block_tensor_t_ order.
 *
 *  A dead modality (its content tensor unallocated) still gets an offset but a zero byte count, so
 *  it contributes nothing and its offset is never dereferenced. @ref total_bytes is the whole block
 *  — the @c block_scalars an @c infiniband_all_gather<b8_t> is wired with.
 */
struct batch_block_layout_t_ {

    /** Each tensor's cache-line-aligned byte offset from the block base. */
    std::size_t offsets[block_tensor_count_k] {};

    /** Each tensor's serialized byte count; zero for a dead modality's content tensor. */
    std::size_t byte_counts[block_tensor_count_k] {};

    /** The whole block's cache-line-rounded size. */
    std::size_t block_bytes = 0;

    /** This tensor's byte offset from the block base. */
    [[nodiscard]] constexpr std::size_t offset(batch_block_tensor_t_ tensor) const noexcept { return offsets[tensor]; }

    /** This tensor's serialized byte count — zero when its modality is out of the composition. */
    [[nodiscard]] constexpr std::size_t byte_count(batch_block_tensor_t_ tensor) const noexcept {
        return byte_counts[tensor];
    }

    /** The whole block's size — every landing and send block spans exactly this. */
    [[nodiscard]] constexpr std::size_t total_bytes() const noexcept { return block_bytes; }
};

/** Compute the layout @p shape implies — pure shape math, so every GPU on every multimem_domain
 *  derives the identical map with no exchanged descriptor, and the mixer re-derives it on demand
 *  instead of storing it. */
[[nodiscard]] static constexpr batch_block_layout_t_ batch_block_layout_(
    multimodal_batch_shape_t const& shape) noexcept {
    batch_block_layout_t_ layout;
    std::size_t const segments = shape.max_segments_per_gpu;
    std::size_t const cells = static_cast<std::size_t>(shape.max_rows_per_gpu) * shape.max_columns_per_row;
    layout.byte_counts[block_segment_offsets_k] = (segments + 1u) * sizeof(u32_t);
    layout.byte_counts[block_segment_lengths_k] = segments * sizeof(u32_t);
    layout.byte_counts[block_segment_modality_k] = segments * sizeof(modality_t);
    // The clique column rides the block even when cliques are off (the layout is fixed shape math)
    // — those bytes are dead on the masked path and small: one u32 per segment.
    layout.byte_counts[block_segment_clique_k] = segments * sizeof(u32_t);
    layout.byte_counts[block_segment_role_k] = segments * sizeof(segment_role_t);
    layout.byte_counts[block_segment_prefix_length_k] = segments * sizeof(u32_t);
    layout.byte_counts[block_segment_identity_k] = segments * sizeof(segment_identity_t);
    layout.byte_counts[block_segment_side_k] = segments * sizeof(late_interaction_side_t);
    layout.byte_counts[block_tokens_k] = cells * sizeof(token_id_t);
    layout.byte_counts[block_image_shapes_k] = segments * 2u * sizeof(u16_t);
    layout.byte_counts[block_video_shapes_k] = segments * 3u * sizeof(u16_t);
    layout.byte_counts[block_images_k] = shape.contains(modality_t::image_k)
                                             ? cells * patch_scalars(shape.image.patch_side, shape.image.channels) *
                                                   sizeof(pixel_t)
                                             : 0u;
    layout.byte_counts[block_videos_k] =
        shape.contains(modality_t::video_k)
            ? cells * tube_scalars(shape.video.tube_frames, shape.video.patch_side, shape.video.channels) *
                  sizeof(pixel_t)
            : 0u;
    layout.byte_counts[block_audio_samples_k] = shape.contains(modality_t::audio_k)
                                                    ? cells * shape.audio.chunk_samples * sizeof(f32_t)
                                                    : 0u;
    std::size_t const choices = segments * shape.max_choices_per_segment;
    layout.byte_counts[block_segment_choices_k] = choices * sizeof(token_id_t);
    layout.byte_counts[block_segment_choice_targets_k] = choices * sizeof(f32_t);
    std::size_t running = 0;
    for (u32_t tensor = 0; tensor != block_tensor_count_k; ++tensor) {
        layout.offsets[tensor] = round_up_to_multiple(running, cache_line_bytes_k);
        running = layout.offsets[tensor] + layout.byte_counts[tensor];
    }
    layout.block_bytes = round_up_to_multiple(running, cache_line_bytes_k);
    return layout;
}

/** Build the read view of a member's own loaded batch, a direct NVLink peer read for a source GPU
 *  on this multimem_domain. A modality absent from the batch leaves an empty view, exactly as the
 *  gather kernels expect. */
static batch_source_t_ source_from_loaded_(multimodal_batch_on_gpu_t const& loaded) noexcept {
    std::size_t const cells = loaded.tokens.numel();
    batch_source_t_ source;
    source.tokens = loaded.tokens.flatten<1>();
    source.segment_offsets = loaded.segment_offsets.view();
    source.segment_lengths = loaded.segment_lengths.view();
    source.segment_modality = loaded.segment_modality.view();
    source.segment_clique = loaded.segment_clique.view();
    source.segment_role = loaded.segment_role.view();
    source.segment_prefix_length = loaded.segment_prefix_length.view();
    source.segment_identity = loaded.segment_identity.view();
    source.segment_side = loaded.segment_side.view();
    source.image_shapes = loaded.image_shapes.view();
    source.video_shapes = loaded.video_shapes.view();
    source.images = as_rows(loaded.images, cells);
    source.videos = as_rows(loaded.videos, cells);
    source.audio_samples = as_rows(loaded.audio_samples, cells);
    source.segment_choices = loaded.segment_choices.view();
    source.segment_choice_targets = loaded.segment_choice_targets.view();
    return source;
}

/** Build the scatter target of a mixed batch; an absent modality leaves an empty span. */
static batch_dest_t_ dest_from_mixed_(multimodal_batch_on_gpu_t& mixed) noexcept {
    std::size_t const cells = mixed.tokens.numel();
    batch_dest_t_ dest;
    dest.tokens = mixed.tokens.flatten<1>();
    dest.segment_modality = mixed.segment_modality.span();
    dest.segment_role = mixed.segment_role.span();
    dest.segment_prefix_length = mixed.segment_prefix_length.span();
    dest.segment_identity = mixed.segment_identity.span();
    dest.segment_side = mixed.segment_side.span();
    dest.image_shapes = mixed.image_shapes.span();
    dest.video_shapes = mixed.video_shapes.span();
    dest.images = as_rows(mixed.images, cells);
    dest.videos = as_rows(mixed.videos, cells);
    dest.audio_samples = as_rows(mixed.audio_samples, cells);
    dest.segment_choices = mixed.segment_choices.span();
    dest.segment_choice_targets = mixed.segment_choice_targets.span();
    return dest;
}

/** Every world GPU's packed batch in the multimem_domain's symmetric windows: world GPU @c domain ·
 *  members+member is block @c domain of that member's window. Resolved arithmetically in-kernel, so
 *  no table bounds the world; a dead modality's zero-byte region reads as null, exactly as the
 *  gather kernels expect. */
struct batch_windows_t_ {
    b8_t const* first_window = nullptr; // device-boundary
    std::size_t member_stride = 0;
    batch_block_layout_t_ layout {};
    u32_t members = 0;
    u32_t count = 0;

    template <typename value_type_>
    [[nodiscard]] __device__ nk::tensor_view<value_type_, 1> region_(b8_t const* block,
                                                                     batch_block_tensor_t_ tensor) const noexcept {
        std::size_t const bytes = layout.byte_counts[tensor];
        if (bytes == 0u) return {};
        return nk::as_values<value_type_>(bytes_view_t {block + layout.offsets[tensor], bytes});
    }

    [[nodiscard]] __device__ batch_source_t_ operator[](u32_t gpu) const noexcept {
        b8_t const* block = first_window + (gpu % members) * member_stride + (gpu / members) * layout.block_bytes;
        batch_source_t_ source;
        source.segment_offsets = region_<u32_t>(block, block_segment_offsets_k);
        source.segment_lengths = region_<u32_t>(block, block_segment_lengths_k);
        source.segment_modality = region_<modality_t>(block, block_segment_modality_k);
        source.segment_clique = region_<u32_t>(block, block_segment_clique_k);
        source.segment_role = region_<segment_role_t>(block, block_segment_role_k);
        source.segment_prefix_length = region_<u32_t>(block, block_segment_prefix_length_k);
        source.segment_identity = region_<segment_identity_t>(block, block_segment_identity_k);
        source.segment_side = region_<late_interaction_side_t>(block, block_segment_side_k);
        source.tokens = region_<token_id_t>(block, block_tokens_k);
        std::size_t const segments = source.segment_lengths.extent(0), cells = source.tokens.extent(0);
        source.image_shapes = as_rows(region_<u16_t>(block, block_image_shapes_k), segments);
        source.video_shapes = as_rows(region_<u16_t>(block, block_video_shapes_k), segments);
        source.images = as_rows(region_<pixel_t>(block, block_images_k), cells);
        source.videos = as_rows(region_<pixel_t>(block, block_videos_k), cells);
        source.audio_samples = as_rows(region_<f32_t>(block, block_audio_samples_k), cells);
        source.segment_choices = as_rows(region_<token_id_t>(block, block_segment_choices_k), segments);
        source.segment_choice_targets = as_rows(region_<f32_t>(block, block_segment_choice_targets_k), segments);
        return source;
    }
};

/** One tensor's region in the exchanged block — its identity and its device source pointer, a named
 *  pair so the pack loop is a plain table walk rather than fourteen hand-spelled copies. */
struct block_copy_t_ {
    batch_block_tensor_t_ tensor;
    void const* source;
};

/** Serialize a member's loaded batch into its outgoing block: one device → device copy per live
 *  tensor into that tensor's shared block offset, enqueued on @p stream ahead of the exchange. A
 *  dead modality's zero-byte tensor (and any null source) is skipped; the landing's source view
 *  nulls the same modality, so those bytes are never read. */
static expected_t pack_batch_into_block_(multimodal_batch_on_gpu_t const& loaded, b8r1_span_t destination,
                                         batch_block_layout_t_ const& layout, executor_stream_t& stream) noexcept {
    block_copy_t_ const copies[block_tensor_count_k] = {
        {block_segment_offsets_k, loaded.segment_offsets.data()},
        {block_segment_lengths_k, loaded.segment_lengths.data()},
        {block_segment_modality_k, loaded.segment_modality.data()},
        {block_segment_clique_k, loaded.segment_clique.data()},
        {block_segment_role_k, loaded.segment_role.data()},
        {block_segment_prefix_length_k, loaded.segment_prefix_length.data()},
        {block_segment_identity_k, loaded.segment_identity.data()},
        {block_segment_side_k, loaded.segment_side.data()},
        {block_tokens_k, loaded.tokens.data()},
        {block_image_shapes_k, loaded.image_shapes.data()},
        {block_video_shapes_k, loaded.video_shapes.data()},
        {block_images_k, loaded.images.data()},
        {block_videos_k, loaded.videos.data()},
        {block_audio_samples_k, loaded.audio_samples.data()},
        {block_segment_choices_k, loaded.segment_choices.data()},
        {block_segment_choice_targets_k, loaded.segment_choice_targets.data()},
    };
    for (block_copy_t_ const& copy : copies) {
        std::size_t const bytes = layout.byte_count(copy.tensor);
        if (bytes == 0u || copy.source == nullptr) continue;
        // vendor-boundary: device → device pack of one batch tensor into its block region — the
        // tensors' `data()` pointers are raw CUdeviceptr sources, not views, so the driver copy is
        // spelled by hand here.
        CUdeviceptr const target = device_address(destination.data() + layout.offset(copy.tensor));
        CUdeviceptr const source = device_address(copy.source);
        if (CUresult packed = cuMemcpyDtoDAsync(target, source, bytes, native_stream(stream)); packed != CUDA_SUCCESS)
            return cuda_failure(packed,
                                "packing batch tensor {} into the exchanged block failed " //
                                "(destination=0x{:x} source=0x{:x} bytes={})",
                                static_cast<u32_t>(copy.tensor), target, source, bytes);
    }
    return {};
}

/** Enqueue one member's mix over @p sources : the clique table into @p clique_cells and
 *  @p clique_first , the geometry pass, the gather into @p mixed , and the world pass into
 *  @p world_lengths and @p world_sources , whose own slice the gather reads. The geometry pass
 *  writes the mixed batch's drops, @p loaded_dropped , the member's own loaded ones, among them. */
template <a_batch_source_table sources_type_>
static expected_t mix_(sources_type_ const& sources, u32r2_span_t clique_cells, u32r2_span_t clique_first,
                       nk::tensor_span<u32_t, 3> text_rows, u32r1_view_t loaded_dropped,
                       multimodal_batch_on_gpu_t& mixed, u32r2_span_t world_lengths, u32r2_span_t world_sources,
                       nk::tensor_span<segment_identity_t, 2> world_identities,
                       nk::tensor_span<modality_t, 2> world_modalities, u32_t gpu_index_in_colocated_domain,
                       data_step_t data_step, u64_t seed, multimodal_batch_shape_t const& shape,
                       executor_stream_t& stream) noexcept {
    u32r1_span_t const mixed_sources = world_sources[gpu_index_in_colocated_domain, nk::slice];
    batch_dest_t_ const dest = dest_from_mixed_(mixed);

    u32r1_span_t const mixed_offsets = mixed.segment_offsets.span(), mixed_lengths = mixed.segment_lengths.span();
    u32r1_span_t const mixed_cliques = mixed.segment_clique.span();
    dim3 const one_block {1u, 1u, 1u}, one_warp {warp_size_k, 1u, 1u};
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    dim3 const segment_grid {shape.max_segments_per_gpu, 1u, 1u};
    expected_t staged = launch_kernel(&batch_clique_cells_kernel_<sources_type_>, dim3 {sources.count, 1u, 1u},
                                      block_shape, stream, sources, clique_cells, clique_first,
                                      shape.max_segments_per_gpu, shape.max_columns_per_row);
    if (staged)
        staged = launch_kernel(&batch_geometry_kernel_<sources_type_>, one_block, one_warp, stream, sources,
                               u32r2_view_t {clique_cells}, u32r2_view_t {clique_first}, mixed_offsets, mixed_lengths,
                               mixed_sources, mixed_cliques, text_rows[gpu_index_in_colocated_domain, nk::slice],
                               segment_order_t_::by_offset_k, loaded_dropped, mixed.dropped.span(),
                               gpu_index_in_colocated_domain, data_step, seed, shape.max_segments_per_gpu,
                               shape.max_rows_per_gpu, shape.max_columns_per_row, shape.max_cliques_per_gpu);
    if (staged)
        staged = launch_kernel(&batch_gather_kernel_<sources_type_>, segment_grid, block_shape, stream, sources, dest,
                               u32r1_view_t {mixed_offsets}, u32r1_view_t {mixed_lengths}, u32r1_view_t {mixed_sources},
                               shape.max_segments_per_gpu);
    if (staged)
        staged = launch_kernel(&batch_world_geometry_kernel_<sources_type_>, dim3 {sources.count, 1u, 1u}, one_warp,
                               stream, sources, u32r2_view_t {clique_cells}, u32r2_view_t {clique_first}, world_lengths,
                               world_sources, text_rows, data_step, seed, shape.max_segments_per_gpu,
                               shape.max_rows_per_gpu, shape.max_columns_per_row, shape.max_cliques_per_gpu);
    if (staged)
        staged = launch_kernel(&batch_world_identities_kernel_<sources_type_>, dim3 {sources.count, 1u, 1u},
                               block_shape, stream, sources, u32r2_view_t {world_lengths}, u32r2_view_t {world_sources},
                               world_identities, world_modalities, shape.max_segments_per_gpu);
    return staged;
}

expected_t ue::mix_batches(std::span<multimodal_batch_on_gpu_t const> filled, std::size_t destination,
                           multimodal_batch_shape_t const& shape, data_step_t data_step, u64_t seed,
                           u32r1_span_t routes, u32r2_span_t clique_cells, u32r2_span_t clique_first,
                           u32r2_span_t text_rows, multimodal_batch_on_gpu_t& mixed,
                           executor_stream_t& stream) noexcept {
    if (filled.size() > max_gpus_per_host_k || destination >= filled.size() ||
        routes.extent(0) != shape.max_segments_per_gpu || clique_cells.extent(0) < filled.size() ||
        clique_first.extent(0) < filled.size() || clique_cells.extent(1) < shape.max_cliques_per_gpu ||
        clique_first.extent(1) < shape.max_cliques_per_gpu || text_rows.extent(0) != 3u ||
        text_rows.extent(1) <= shape.max_rows_per_gpu)
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "destination {} of {} batches over {} routes, [{}x{}] clique tables and " //
                                "[{}x{}] text rows, at most {} batches",
                                destination, filled.size(), routes.extent(0), clique_cells.extent(0),
                                clique_cells.extent(1), text_rows.extent(0), text_rows.extent(1), max_gpus_per_host_k);
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "context entry failed for the batch mix");
    batch_sources_t_ sources;
    sources.count = static_cast<u32_t>(filled.size());
    for (u32_t batch = 0; batch != sources.count; ++batch) sources.entries[batch] = source_from_loaded_(filled[batch]);
    u32r1_span_t const offsets = mixed.segment_offsets.span(), lengths = mixed.segment_lengths.span();
    dim3 const one_warp {warp_size_k, 1u, 1u}, block_shape {kernel_block_size_default_k, 1u, 1u};
    expected_t staged = launch_kernel(&batch_clique_cells_kernel_<batch_sources_t_>, dim3 {sources.count, 1u, 1u},
                                      block_shape, stream, sources, clique_cells, clique_first,
                                      shape.max_segments_per_gpu, shape.max_columns_per_row);
    if (staged)
        staged = launch_kernel(&batch_geometry_kernel_<batch_sources_t_>, dim3 {1u, 1u, 1u}, one_warp, stream, sources,
                               u32r2_view_t {clique_cells}, u32r2_view_t {clique_first}, offsets, lengths, routes,
                               mixed.segment_clique.span(), text_rows, segment_order_t_::by_clique_k,
                               filled[destination].dropped.view(), mixed.dropped.span(),
                               static_cast<u32_t>(destination), data_step, seed, shape.max_segments_per_gpu,
                               shape.max_rows_per_gpu, shape.max_columns_per_row, shape.max_cliques_per_gpu);
    if (staged)
        staged = launch_kernel(&batch_gather_kernel_<batch_sources_t_>, dim3 {shape.max_segments_per_gpu, 1u, 1u},
                               block_shape, stream, sources, dest_from_mixed_(mixed), u32r1_view_t {offsets},
                               u32r1_view_t {lengths}, u32r1_view_t {routes}, shape.max_segments_per_gpu);
    return staged;
}

expected<multimodal_batch_mixer_t> multimodal_batch_mixer_t::make(
    multimem_domain_t& multimem, colocated_domain_t& colocated, std::span<gpu_arena_t> arenas,
    multimodal_batch_shape_t shape, u64_t seed, cuda_executor_t& streams, f64_t timeout_seconds) noexcept {
    using result_t = expected<multimodal_batch_mixer_t>;
    std::size_t const members = multimem.local_member_count();
    if (members == 0 || arenas.size() != members)
        return result_t::fail(status_code_t::invalid_argument_k,
                              "every local multimem_domain member needs its arena ({} members, {} arenas)", members,
                              arenas.size());
    if (members > max_gpus_per_host_k)
        return result_t::fail(status_code_t::unsupported_k, "{} members exceed max_gpus_per_host_k ({})", members,
                              max_gpus_per_host_k);
    if (streams.size() != members)
        return result_t::fail(status_code_t::invalid_argument_k,
                              "every member needs its stream ({} members, {} streams)", members, streams.size());
    u32_t const domains = colocated.multimem_domain_count();
    // Level-1 precondition: every local member's arena readable by every other — visibility is the
    // arenas' construction-time configuration, validated here, never granted here.
    for (std::size_t member = 0; member != members; ++member)
        for (std::size_t peer = 0; peer != members; ++peer)
            if (!arenas[member].is_visible_to(static_cast<int>(peer)))
                return result_t::fail(status_code_t::invalid_argument_k,
                                      "member {}'s arena is not visible to device {} — " //
                                      "construct it with `visible_to`",
                                      member, peer);
    multimodal_batch_mixer_t mixer;
    mixer.multimem_ = &multimem;
    mixer.seed_ = seed;
    mixer.shape_ = shape;
    mixer.domains_ = domains;
    mixer.multimem_domain_index_ = colocated.topology().multimem_domain_index();
    mixer.first_gpu_index_in_colocated_domain_ = colocated.topology().shape.gpu_index_of_multimem_member(
        mixer.multimem_domain_index_, 0u);
    // Each member's world routing tables, on its own arena: the geometry pass writes its own slice
    // of the sources, the gather pass reads it back, and the world pass fills the rest.
    std::size_t const world_gpus = colocated.topology().shape.gpus_per_colocated_domain;
    std::size_t const segments = shape.max_segments_per_gpu;
    std::size_t const cliques = shape.max_cliques_per_gpu != 0u ? shape.max_cliques_per_gpu : 1u;
    if (mixer.world_lengths_.resize(members) != status_code_t::success_k ||
        mixer.world_sources_.resize(members) != status_code_t::success_k ||
        mixer.clique_cells_.resize(members) != status_code_t::success_k ||
        mixer.clique_first_.resize(members) != status_code_t::success_k ||
        mixer.text_rows_.resize(members) != status_code_t::success_k ||
        mixer.world_identities_.resize(members) != status_code_t::success_k ||
        mixer.world_modalities_.resize(members) != status_code_t::success_k)
        return result_t::fail(status_code_t::out_of_memory_k, "routing table allocation failed ({} members)", members);
    for (std::size_t member = 0; member != members; ++member) {
        [[maybe_unused]] status_t const gpu_scope = (streams.stream(member)).bind();
        if (gpu_scope.failed())
            return result_t::fail(status_code_t::device_k, "context entry failed for member {}'s routing tables",
                                  member);
        gpu_arena_alloc<u32_t> const routing_alloc {arenas[member]};
        bool const allocated =
            allocate_uninitialized(mixer.world_lengths_[member], {world_gpus, segments}, routing_alloc) &&
            allocate_uninitialized(mixer.world_sources_[member], {world_gpus, segments}, routing_alloc) &&
            allocate_uninitialized(mixer.clique_cells_[member], {world_gpus, cliques}, routing_alloc) &&
            allocate_uninitialized(mixer.clique_first_[member], {world_gpus, cliques}, routing_alloc) &&
            allocate_uninitialized(mixer.text_rows_[member],
                                   {world_gpus, std::size_t {3}, std::size_t {shape.max_rows_per_gpu} + 1u},
                                   routing_alloc) &&
            allocate_uninitialized(mixer.world_identities_[member], {world_gpus, segments},
                                   gpu_arena_alloc<segment_identity_t> {arenas[member]}) &&
            allocate_uninitialized(mixer.world_modalities_[member], {world_gpus, segments},
                                   gpu_arena_alloc<modality_t> {arenas[member]});
        if (!allocated)
            return result_t::fail(status_code_t::out_of_memory_k,
                                  "member {}'s routing tables allocation failed ({} GPUs of {} segments)", member,
                                  world_gpus, segments);
    }
    std::size_t const block_bytes = batch_block_layout_(shape).total_bytes();
    if (payload_scalars_needed(shape, colocated.topology().shape) == 0) return result_t {std::move(mixer)};
    auto [window, status] = multimem.reserve(domains * block_bytes / sizeof(f32_t));
    if (!status) return result_t::fail(std::move(status));
    mixer.window_ = window;
    if (domains == 1u) return result_t {std::move(mixer)};
    if (mixer.gather_buffers_.resize(members) != status_code_t::success_k)
        return result_t::fail(status_code_t::out_of_memory_k, "all-gather buffer table allocation failed ({} members)",
                              members);
    for (std::size_t member = 0; member != members; ++member) {
        [[maybe_unused]] status_t const gpu_scope = (streams.stream(member)).bind();
        if (gpu_scope.failed())
            return result_t::fail(status_code_t::device_k, "context entry failed wiring member {}", member);
        u32_t const member_index = static_cast<u32_t>(multimem.member_offset() + member);
        auto [gather_buffer, make_status] = infiniband_all_gather<b8_t>::make(
            colocated, member_index, arenas[member], block_bytes, streams.stream(member), timeout_seconds);
        if (!make_status) return result_t::fail(std::move(make_status));
        mixer.gather_buffers_[member] = std::move(gather_buffer);
    }
    return result_t {std::move(mixer)};
}

std::size_t multimodal_batch_mixer_t::payload_scalars_needed(multimodal_batch_shape_t const& shape,
                                                             mesh_shape_t const& mesh) noexcept {
    if (mesh.gpus_per_host_domain == mesh.gpus_per_colocated_domain) return 0;
    return mesh.multimem_domain_count() * batch_block_layout_(shape).total_bytes() / sizeof(f32_t);
}

expected_t multimodal_batch_mixer_t::operator()(std::size_t local, data_step_t data_step,
                                                std::span<multimodal_batch_on_gpu_t const> loaded,
                                                multimodal_batch_on_gpu_t& mixed, executor_stream_t& stream) noexcept {
    std::size_t const members = world_sources_.size();
    if (local >= members) return expected_t::fail(status_code_t::invalid_argument_k, "member {} of {}", local, members);
    if (loaded.size() != members)
        return expected_t::fail(status_code_t::invalid_argument_k, "every member needs its loaded batch ({} of {})",
                                loaded.size(), members);
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "context entry failed ({})", local);
    std::size_t const member_index = multimem_->member_offset() + local;

    auto local_source = [&](std::size_t member, batch_source_t_& source) noexcept -> expected_t {
        source = source_from_loaded_(loaded[member]);
        if (source.tokens.empty() || source.segment_offsets.empty() || source.segment_lengths.empty() ||
            source.segment_modality.empty())
            return expected_t::fail(status_code_t::invalid_argument_k, "member {}'s loaded batch is unallocated",
                                    member);
        if (source.tokens.data() == mixed.tokens.data())
            return expected_t::fail(status_code_t::invalid_argument_k,
                                    "loaded and mixed batches must be distinct storage (member={})", member);
        return {};
    };
    batch_sources_t_ sources; // a kernel argument, so the peer table needs no device copy and owns nothing
    sources.count = static_cast<u32_t>(members);
    for (u32_t member = 0; member != sources.count; ++member)
        if (expected_t built = local_source(member, sources.entries[member]); !built) return built;

    batch_block_layout_t_ const block_layout = batch_block_layout_(shape_); // pure shape math, never stored
    if (window_.scalars != 0) {
        b8r1_span_t const window = multimem_->window_bytes(member_index, window_);
        expected_t packed {};
        if (domains_ == 1u) packed = pack_batch_into_block_(loaded[local], window, block_layout, stream);
        else {
            infiniband_all_gather<b8_t>& gather = gather_buffers_[local];
            packed = pack_batch_into_block_(loaded[local], gather.own_block(), block_layout, stream);
            if (packed) packed = gather(stream);
            if (packed) packed = copy_device_to_device(gather.payload(), window, stream);
        }
        if (!packed) return packed;
    }

    // The step's first barrier orders "everyone loaded" before any peer read; the round is the
    // member's own, self-advanced inside the barrier kernel.
    if (expected_t arrived = multimem_->barrier(member_index, stream); !arrived) return arrived;

    // The routing destination is this member's world coordinate — the multimem_domains claim
    // disjoint destination ranges in the members·domains world (a single domain's base is 0).
    u32_t const gpu_index_in_colocated_domain = first_gpu_index_in_colocated_domain_ + static_cast<u32_t>(member_index);
    u32r2_span_t const world_lengths = world_lengths_[local].span(), world_sources = world_sources_[local].span();
    nk::tensor_span<segment_identity_t, 2> const world_identities = world_identities_[local].span();
    nk::tensor_span<modality_t, 2> const world_modalities = world_modalities_[local].span();
    if (window_.scalars != 0) {
        batch_windows_t_ windows;
        windows.first_window = multimem_->window_bytes(0, window_).data();
        windows.member_stride = multimem_->member(0).replica_stride_words * sizeof(u32_t);
        windows.layout = block_layout;
        windows.members = static_cast<u32_t>(multimem_->member_count());
        windows.count = windows.members * domains_;
        return mix_(windows, clique_cells_[local].span(), clique_first_[local].span(), text_rows_[local].span(),
                    loaded[local].dropped.view(), mixed, world_lengths, world_sources, world_identities,
                    world_modalities, gpu_index_in_colocated_domain, data_step, seed_, shape_, stream);
    }
    return mix_(sources, clique_cells_[local].span(), clique_first_[local].span(), text_rows_[local].span(),
                loaded[local].dropped.view(), mixed, world_lengths, world_sources, world_identities, world_modalities,
                gpu_index_in_colocated_domain, data_step, seed_, shape_, stream);
}

expected_t multimodal_batch_mixer_t::operator()(data_step_t data_step,
                                                std::span<multimodal_batch_on_gpu_t const> loaded,
                                                std::span<multimodal_batch_on_gpu_t> mixed,
                                                cuda_executor_t& streams) noexcept {
    std::size_t const members = world_sources_.size();
    if (streams.size() != members || mixed.size() != members)
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "every member needs its stream and mixed batch ({} members)", members);
    for (std::size_t local = 0; local != members; ++local)
        if (expected_t staged = (*this)(local, data_step, loaded, mixed[local], streams.stream(local)); !staged)
            return staged;
    return {};
}
