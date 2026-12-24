/**
 *  @file src/encode_media.cpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief The verbs of @c encode.h over encoded files: images, clips and recordings, planned from
 *      their headers or a demux and decoded on the host by the codecs of @c src/media.
 *
 *  A build without the codecs links @c encode_media_absent.cpp in its place.
 */
#include "uform/media/audio.hpp" // `decode_audio`
#include "uform/media/video.hpp" // `demux_video`, `decode_video_frames`

#include "encode.hpp"

using namespace unum::uform;

#pragma region Packers

/** JPEG, PNG and WebP files, planned from their headers and decoded on the host. */
struct images_packer_t {
    static constexpr modality_t modality_k = modality_t::image_k;
    util::tape_view<util::b8_t const> tape;

    std::size_t cell_bytes(ue::geometry_t const& geometry) const noexcept { return geometry.image_scalars(); }
    failure_t validate(ue::geometry_t const& geometry) const noexcept { return validate_images(geometry); }
    template <typename site_type_>
    failure_t prepare(site_type_&, std::size_t, ue::geometry_t const&) noexcept {
        return {};
    }

    failure_t plan_and_stage(std::size_t item, item_plan_t& plan, util::bytes_span_t cells,
                             ue::geometry_t const& geometry, std::size_t) const noexcept {
        auto [image_plan, status] = um::plan_image(tape[item], geometry.image_patch_side, geometry.columns);
        if (!status) return media_failure(status.status_, "An image file could not be probed");
        plan.tokens = static_cast<util::u32_t>(image_plan.grid.rows) * image_plan.grid.columns;
        plan.spanned = native_patches(image_plan.native, geometry.image_patch_side);
        plan.shape[0] = image_plan.grid.rows, plan.shape[1] = image_plan.grid.columns;
        cells = cells.first(plan.tokens * cell_bytes(geometry));
        std::size_t const side = geometry.image_patch_side;
        util::expected_t const decoded = um::decode_image(
            tape[item], image_plan,
            nk::as_writable_values<util::pixel_t>(cells).reshape<5>({plan.shape[0], plan.shape[1], side, side, 4}));
        if (!decoded) return media_failure(decoded.status_, "An image file could not be decoded");
        return {};
    }
};

/** The video modality's slice of @p geometry , as the planner and the decoder take it. */
static ue::video_batch_shape_t video_shape_of(ue::geometry_t const& geometry) noexcept {
    return {geometry.video_patch_side, geometry.video_channels, geometry.video_tube_frames,
            geometry.video_frame_stride};
}

/** MP4 or WebM clips, demuxed to plan their tubes and decoded in software. */
struct videos_packer_t {
    static constexpr modality_t modality_k = modality_t::video_k;
    util::tape_view<util::b8_t const> tape;

    std::size_t cell_bytes(ue::geometry_t const& geometry) const noexcept { return geometry.video_scalars(); }

    failure_t validate(ue::geometry_t const& geometry) const noexcept {
        if (!geometry.video_patch_side || !geometry.video_tube_frames)
            return {uform_status_unsupported_k, "The model was not trained on video"};
        if (geometry.video_channels != um::video_channels_k)
            return {uform_status_unsupported_k, "The model's video frames are not RGB"};
        return {};
    }

    template <typename site_type_>
    failure_t prepare(site_type_&, std::size_t, ue::geometry_t const&) noexcept {
        return {};
    }

    failure_t plan_and_stage(std::size_t item, item_plan_t& plan, util::bytes_span_t cells,
                             ue::geometry_t const& geometry, std::size_t) const noexcept {
        auto [clip, status] = um::demux_video(tape[item]);
        if (!status) return media_failure(status.status_, "A clip could not be demuxed");
        ue::video_batch_shape_t const shape = video_shape_of(geometry);
        um::video_grid_t const grid = um::video_tube_grid(clip.frames, clip.extent, shape, geometry.columns);
        std::size_t const sampled = util::divide_round_up(clip.frames ? clip.frames : 1,
                                                          shape.frame_stride ? shape.frame_stride : 1);
        plan.tokens = static_cast<util::u32_t>(grid.temporal_groups) * grid.patch_rows * grid.patch_columns;
        plan.spanned = util::divide_round_up(sampled, shape.tube_frames) *
                       native_patches(clip.extent, geometry.video_patch_side);
        plan.shape[0] = grid.temporal_groups, plan.shape[1] = grid.patch_rows, plan.shape[2] = grid.patch_columns;
        cells = cells.first(plan.tokens * cell_bytes(geometry));
        std::size_t const side = geometry.video_patch_side;
        um::pixel_tubes_span_t const tubes = nk::as_writable_values<util::pixel_t>(cells).reshape<6>(
            {plan.shape[0], std::size_t {plan.shape[1]} * plan.shape[2], shape.tube_frames, side, side,
             um::video_channels_k});
        util::expected_t const decoded = um::decode_video_frames(clip, {plan.shape[0], plan.shape[1], plan.shape[2]},
                                                                 shape, tubes);
        if (!decoded) return media_failure(decoded.status_, "A clip could not be decoded");
        return {};
    }
};

/** WAV, FLAC, MP3 or Opus files, decoded once into the whole context of their grid stride, where
 *  their heard frames are counted. */
struct recordings_packer_t {
    static constexpr modality_t modality_k = modality_t::audio_k;
    util::tape_view<util::b8_t const> tape;

    std::size_t cell_bytes(ue::geometry_t const& geometry) const noexcept {
        return std::size_t {geometry.audio_chunk_samples} * sizeof(util::f32_t);
    }
    failure_t validate(ue::geometry_t const& geometry) const noexcept { return validate_audio(geometry); }
    template <typename site_type_>
    failure_t prepare(site_type_&, std::size_t, ue::geometry_t const&) noexcept {
        return {};
    }

    /** The decoder pads a short clip with exact silence, so its frames end with the last nonzero
     *  sample; a clip reaching the stride's last frame counts as cut there. */
    failure_t plan_and_stage(std::size_t item, item_plan_t& plan, util::bytes_span_t cells,
                             ue::geometry_t const& geometry, std::size_t) const noexcept {
        auto const samples = nk::as_writable_values<util::f32_t>(cells);
        util::expected_t const decoded = um::decode_audio(tape[item], geometry.audio_sample_rate, samples);
        if (!decoded) return media_failure(decoded.status_, "A recording could not be decoded");
        std::size_t heard = samples.extent(0);
        while (heard && samples[heard - 1] == 0.0f) --heard;
        std::size_t const frames = util::divide_round_up(heard, geometry.audio_chunk_samples);
        plan.tokens = static_cast<util::u32_t>(frames ? frames : 1);
        plan.spanned = frames == ue::media_cells(ue::modality_t::audio_k, geometry.columns) ? frames + 1 : plan.tokens;
        return {};
    }
};

#pragma endregion Packers

static prepared_call_t serve_image_encode(uform_image_encode_t& arguments) noexcept {
    uform_tape_view_t const tape = arguments.images;
    images_packer_t packer {tape_of<util::b8_t const>(tape, arguments.count)};
    return encode_call(arguments, packer, tape, uform_scalar_u8_k, {tape.data, tape.offsets});
}

static prepared_call_t serve_video_encode(uform_video_encode_t& arguments) noexcept {
    uform_tape_view_t const tape = arguments.videos;
    videos_packer_t packer {tape_of<util::b8_t const>(tape, arguments.count)};
    return encode_call(arguments, packer, tape, uform_scalar_u8_k, {tape.data, tape.offsets});
}

static prepared_call_t serve_audio_encode(uform_audio_encode_t& arguments) noexcept {
    uform_tape_view_t const tape = arguments.recordings;
    recordings_packer_t packer {tape_of<util::b8_t const>(tape, arguments.count)};
    return encode_call(arguments, packer, tape, uform_scalar_u8_k, {tape.data, tape.offsets});
}

extern "C" {

UFORM_EXPORT void uform_image_encode(uform_image_encode_t* arguments) { route<&serve_image_encode>(arguments); }

UFORM_EXPORT void uform_video_encode(uform_video_encode_t* arguments) { route<&serve_video_encode>(arguments); }

UFORM_EXPORT void uform_audio_encode(uform_audio_encode_t* arguments) { route<&serve_audio_encode>(arguments); }

} // extern "C"
