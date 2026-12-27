/**
 *  @file src/encode.hpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief What every encode verb shares once its packer is chosen: the plans, the sites a call
 *      computes on, and the body that sizes the outputs, packs each slice and runs the model's
 *      tower over it.
 *
 *  Included by @c encode.cpp, whose verbs take decoded inputs, and by @c encode_media.cpp, whose
 *  verbs decode files, so a build without the codecs links the first alone.
 *
 *  A RAM call packs its batch and reserves the tower's scratch from its own arena, which keeps the
 *  high-water mark. A VRAM call plans in the executor's host pages and packs what the devices read
 *  into its first device's pinned pages; each device copies its run of the slice into its own
 *  scratch, writes its share of the outputs there, and copies it into the arena when the arena
 *  lives on another device or in page-locked host pages.
 */
#pragma once

#include <cstring> // `std::memcpy`, `std::memset`

#include <concepts>         // `std::same_as`, `std::convertible_to` - a call's arguments and packer
#include <initializer_list> // `std::initializer_list` - the inputs a call checks against its arena
#include <limits>           // `std::numeric_limits` - the most tokens a slice's 32-bit offsets reach
#include <span>             // `std::span` - an item's bytes as the decoders take them

#include <forkunion/locks.hpp> // `fu::spin_mutex_t` - the guard over a batch's results

#include "uform/media/image.hpp" // `image_extent_t`, `image_channels_k`

#include "encoder_punned.hpp" // `encoder_verbs` - what a model's towers answer to

namespace unum::uform {

namespace ue = unum::uform::encoder;
namespace um = unum::uform::media;

using encoder::modality_t;

#pragma region Plans

/** A failure the steps of a call report before it is final, with its static message: the outcome
 *  it finishes with. */
using failure_t = uform_outcome_t;

/** The C failure a media decoder's @p status crosses into, with the decoder's note or else the
 *  static @p note : whatever the bytes do not decode to is malformed. */
inline failure_t media_failure(util::status_t status, char const* note) noexcept {
    char const* const noted = status.note ? status.note : note;
    switch (status.code) {
    case util::status_code_t::out_of_memory_k: return {uform_status_out_of_memory_k, noted};
    case util::status_code_t::unsupported_k: return {uform_status_unsupported_k, noted};
    default: return {uform_status_malformed_k, noted};
    }
}

/** What one item's plan decides as its slice packs it. */
struct item_plan_t {

    /** Tokens the item keeps after truncation; an empty item keeps none and pools to a zero row. */
    util::u32_t tokens = 0;

    /** Tokens the item spans before truncation. */
    std::size_t spanned = 0;

    /** The factorization its coordinates read: an image's @c (rows,columns) , a clip's
     *  @c (groups,rows,columns) . */
    util::u16_t shape[3] = {};
};

/** Cells one item of @p modality may fill, its stride in the batch grid: the whole context for
 *  text, else its media cells. */
inline std::size_t item_cells(modality_t modality, util::u32_t columns) noexcept {
    return modality == modality_t::text_k ? columns : ue::media_cells(modality, columns);
}

inline nk_dtype_t output_dtype(uform_scalar_t scalar) noexcept {
    switch (scalar) {
    case uform_scalar_f16_k: return nk_f16_k;
    case uform_scalar_bf16_k: return nk_bf16_k;
    default: return nk_f32_k;
    }
}

/** The refusals of every image verb: a model without the image entry, or one whose pixels
 *  are not RGBA. */
inline failure_t validate_images(ue::geometry_t const& geometry) noexcept {
    if (!geometry.image_patch_side) return {uform_status_unsupported_k, "The model was not trained on images"};
    if (geometry.image_channels != um::image_channels_k)
        return {uform_status_unsupported_k, "The model's images are not RGBA"};
    return {};
}

/** The patch count an image of @p native extent spans before truncation. */
inline std::size_t native_patches(um::image_extent_t native, util::u32_t patch_side) noexcept {
    return util::divide_round_up(std::size_t {native.width}, patch_side) *
           util::divide_round_up(std::size_t {native.height}, patch_side);
}

/** The refusal of every audio verb: a model without the audio entry. */
inline failure_t validate_audio(ue::geometry_t const& geometry) noexcept {
    if (!geometry.audio_chunk_samples || !geometry.audio_sample_rate)
        return {uform_status_unsupported_k, "The model was not trained on audio"};
    return {};
}

#pragma endregion Plans

#pragma region Sites

/** The C status a tower's failure crosses into: a batch it calls invalid is a packing defect of
 *  the encode verbs. */
inline failure_t tower_failure(util::status_t status) noexcept {
    switch (status.code) {
    case util::status_code_t::invalid_argument_k:
        return {uform_status_internal_k, status.note ? status.note : "The tower refused a packed batch"};
    case util::status_code_t::out_of_memory_k:
        return {uform_status_out_of_memory_k, status.note ? status.note : "The tower ran out of memory"};
    case util::status_code_t::unsupported_k:
        return {uform_status_unsupported_k,
                status.note ? status.note : "No kernel of the model's class takes the batch's shapes"};
    default:
        return {status_of(status), status.note ? status.note : "The tower or its device failed to encode the batch"};
    }
}

/** @p view over @p data in place of its own storage, its shape kept; an absent
 *  view stays absent. */
template <typename view_type_>
view_type_ rebased(view_type_ view, void const* data) noexcept {
    if (!view.byte_data()) return view;
    return view_type_ {static_cast<nk::byte_t const*>(data), view.shape()};
}

/** @p rows over @p staging in place of their own storage, their shape kept; absent
 *  rows stay absent. */
inline ue::rows_span_t rebased(ue::rows_span_t rows, util::bytes_span_t staging) noexcept {
    if (rows.empty()) return rows;
    return {nk::tensor_span<util::b8_t, 2> {staging.data(), rows.bytes.extent(0), rows.bytes.extent(1)}, rows.dtype};
}

/** A failure of the engine's own vocabulary, with its note or else the static @p note . */
inline failure_t failure_of(util::status_t status, char const* note) noexcept {
    return {status_of(status), status.note ? status.note : note};
}

/** What a choice's items offer and where their probabilities land: item @c i the bytes
 *  @c [offsets[i],offsets[i+1]) , whose probabilities take the same places of the call's arena,
 *  each at the inverse temperature of its group; empty for every other call. All but the
 *  probabilities are host pages a device reads. */
struct choices_t {
    std::span<std::size_t> offsets {};
    std::span<util::u8_t> bytes {};
    std::span<util::f32_t> inverse_temperatures {};
    std::span<util::f32_t> probabilities {};

    std::size_t count() const noexcept { return inverse_temperatures.size(); }

    /** The @p items items from @p first on, over the same bytes and probabilities. */
    choices_t slice(std::size_t first, std::size_t items) const noexcept {
        if (!count()) return {};
        return {offsets.subspan(first, items + 1), bytes, inverse_temperatures.subspan(first, items), probabilities};
    }
};

/** A RAM call: the host tower on a pool, packing into the call's own arena, which also holds the
 *  staging, the transfers and the scratch, each reserved before it is allocated. */
struct ram_site_t {
    fu::pool_t& pool;
    uform_arena_handle_t& arena;

    /** What only the host reads, and what the tower reads, both the call's arena on the host. */
    chunked_arena_t& staging;
    chunked_arena_t& transfers;

    /** The variant the model's load picked, and its one host tower. */
    encoder_verbs<vendored_residency_t::ram_k> const& verbs;
    void const* tower = nullptr;

    /** The executor's ceiling on each thread's scratch, zero for none. */
    std::size_t scratch_limit = 0;
    util::bytes_span_t scratch {};

    /** @b [segments,masked_vocabulary] the logits a slice's choices are read at. */
    util::f32r2_span_t masked_logits {};

    /** Makes room for @p bytes of host allocations in the call's arena. */
    failure_t reserve_staging(std::size_t bytes) noexcept {
        util::status_t const reserved = reserve_arena(arena, bytes);
        return reserved.failed() ? failure_of(reserved, "Failed to allocate the staging") : failure_t {};
    }

    /** Reserves the tower's scratch for up to @p tokens tokens in @p segments items and their
     *  logits over @p masked_vocabulary , with @p transfer_bytes of transfers beside them, and
     *  allocates the scratch and the logits. */
    failure_t reserve(std::size_t tokens, std::size_t segments, std::size_t, ue::outputs_t,
                      std::size_t masked_vocabulary, std::size_t, std::size_t transfer_bytes) noexcept {
        std::size_t bytes = 0;
        if (tokens) {
            auto [needed, status] = verbs.scratch_bytes(tower, tokens, segments, pool);
            if (!status) return tower_failure(status.status_);
            bytes = needed;
        }
        std::size_t const threads = pool.threads_count() ? pool.threads_count() : 1;
        if (scratch_limit && bytes / threads + (bytes % threads != 0) > scratch_limit)
            return {uform_status_out_of_memory_k, "The executor's scratch limit is too low"};
        std::size_t const logits = segments * masked_vocabulary;
        if (failure_t const reserved = reserve_staging(
                chunked_arena_t::footprint(bytes) + chunked_arena_t::footprint<util::f32_t>(logits) + transfer_bytes);
            reserved.message)
            return reserved;
        util::b8_t* const data = static_cast<util::b8_t*>(staging.allocate(bytes));
        if (!data && bytes) return {uform_status_out_of_memory_k, "Failed to allocate the activations"};
        scratch = {data, bytes};
        if (!logits) return {};
        util::f32_t* const rows = staging.template allocate<util::f32_t>(logits);
        if (!rows) return {uform_status_out_of_memory_k, "Failed to allocate the logits"};
        masked_logits = {rows, segments, masked_vocabulary};
        return {};
    }

    failure_t encode(ue::multimodal_batch_view_t const& batch, util::bytes_view_t, std::span<std::size_t const>,
                     std::size_t, ue::outputs_t outputs, choices_t const& choices) noexcept {
        std::size_t const items = choices.count();
        if (items) outputs.masked_logits = masked_logits[nk::range(0, items), nk::slice];
        util::expected_t encoded = verbs.encode(tower, batch, outputs, scratch, pool);
        if (!encoded) return tower_failure(encoded.status_);
        for (std::size_t item = 0; item != items; ++item)
            ue::choose_bytes_item(outputs.masked_logits, item, choices.bytes, choices.offsets[item],
                                  choices.offsets[item + 1], choices.inverse_temperatures[item], choices.probabilities);
        return {};
    }

    failure_t land(util::bytes_span_t target, util::bytes_view_t source) noexcept {
        std::memcpy(target.data(), source.data(), source.size());
        return {};
    }
    failure_t finish() noexcept { return {}; }

    /** The stream that may finish the call: none, as the host runs it. */
    lead_stream_t finishing_stream() const noexcept { return {}; }
};

/** One stream of a VRAM call: the executor's stream record, the model's replica on its device, and
 *  its regions of the stream's activations. */
template <typename stream_type_>
struct vram_shard {
    stream_type_* stream = nullptr;
    vram_replica_t const* replica = nullptr;
    util::bytes_span_t scratch {};

    /** Room for a whole slice's cells, of which the shard copies in only its own run, at
     *  the run's offset. */
    util::bytes_span_t cells {};

    /** @b [segments,2] and @b [segments,3] the media shapes of the shard's run. */
    nk::tensor_span<util::u16_t, 2> image_shapes {}, video_shapes {};

    /** Where the shard writes its outputs before copying them into an arena on another device or in
     *  page-locked pages; empty where it writes the arena directly. */
    util::bytes_span_t embeddings {}, states {}, token_vectors {};

    /** @b [segments,masked_vocabulary] the logits a slice's choices are read at. */
    util::f32r2_span_t masked_logits {};

    /** Room for every byte a choice offers, of which the shard copies in only its own run, at the
     *  run's offset, and for their probabilities, as @ref embeddings is room for its rows. */
    std::span<util::u8_t> choices {};
    std::span<util::f32_t> probabilities {};
};

/** A VRAM call: plans on the decoder pool into the executor's host pages, packs into the lead
 *  stream's pinned pages, and splits each slice across the streams whose devices hold a replica, by
 *  token count, through the verbs of the variant @p residency_ 's load picked, moving each shard's
 *  run in and its outputs out through the vendor's copies. */
template <vendored_residency_t residency_>
struct vram_site {
    using entries_kit_t = entries_kit_of<residency_>;
    using stream_t = typename executor_of<residency_>::stream_t;
    using shard_t = vram_shard<stream_t>;
    static constexpr failure_t unbound_k {uform_status_device_k, "A device failed to become current"};

    fu::pool_t& pool;
    chunked_arena_t& staging;
    chunked_arena_t& transfers;

    /** The executor's first stream, whose device the call's arena and pinned pages belong to, and
     *  whose shard writes an arena in device memory directly. */
    stream_t& lead;
    encoder_verbs<residency_> const& verbs;

    /** Where the call's arena lives: the lead's device memory or pages page-locked for it. */
    uform_residency_t arena_residency;
    util::per_gpu_array<shard_t> shards {};
    std::size_t cell_bytes = 0;

    /** The lead's device memory @ref land passes host bytes through into page-locked pages; empty
     *  where the lead writes the arena directly. */
    util::bytes_span_t bounce {};

    /** Whether the shard on @p stream computes its outputs in its own memory, then copies them into
     *  the arena; a lead that shares the host's memory writes either arena in place. */
    bool copies_out(stream_t const& stream) const noexcept {
        return &stream != &lead || (arena_residency == uform_residency_ram_k && !entries_kit_t::shares_host_memory_k);
    }

    /** Makes room for @p bytes of host allocations in the executor's staging pages. */
    failure_t reserve_staging(std::size_t bytes) noexcept {
        util::status_t const reserved = util::reserve_host_pages(staging, bytes);
        return reserved.failed() ? failure_of(reserved, "Failed to allocate the staging") : failure_t {};
    }

    /** Queues every other shard behind the lead, whose earlier work may still read the arena, then
     *  reserves every shard's activations for up to @p tokens tokens in @p segments items and
     *  @p choices choices of the call, and the lead stream's @p transfer_bytes of pinned pages,
     *  and allocates each shard's regions. */
    failure_t reserve(std::size_t tokens, std::size_t segments, std::size_t bytes_per_cell, ue::outputs_t surfaces,
                      std::size_t masked_vocabulary, std::size_t choices, std::size_t transfer_bytes) noexcept {
        for (shard_t const& shard : shards) {
            if (shard.stream == &lead) continue;
            util::status_t const followed = shard.stream->follow(lead);
            if (followed.failed()) return failure_of(followed, "A device failed to follow the lead stream");
        }
        cell_bytes = bytes_per_cell;
        std::size_t lead_reserved = 0;
        for (shard_t& shard : shards) {
            stream_t& stream = *shard.stream;
            if (stream.bind().failed()) return unbound_k;
            std::size_t bytes = 0;
            if (tokens) {
                auto [needed, status] = verbs.scratch_bytes(shard.replica->tower, tokens, segments, stream);
                if (!status) return tower_failure(status.status_);
                bytes = needed;
            }
            bool const elsewhere = &stream != &lead, copied = copies_out(stream);
            auto const staged_bytes = [&](ue::rows_span_t surface, std::size_t rows) noexcept {
                return copied && !surface.empty() ? rows * surface.bytes.extent(1) : 0;
            };
            // A slice's offsets or one row of zeros
            std::size_t const bounce_bytes = !elsewhere && copied ? fu::max_of((segments + 1) * sizeof(std::size_t),
                                                                               staged_bytes(surfaces.embeddings, 1))
                                                                  : 0;
            std::size_t const footprint =
                chunked_arena_t::footprint(bytes) + chunked_arena_t::footprint(tokens * cell_bytes) +
                chunked_arena_t::footprint(bounce_bytes) + chunked_arena_t::footprint<util::u16_t>(segments * 2) +
                chunked_arena_t::footprint<util::u16_t>(segments * 3) +
                chunked_arena_t::footprint(staged_bytes(surfaces.embeddings, segments)) +
                chunked_arena_t::footprint(staged_bytes(surfaces.states, tokens)) +
                chunked_arena_t::footprint(staged_bytes(surfaces.token_vectors, tokens)) +
                chunked_arena_t::footprint<util::f32_t>(segments * masked_vocabulary) +
                chunked_arena_t::footprint(choices) + chunked_arena_t::footprint<util::f32_t>(copied ? choices : 0);
            std::size_t const pinned = elsewhere ? 0 : transfer_bytes;
            if (util::status_t const reserved = stream.memory.reserve(stream, footprint, pinned); reserved.failed())
                return failure_of(reserved, "The executor's scratch limit is too low");
            lead_reserved += !elsewhere;
            chunked_arena_t& memory = stream.memory.activations;
            failure_t failure {};
            auto const allocate = [&](std::size_t size) noexcept {
                util::b8_t* const data = static_cast<util::b8_t*>(memory.allocate(size));
                if (!data && size) failure = {uform_status_out_of_memory_k, "The executor's scratch limit is too low"};
                return util::bytes_span_t {data, data ? size : 0};
            };
            auto const shapes = [&](std::size_t axes) noexcept {
                util::bytes_span_t const shape_bytes = allocate(segments * axes * sizeof(util::u16_t));
                return nk::as_writable_values<util::u16_t>(shape_bytes).reshape<2>({segments, axes});
            };
            shard.scratch = allocate(bytes);
            shard.cells = allocate(tokens * cell_bytes);
            if (!elsewhere) bounce = allocate(bounce_bytes);
            shard.image_shapes = shapes(2);
            shard.video_shapes = shapes(3);
            shard.embeddings = allocate(staged_bytes(surfaces.embeddings, segments));
            shard.states = allocate(staged_bytes(surfaces.states, tokens));
            shard.token_vectors = allocate(staged_bytes(surfaces.token_vectors, tokens));
            if (masked_vocabulary) {
                util::bytes_span_t const logits = allocate(segments * masked_vocabulary * sizeof(util::f32_t));
                shard.masked_logits = nk::as_writable_values<util::f32_t>(logits).reshape<2>(
                    {segments, masked_vocabulary});
            }
            std::size_t const staged = copied ? choices : 0;
            shard.choices = {nk::as_writable_values<util::u8_t>(allocate(choices)).data(), choices};
            shard.probabilities = {nk::as_writable_values<util::f32_t>(allocate(staged * sizeof(util::f32_t))).data(),
                                   staged};
            if (failure.message) return failure;
        }
        // A lead holding no replica still holds the pinned pages
        if (!lead_reserved) {
            if (lead.bind().failed()) return unbound_k;
            if (util::status_t const reserved = lead.memory.reserve(lead, 0, transfer_bytes); reserved.failed())
                return failure_of(reserved, "Failed to allocate the pinned pages");
        }
        return {};
    }

    /** Runs the items of @p batch , whose cells @p cells hold @p stride cells apart, on every
     *  shard, each taking a contiguous run of items of about equal tokens by @p packed_offsets ,
     *  their outputs landing at the run's rows. */
    failure_t encode(ue::multimodal_batch_view_t const& batch, util::bytes_view_t cells,
                     std::span<std::size_t const> packed_offsets, std::size_t stride, ue::outputs_t outputs,
                     choices_t const& choices) noexcept {
        std::size_t const segments = packed_offsets.size() - 1, origin = packed_offsets[0];
        std::size_t const tokens = packed_offsets[segments] - origin, count = shards.size();
        failure_t const moved {uform_status_device_k, "A device failed to copy a batch or its outputs"};
        std::size_t first = 0;
        for (std::size_t index = 0; index != count && first != segments; ++index) {
            std::size_t last = first;
            std::size_t const target = util::divide_round_up((index + 1) * tokens, count);
            while (last != segments && (packed_offsets[last + 1] - origin <= target || index + 1 == count)) ++last;
            if (last == first) continue;
            shard_t const& shard = shards[index];
            if (shard.stream->bind().failed()) return unbound_k;
            auto& stream = *shard.stream;
            auto const copied = [&](util::bytes_span_t into, util::bytes_view_t from) noexcept {
                return from.empty() || entries_kit_t::copy(into, from, stream) == nk_success_k;
            };
            std::size_t const begin = packed_offsets[first] - origin, end = packed_offsets[last] - origin;
            std::size_t const items = last - first;
            auto const shard_items = nk::range(first, last);
            nk::tensor_span<util::u16_t, 2> const image_shapes = shard.image_shapes[nk::range(0, items), nk::slice];
            nk::tensor_span<util::u16_t, 2> const video_shapes = shard.video_shapes[nk::range(0, items), nk::slice];
            // The run ends at its last item's live cells, so a lone short item uploads no padding
            std::size_t const run_first = first * stride * cell_bytes;
            std::size_t const run_bytes = ((last - first - 1) * stride + batch.segment_lengths[last - 1]) * cell_bytes;
            if (!copied(shard.cells.subspan(run_first, run_bytes), cells.subspan(run_first, run_bytes)) ||
                !copied(nk::as_writable_bytes(image_shapes).values().value,
                        nk::as_bytes(batch.image_shapes[shard_items, nk::slice]).values().value) ||
                !copied(nk::as_writable_bytes(video_shapes).values().value,
                        nk::as_bytes(batch.video_shapes[shard_items, nk::slice]).values().value))
                return moved;

            ue::multimodal_batch_view_t shard_batch = batch;
            shard_batch.segment_offsets = batch.segment_offsets[nk::range(first, last + 1), nk::slice];
            shard_batch.segment_lengths = batch.segment_lengths[shard_items, nk::slice];
            shard_batch.segment_modality = batch.segment_modality[shard_items, nk::slice];
            shard_batch.image_shapes = image_shapes;
            shard_batch.video_shapes = video_shapes;
            shard_batch.tokens = rebased(batch.tokens, shard.cells.data());
            shard_batch.images = rebased(batch.images, shard.cells.data());
            shard_batch.videos = rebased(batch.videos, shard.cells.data());
            shard_batch.audio_samples = rebased(batch.audio_samples, shard.cells.data());

            ue::outputs_t const landing {outputs.embeddings.slice(first, items),
                                         outputs.states.slice(begin, end - begin),
                                         outputs.token_vectors.slice(begin, end - begin),
                                         {}};
            bool const copies = copies_out(stream);
            ue::outputs_t shard_outputs = landing;
            if (copies)
                shard_outputs = {rebased(landing.embeddings, shard.embeddings),
                                 rebased(landing.states, shard.states),
                                 rebased(landing.token_vectors, shard.token_vectors),
                                 {}};
            choices_t const offered = choices.slice(first, items);
            if (offered.count()) shard_outputs.masked_logits = shard.masked_logits[nk::range(0, items), nk::slice];
            util::expected_t encoded = verbs.encode(shard.replica->tower, shard_batch, shard_outputs, shard.scratch,
                                                    stream);
            if (!encoded) return tower_failure(encoded.status_);
            if (copies &&
                (!copied(landing.embeddings.bytes.values().value, shard_outputs.embeddings.bytes.values().value) ||
                 !copied(landing.states.bytes.values().value, shard_outputs.states.bytes.values().value) ||
                 !copied(landing.token_vectors.bytes.values().value, shard_outputs.token_vectors.bytes.values().value)))
                return moved;
            if (offered.count()) {
                std::size_t const lowest = offered.offsets.front(), values = offered.offsets.back() - lowest;
                std::span<util::f32_t> const probabilities = copies ? shard.probabilities : offered.probabilities;
                if (!copied(std::as_writable_bytes(shard.choices.subspan(lowest, values)),
                            std::as_bytes(offered.bytes.subspan(lowest, values))))
                    return moved;
                if (entries_kit_t::choose_bytes(shard_outputs.masked_logits,
                                                {offered.offsets, shard.choices, offered.inverse_temperatures},
                                                probabilities, stream) != nk_success_k)
                    return {uform_status_device_k, "A device failed to score a batch's choices"};
                if (copies && !copied(std::as_writable_bytes(offered.probabilities.subspan(lowest, values)),
                                      std::as_bytes(probabilities.subspan(lowest, values))))
                    return moved;
            }
            first = last;
        }
        return {};
    }

    /** Copies host bytes into the arena in the lead stream's order, as work queued there may still
     *  read what the arena held; @ref finish waits for it. Page-locked pages take them through
     *  @ref bounce , as a copy between host pages holds the caller until the stream reaches it. */
    failure_t land(util::bytes_span_t target, util::bytes_view_t source) noexcept {
        failure_t const refused {uform_status_device_k, "A device failed to copy into the arena"};
        if (lead.bind().failed()) return unbound_k;
        if (source.size() <= bounce.size()) {
            util::bytes_span_t const passed = bounce.first(source.size());
            if (entries_kit_t::copy(passed, source, lead) != nk_success_k) return refused;
            source = passed;
        }
        return entries_kit_t::copy(target, source, lead) == nk_success_k ? failure_t {} : refused;
    }

    /** Joins every other shard's stream onto the lead's, waits on the lead once, then binds the
     *  lead's device, where later outputs grow. */
    failure_t finish() noexcept {
        failure_t failure {};
        for (shard_t const& shard : shards) {
            if (shard.stream == &lead) continue;
            util::status_t const joined = lead.follow(*shard.stream);
            if (joined.succeeded()) continue;
            // A shard that never joined drains alone before the next call reuses its memory
            static_cast<void>(shard.stream->wait());
            if (!failure.message) failure = failure_of(joined, "A device failed to join the lead stream");
        }
        if (util::status_t const drained = lead.wait(); drained.failed() && !failure.message)
            failure = failure_of(drained, "A device failed the work queued on it");
        if (lead.bind().failed() && !failure.message) failure = unbound_k;
        return failure;
    }

    /** The stream that may finish the call: the lead when its device alone runs the call's device
     *  work, as a callback on it cannot see another device's failure. */
    lead_stream_t finishing_stream() noexcept {
        if (shards.size() != 1 || shards[0].stream != &lead) return {};
        return &lead;
    }
};

#pragma endregion Sites

#pragma region Calls

/** A choice's arguments, which land probabilities over its choices rather than any surface. */
template <typename arguments_type_>
concept a_choice_call = requires(arguments_type_& arguments) { arguments.probabilities; };

/** The arguments of the encode verbs. */
template <typename arguments_type_>
concept an_encode_call =
    std::same_as<arguments_type_, uform_text_encode_t> || std::same_as<arguments_type_, uform_text_choose_t> ||
    std::same_as<arguments_type_, uform_image_encode_t> || std::same_as<arguments_type_, uform_image_encode_pixels_t> ||
    std::same_as<arguments_type_, uform_video_encode_t> || std::same_as<arguments_type_, uform_audio_encode_t> ||
    std::same_as<arguments_type_, uform_audio_encode_samples_t>;

/** What plans each item of a verb's tape and stages its cells. */
template <typename packer_type_>
concept a_packer = requires(packer_type_& packer, ue::geometry_t const& geometry, item_plan_t& plan,
                            util::bytes_span_t cells, std::size_t index) {
    { packer_type_::modality_k } -> std::convertible_to<modality_t>;
    { packer.cell_bytes(geometry) } -> std::same_as<std::size_t>;
    { packer.validate(geometry) } -> std::same_as<failure_t>;
    { packer.plan_and_stage(index, plan, cells, geometry, index) } -> std::same_as<failure_t>;
};

/** The surfaces a call's arguments name, and the scalar they land as. */
struct requested_t {
    uform_rows_view_t* embeddings = nullptr;
    uform_rows_tape_view_t* states = nullptr;
    uform_rows_tape_view_t* token_vectors = nullptr;
    uform_scalar_t scalar = uform_scalar_f32_k;
};

/** The surfaces @p arguments name; a choice names none of them, as it lands probabilities. */
template <typename arguments_type_>
requested_t requested_of(arguments_type_ const& arguments) noexcept {
    if constexpr (a_choice_call<arguments_type_>) return {};
    else return {arguments.embeddings, arguments.states, arguments.token_vectors, arguments.outputs_scalar};
}

/** The refusals @p tape shares with every tape a call reads: storage, ascending offsets and
 *  @p element . */
inline failure_t validate_tape(uform_tape_view_t const& tape, std::size_t count, uform_scalar_t element) noexcept {
    if (!tape.offsets || (!tape.data && count && tape.offsets[count] != tape.offsets[0]))
        return {uform_status_invalid_argument_k, "The tape must name its storage and offsets"};
    if (!offsets_ascend(tape, count)) return {uform_status_invalid_argument_k, "A tape's offsets descend"};
    if (util::stored_enum_value(tape.scalar) != element)
        return {uform_status_unsupported_layout_k, "The tape holds another scalar"};
    return {};
}

/** The refusals of a choice beyond its states': the decoder, the choices and the groups. */
inline failure_t validate_choices(uform_text_choose_t const& arguments) noexcept {
    ue::geometry_t const& geometry = arguments.model->geometry;
    if (!geometry.masked_vocabulary) return {uform_status_unsupported_k, "The model has no byte decoder"};
    if (!arguments.probabilities) return {uform_status_invalid_argument_k, "The probabilities must not be null"};
    if (failure_t const refused = validate_tape(arguments.choices, arguments.count, uform_scalar_u8_k); refused.message)
        return refused;
    if (arguments.temperature_groups)
        for (std::size_t item = 0; item != arguments.count; ++item)
            if (arguments.temperature_groups[item] >= geometry.choice_temperature_groups)
                return {uform_status_invalid_argument_k, "A temperature group exceeds the model's"};
    return {};
}

/** The refusals every encode verb shares before it claims its arena. */
template <typename arguments_type_>
failure_t validate_call(arguments_type_ const& arguments, uform_tape_view_t const& tape,
                        uform_scalar_t element) noexcept {
    if (!arguments.model) return {uform_status_uninitialized_k, "The model is null or closed"};
    // The router runs a completion it cannot name as a blocking one, so the body refuses it
    if (util::past_last_enumerator(arguments.completion, uform_completion_deferred_k))
        return {uform_status_invalid_argument_k, "The completion names no value"};
    // A value the enum never names is malformed; a named one no output lands as is unsupported
    if constexpr (!a_choice_call<arguments_type_>)
        if (!listed_in(scalars_k, arguments.outputs_scalar))
            return {uform_status_invalid_argument_k, "The outputs scalar names no value"};
    requested_t const requested = requested_of(arguments);
    if constexpr (a_choice_call<arguments_type_>) {
        if (failure_t const refused = validate_choices(arguments); refused.message) return refused;
    }
    else if (!requested.embeddings && !requested.states && !requested.token_vectors)
        return {uform_status_invalid_argument_k, "Name the embeddings, the states or the token vectors"};
    if (requested.token_vectors && !arguments.model->geometry.token_width)
        return {uform_status_unsupported_k, "The model has no token head"};
    if (!output_bytes(requested.scalar)) return {uform_status_unsupported_k, "Outputs land as f32, f16 or bf16 only"};
    return validate_tape(tape, arguments.count, element);
}

/** The values every choice of @p arguments offers together, which its probabilities take. */
inline std::size_t choice_values(uform_text_choose_t const& arguments) noexcept {
    util::tape_view<util::u8_t const> const choices = tape_of<util::u8_t const>(arguments.choices, arguments.count);
    return choices.offsets[arguments.count] - choices.offsets[0];
}

/** The footprint of the pages @ref stage_choices takes for @p count items and @p values bytes. */
inline std::size_t choices_footprint(std::size_t count, std::size_t values) noexcept {
    return chunked_arena_t::footprint<std::size_t>(count + 1) + chunked_arena_t::footprint(values + 1) +
           chunked_arena_t::footprint<util::f32_t>(count + 1);
}

/** Copies what every item of @p arguments offers, and its group's inverse temperature, into
 *  @p pages , for probabilities landing in @p probabilities ; empty when the pages are full. */
inline choices_t stage_choices(uform_text_choose_t const& arguments, chunked_arena_t& pages,
                               std::span<util::f32_t> probabilities) noexcept {
    std::size_t const count = arguments.count, values = probabilities.size();
    util::tape_view<util::u8_t const> const tape = tape_of<util::u8_t const>(arguments.choices, count);
    std::size_t* const offsets = pages.template allocate<std::size_t>(count + 1);
    util::u8_t* const bytes = pages.template allocate<util::u8_t>(values + 1);
    util::f32_t* const inverse_temperatures = pages.template allocate<util::f32_t>(count + 1);
    if (!offsets || !bytes || !inverse_temperatures) return {};
    for (std::size_t item = 0; item != count; ++item) {
        std::span<util::u8_t const> const offered = tape[item];
        offsets[item] = tape.offsets[item] - tape.offsets[0];
        if (!offered.empty()) std::memcpy(bytes + offsets[item], offered.data(), offered.size());
        std::size_t const group = arguments.temperature_groups ? arguments.temperature_groups[item] : 0;
        inverse_temperatures[item] = arguments.model->choice_inverse_temperatures[group];
    }
    offsets[count] = values;
    return {{offsets, count + 1}, {bytes, values}, {inverse_temperatures, count}, probabilities};
}

/** Runs @p step for every item of @c [begin,end) on @p pool , answering the first
 *  failure any reported. */
template <typename step_type_>
failure_t for_items(fu::pool_t& pool, std::size_t begin, std::size_t end, step_type_ step) noexcept {
    failure_t first {};
    fu::spin_mutex_t guard;
    util::status_t const dispatched = util::status_from_(
        pool.for_n(end - begin, [&](std::size_t task, std::size_t thread) noexcept {
            failure_t const failure = step(begin + task, thread);
            if (!failure.message) return;
            st::unique_lock<fu::spin_mutex_t> lock(guard);
            if (!first.message) first = failure;
        }));
    if (dispatched != util::status_code_t::success_k)
        return {status_of(dispatched), "The executor's pool refused the batch"};
    return first;
}

/** Lands @p zero_row as the embedding of every item of @p slice , all of them empty, which the
 *  tower refuses and each pools to a zero row. */
template <typename site_type_>
failure_t land_zero_rows(site_type_& site, ue::rows_span_t embeddings, slice_t slice,
                         util::bytes_span_t zero_row) noexcept {
    for (std::size_t item = slice.begin; item != slice.end; ++item)
        if (failure_t const landed = site.land(embeddings.bytes.row(item).values().value, zero_row); landed.message)
            return landed;
    return {};
}

/**
 *  @brief The body every encode verb shares once its arena is rewound: size the outputs, then plan,
 *      pack and encode each slice on @p site in one dispatch, and land the views and the stats.
 *  @param[in] arena The call's arena, where the outputs land.
 *
 *  Each slice finishes before the next one packs, so the pinned pages a device still reads are
 *  never overwritten, and a progress report means its items are encoded. A call without a handler,
 *  whose one slice runs on the lead stream alone, leaves the slice and the call's end to it.
 */
template <typename arguments_type_, typename packer_type_, typename site_type_>
prepared_call_t encode_items(arguments_type_& arguments, packer_type_& packer, site_type_& site,
                             uform_arena_handle_t& arena) noexcept {
    chunked_arena_t& memory = arena.chunks;
    ue::geometry_t const& geometry = arguments.model->geometry;
    chunked_arena_t &staging = site.staging, &transfers = site.transfers;
    std::size_t const count = arguments.count, threads = site.pool.threads_count();

    if (failure_t const prepared = packer.prepare(site, threads, geometry); prepared.message) return {prepared};
    if (failure_t const reserved = site.reserve_staging(chunked_arena_t::footprint<item_plan_t>(count ? count : 1));
        reserved.message)
        return {reserved};
    item_plan_t* const plans = staging.template allocate<item_plan_t>(count ? count : 1);
    if (!plans) return {{uform_status_out_of_memory_k, "Failed to allocate the plans"}};
    for (std::size_t item = 0; item != count; ++item) plans[item] = {};
    // Each item stages at its own stride of the grid, so its plan needs no dispatch of its own, and
    // the outputs a token count sizes take the grid's bound
    std::size_t const stride = item_cells(packer_type_::modality_k, geometry.columns);
    if (util::wraps_on_multiply(count, stride))
        return {{uform_status_out_of_memory_k, "The batch's grid overflows the address space"}};
    std::size_t const bound = count * stride;
    std::size_t tokens = 0, truncated = 0;

    requested_t const requested = requested_of(arguments);
    std::size_t const row_bytes = geometry.hidden * output_bytes(requested.scalar);
    std::size_t const token_row_bytes = geometry.token_width * output_bytes(requested.scalar);
    std::size_t const cell_bytes = packer.cell_bytes(geometry);
    if (util::wraps_on_multiply(bound, fu::max_of(fu::max_of(row_bytes, token_row_bytes), cell_bytes)) ||
        util::wraps_on_multiply(count, geometry.masked_vocabulary))
        return {{uform_status_out_of_memory_k, "The batch's outputs overflow the address space"}};
    bool const ragged = requested.states || requested.token_vectors;
    std::size_t values = 0; // the probabilities a choice lands
    if constexpr (a_choice_call<arguments_type_>) values = choice_values(arguments);
    // An output named lands at least one byte, as the outputs below take no less
    auto const output_footprint = [](std::size_t bytes) noexcept {
        return chunked_arena_t::footprint(bytes ? bytes : 1);
    };
    bool const lists = ragged || a_choice_call<arguments_type_>; // whether items land offsets
    std::size_t const output_bytes = (lists ? chunked_arena_t::footprint<std::size_t>(count + 1) : 0) +
                                     (requested.embeddings ? output_footprint(count * row_bytes) : 0) +
                                     (requested.states ? output_footprint(bound * row_bytes) : 0) +
                                     (requested.token_vectors ? output_footprint(bound * token_row_bytes) : 0) +
                                     (a_choice_call<arguments_type_> ? output_footprint(values * sizeof(util::f32_t))
                                                                     : 0);
    if (util::status_t const reserved = reserve_arena(arena, output_bytes); reserved.failed())
        return {failure_of(reserved, "Failed to allocate the outputs")};
    std::size_t* const landed_offsets_memory = lists ? memory.template allocate<std::size_t>(count + 1) : nullptr;
    auto const output = [&](void* requested_view, chunked_arena_t& into, std::size_t bytes) noexcept {
        return requested_view ? static_cast<util::b8_t*>(into.allocate(bytes ? bytes : 1)) : nullptr;
    };
    util::b8_t* const embeddings = output(requested.embeddings, memory, count * row_bytes);
    util::b8_t* const states = output(requested.states, memory, bound * row_bytes);
    util::b8_t* const token_vectors = output(requested.token_vectors, memory, bound * token_row_bytes);
    util::f32_t* const probabilities = a_choice_call<arguments_type_>
                                           ? memory.template allocate<util::f32_t>(values ? values : 1)
                                           : nullptr;
    if ((lists && !landed_offsets_memory) || (requested.embeddings && !embeddings) || (requested.states && !states) ||
        (requested.token_vectors && !token_vectors) || (a_choice_call<arguments_type_> && !probabilities))
        return {{uform_status_out_of_memory_k, "Failed to allocate the outputs"}};
    std::span<std::size_t> const landed_offsets {landed_offsets_memory, lists ? count + 1 : 0};
    nk_dtype_t const dtype = output_dtype(requested.scalar);
    ue::outputs_t surfaces {{nk::tensor_span<util::b8_t, 2> {embeddings, count, row_bytes}, dtype},
                            {nk::tensor_span<util::b8_t, 2> {states, bound, row_bytes}, dtype},
                            {nk::tensor_span<util::b8_t, 2> {token_vectors, bound, token_row_bytes}, dtype},
                            {}};
    progress_ticks_t ticks {arguments.progress, count};
    // No handler to report to and one device: its stream finishes the one slice
    lead_stream_t const finishing = arguments.progress.callback ? lead_stream_t {} : site.finishing_stream();
    bool const may_hand_off = !std::holds_alternative<std::monostate>(finishing);
    std::size_t widest_items = 0, widest_tokens = 0;
    for (slice_t const slice : ticks) {
        std::size_t const items = slice.end - slice.begin;
        widest_items = items > widest_items ? items : widest_items;
    }
    widest_tokens = widest_items * stride;
    if (widest_tokens > (std::numeric_limits<util::u32_t>::max)())
        return {{uform_status_out_of_memory_k, "A slice's grid overflows its 32-bit segment offsets"}};
    // The pinned pages every slice packs into, and what a choice offers
    std::size_t const masked_vocabulary = a_choice_call<arguments_type_> ? geometry.masked_vocabulary : 0;
    std::size_t const transfer_bytes = chunked_arena_t::footprint<std::size_t>(count + 1) +
                                       chunked_arena_t::footprint<util::u32_t>(widest_items + 1) * 2 +
                                       chunked_arena_t::footprint<modality_t>(widest_items + 1) +
                                       chunked_arena_t::footprint<util::u16_t>(widest_items * 2 + 2) +
                                       chunked_arena_t::footprint<util::u16_t>(widest_items * 3 + 3) +
                                       chunked_arena_t::footprint(widest_tokens * cell_bytes + 1) +
                                       chunked_arena_t::footprint(row_bytes) +
                                       (a_choice_call<arguments_type_> ? choices_footprint(count, values) : 0);
    if (failure_t const reserved = site.reserve(widest_tokens, widest_items, cell_bytes, surfaces, masked_vocabulary,
                                                values, transfer_bytes);
        reserved.message)
        return {reserved};
    // In pinned pages, as a copy of many pageable bytes holds the caller until its stream runs it
    std::size_t* const offsets_memory = transfers.template allocate<std::size_t>(count + 1);
    if (!offsets_memory) return {{uform_status_out_of_memory_k, "Failed to allocate the offsets"}};
    std::span<std::size_t> const offsets {offsets_memory, count + 1};
    offsets[0] = 0;
    // A batch of no items lands its one offset here, as no slice runs to land it
    if (ragged && !count)
        if (failure_t const landed = site.land(std::as_writable_bytes(landed_offsets), std::as_bytes(offsets));
            landed.message)
            return {landed};
    util::u32_t* const segment_offsets = transfers.template allocate<util::u32_t>(widest_items + 1);
    util::u32_t* const segment_lengths = transfers.template allocate<util::u32_t>(widest_items + 1);
    modality_t* const segment_modality = transfers.template allocate<modality_t>(widest_items + 1);
    util::u16_t* const image_shapes = transfers.template allocate<util::u16_t>(widest_items * 2 + 2);
    util::u16_t* const video_shapes = transfers.template allocate<util::u16_t>(widest_items * 3 + 3);
    util::b8_t* const cells_memory = static_cast<util::b8_t*>(transfers.allocate(widest_tokens * cell_bytes + 1));
    util::b8_t* const zero_row_memory = static_cast<util::b8_t*>(transfers.allocate(row_bytes));
    if (!segment_offsets || !segment_lengths || !segment_modality || !image_shapes || !video_shapes || !cells_memory ||
        !zero_row_memory)
        return {{uform_status_out_of_memory_k, "Failed to allocate the batch"}};
    choices_t choices;
    if constexpr (a_choice_call<arguments_type_>) {
        choices = stage_choices(arguments, transfers, {probabilities, values});
        if (choices.offsets.empty()) return {{uform_status_out_of_memory_k, "Failed to allocate the choices"}};
        if (failure_t const landed = site.land(std::as_writable_bytes(landed_offsets), std::as_bytes(choices.offsets));
            landed.message)
            return {landed};
    }
    util::bytes_span_t const cells {cells_memory, widest_tokens * cell_bytes};
    util::bytes_span_t const zero_row {zero_row_memory, row_bytes};
    nk::tensor_span<util::u16_t, 2> const image_shape_rows {image_shapes, widest_items + 1, 2};
    nk::tensor_span<util::u16_t, 2> const video_shape_rows {video_shapes, widest_items + 1, 3};
    std::memset(zero_row.data(), 0, zero_row.size());

    for (slice_t const slice : ticks) {
        std::size_t const items = slice.end - slice.begin;
        failure_t const staged = for_items(
            site.pool, slice.begin, slice.end, [&](std::size_t item, std::size_t thread) noexcept {
                return packer.plan_and_stage(
                    item, plans[item], cells.subspan((item - slice.begin) * stride * cell_bytes, stride * cell_bytes),
                    geometry, thread);
            });
        if (staged.message) return {staged};
        for (std::size_t item = slice.begin; item != slice.end; ++item) {
            offsets[item + 1] = offsets[item] + plans[item].tokens;
            tokens += plans[item].tokens, truncated += plans[item].spanned > plans[item].tokens;
        }
        // Final once staged, so they land before the device work a stream may finish
        if (ragged)
            if (failure_t const landed = site.land(
                    std::as_writable_bytes(landed_offsets.subspan(slice.begin, items + 1)),
                    std::as_bytes(offsets.subspan(slice.begin, items + 1)));
                landed.message)
                return {landed};
        std::size_t const first_row = offsets[slice.begin], slice_tokens = offsets[slice.end] - first_row;
        std::size_t const slice_cells = items * stride;
        for (std::size_t item = 0; item != items; ++item) {
            item_plan_t const& plan = plans[slice.begin + item];
            segment_offsets[item] = static_cast<util::u32_t>(item * stride);
            segment_lengths[item] = plan.tokens;
            segment_modality[item] = packer_type_::modality_k;
            for (std::size_t axis = 0; axis != 2; ++axis) image_shape_rows[item, axis] = plan.shape[axis];
            for (std::size_t axis = 0; axis != 3; ++axis) video_shape_rows[item, axis] = plan.shape[axis];
        }
        segment_offsets[items] = static_cast<util::u32_t>(slice_cells);

        if (slice_tokens) {
            std::size_t const side = geometry.image_patch_side, video_side = geometry.video_patch_side;
            ue::multimodal_batch_view_t batch;
            batch.segment_offsets = {segment_offsets, items + 1};
            batch.segment_lengths = {segment_lengths, items};
            batch.segment_modality = {segment_modality, items};
            batch.image_shapes = {image_shapes, items, 2};
            batch.video_shapes = {video_shapes, items, 3};
            void* const content = cells.data();
            switch (packer_type_::modality_k) {
            case modality_t::text_k: batch.tokens = {static_cast<util::token_id_t*>(content), 1, slice_cells}; break;
            case modality_t::image_k:
                batch.images = {static_cast<util::pixel_t*>(content),
                                {1, slice_cells, side, side, geometry.image_channels}};
                break;
            case modality_t::video_k:
                batch.videos = {
                    static_cast<util::pixel_t*>(content),
                    {1, slice_cells, geometry.video_tube_frames, video_side, video_side, geometry.video_channels}};
                break;
            case modality_t::audio_k:
                batch.audio_samples = {static_cast<util::f32_t*>(content),
                                       {1, slice_cells, geometry.audio_chunk_samples}};
                break;
            }
            ue::outputs_t outputs {surfaces.embeddings.slice(slice.begin, items),
                                   surfaces.states.slice(first_row, slice_tokens),
                                   surfaces.token_vectors.slice(first_row, slice_tokens),
                                   {}};
            if (failure_t const encoded = site.encode(batch, cells, offsets.subspan(slice.begin, items + 1), stride,
                                                      outputs, choices.slice(slice.begin, items));
                encoded.message)
                return {encoded};
        }
        else if (embeddings)
            if (failure_t const landed = land_zero_rows(site, surfaces.embeddings, slice, zero_row); landed.message)
                return {landed};
        if (may_hand_off && slice.end == count) break;
        if (failure_t const finished = site.finish(); finished.message) return {finished};
        if (ticks(slice.end) == continuation_t::cancel_k)
            return {{uform_status_cancelled_k, "The caller's handler stopped the call"}};
    }
    // The views and stats land before a stream may finish the call, which clears them on failure
    uform_scalar_t const scalar = requested.scalar;
    if (requested.embeddings) *requested.embeddings = {embeddings, row_bytes, geometry.hidden, scalar};
    if (requested.states) *requested.states = {{states, row_bytes, geometry.hidden, scalar}, landed_offsets.data()};
    if (requested.token_vectors)
        *requested.token_vectors = {{token_vectors, token_row_bytes, geometry.token_width, scalar},
                                    landed_offsets.data()};
    if constexpr (a_choice_call<arguments_type_>)
        *arguments.probabilities = {probabilities, landed_offsets.data(), uform_scalar_f32_k};
    if (arguments.stats) *arguments.stats = {truncated, tokens};
    if (may_hand_off) return {{uform_status_success_k, nullptr}, finishing};
    if (failure_t const finished = site.finish(); finished.message) return {finished};
    return {{uform_status_success_k, nullptr}};
}

/** A VRAM call through @p verbs : one shard per stream of @p gpus whose device holds one of
 *  @p replicas , planned on the threads and staging pages of @p executor , holding the GPU
 *  executor's claim in its holding call until the call's end, which its stream may reach. Rewinds
 *  @p arena , holding none of @p inputs , once nothing about the placement can refuse the call. */
template <vendored_residency_t residency_, an_encode_call arguments_type_, a_packer packer_type_>
prepared_call_t encode_on_devices(arguments_type_& arguments, packer_type_& packer,
                                  encoder_verbs<residency_> const& verbs,
                                  util::per_gpu_array<vram_replica_t> const& replicas, executor_of<residency_>& gpus,
                                  uform_executor_handle_t& executor, uform_arena_handle_t& arena,
                                  std::initializer_list<void const*> inputs) noexcept {
    // The executor serializes its streams, so a second call on it answers contended
    auto [claim, claim_status] = gpus.claim();
    if (claim_status.failed()) return {{uform_status_contended_k, "Another call holds the executor"}};
    executor.holding_call.device_claim = std::move(claim);
    [[maybe_unused]] auto const caller = util::caller_of(gpu_drivers(), gpus);
    auto& lead = gpus.stream(0);
    executor.staging.rewind();
    // The arena and the pinned pages live on the lead device, where the outputs grow first
    if (lead.bind().failed()) return {vram_site<residency_>::unbound_k};
    vram_site<residency_> site {executor.threads, executor.staging, lead.memory.transfers, lead, verbs,
                                arena.residency};
    for (std::size_t index = 0; index != gpus.size(); ++index) {
        auto& stream = gpus.stream(index);
        util::i32_t const ordinal = listed_ordinal_of<executor_of<residency_>>(stream);
        for (vram_replica_t const& replica : replicas)
            if (replica.ordinal == ordinal &&
                site.shards.push_back({&stream, &replica}) != util::status_code_t::success_k)
                return {{uform_status_internal_k, "More devices than one process drives"}};
    }
    if (!site.shards.size()) return {{uform_status_device_k, "The model holds no replica on the executor"}};
    if (failure_t const refused = rewind_arena(arena, inputs); refused.message) return {refused};
    prepared_call_t const prepared = encode_items(arguments, packer, site, arena);
    if (!std::holds_alternative<std::monostate>(prepared.lead)) return prepared;
    // A failed slice leaves work submitted, which drains before the next call reuses what it reads
    failure_t const drained = site.finish();
    return prepared.outcome.status == uform_status_success_k && drained.message ? prepared_call_t {drained} : prepared;
}

/** Every encode verb's body: refuse, pick where the call computes, rewind the arena, and encode. */
template <an_encode_call arguments_type_, a_packer packer_type_>
prepared_call_t encode_call(arguments_type_& arguments, packer_type_& packer, uform_tape_view_t const& tape,
                            uform_scalar_t element, std::initializer_list<void const*> inputs) noexcept {
    if (failure_t const refused = validate_call(arguments, tape, element); refused.message) return {refused};
    if (failure_t const refused = packer.validate(arguments.model->geometry); refused.message) return {refused};
    if (!arguments.arena) return {{uform_status_uninitialized_k, "The arena must not be null"}};
    uform_arena_t const arena = arguments.arena;
    uform_executor_t const executor = arguments.executor;
    uform_model_handle_t const& model = *arguments.model;

    return std::visit(
        [&]<vendored_residency_t residency_>(encoder_verbs<residency_> const* verbs) noexcept -> prepared_call_t {
            if constexpr (residency_ == vendored_residency_t::ram_k) {
                if (executor && !std::holds_alternative<std::monostate>(executor->device))
                    return {{uform_status_device_k, "A RAM model computes on a RAM executor or none"}};
                if (arena->executor && !std::holds_alternative<std::monostate>(arena->executor->device))
                    return {{uform_status_device_k, "The host cannot write a GPU executor's arena"}};
                if (failure_t const refused = rewind_arena(*arena, inputs); refused.message) return {refused};
                fu::pool_t caller; // empty, so it runs every dispatch on the calling thread
                ram_site_t site {executor ? executor->threads : caller,
                                 *arena,
                                 arena->chunks,
                                 arena->chunks,
                                 *verbs,
                                 model.towers[0].tower,
                                 executor ? executor->scratch_limit : 0};
                return encode_items(arguments, packer, site, *arena);
            }
            else if constexpr (!gpu_vendor_compiled(vendor_of(residency_)))
                return {{uform_status_unsupported_k, "This build drives no GPU of the model's vendor"}};
            else {
                auto* const gpus = executor ? std::get_if<executor_of<residency_>>(&executor->device) : nullptr;
                if (!gpus) return {{uform_status_device_k, "A VRAM model computes on a VRAM executor of its vendor"}};
                if (!arena->executor || !std::holds_alternative<executor_of<residency_>>(arena->executor->device))
                    return {{uform_status_device_k, "The GPU cannot write the arena's memory"}};
                return encode_on_devices(arguments, packer, *verbs, model.towers, *gpus, *executor, *arena, inputs);
            }
        },
        model.tables);
}

#pragma endregion Calls

} // namespace unum::uform
