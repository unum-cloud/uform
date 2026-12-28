/**
 *  @file test/mixer.cu
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Conformance suite for @ref multimodal_batch_mixer_t — the cross-GPU segment shuffle.
 *
 *  Builds the composition root ( @ref mesh_topology_t::bootstrap → per-GPU arenas / streams →
 *  @ref multimem_domain_t → @ref colocated_domain_t → the mixer), fabricates every member's
 *  loaded batch with a token signature distinct per @c (gpu_index,segment,column) — the world
 *  coordinate — runs one mix, and asserts each mixed segment equals its @ref epoch_permutation
 *  source: the routing bijection, the length / modality descriptor travel, and the token content.
 *  One process per host_domain under the same @c UFORM_HOST_DOMAIN_COUNT contract as the base
 *  suite: one node exercises the NVLink multimem_domain alone, two nodes add the InfiniBand
 *  full-batch exchange to same-index landings.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstddef> // `std::size_t`
#include <cstdlib> // `::setenv`, `std::getenv`, `std::atoi` — eager module loading, the host_domain contract

#include <algorithm> // `std::sort`, `std::equal`
#include <utility>   // `std::move`, `std::pair`, `std::to_underlying`
#include <span>      // `std::span`
#include <vector>    // `std::vector`

#include <cuda.h> // `cuInit`, `cuDeviceGetCount`, `cuStreamSynchronize`

#include "uform/utilities/vram_nvidia_memory.hpp"     // `gpu_arena_t`, `gpu_arena_alloc_t`, `pinned_alloc`
#include "uform/utilities/infiniband_collectives.cuh" // `colocated_domain_t`
#include "uform/utilities/mesh.hpp"                   // `mesh_topology_t`, `host_domain_index_from_environment`
#include "uform/utilities/multimem_collectives.cuh"   // `multimem_domain_t`
#include "uform/encoder/multimodal_batch.cuh"         // `multimodal_batch_on_gpu_t`, the shape, the mixer
#include "uform/train/contrastive_relations.cuh"      // `relate_roles`, `contrastive_edges`
#include "uform/utilities/vram_nvidia_schedule.cuh"   // `executor_stream_t`, `copy_host_to_device`
#include "uform/utilities/types.hpp"                  // `epoch_permutation`, `data_step_t`, `token_id_t`, `modality_t`

#include "harness.hpp" // `run_test_case`, `expect_true`

namespace ue = unum::uform::encoder;
using ue::modality_t;
using ue::multimodal_batch_mixer_t;
using ue::multimodal_batch_on_gpu_t;
using ue::multimodal_batch_shape_t;
using ue::segment_role_t;
using namespace unum::uform::utilities;
namespace ut = unum::uform::train;
using namespace unum::uform::test;

/** Segments per member — the routing axis; small, so the whole world permutation is
 *  easy to mirror. */
inline constexpr u32_t segments_per_member_k = 8u;

/** Tokens per segment — a short run whose per-column signature the oracle reproduces exactly. */
inline constexpr u32_t tokens_per_segment_k = 3u;

/** Members to exercise on one box — one multimem_domain's worth, capped by the
 *  visible device count. */
inline constexpr u32_t members_cap_k = 8u;

/** A rank-1 pinned host tensor of @p value_type_ — the sanctioned host staging
 *  / readback buffer. */
template <typename value_type_>
using pinned1_t = nk::tensor<value_type_, pinned_alloc<value_type_>, 1>;

/** The rank-2 twin of @ref pinned1_t . */
template <typename value_type_>
using pinned2_t = nk::tensor<value_type_, pinned_alloc<value_type_>, 2>;

/** The modality of segment @p segment of every member's batch: one picture, and texts. */
[[nodiscard]] static modality_t segment_modality_(u32_t segment) noexcept {
    return segment == 0u ? modality_t::image_k : modality_t::text_k;
}

/** The deterministic token a member's segment writes at a column — distinct per
 *  @c (member,segment,column) so a mislaid route mismatches. Wraps into @ref token_id_t ; the
 *  oracle wraps identically. */
[[nodiscard]] static token_id_t signature_token_(u32_t member, u32_t segment, u32_t column) noexcept {
    return static_cast<token_id_t>((member * 131u + segment) * 17u + column + 1u);
}

/**
 *  @brief Fabricate member @p member 's loaded batch: @ref segments_per_member_k segments of
 *      @ref segment_modality_ , each @ref tokens_per_segment_k columns, packed contiguously into
 *      row 0, tokens carrying @ref signature_token_ . Staged host → device through the pinned +
 *      @ref copy_host_to_device path, synchronized before returning.
 *  @param[in,out] batch The member's loaded batch, its geometry and tokens overwritten.
 *  @param[in] member This member's world coordinate ( @c gpu_index_in_colocated_domain ), folded
 *      into every token signature.
 *  @param[in,out] stream The member's stream the staging enqueues on.
 */
[[nodiscard]] static expected_t fabricate_loaded_(multimodal_batch_on_gpu_t& batch, u32_t member,
                                                  executor_stream_t& stream) noexcept {
    u32_t const S = segments_per_member_k, L = tokens_per_segment_k;
    u32_t const rows = static_cast<u32_t>(batch.tokens.extent(0));
    u32_t const columns = static_cast<u32_t>(batch.tokens.extent(1));

    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "context entry failed for member {}", member);

    pinned1_t<u32_t> offsets = make_zeros<pinned1_t<u32_t>>({static_cast<std::size_t>(S) + 1u});
    pinned1_t<u32_t> lengths = make_zeros<pinned1_t<u32_t>>({S});
    pinned1_t<modality_t> modality = make_zeros<pinned1_t<modality_t>>({S});
    pinned1_t<token_id_t> tokens = make_zeros<pinned1_t<token_id_t>>({static_cast<std::size_t>(rows) * columns});
    if (!offsets || !lengths || !modality || !tokens)
        return expected_t::fail(status_code_t::out_of_memory_k, "loaded fabrication scratch alloc failed");

    for (u32_t s = 0; s != S; ++s) {
        offsets[s] = s * L;
        lengths[s] = L;
        modality[s] = segment_modality_(s);
        for (u32_t j = 0; j != L; ++j) tokens[offsets[s] + j] = signature_token_(member, s, j);
    }
    offsets[S] = S * L;

    if (expected_t staged = copy_host_to_device(offsets.view(), batch.segment_offsets.span(), stream); !staged)
        return staged;
    if (expected_t staged = copy_host_to_device(lengths.view(), batch.segment_lengths.span(), stream); !staged)
        return staged;
    if (expected_t staged = copy_host_to_device(modality.view(), batch.segment_modality.span(), stream); !staged)
        return staged;
    if (expected_t staged = copy_host_to_device(tokens.view(), batch.tokens.span().flatten<1>(), stream); !staged)
        return staged;
    if (CUresult synced = cuStreamSynchronize(native_stream(stream)); synced != CUDA_SUCCESS)
        return cuda_failure(synced, "loaded fabrication sync failed for member {}", member);
    return {};
}

/**
 *  @brief Read member @p member 's mixed batch back and assert every segment equals its
 *      @ref epoch_permutation source: destination @c member · S+s pulls world source @c src , whose
 *      member is @c src/S and segment @c src%S ; the mixed segment must have that source's length,
 *      its modality, the same as every GPU's view of the world tells, and a text's tokens.
 *  @param[in,out] mixed The member's mixed batch to read back.
 *  @param[in] world_modalities The world's modalities as this member holds them.
 *  @param[in] member This member's world coordinate ( @c gpu_index_in_colocated_domain ) — its destination
 *      range's base.
 *  @param[in] member_count The world's member count — the permutation's segment span is @c S·member_count .
 *  @param[in] seed The routing seed the mixer was built with.
 *  @param[in] step The data step the mix ran at.
 *  @param[in,out] stream The member's stream the readback enqueues on.
 */
[[nodiscard]] static expected_t verify_mixed_(multimodal_batch_on_gpu_t& mixed,
                                              nk::tensor_view<modality_t, 2> world_modalities, u32_t member,
                                              u32_t member_count, u64_t seed, data_step_t step,
                                              executor_stream_t& stream) noexcept {
    u32_t const S = segments_per_member_k, L = tokens_per_segment_k;
    u32_t const rows = static_cast<u32_t>(mixed.tokens.extent(0));
    u32_t const columns = static_cast<u32_t>(mixed.tokens.extent(1));

    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "context entry failed for member {}", member);

    pinned1_t<u32_t> offsets = make_zeros<pinned1_t<u32_t>>({static_cast<std::size_t>(S) + 1u});
    pinned1_t<u32_t> lengths = make_zeros<pinned1_t<u32_t>>({S});
    pinned1_t<modality_t> modality = make_zeros<pinned1_t<modality_t>>({S});
    pinned1_t<modality_t> world_modality = make_zeros<pinned1_t<modality_t>>({S});
    pinned1_t<token_id_t> tokens = make_zeros<pinned1_t<token_id_t>>({static_cast<std::size_t>(rows) * columns});
    if (!offsets || !lengths || !modality || !world_modality || !tokens)
        return expected_t::fail(status_code_t::out_of_memory_k, "mixed readback scratch alloc failed");

    if (expected_t read = copy_device_to_host(mixed.segment_offsets.view(), offsets.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.segment_lengths.view(), lengths.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.segment_modality.view(), modality.span(), stream); !read)
        return read;
    if (expected_t read = copy_device_to_host(world_modalities[member, nk::slice], world_modality.span(), stream);
        !read)
        return read;
    if (expected_t read = copy_device_to_host(mixed.tokens.view().flatten<1>(), tokens.span(), stream); !read)
        return read;
    if (CUresult synced = cuStreamSynchronize(native_stream(stream)); synced != CUDA_SUCCESS)
        return cuda_failure(synced, "mixed readback sync failed for member {}", member);

    std::size_t const world = static_cast<std::size_t>(S) * member_count;
    for (u32_t s = 0; s != S; ++s) {
        std::size_t const destination = static_cast<std::size_t>(member) * S + s;
        std::size_t const source = epoch_permutation(seed, step, destination, world);
        u32_t const source_member = static_cast<u32_t>(source / S);
        u32_t const source_segment = static_cast<u32_t>(source % S);
        expect_true(lengths[s] == L, "member {} segment {}: mixed length {} != source length {}", member, s, lengths[s],
                    L);
        expect_true(modality[s] == segment_modality_(source_segment) && world_modality[s] == modality[s],
                    "member {} segment {}: modality {} mixed and {} in the world, from source segment {}", member, s,
                    std::to_underlying(modality[s]), std::to_underlying(world_modality[s]), source_segment);
        if (modality[s] != modality_t::text_k) continue; // a picture routes its pixels, and this batch has none
        u32_t const offset = offsets[s];
        for (u32_t j = 0; j != L; ++j) {
            token_id_t const got = tokens[offset + j];
            token_id_t const want = signature_token_(source_member, source_segment, j);
            expect_true(got == want, "member {} segment {} column {}: token {} != source ({},{}) token {}", member, s,
                        j, got, source_member, source_segment, want);
        }
    }
    return {};
}

/** Assert the routing is a bijection over the world's @c S·member_count segments — every destination maps
 *  to a distinct source — mirroring @ref epoch_permutation host-side so a broken permutation is caught even
 *  before the device gather. */
static void routing_is_a_bijection(u32_t member_count, u64_t seed, data_step_t step) {
    std::size_t const world = static_cast<std::size_t>(segments_per_member_k) * member_count;
    st::basic_vector<u8_t> seen;
    if (!expect_true(!st::failed(seen.resize(world)), "bijection scratch alloc failed")) return;
    for (std::size_t index = 0; index != world; ++index) seen[index] = 0u;
    bool bijection = true;
    for (std::size_t destination = 0; destination != world; ++destination) {
        std::size_t const source = epoch_permutation(seed, step, destination, world);
        if (source >= world || seen[source] != 0u) bijection = false;
        else seen[source] = 1u;
    }
    expect_true(bijection, "the routing must be a bijection over {} world segments", world);
}

/** One segment of a clique batch: where it lies, its clique, and what it was fabricated as. */
struct clique_segment_t {

    /** The segment's flat pack position in its batch's grid. */
    u32_t offset = 0;

    /** The segment's cells, zero for an empty member of its clique. */
    u32_t length = 0;

    /** The segment's clique in its batch. */
    u32_t clique = 0;

    /** The segment's position within its clique, which tells its role. */
    u32_t position = 0;

    modality_t modality = modality_t::text_k;

    /** The member and the segment that sign the tokens, whatever batches they moved through. */
    u32_t signing_member = 0, signing_segment = 0;
};

/** A batch's clique segments in index order, without the PAD tail. */
using clique_segments_t = std::vector<clique_segment_t>;

/** The cliques and the segments one fabricated pattern takes. */
inline constexpr u32_t pattern_cliques_k = 3u, pattern_segments_k = 7u;

/** The role of a fabricated clique's segment at @p position . */
[[nodiscard]] static segment_role_t clique_role_(u32_t position) noexcept {
    segment_role_t const roles[] = {segment_role_t::positive_target_k, segment_role_t::positive_anchor_k,
                                    segment_role_t::negative_anchor_k};
    return roles[position];
}

/** The segments member @p member fabricates, @p patterns times three cliques: an image with two
 *  texts, a text alone, and two texts around an empty member. Texts go back to earlier rows with
 *  room. Every second image becomes a @p second_media . */
[[nodiscard]] static clique_segments_t fabricated_segments_(u32_t member, u32_t patterns, modality_t second_media) {
    clique_segment_t const pattern[] = {
        {.length = 5, .clique = 0, .position = 0, .modality = modality_t::image_k},
        {.length = 8, .clique = 0, .position = 1},
        {.length = 7, .clique = 0, .position = 2},
        {.length = 9, .clique = 1, .position = 0},
        {.length = 10, .clique = 2, .position = 0},
        {.length = 0, .clique = 2, .position = 1},
        {.length = 6, .clique = 2, .position = 2},
    };
    clique_segments_t segments;
    u32_t cursor = 0;
    for (u32_t repeat = 0; repeat != patterns; ++repeat)
        for (clique_segment_t segment : pattern) {
            segment.offset = cursor, segment.clique += repeat * pattern_cliques_k;
            segment.signing_member = member, segment.signing_segment = static_cast<u32_t>(segments.size());
            if (repeat % 2u && segment.modality == modality_t::image_k) segment.modality = second_media;
            cursor += segment.length;
            segments.push_back(segment);
        }
    return segments;
}

/**
 *  @brief Write @p segments into @p batch with their tokens, the tail PAD of zero length. Mirrors
 *      @ref fabricate_loaded_ 's staging.
 *  @param[in,out] batch The member's loaded batch, its geometry, cliques, and tokens overwritten.
 *  @param[in] segments What to write.
 *  @param[in] pad_clique The clique of a PAD, one past the batch's last.
 *  @param[in,out] stream The member's stream the staging enqueues on.
 */
[[nodiscard]] static expected_t stage_cliques_(multimodal_batch_on_gpu_t& batch, clique_segments_t const& segments,
                                               u32_t pad_clique, executor_stream_t& stream) noexcept {
    std::size_t const S = batch.segment_lengths.extent(0);
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "context entry failed");

    pinned1_t<u32_t> offsets = make_zeros<pinned1_t<u32_t>>({S + 1u});
    pinned1_t<u32_t> lengths = make_zeros<pinned1_t<u32_t>>({S});
    pinned1_t<modality_t> modality = make_zeros<pinned1_t<modality_t>>({S});
    pinned1_t<u32_t> cliques = make_zeros<pinned1_t<u32_t>>({S});
    pinned1_t<segment_role_t> roles = make_zeros<pinned1_t<segment_role_t>>({S});
    std::size_t const cells = batch.tokens.extent(0) * batch.tokens.extent(1), C = batch.segment_choices.extent(1);
    pinned1_t<token_id_t> tokens = make_zeros<pinned1_t<token_id_t>>({cells});
    pinned1_t<f32_t> samples = make_zeros<pinned1_t<f32_t>>({cells});
    pinned2_t<token_id_t> choices = make_zeros<pinned2_t<token_id_t>>({S, C});
    pinned2_t<f32_t> targets = make_zeros<pinned2_t<f32_t>>({S, C});
    if (!offsets || !lengths || !modality || !cliques || !roles || !tokens || !samples || !choices || !targets)
        return expected_t::fail(status_code_t::out_of_memory_k, "clique staging scratch alloc failed");

    u32_t end = 0;
    for (std::size_t index = 0; index != segments.size(); ++index) {
        clique_segment_t const& segment = segments[index];
        offsets[index] = segment.offset, lengths[index] = segment.length, cliques[index] = segment.clique;
        modality[index] = segment.modality, roles[index] = clique_role_(segment.position);
        end = fu::max_of(end, segment.offset + segment.length);
        for (u32_t choice = 0; choice != C; ++choice) {
            choices[index, choice] = signature_token_(segment.signing_member, segment.signing_segment, choice);
            targets[index, choice] = static_cast<f32_t>(choices[index, choice]);
        }
        for (u32_t column = 0; column != segment.length; ++column) {
            token_id_t const token = signature_token_(segment.signing_member, segment.signing_segment, column);
            if (segment.modality == modality_t::text_k) tokens[segment.offset + column] = token;
            else if (segment.modality == modality_t::audio_k)
                samples[segment.offset + column] = static_cast<f32_t>(token);
        }
    }
    for (std::size_t pad = segments.size(); pad != S; ++pad) offsets[pad] = end, cliques[pad] = pad_clique;
    offsets[S] = end;

    if (expected_t staged = copy_host_to_device(offsets.view(), batch.segment_offsets.span(), stream); !staged)
        return staged;
    if (expected_t staged = copy_host_to_device(lengths.view(), batch.segment_lengths.span(), stream); !staged)
        return staged;
    if (expected_t staged = copy_host_to_device(modality.view(), batch.segment_modality.span(), stream); !staged)
        return staged;
    if (expected_t staged = copy_host_to_device(cliques.view(), batch.segment_clique.span(), stream); !staged)
        return staged;
    if (expected_t staged = copy_host_to_device(roles.view(), batch.segment_role.span(), stream); !staged)
        return staged;
    expected_t staged = copy_host_to_device(tokens.view(), batch.tokens.span().flatten<1>(), stream);
    if (staged) staged = copy_host_to_device(samples.view(), batch.audio_samples.span().flatten<1>(), stream);
    if (staged)
        staged = copy_host_to_device(choices.view().flatten<1>(), batch.segment_choices.span().flatten<1>(), stream);
    if (staged)
        staged = copy_host_to_device(targets.view().flatten<1>(), batch.segment_choice_targets.span().flatten<1>(),
                                     stream);
    if (!staged) return staged;
    if (CUresult synced = cuStreamSynchronize(native_stream(stream)); synced != CUDA_SUCCESS)
        return cuda_failure(synced, "clique staging sync failed");
    return {};
}

/** The order a mixed batch numbers its segments in: a step's by offset, a per-card
 *  mix's by clique. */
enum class numbering_t : u8_t { by_offset_k, by_clique_k };

/** What a mix should deliver to one destination: the placed segments, and the live ones of the
 *  cliques that found no room. */
struct mirrored_mix_t {
    clique_segments_t segments {};
    u32_t dropped = 0;
};

/**
 *  @brief Host-mirror the clique-cohesive geometry walk for @p destination — the same
 *      trial-then-commit placement the kernel runs, over the loaders' own
 *      @ref ue::first_row_with_room . A clique that cannot land whole is skipped whole, exactly as
 *      the kernel drops it, and a later one may still land.
 *  @param[in] sources Every source batch's segments, by world coordinate.
 *  @param[in] destination The destination's world coordinate — its window of the world's cells.
 *  @param[in] shape The batches' shape.
 *  @param[in] seed The routing seed the mix ran with.
 *  @param[in] step The data step the mix ran at.
 *  @param[in] numbering The order the segments are numbered in.
 */
[[nodiscard]] static mirrored_mix_t mirror_mix_(std::span<clique_segments_t const> sources, std::size_t destination,
                                                multimodal_batch_shape_t const& shape, u64_t seed, data_step_t step,
                                                numbering_t numbering) {
    u32_t const columns_per_row = shape.max_columns_per_row;
    auto const cells_of = [&](clique_segment_t const& segment) noexcept {
        return segment.modality == modality_t::text_k ? segment.length
                                                      : ue::media_cells(segment.modality, columns_per_row);
    };
    u64_t total_cells = 0, walked_cells = 0;
    for (clique_segments_t const& source : sources)
        for (clique_segment_t const& segment : source) total_cells += cells_of(segment);
    u64_t const window_begin = total_cells * destination / sources.size();
    u64_t const window_end = total_cells * (destination + 1u) / sources.size();
    std::size_t const world_cliques = std::size_t {shape.max_cliques_per_gpu} * sources.size();

    mirrored_mix_t mirror;
    std::vector<u32_t> room;
    u32_t clips = 0, stills = 0, landed_cliques = 0;
    for (std::size_t world_rank = 0; world_rank != world_cliques && walked_cells < window_end; ++world_rank) {
        std::size_t const world_clique = epoch_permutation(seed, step, world_rank, world_cliques);
        clique_segments_t clique;
        u64_t const clique_begin = walked_cells;
        for (clique_segment_t const& segment : sources[world_clique / shape.max_cliques_per_gpu])
            if (segment.clique == world_clique % shape.max_cliques_per_gpu && segment.length != 0u)
                clique.push_back(segment), walked_cells += cells_of(segment);
        if (clique_begin < window_begin || clique.empty()) continue;

        std::vector<u32_t> trial_room = room;
        u32_t trial_clips = clips, trial_stills = stills;
        for (clique_segment_t& segment : clique) {
            segment.clique = landed_cliques;
            if (segment.modality != modality_t::text_k) {
                u32_t& cursor = segment.modality == modality_t::video_k ? trial_clips : trial_stills;
                segment.offset = round_up_to_multiple(cursor, cells_of(segment));
                cursor = segment.offset + segment.length;
                continue;
            }
            u32_t const opened = static_cast<u32_t>(trial_room.size());
            u32_t const row = ue::first_row_with_room(trial_room.data(), opened, segment.length);
            if (row == opened) trial_room.push_back(columns_per_row);
            segment.offset = (row + 1u) * columns_per_row - trial_room[row];
            trial_room[row] -= segment.length;
        }
        if (divide_round_up(trial_clips, columns_per_row) + divide_round_up(trial_stills, columns_per_row) +
                    trial_room.size() >
                shape.max_rows_per_gpu ||
            mirror.segments.size() + clique.size() > shape.max_segments_per_gpu) {
            mirror.dropped += static_cast<u32_t>(clique.size());
            continue;
        }
        mirror.segments.insert(mirror.segments.end(), clique.begin(), clique.end());
        room = trial_room, clips = trial_clips, stills = trial_stills, ++landed_cliques;
    }
    // The stills' rows follow the clips', and the texts' both.
    u32_t const stills_begin = round_up_to_multiple(clips, columns_per_row);
    u32_t const trail_begin = stills_begin + round_up_to_multiple(stills, columns_per_row);
    for (clique_segment_t& segment : mirror.segments)
        if (segment.modality != modality_t::video_k)
            segment.offset += segment.modality == modality_t::text_k ? trail_begin : stills_begin;
    if (numbering == numbering_t::by_offset_k)
        std::sort(
            mirror.segments.begin(), mirror.segments.end(),
            [](clique_segment_t const& left, clique_segment_t const& right) { return left.offset < right.offset; });
    return mirror;
}

/** Assert that a step batch's offsets ascend without overlap, and that @ref relate_roles names, for
 *  every segment, the others of its clique that attract it and repel it, however far apart. */
static void check_step_batch_(u32r1_view_t offsets, u32r1_view_t lengths, u32r1_view_t cliques,
                              nk::tensor_view<segment_role_t, 1> roles) {
    u32_t const S = static_cast<u32_t>(lengths.extent(0));
    for (u32_t s = 0; s != S; ++s)
        expect_true(offsets[s] + lengths[s] <= offsets[s + 1u], "segment {} ends at {}, past the next one's {}", s,
                    offsets[s] + lengths[s], offsets[s + 1u]);
    auto [edges, status] = ut::contrastive_edges<nk::aligned_allocator<b8_t>>::make(S,
                                                                                    ut::relation_edges_capacity(S, 3u));
    if (!expect_true(status, "edges: {}", status.description_)) return;
    if (expected_t related = ut::relate_roles(cliques, roles, lengths, {}, 0u, edges);
        !expect_true(related, "relate: {}", related.description_))
        return;
    ut::contrastive_edges_view_t const attract = edges.attract(), repel = edges.repel();
    for (u32_t s = 0; s != S; ++s) {
        std::vector<u32_t> attracted, repelled;
        for (u32_t other = 0; other != S; ++other) {
            if (other == s || lengths[s] == 0u || lengths[other] == 0u || cliques[s] != cliques[other]) continue;
            bool const is_negative_anchor = roles[s] == segment_role_t::negative_anchor_k,
                       other_is_negative_anchor = roles[other] == segment_role_t::negative_anchor_k;
            if (!is_negative_anchor && !other_is_negative_anchor) attracted.push_back(other);
            else if ((is_negative_anchor ? roles[other] : roles[s]) == segment_role_t::positive_target_k)
                repelled.push_back(other);
        }
        u32_t const* const attract_ids = attract.ids.data();
        u32_t const* const repel_ids = repel.ids.data();
        expect_true(std::equal(attracted.begin(), attracted.end(), attract_ids + attract.offsets[s],
                               attract_ids + attract.offsets[s + 1u]) &&
                        std::equal(repelled.begin(), repelled.end(), repel_ids + repel.offsets[s],
                                   repel_ids + repel.offsets[s + 1u]),
                    "segment {} of clique {} names other segments than its clique's", s, cliques[s]);
    }
}

/**
 *  @brief Read a mixed batch of cliques back and assert it equals @p mirror exactly.
 *
 *  It checks every placed segment's offset, length, destination-local clique, modality, role,
 *  choices and tokens or audio samples, and a zero-length, no-clique tail at the last one's end —
 *  so a dropped clique is dropped @b whole and a surviving one is intact.
 *
 *  @param[in,out] mixed The mixed batch to read back.
 *  @param[in] mirror What it should hold, and the dropped segments it should have counted.
 *  @param[in] pad_clique The clique of a PAD, one past the batch's last.
 *  @param[in] numbering The order the segments are numbered in.
 *  @param[in,out] stream The member's stream the readback enqueues on.
 */
[[nodiscard]] static expected_t verify_cliques_(multimodal_batch_on_gpu_t& mixed, mirrored_mix_t const& mirror,
                                                u32_t pad_clique, numbering_t numbering,
                                                executor_stream_t& stream) noexcept {
    std::size_t const S = mixed.segment_lengths.extent(0);
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "context entry failed");

    pinned1_t<u32_t> offsets = make_uninitialized<pinned1_t<u32_t>>({S + 1u});
    pinned1_t<u32_t> lengths = make_uninitialized<pinned1_t<u32_t>>({S});
    pinned1_t<u32_t> cliques = make_uninitialized<pinned1_t<u32_t>>({S});
    pinned1_t<modality_t> modality = make_uninitialized<pinned1_t<modality_t>>({S});
    pinned1_t<segment_role_t> roles = make_uninitialized<pinned1_t<segment_role_t>>({S});
    pinned1_t<u32_t> dropped = make_uninitialized<pinned1_t<u32_t>>({3});
    std::size_t const cells = mixed.tokens.extent(0) * mixed.tokens.extent(1), C = mixed.segment_choices.extent(1);
    pinned1_t<token_id_t> tokens = make_uninitialized<pinned1_t<token_id_t>>({cells});
    pinned1_t<f32_t> samples = make_uninitialized<pinned1_t<f32_t>>({cells});
    pinned2_t<token_id_t> choices = make_uninitialized<pinned2_t<token_id_t>>({S, C});
    pinned2_t<f32_t> targets = make_uninitialized<pinned2_t<f32_t>>({S, C});
    if (!offsets || !lengths || !cliques || !modality || !roles || !dropped || !tokens || !samples || !choices ||
        !targets)
        return expected_t::fail(status_code_t::out_of_memory_k, "clique readback scratch alloc failed");

    if (expected_t read = copy_device_to_host(mixed.segment_offsets.view(), offsets.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.segment_lengths.view(), lengths.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.segment_clique.view(), cliques.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.segment_modality.view(), modality.span(), stream); !read)
        return read;
    if (expected_t read = copy_device_to_host(mixed.segment_role.view(), roles.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.dropped.view(), dropped.span(), stream); !read) return read;
    expected_t read = copy_device_to_host(mixed.tokens.view().flatten<1>(), tokens.span(), stream);
    if (read) read = copy_device_to_host(mixed.audio_samples.view().flatten<1>(), samples.span(), stream);
    if (read)
        read = copy_device_to_host(mixed.segment_choices.view().flatten<1>(), choices.span().flatten<1>(), stream);
    if (read)
        read = copy_device_to_host(mixed.segment_choice_targets.view().flatten<1>(), targets.span().flatten<1>(),
                                   stream);
    if (!read) return read;
    if (CUresult synced = cuStreamSynchronize(native_stream(stream)); synced != CUDA_SUCCESS)
        return cuda_failure(synced, "clique readback sync failed");

    expect_true(dropped[0] == mirror.dropped, "counted {} dropped segments, the mirror drops {}", dropped[0],
                mirror.dropped);
    u32_t end = 0;
    for (std::size_t s = 0; s != mirror.segments.size(); ++s) {
        clique_segment_t const& want = mirror.segments[s];
        expect_true(offsets[s] == want.offset && lengths[s] == want.length && cliques[s] == want.clique,
                    "segment {}: placed (offset={},length={},clique={}) != mirror ({},{},{})", s, offsets[s],
                    lengths[s], cliques[s], want.offset, want.length, want.clique);
        expect_true(modality[s] == want.modality && roles[s] == clique_role_(want.position),
                    "segment {}: modality {} and role {} are not its source's", s, std::to_underlying(modality[s]),
                    std::to_underlying(roles[s]));
        end = fu::max_of(end, want.offset + want.length);
        for (u32_t choice = 0; choice != C; ++choice) {
            token_id_t const want_choice = signature_token_(want.signing_member, want.signing_segment, choice);
            expect_true(choices[s, choice] == want_choice && targets[s, choice] == static_cast<f32_t>(want_choice),
                        "segment {}: choice {} and its target are not source ({},{})'s", s, choice, want.signing_member,
                        want.signing_segment);
        }
        if (want.modality != modality_t::text_k && want.modality != modality_t::audio_k) continue;
        for (u32_t column = 0; column != want.length; ++column) {
            token_id_t const got = want.modality == modality_t::text_k
                                       ? tokens[want.offset + column]
                                       : static_cast<token_id_t>(samples[want.offset + column]);
            token_id_t const want_token = signature_token_(want.signing_member, want.signing_segment, column);
            expect_true(got == want_token, "segment {} column {}: token {} != source ({},{}) token {}", s, column, got,
                        want.signing_member, want.signing_segment, want_token);
        }
    }
    for (std::size_t s = mirror.segments.size(); s != S; ++s)
        expect_true(lengths[s] == 0u && cliques[s] == pad_clique && offsets[s] == end,
                    "segment {}: the tail must be a no-clique PAD at {} (offset={} length={} clique={})", s, end,
                    offsets[s], lengths[s], cliques[s]);
    expect_true(offsets[S] == end, "the table ends at {}, not {}", offsets[S], end);
    if (numbering == numbering_t::by_offset_k)
        check_step_batch_(offsets.view(), lengths.view(), cliques.view(), roles.view());
    return {};
}

/** One tier's per-member surfaces — the movable half of the world stand-up both tiers share;
 *  the domains and the mixer pin references into it, so they are constructed in the tier itself
 *  and never moved. */
struct mixer_members_t {

    /** The visible device ordinals, table-shaped for the arena visibility lists. */
    st::basic_vector<i32_t> devices {};

    /** The executor with one stream per member - every fabrication, mix, and readback enqueues
     *  here. */
    cuda_executor_t streams {};

    /** One peer-visible arena per member — the batches and the mixer's scratch live off these. */
    st::basic_vector<gpu_arena_t> arenas {};

    /** Each member's loaded (source) batch. */
    st::basic_vector<multimodal_batch_on_gpu_t> loaded {};

    /** Each member's mixed (destination) batch. */
    st::basic_vector<multimodal_batch_on_gpu_t> mixed {};
};

/** Stand up @p member_count members' streams, peer-visible arenas, and loaded / mixed batches at
 *  @p shape — the bring-up both mixer tiers share; fabrication and the domains stay tier-local. */
[[nodiscard]] static expected<mixer_members_t> stand_up_members_(u32_t member_count,
                                                                 multimodal_batch_shape_t shape) noexcept {
    using result_t = expected<mixer_members_t>;
    mixer_members_t members;
    if (st::failed(members.devices.resize(member_count)))
        return result_t::fail(status_code_t::out_of_memory_k, "device table alloc failed");
    for (u32_t member = 0; member != member_count; ++member) members.devices[member] = static_cast<i32_t>(member);
    auto [streams, spawn_status] = spawn_test_executor({members.devices.data(), member_count});
    if (!spawn_status) return result_t::fail(std::move(spawn_status));
    members.streams = std::move(streams);
    if (st::failed(members.arenas.reserve(member_count)) || st::failed(members.loaded.reserve(member_count)) ||
        st::failed(members.mixed.reserve(member_count)))
        return result_t::fail(status_code_t::out_of_memory_k, "per-member table reservation failed");
    for (u32_t member = 0; member != member_count; ++member) {
        [[maybe_unused]] status_t const gpu_scope = (members.streams.stream(member)).bind();
        auto [arena, make_arena_status] = gpu_arena_t::make(static_cast<int>(member), 512ull << 20, members.devices);
        if (!make_arena_status) return result_t::fail(std::move(make_arena_status));
        if (st::failed(members.arenas.push_back(std::move(arena))))
            return result_t::fail(status_code_t::out_of_memory_k, "member {} arena append failed", member);
        auto [loaded_batch, make_loaded_batch_status] = multimodal_batch_on_gpu_t::make(
            gpu_arena_alloc_t {members.arenas[member]}, shape);
        if (!make_loaded_batch_status) return result_t::fail(std::move(make_loaded_batch_status));
        if (st::failed(members.loaded.push_back(std::move(loaded_batch))))
            return result_t::fail(status_code_t::out_of_memory_k, "member {} loaded batch append failed", member);
        auto [mixed_batch, make_mixed_batch_status] = multimodal_batch_on_gpu_t::make(
            gpu_arena_alloc_t {members.arenas[member]}, shape);
        if (!make_mixed_batch_status) return result_t::fail(std::move(make_mixed_batch_status));
        if (st::failed(members.mixed.push_back(std::move(mixed_batch))))
            return result_t::fail(status_code_t::out_of_memory_k, "member {} mixed batch append failed", member);
        expected_t zeroed = zero_async(members.loaded[member].dropped.span(), members.streams.stream(member));
        if (zeroed) zeroed = zero_async(members.mixed[member].dropped.span(), members.streams.stream(member));
        if (!zeroed) return result_t::fail(std::move(zeroed));
    }
    return result_t {std::move(members)};
}

/**
 *  @brief The mixer tier: stand up the domains over every visible GPU — one process per
 *      host_domain, reading the same @c UFORM_HOST_DOMAIN_COUNT contract as the base suite, so a
 *      two-node run exercises the InfiniBand full-batch exchange.
 *
 *  It fabricates each member's loaded batch under its @b global member signature, runs one mix
 *  through the eager overload, and verifies every mixed segment against its world source. Skips
 *  cleanly when the box cannot host a multicast multimem_domain (the make fails loudly).
 */
static case_result_t test_routes_segments() {
    int device_count = 0;
    if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count < 1)
        return case_result_t::skipped(no_gpu_device_k);
    u32_t const member_count = fu::min_of<u32_t>(static_cast<u32_t>(device_count), members_cap_k);
    u64_t const seed = 0xA5A5C0FFEEULL;
    data_step_t const step {1u};

    u32_t const host_domain_index = host_domain_index_from_environment();
    u32_t const host_domain_count = host_domain_count_from_environment();
    auto [topology, bootstrap_status] = mesh_topology_t::bootstrap(host_domain_index, host_domain_count,
                                                                   &pause_between_polls, member_count);
    if (!expect_true(bootstrap_status, "mesh bootstrap: {}", bootstrap_status.description_)) return {};
    // The routing world spans every multimem_domain's members; this domain's GPUs cover the world
    // coordinates [first, first + member_count) the signatures and the oracle both use.
    u32_t const world_member_count = member_count * host_domain_count;
    u32_t const first_gpu_index_in_colocated_domain = topology.shape.gpu_index_of_multimem_member(
        topology.multimem_domain_index(), 0u);

    multimodal_batch_shape_t shape;
    shape.max_rows_per_gpu = 8u; // half a row for each segment of any draw, were they all pictures
    shape.max_segments_per_gpu = segments_per_member_k;
    shape.max_columns_per_row = 64u; // more than a member's tokens, so no text jumps a row

    auto [members, stand_up_status] = stand_up_members_(member_count, shape);
    if (!expect_true(stand_up_status, "member stand-up: {}", stand_up_status.description_)) return {};
    for (u32_t member = 0; member != member_count; ++member)
        if (expected_t built = fabricate_loaded_(members.loaded[member], first_gpu_index_in_colocated_domain + member,
                                                 members.streams.stream(member));
            !expect_true(built, "fabricate loaded on GPU {}: {}", member, built.description_))
            return {};

    routing_is_a_bijection(world_member_count, seed, step);

    auto [multimem, make_multimem_status] = multimem_domain_t::make(
        topology, members.devices, 1024u + multimodal_batch_mixer_t::payload_scalars_needed(shape, topology.shape),
        members.streams, wait_limit_k.count());
    if (!expect_true(make_multimem_status, "multimem_domain make (needs multicast capability): {}",
                     make_multimem_status.description_))
        return {};
    auto [colocated, make_colocated_status] = colocated_domain_t::make(topology);
    if (!expect_true(make_colocated_status, "colocated_domain make: {}", make_colocated_status.description_)) return {};
    auto [mixer, make_mixer_status] = multimodal_batch_mixer_t::make(multimem, colocated, members.arenas, shape, seed,
                                                                     members.streams);
    if (!expect_true(make_mixer_status, "mixer make: {}", make_mixer_status.description_)) return {};

    std::span<multimodal_batch_on_gpu_t const> const loaded_view = members.loaded;
    if (expected_t mixed_ok = mixer(step, loaded_view, members.mixed, members.streams);
        !expect_true(mixed_ok, "the mix should run: {}", mixed_ok.description_))
        return {};

    for (u32_t member = 0; member != member_count; ++member)
        if (expected_t verified = verify_mixed_(members.mixed[member], mixer.world_modalities(member),
                                                first_gpu_index_in_colocated_domain + member, world_member_count, seed,
                                                step, members.streams.stream(member));
            !verified)
            expect_true(false, "verify mixed on GPU {}: {}", member, verified.description_);
    return {};
}

/**
 *  @brief The clique-cohesion tier: the same bring-up as @ref test_routes_segments but with a
 *      nonzero clique budget, clique fabrication, and the exact host mirror of the clique walk
 *      as the oracle.
 *
 *  Runs @p rows × @p columns_per_row roomy, where cliques drop whole for want of segments alone,
 *  tight, where they do for want of rows and later ones still land, tall, where texts open more
 *  rows than the 32 a warp reads at once and a dropped clique's trial would mislead a later one,
 *  and wide, where clips as the @p second_media align apart from images. Every source batch
 *  stays valid — only the receive side can overflow. One GPU then deals its batches among
 *  themselves, as a fill of several entries does, and a last mix routes such deals across the
 *  GPUs into a step's batch.
 */
static case_result_t test_routes_cliques(u32_t rows, u32_t columns_per_row, u32_t patterns, modality_t second_media) {
    int device_count = 0;
    if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count < 1)
        return case_result_t::skipped(no_gpu_device_k);
    u32_t const member_count = fu::min_of<u32_t>(static_cast<u32_t>(device_count), members_cap_k);
    u64_t const seed = 0xBA65C0FFEEULL;
    data_step_t const step {23u}; // whose permutation drops cliques for either reason

    u32_t const host_domain_index = host_domain_index_from_environment();
    u32_t const host_domain_count = host_domain_count_from_environment();
    auto [topology, bootstrap_status] = mesh_topology_t::bootstrap(host_domain_index, host_domain_count,
                                                                   &pause_between_polls, member_count);
    if (!expect_true(bootstrap_status, "mesh bootstrap: {}", bootstrap_status.description_)) return {};
    u32_t const world_member_count = member_count * host_domain_count;
    u32_t const first_gpu_index_in_colocated_domain = topology.shape.gpu_index_of_multimem_member(
        topology.multimem_domain_index(), 0u);

    multimodal_batch_shape_t shape;
    shape.max_rows_per_gpu = rows;
    shape.max_segments_per_gpu = pattern_segments_k * patterns;
    shape.max_columns_per_row = columns_per_row;
    shape.max_cliques_per_gpu = shape.max_segments_per_gpu; // one-text cliques fill a table as fast as segments
    shape.max_choices_per_segment = 2u, shape.audio.chunk_samples = 1u;
    u32_t const pad_clique = shape.max_cliques_per_gpu;

    std::vector<clique_segments_t> sources;
    for (u32_t member = 0; member != world_member_count; ++member)
        sources.push_back(fabricated_segments_(member, patterns, second_media));
    auto [members, stand_up_status] = stand_up_members_(member_count, shape);
    if (!expect_true(stand_up_status, "member stand-up: {}", stand_up_status.description_)) return {};
    for (u32_t member = 0; member != member_count; ++member)
        if (expected_t staged = stage_cliques_(members.loaded[member],
                                               sources[first_gpu_index_in_colocated_domain + member], pad_clique,
                                               members.streams.stream(member));
            !expect_true(staged, "stage clique on GPU {}: {}", member, staged.description_))
            return {};

    auto [multimem, make_multimem_status] = multimem_domain_t::make(
        topology, members.devices, 1024u + multimodal_batch_mixer_t::payload_scalars_needed(shape, topology.shape),
        members.streams, wait_limit_k.count());
    if (!expect_true(make_multimem_status, "multimem_domain make (needs multicast capability): {}",
                     make_multimem_status.description_))
        return {};
    auto [colocated, make_colocated_status] = colocated_domain_t::make(topology);
    if (!expect_true(make_colocated_status, "colocated_domain make: {}", make_colocated_status.description_)) return {};
    auto [mixer, make_mixer_status] = multimodal_batch_mixer_t::make(multimem, colocated, members.arenas, shape, seed,
                                                                     members.streams);
    if (!expect_true(make_mixer_status, "mixer make: {}", make_mixer_status.description_)) return {};

    std::span<multimodal_batch_on_gpu_t const> const loaded_view = members.loaded;
    if (expected_t mixed_ok = mixer(step, loaded_view, members.mixed, members.streams);
        !expect_true(mixed_ok, "the clique mix should run: {}", mixed_ok.description_))
        return {};

    for (u32_t member = 0; member != member_count; ++member)
        if (expected_t verified = verify_cliques_(members.mixed[member],
                                                  mirror_mix_(sources, first_gpu_index_in_colocated_domain + member,
                                                              shape, seed, step, numbering_t::by_offset_k),
                                                  pad_clique, numbering_t::by_offset_k, members.streams.stream(member));
            !verified)
            expect_true(false, "verify clique on GPU {}: {}", member, verified.description_);

    executor_stream_t& stream = members.streams.stream(0);
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    gpu_arena_alloc<u32_t> const alloc {members.arenas[0]};
    u32r1_tensor_arena_t routes;
    u32r2_tensor_arena_t clique_cells, clique_first, text_rows;
    if (!expect_true(allocate_uninitialized(routes, {std::size_t {shape.max_segments_per_gpu}}, alloc) &&
                         allocate_uninitialized(clique_cells, {std::size_t {2}, pad_clique}, alloc) &&
                         allocate_uninitialized(clique_first, {std::size_t {2}, pad_clique}, alloc) &&
                         allocate_uninitialized(text_rows, {std::size_t {3}, std::size_t {rows} + 1u}, alloc),
                     "the deal's scratch should allocate"))
        return {};
    auto [deals, make_deals_status] = stand_up_members_(1u, shape);
    if (!expect_true(make_deals_status, "deal stand-up: {}", make_deals_status.description_)) return {};
    st::basic_vector<multimodal_batch_on_gpu_t> filled;
    if (!expect_true(!st::failed(filled.push_back(std::move(deals.loaded[0]))) &&
                         !st::failed(filled.push_back(std::move(deals.mixed[0]))),
                     "the filled batches should append"))
        return {};
    clique_segments_t const filled_segments[2] = {fabricated_segments_(0u, patterns, second_media),
                                                  fabricated_segments_(1u, patterns, second_media)};
    for (u32_t batch = 0; batch != 2u; ++batch)
        if (expected_t staged = stage_cliques_(filled[batch], filled_segments[batch], pad_clique, stream);
            !expect_true(staged, "stage filled batch {}: {}", batch, staged.description_))
            return {};
    // One batch dealt alone, then both of a fill, whose first deal stays loaded for the mix below.
    for (auto const& [count, destination] : {std::pair {1u, 0u}, std::pair {2u, 1u}, std::pair {2u, 0u}}) {
        expected_t dealt = ue::mix_batches(std::span {filled}.first(count), destination, shape, step, seed,
                                           routes.span(), clique_cells.span(), clique_first.span(), text_rows.span(),
                                           members.loaded[0], stream);
        if (dealt)
            dealt = verify_cliques_(members.loaded[0],
                                    mirror_mix_(std::span {filled_segments}.first(count), destination, shape, seed,
                                                step, numbering_t::by_clique_k),
                                    pad_clique, numbering_t::by_clique_k, stream);
        expect_true(dealt, "deal {} of {} batches: {}", destination, count, dealt.description_);
    }

    // The step's mix of every GPU's deal: GPU 0 reads its own, and the others the same as staged.
    data_step_t const next_step {step.ordinal + 1u};
    mirrored_mix_t const deal = mirror_mix_(filled_segments, 0u, shape, seed, step, numbering_t::by_clique_k);
    std::vector<clique_segments_t> const deals_of_world(world_member_count, deal.segments);
    for (u32_t member = 0; member != member_count; ++member) {
        expected_t staged = zero_async(members.mixed[member].dropped.span(), members.streams.stream(member));
        if (staged && member != 0u)
            staged = stage_cliques_(members.loaded[member], deal.segments, pad_clique, members.streams.stream(member));
        if (!expect_true(staged, "stage the deal on GPU {}: {}", member, staged.description_)) return {};
    }
    if (expected_t mixed_ok = mixer(next_step, loaded_view, members.mixed, members.streams);
        !expect_true(mixed_ok, "the mix of deals should run: {}", mixed_ok.description_))
        return {};
    for (u32_t member = 0; member != member_count; ++member) {
        mirrored_mix_t mirror = mirror_mix_(deals_of_world, first_gpu_index_in_colocated_domain + member, shape, seed,
                                            next_step, numbering_t::by_offset_k);
        mirror.dropped += member == 0u ? deal.dropped : 0u; // the loaded batch's own drops add up
        if (expected_t verified = verify_cliques_(members.mixed[member], mirror, pad_clique, numbering_t::by_offset_k,
                                                  members.streams.stream(member));
            !verified)
            expect_true(false, "verify the mix of deals on GPU {}: {}", member, verified.description_);
    }
    return {};
}

int main(int argc, char** argv) {
    // The mixer runs eagerly (no captured graph) and its barrier is a device spin. Under CUDA's
    // default lazy module loading, the first kernel launched after the barrier blocks on its module
    // load while the barrier already spins — stranding the single host thread that still owes the
    // other members' arrivals. Eager loading resolves every module up front, so the post-barrier
    // launch never touches the loader. The suite initializes CUDA, so the setting lands before it.
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    start_test_run(argc, argv);
    [[maybe_unused]] CUresult const initialized = cuInit(0); // a failure leaves no device to count, so each case skips
    run_test_case("test_routes_segments", test_routes_segments);
    run_test_case("test_routes_cliques(8, 16, 1)", test_routes_cliques, 8u, 16u, 1u, modality_t::image_k);
    run_test_case("test_routes_cliques(4, 12, 1)", test_routes_cliques, 4u, 12u, 1u, modality_t::image_k);
    run_test_case("test_routes_cliques(46, 18, 16)", test_routes_cliques, 46u, 18u, 16u, modality_t::audio_k);
    run_test_case("test_routes_cliques(4, 4096, 8)", test_routes_cliques, 4u, 4096u, 8u, modality_t::video_k);
    return finish_test_run();
}
