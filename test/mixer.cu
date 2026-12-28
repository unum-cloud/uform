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

#include <utility> // `std::move`, `std::to_underlying`
#include <span>    // `std::span`

#include <cuda.h> // `cuInit`, `cuDeviceGetCount`, `cuStreamSynchronize`

#include "uform/utilities/array.hpp"                  // `stack_array`
#include "uform/utilities/vram_nvidia_memory.hpp"     // `gpu_arena_t`, `gpu_arena_alloc_t`, `pinned_alloc`
#include "uform/utilities/infiniband_collectives.cuh" // `colocated_domain_t`
#include "uform/utilities/mesh.hpp"                   // `mesh_topology_t`, `host_domain_index_from_environment`
#include "uform/utilities/multimem_collectives.cuh"   // `multimem_domain_t`
#include "uform/encoder/multimodal_batch.cuh"         // `multimodal_batch_on_gpu_t`, the shape, the mixer
#include "uform/utilities/vram_nvidia_schedule.cuh"   // `executor_stream_t`, `copy_host_to_device`
#include "uform/utilities/types.hpp"                  // `epoch_permutation`, `data_epoch_t`, `token_id_t`, `modality_t`

#include "harness.hpp" // `run_test_case`, `expect_true`

namespace ue = unum::uform::encoder;
using ue::modality_t;
using ue::multimodal_batch_mixer_t;
using ue::multimodal_batch_on_gpu_t;
using ue::multimodal_batch_shape_t;
using ue::segment_role_t;
using namespace unum::uform::utilities;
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
 *  @param[in] epoch The data epoch the mix ran at.
 *  @param[in,out] stream The member's stream the readback enqueues on.
 */
[[nodiscard]] static expected_t verify_mixed_(multimodal_batch_on_gpu_t& mixed,
                                              nk::tensor_view<modality_t, 2> world_modalities, u32_t member,
                                              u32_t member_count, u64_t seed, data_epoch_t epoch,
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
        std::size_t const source = epoch_permutation(seed, epoch, destination, world);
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
static void routing_is_a_bijection(u32_t member_count, u64_t seed, data_epoch_t epoch) {
    std::size_t const world = static_cast<std::size_t>(segments_per_member_k) * member_count;
    st::basic_vector<u8_t> seen;
    if (!expect_true(!st::failed(seen.resize(world)), "bijection scratch alloc failed")) return;
    for (std::size_t index = 0; index != world; ++index) seen[index] = 0u;
    bool bijection = true;
    for (std::size_t destination = 0; destination != world; ++destination) {
        std::size_t const source = epoch_permutation(seed, epoch, destination, world);
        if (source >= world || seen[source] != 0u) bijection = false;
        else seen[source] = 1u;
    }
    expect_true(bijection, "the routing must be a bijection over {} world segments", world);
}

/** Cliques per member in the clique-cohesion tier — the latched routing capacity. */
inline constexpr u32_t cliques_per_member_k = 3u;

/** The clique ID a PAD segment has — one past the last valid clique, the mixer's no-clique
 *  @c end sentinel. */
inline constexpr u32_t pad_clique_k = cliques_per_member_k;

/** Clique @p clique 's live segment count — deliberately different per clique (
 *  @c {3,1,2} ), so the tier exercises the fixed-capacity / variable-degree law rather
 *  than a uniform special case. */
[[nodiscard]] static u32_t clique_degree_(u32_t clique) noexcept {
    u32_t const degrees[cliques_per_member_k] = {3u, 1u, 2u};
    return degrees[clique];
}

/** The role of a fabricated clique's segment at @p position : its positive leads and the rest
 *  are wrong captions. */
[[nodiscard]] static segment_role_t clique_role_(u32_t position) noexcept {
    return position == 0u ? segment_role_t::positive_target_k : segment_role_t::negative_anchor_k;
}

/** The segment index where clique @p clique 's contiguous run starts in a fabricated
 *  batch of cliques. */
[[nodiscard]] static u32_t clique_first_segment_(u32_t clique) noexcept {
    u32_t first = 0;
    for (u32_t earlier = 0; earlier != clique; ++earlier) first += clique_degree_(earlier);
    return first;
}

/**
 *  @brief Fabricate member @p member 's loaded batch of cliques: @ref cliques_per_member_k cliques
 *      of @ref clique_degree_ segments packed contiguously in clique order, each
 *      @ref tokens_per_segment_k columns of @ref signature_token_ , the tail PAD (zero length).
 *      Mirrors @ref fabricate_loaded_ 's staging.
 *  @param[in,out] batch The member's loaded batch, its geometry, cliques, and tokens overwritten.
 *  @param[in] member This member's world coordinate, folded into every token signature.
 *  @param[in,out] stream The member's stream the staging enqueues on.
 */
[[nodiscard]] static expected_t fabricate_cliques_(multimodal_batch_on_gpu_t& batch, u32_t member,
                                                   executor_stream_t& stream) noexcept {
    u32_t const S = segments_per_member_k, L = tokens_per_segment_k;

    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "context entry failed for member {}", member);

    pinned1_t<u32_t> offsets = make_zeros<pinned1_t<u32_t>>({static_cast<std::size_t>(S) + 1u});
    pinned1_t<u32_t> lengths = make_zeros<pinned1_t<u32_t>>({S});
    pinned1_t<modality_t> modality = make_zeros<pinned1_t<modality_t>>({S});
    pinned1_t<u32_t> cliques = make_zeros<pinned1_t<u32_t>>({S});
    pinned1_t<segment_role_t> roles = make_zeros<pinned1_t<segment_role_t>>({S});
    pinned1_t<token_id_t> tokens = make_zeros<pinned1_t<token_id_t>>({batch.tokens.extent(0) * batch.tokens.extent(1)});
    if (!offsets || !lengths || !modality || !cliques || !roles || !tokens)
        return expected_t::fail(status_code_t::out_of_memory_k, "clique fabrication scratch alloc failed");

    u32_t segment = 0;
    for (u32_t clique = 0; clique != cliques_per_member_k; ++clique)
        for (u32_t position = 0; position != clique_degree_(clique); ++position, ++segment) {
            offsets[segment] = segment * L;
            lengths[segment] = L;
            modality[segment] = modality_t::text_k;
            cliques[segment] = clique;
            roles[segment] = clique_role_(position);
            for (u32_t j = 0; j != L; ++j) tokens[offsets[segment] + j] = signature_token_(member, segment, j);
        }
    for (u32_t pad = segment; pad != S; ++pad) {
        offsets[pad] = segment * L;
        // Keeps the fabrication self-consistent; the mixer's nonzero-length filter is what actually
        // excludes a PAD from every clique, whatever its tag.
        cliques[pad] = pad_clique_k;
    }
    offsets[S] = segment * L;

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
    if (expected_t staged = copy_host_to_device(tokens.view(), batch.tokens.span().flatten<1>(), stream); !staged)
        return staged;
    if (CUresult synced = cuStreamSynchronize(native_stream(stream)); synced != CUDA_SUCCESS)
        return cuda_failure(synced, "clique fabrication sync failed for member {}", member);
    return {};
}

/** One host-mirrored mixed segment — what the geometry kernel must have written for it. */
struct mirrored_segment_t {

    /** The segment's flat pack position in the mixed grid. */
    u32_t offset = 0;

    /** The segment's live token count. */
    u32_t length = 0;

    /** The destination-local clique the segment was renumbered into. */
    u32_t clique = 0;

    /** The world member the segment was gathered from. */
    u32_t source_member = 0;

    /** The segment's index within its source member's batch. */
    u32_t source_segment = 0;
};

/** A member's host-mirrored clique walk — each placed segment's placement and world source,
 *  index-aligned to the mixed batch; everything past @c size() is the PAD tail. */
using mirrored_geometry_t = stack_array<mirrored_segment_t, segments_per_member_k>;

/**
 *  @brief Host-mirror the clique-cohesive geometry walk for destination @p member — the same
 *      trial-then-commit cursor scan the kernel runs, over the fabrication's known degrees. A
 *      clique that cannot land whole is skipped whole, exactly as the kernel drops it.
 *  @param[in] member The destination's world coordinate — its window of the world's cells.
 *  @param[in] world_member_count The world's member count — the clique permutation spans the
 *      @c cliques_per_member_k × @p world_member_count live cliques, and each member takes an even
 *      share of their cells.
 *  @param[in] seed The routing seed the mixer was built with.
 *  @param[in] epoch The data epoch the mix ran at.
 *  @param[in] rows The mixed grid's row capacity.
 *  @param[in] columns_per_row The mixed grid's row width.
 *  @param[out] dropped The segments of the cliques skipped whole.
 */
[[nodiscard]] static mirrored_geometry_t mirror_clique_geometry_(u32_t member, u32_t world_member_count, u64_t seed,
                                                                 data_epoch_t epoch, u32_t rows, u32_t columns_per_row,
                                                                 u32_t& dropped) noexcept {
    u32_t const L = tokens_per_segment_k;
    u32_t const capacity = rows * columns_per_row;
    std::size_t const world_cliques = static_cast<std::size_t>(cliques_per_member_k) * world_member_count;
    u64_t const member_cells = static_cast<u64_t>(clique_first_segment_(cliques_per_member_k)) * L;
    u64_t const total_cells = member_cells * world_member_count;
    u64_t const window_begin = total_cells * member / world_member_count;
    u64_t const window_end = total_cells * (member + 1u) / world_member_count;
    mirrored_geometry_t mirror;
    u32_t cursor = 0, landed_cliques = 0;
    u64_t walked_cells = 0;
    dropped = 0;
    for (std::size_t world_rank = 0; world_rank != world_cliques && walked_cells < window_end; ++world_rank) {
        std::size_t const source_clique_world = epoch_permutation(seed, epoch, world_rank, world_cliques);
        u32_t const source_member = static_cast<u32_t>(source_clique_world / cliques_per_member_k);
        u32_t const source_clique = static_cast<u32_t>(source_clique_world % cliques_per_member_k);
        u32_t const degree = clique_degree_(source_clique);
        u64_t const clique_begin = walked_cells;
        walked_cells += static_cast<u64_t>(degree) * L;
        if (clique_begin < window_begin) continue;

        u32_t trial_cursor = cursor;
        bool fits = mirror.size() + degree <= segments_per_member_k;
        for (u32_t position = 0; position != degree && fits; ++position) {
            u32_t const room_in_row = columns_per_row - trial_cursor % columns_per_row;
            if (L > room_in_row) trial_cursor += room_in_row;
            fits = trial_cursor + L <= capacity;
            trial_cursor += L;
        }
        if (!fits) { // dropped whole, exactly as the kernel drops it
            dropped += degree;
            continue;
        }

        for (u32_t position = 0; position != degree; ++position) {
            u32_t const room_in_row = columns_per_row - cursor % columns_per_row;
            if (L > room_in_row) cursor += room_in_row;
            mirrored_segment_t placed;
            placed.offset = cursor;
            placed.length = L;
            placed.clique = landed_cliques;
            placed.source_member = source_member;
            placed.source_segment = clique_first_segment_(source_clique) + position;
            [[maybe_unused]] status_t const mirrored = mirror.push_back(placed);
            cursor += L;
        }
        ++landed_cliques;
    }
    return mirror;
}

/**
 *  @brief Read member @p member 's mixed batch of cliques back and assert it equals the
 *      host mirror exactly.
 *
 *  It checks every placed segment's offset, length, destination-local clique, and tokens;
 *  contiguous clique runs in ascending order (cohesion); and a zero-length, no-clique tail — so a
 *  dropped clique is provably dropped @b whole and a surviving one provably intact.
 *
 *  @param[in,out] mixed The member's mixed batch to read back.
 *  @param[in] member This member's world coordinate — its destination range's base.
 *  @param[in] world_member_count The world's member count — the clique permutation spans
 *      @c cliques_per_member_k × @p world_member_count .
 *  @param[in] seed The routing seed the mixer was built with.
 *  @param[in] epoch The data epoch the mix ran at.
 *  @param[in,out] stream The member's stream the readback enqueues on.
 */
[[nodiscard]] static expected_t verify_cliques_(multimodal_batch_on_gpu_t& mixed, u32_t member,
                                                u32_t world_member_count, u64_t seed, data_epoch_t epoch,
                                                executor_stream_t& stream) noexcept {
    u32_t const S = segments_per_member_k, L = tokens_per_segment_k;
    u32_t const rows = static_cast<u32_t>(mixed.tokens.extent(0));
    u32_t const columns = static_cast<u32_t>(mixed.tokens.extent(1));

    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "context entry failed for member {}", member);

    pinned1_t<u32_t> offsets = make_uninitialized<pinned1_t<u32_t>>({static_cast<std::size_t>(S) + 1u});
    pinned1_t<u32_t> lengths = make_uninitialized<pinned1_t<u32_t>>({S});
    pinned1_t<u32_t> cliques = make_uninitialized<pinned1_t<u32_t>>({S});
    pinned1_t<segment_role_t> roles = make_uninitialized<pinned1_t<segment_role_t>>({S});
    pinned1_t<u32_t> dropped = make_uninitialized<pinned1_t<u32_t>>({3});
    pinned1_t<token_id_t> tokens = make_uninitialized<pinned1_t<token_id_t>>(
        {static_cast<std::size_t>(rows) * columns});
    if (!offsets || !lengths || !cliques || !roles || !dropped || !tokens)
        return expected_t::fail(status_code_t::out_of_memory_k, "clique readback scratch alloc failed");

    if (expected_t read = copy_device_to_host(mixed.segment_offsets.view(), offsets.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.segment_lengths.view(), lengths.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.segment_clique.view(), cliques.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.segment_role.view(), roles.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.dropped.view(), dropped.span(), stream); !read) return read;
    if (expected_t read = copy_device_to_host(mixed.tokens.view().flatten<1>(), tokens.span(), stream); !read)
        return read;
    if (CUresult synced = cuStreamSynchronize(native_stream(stream)); synced != CUDA_SUCCESS)
        return cuda_failure(synced, "clique readback sync failed for member {}", member);

    u32_t mirrored_dropped = 0;
    mirrored_geometry_t const mirror = mirror_clique_geometry_(member, world_member_count, seed, epoch, rows, columns,
                                                               mirrored_dropped);
    expect_true(dropped[0] == mirrored_dropped, "member {}: counted {} dropped segments, the mirror drops {}", member,
                dropped[0], mirrored_dropped);
    u32_t const placed = static_cast<u32_t>(mirror.size());
    for (u32_t s = 0; s != placed; ++s) {
        mirrored_segment_t const& want = mirror[s];
        expect_true(offsets[s] == want.offset && lengths[s] == want.length && cliques[s] == want.clique,
                    "member {} segment {}: placed (offset={},length={},clique={}) != mirror ({},{},{})", member, s,
                    offsets[s], lengths[s], cliques[s], want.offset, want.length, want.clique);
        expect_true(s == 0 || cliques[s] >= cliques[s - 1u],
                    "member {} segment {}: clique {} breaks the cohesive order", member, s, cliques[s]);
        bool const leads = s == 0 || cliques[s] != cliques[s - 1u];
        expect_true(roles[s] == clique_role_(leads ? 0u : 1u), "member {} segment {}: role {} is not its source's",
                    member, s, std::to_underlying(roles[s]));
        for (u32_t j = 0; j != L; ++j) {
            token_id_t const got = tokens[offsets[s] + j];
            token_id_t const want_token = signature_token_(want.source_member, want.source_segment, j);
            expect_true(got == want_token, "member {} segment {} column {}: token {} != source ({},{}) token {}",
                        member, s, j, got, want.source_member, want.source_segment, want_token);
        }
    }
    for (u32_t s = placed; s != S; ++s)
        expect_true(lengths[s] == 0u && cliques[s] == pad_clique_k,
                    "member {} segment {}: the tail must be a no-clique PAD (length={} clique={})", member, s,
                    lengths[s], cliques[s]);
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
    data_epoch_t const epoch {1u};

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

    routing_is_a_bijection(world_member_count, seed, epoch);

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
    if (expected_t mixed_ok = mixer(epoch, loaded_view, members.mixed, members.streams);
        !expect_true(mixed_ok, "the mix should run: {}", mixed_ok.description_))
        return {};

    for (u32_t member = 0; member != member_count; ++member)
        if (expected_t verified = verify_mixed_(members.mixed[member], mixer.world_modalities(member),
                                                first_gpu_index_in_colocated_domain + member, world_member_count, seed,
                                                epoch, members.streams.stream(member));
            !verified)
            expect_true(false, "verify mixed on GPU {}: {}", member, verified.description_);
    return {};
}

/**
 *  @brief The clique-cohesion tier: the same bring-up as @ref test_routes_segments but with a
 *      nonzero clique budget, clique fabrication, and the exact host mirror of the clique walk
 *      as the oracle.
 *
 *  Runs twice — @p rows × @p columns_per_row sized roomy (every clique lands) and tight (the grid
 *  barely holds one member's own load, so a permutation draw that concentrates heavy cliques on one
 *  destination forces whole-clique drops; the mirror predicts each drop exactly, so the tier is a
 *  strict oracle either way). Every source batch stays valid — only the receive side can overflow.
 */
static case_result_t test_routes_cliques(u32_t rows, u32_t columns_per_row) {
    int device_count = 0;
    if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count < 1)
        return case_result_t::skipped(no_gpu_device_k);
    u32_t const member_count = fu::min_of<u32_t>(static_cast<u32_t>(device_count), members_cap_k);
    u64_t const seed = 0xBA65C0FFEEULL;
    data_epoch_t const epoch {2u};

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
    shape.max_segments_per_gpu = segments_per_member_k;
    shape.max_columns_per_row = columns_per_row;
    shape.max_cliques_per_gpu = cliques_per_member_k;

    auto [members, stand_up_status] = stand_up_members_(member_count, shape);
    if (!expect_true(stand_up_status, "member stand-up: {}", stand_up_status.description_)) return {};
    for (u32_t member = 0; member != member_count; ++member)
        if (expected_t built = fabricate_cliques_(members.loaded[member], first_gpu_index_in_colocated_domain + member,
                                                  members.streams.stream(member));
            !expect_true(built, "fabricate clique on GPU {}: {}", member, built.description_))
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
    if (expected_t mixed_ok = mixer(epoch, loaded_view, members.mixed, members.streams);
        !expect_true(mixed_ok, "the clique mix should run: {}", mixed_ok.description_))
        return {};

    for (u32_t member = 0; member != member_count; ++member)
        if (expected_t verified = verify_cliques_(members.mixed[member], first_gpu_index_in_colocated_domain + member,
                                                  world_member_count, seed, epoch, members.streams.stream(member));
            !verified)
            expect_true(false, "verify clique on GPU {}: {}", member, verified.description_);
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
    run_test_case("test_routes_cliques(2, 64)", test_routes_cliques, 2u, 64u); // every clique lands whole
    // Tight: 20 cells hold one member's own 18-token load (sources stay valid) but not every
    // receive combination — a destination drawing two heavy cliques overflows and must drop
    // whole, mirror-verified.
    run_test_case("test_routes_cliques(1, 20)", test_routes_cliques, 1u, 20u);
    return finish_test_run();
}
