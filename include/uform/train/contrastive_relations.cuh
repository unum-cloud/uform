/**
 *  @file include/uform/train/contrastive_relations.cuh
 *  @author Ash Vardanian
 *  @date July 2, 2026
 *  @brief The contrastive relation graph: per-pair attract / repel / ignore semantics over
 *      the global vertex axis, as compressed sparse rows — the edge sets of the force layout
 *      the losses relax.
 *
 *  Both contrastive losses (segments and tokens) score a
 *  @b [from_vertices_per_gpu,to_vertices_per_mesh] cell grid and need one answer per cell: whether
 *  it attracts, repels or is ignored, and its weight. This file alone gives that answer — a
 *  device-readable view, the per-cell resolver, and the host owner that stages it capture-safely.
 *
 *  @section relations_semantics Per-cell contract
 *
 *  For local vertex @c i and @b global vertex @c j , resolved by @c contrastive_pair_relation in
 *  this exact precedence order (first match wins):
 *
 *      1. Either side is PAD (effective length 0) — ignored, the cell does not exist.
 *      2. @c j is in row @c i of the ignore set — ignored, a known false negative.
 *      3. @c j is @c i 's own copy while edges and identities name the positives — ignored.
 *      4. @c j is in row @c i of the attract set — attracts at the edge's weight.
 *      5. @c j and @c i name one item — attracts at weight 1.
 *      6. @c j is in row @c i of the repel set — repels at the edge's weight.
 *      7. @c j and @c i name one source or hold one content, or either names no entry — ignored,
 *         as @c relate_identities details.
 *      8. Every other cell — repels at @c ambient_repulsion_weight .
 *
 *  A cell that would act at no weight is ignored too, so @c ambient_repulsion_weight==0 removes the
 *  background repulsion. Where @ref contrastive_positives_t says a vertex's positive is its own
 *  copy, vertex @c i attracts its global copy at @c self_edge_base+i with unit weight and every
 *  other pair repels with @c ambient_repulsion_weight — the classic in-batch contract, bit-for-bit.
 *
 *  Padding is @b state of the graph, not a parameter threaded through kernels: the view holds
 *  optional effective-length columns for the local vertices and the global axis, and the resolver
 *  reads them itself. Empty columns mean everything is live.
 *
 *  @section relations_staging Staging and capture
 *
 *  Ids index the @b global (post-all-gather) vertex axis and are staged global — no rank-local
 *  rebasing scratch downstream. Within each vertex's run the ids are @b sorted ascending: the
 *  in-kernel membership test is a per-row binary search, so an unsorted run silently mis-scores —
 *  which is exactly why @ref unum::uform::train::contrastive_relations_t::upload validates every
 *  invariant host-side, where the data still is, and fails @b loudly (capacity overflow included:
 *  an overflowing graph is an error, never a silent fallback to the self-edge default).
 *
 *  The device columns are NumKong rank-1 tensors owning memory through @c cuda_arena_allocator —
 *  allocated @b once at fixed capacity, so device addresses never change;
 *  only per-step @b contents are re-uploaded, and a captured graph replays against fresh edges.
 *  One loud exception: the view a kernel took @b by value at capture bakes in where the
 *  positives come from — flipping them requires a @b recapture; contents-only changes never do.
 */
#pragma once

#include <cstdint> // `std::uint32_t`

#include <algorithm> // `std::any_of`, `std::fill_n`
#include <limits>    // `std::numeric_limits`, the live end nobody named
#include <memory>    // `std::allocator_traits`, the edge owner's per-type rebinding
#include <utility>   // `std::to_underlying`, a role's row of the table

#include <cuda.h> // `cuMemcpyHtoDAsync`, `cuMemsetD8Async`
#if defined(__CUDACC__)
#include <cub/thread/thread_search.cuh> // `cub::LowerBound` — the per-run membership search
#endif

#include <numkong/tensor.hpp> // `nk::tensor`, `nk::tensor_view` — owning columns and views into memory owned elsewhere

#include "uform/utilities/vram_nvidia_memory.hpp"   // `cuda_arena_t`, `cuda_arena_allocator` backing the owning tensors
#include "uform/encoder/multimodal_batch.hpp"       // `segment_role_t`, the roles the builder reads
#include "uform/utilities/vram_nvidia_schedule.cuh" // `executor_stream_t` ordering the uploads
#include "uform/utilities/types.hpp"                // `expected`, `expected_t`, `status_t`

namespace unum::uform::train {
using namespace unum::uform::utilities;
using encoder::modality_view_t;
using encoder::segment_identity_t;
using encoder::segment_role_t;

namespace nk = ashvardanian::numkong;

/** A per-anchor temperature-group id — a runtime category selecting one learnable (β, bias) entry
 *  from the recipe's device tables. Open by design: the group set is counted at runtime through
 *  @ref unum::uform::train::contrastive_recipe_t::temperature_group_count , never a fixed
 *  compile-time enumeration. */
enum class temperature_group_t : u32_t {};

/**
 *  @brief Scaling and labeling knobs of a contrastive loss — host fallbacks plus optional device
 *      views of the learnable scalars, so a captured step reads per-step-updated values without
 *      a host readback.
 *
 *  When @c inverse_temperature_device / @c bias_device are non-empty they override the host
 *  scalars; @c from_vertex_temperature_group (when non-empty, @b [from_vertices_per_gpu] )
 *  selects each vertex's entry — e.g. a per-modality or per-dataset temperature group, one
 *  learnable (β, bias) per group, selected per anchor vertex. An empty selector means every
 *  vertex uses entry 0, bit-identical to the single-entry path. Views instead of raw pointers:
 *  every device column has its own extent, so the entry count is never a separately-passed
 *  integer that can disagree.
 */
struct contrastive_recipe_t {

    /** Logit scale β applied to every cosine; overridden by @ref inverse_temperature_device . */
    f32_t inverse_temperature = 1.0f;

    /** Additive logit bias; overridden by @ref bias_device . */
    f32_t bias = 0.0f;

    /** Weight of every pair the graph names no edge for — the ambient all-pairs repulsion. The
     *  kernels read the copy on @ref contrastive_relations_view_t (staged through @c upload ); this
     *  one is inert after upload. */
    f32_t ambient_repulsion_weight = 1.0f;

    /** Optional @b [temperature_group_count] Float32 device entries of the learnable β; empty falls
     *  back to the host scalar. */
    f32r1_view_t inverse_temperature_device {};

    /** Optional @b [temperature_group_count] Float32 device entries of the learnable bias; empty
     *  falls back to the host scalar. */
    f32r1_view_t bias_device {};

    /** Optional @b [from_vertices_per_gpu] per-anchor temperature-group selector; empty means group
     *  0 for every vertex. */
    nk::tensor_view<temperature_group_t, 1> from_vertex_temperature_group {};

    /** Number of (β, bias) entries — read from the device views; 1 on the host-scalar fallback. */
    [[nodiscard]] constexpr u32_t temperature_group_count() const noexcept {
        return inverse_temperature_device.empty() ? 1u : static_cast<u32_t>(inverse_temperature_device.extent(0));
    }

    /** The recipe of the from-vertices @c [begin,end) alone. */
    [[nodiscard]] contrastive_recipe_t slice_rows(u32_t begin, u32_t end) const noexcept {
        contrastive_recipe_t part = *this;
        if (!from_vertex_temperature_group.empty())
            part.from_vertex_temperature_group = from_vertex_temperature_group[nk::range(begin, end), nk::slice];
        return part;
    }
};

/** The three edge sets of a relation graph, in their storage order, and how a pair of
 *  vertices acts. */
enum class contrastive_edge_set_t : u32_t {
    attract_k = 0,
    repel_k = 1,
    ignore_k = 2,
};

/** One resolved cell: the set it acts as and its weight, zero for an ignored cell alone. */
struct contrastive_pair_relation_t {
    contrastive_edge_set_t set = contrastive_edge_set_t::ignore_k;
    f32_t weight = 0.0f;

    /** A cell of @p set at @p weight , which no weight makes an ignored one. */
    [[nodiscard]] static constexpr contrastive_pair_relation_t weighed(contrastive_edge_set_t set,
                                                                       f32_t weight) noexcept {
        return weight != 0.0f ? contrastive_pair_relation_t {set, weight} : contrastive_pair_relation_t {};
    }
};

/** One CSR edge set over a GPU's vertex rows, as views into columns owned elsewhere: @b [rows+1]
 *  offsets, the global vertex IDs ascending per row, and per-edge weights, which an ignore set has
 *  none of. Empty offsets name no set. */
struct contrastive_edges_view_t {
    u32r1_view_t offsets {};
    u32r1_view_t ids {};
    f32r1_view_t weights {};
};

/** The per-vertex columns of one side of the graph, device views the batch pipeline owns; each is
 *  optional and spans the side's vertices. */
struct contrastive_vertices_view_t {

    /** Token counts, 0 marking PAD, which no pair resolves against; empty means all are live. */
    u32r1_view_t effective_length {};

    /** What each vertex is, PAD naming nothing; empty relates none. */
    nk::tensor_view<segment_identity_t, 1> identity {};

    /** The modality the retrieval ranks a row's best positive among; empty ranks every vertex. */
    modality_view_t modality {};

    /** One past the last vertex of any one GPU that is not PAD, as the host that numbered them
     *  knows; the largest value promises nothing. */
    u32_t live_end = (std::numeric_limits<u32_t>::max)();

    /** The vertices worth scoring of the first @p count . */
    [[nodiscard]] constexpr u32_t scored(u32_t count) const noexcept { return fu::min_of(count, live_end); }
};

/** The @c live_end of host @p lengths : one past the last vertex that is not PAD. */
[[nodiscard]] inline u32_t live_end_of(u32r1_view_t lengths) noexcept {
    u32_t end = static_cast<u32_t>(lengths.extent(0));
    while (end != 0u && lengths[end - 1u] == 0u) --end;
    return end;
}

/** The @c live_end of a side whose GPUs have host @p lengths , @b [gpus,vertices] . */
[[nodiscard]] inline u32_t live_end_of(u32r2_view_t lengths) noexcept {
    u32_t end = 0;
    for (std::size_t gpu = 0; gpu != lengths.extent(0); ++gpu)
        end = fu::max_of(end, live_end_of(lengths[gpu, nk::slice]));
    return end;
}

/** Where a row's positives come from. */
enum class contrastive_positives_t : u32_t {

    /** Every vertex attracts its own copy on the global axis, and no edge or identity is read. */
    own_copy_k = 0,

    /** Attract edges and shared items name them, and a row or a whole GPU may have none. */
    named_k = 1,
};

/**
 *  @brief The device-readable relation graph — NumKong views into the staged columns, passed
 *      to kernels @b by value.
 *
 *  Three edge sets over the local vertex rows and the columns of both sides. All IDs are @b global
 *  vertex IDs, sorted ascending within each row's run.
 */
struct contrastive_relations_view_t {

    /** The edge sets over the rows. Attract offsets are always present; the other two sets may
     *  be empty. */
    contrastive_edges_view_t attract {}, repel {}, ignore {};

    /** The @b [from_vertices_per_gpu] rows, and the @b [to_vertices_per_mesh] candidates by
     *  global ID. */
    contrastive_vertices_view_t from_vertices {}, to_vertices {};

    /** Whether an edge names a vertex of another GPU, whose own edges this graph does not hold. */
    bool crosses_gpus = false;

    /** Where the rows' positives come from. */
    contrastive_positives_t positives = contrastive_positives_t::own_copy_k;

    /** Global ID of local vertex 0's own copy. */
    std::size_t self_edge_base = 0;

    /** Weight of every unnamed cell; 0 removes in-batch negatives. */
    f32_t ambient_repulsion_weight = 1.0f;

    /** Number of from-vertex rows the graph describes — one less than the offsets row. Like the
     *  views' own accessors, @c constexpr and therefore device-callable. */
    [[nodiscard]] constexpr u32_t from_vertices_per_gpu() const noexcept {
        return attract.offsets.empty() ? 0u : static_cast<u32_t>(attract.offsets.extent(0) - 1u);
    }

    /** The graph over the rows @c [begin,end) alone, against the same candidates. */
    [[nodiscard]] contrastive_relations_view_t slice_rows(u32_t begin, u32_t end) const noexcept {
        contrastive_relations_view_t part = *this;
        for (contrastive_edges_view_t* const set : {&part.attract, &part.repel, &part.ignore})
            if (!set->offsets.empty()) set->offsets = set->offsets[nk::range(begin, end + 1u), nk::slice];
        auto const rows = nk::range(begin, end);
        contrastive_vertices_view_t& kept = part.from_vertices;
        if (!kept.effective_length.empty()) kept.effective_length = kept.effective_length[rows, nk::slice];
        if (!kept.identity.empty()) kept.identity = kept.identity[rows, nk::slice];
        if (!kept.modality.empty()) kept.modality = kept.modality[rows, nk::slice];
        kept.live_end = from_vertices.scored(end) - from_vertices.scored(begin);
        part.self_edge_base += begin;
        return part;
    }
};

/** What two segments' identities alone say about the pair. */
enum class segment_relation_t : u32_t {
    unrelated_k = 0,
    attract_k = 1,
    ignore_k = 2,
};

/**
 *  @brief Relate two segments of different cliques by what each one is.
 *
 *  Two segments of one item attract. Clips of one video, sections of one article and two equal
 *  captions are neither pairs nor negatives. A label names no entry, so other cliques ignore it.
 */
[[nodiscard]] constexpr segment_relation_t relate_identities(segment_identity_t const& one,
                                                             segment_identity_t const& other) noexcept {
    if (!one.item.is_nil() && one.item == other.item) return segment_relation_t::attract_k;
    bool const same_source = !one.source.is_nil() && one.source == other.source;
    bool const same_content = one.content != 0u && one.content == other.content;
    if (same_source || same_content) return segment_relation_t::ignore_k;
    // What names no entry cannot be the negative of another clique's entry
    if (!one.names_an_entry() || !other.names_an_entry()) return segment_relation_t::ignore_k;
    return segment_relation_t::unrelated_k;
}

#if defined(__CUDACC__)

/** Membership search inside one sorted CSR run — CUB's thread-level lower bound plus the equality
 *  check; the position of @p id , or @p end when absent. Vendor boundary: CUB takes a raw pointer
 *  and a count, not a view, into the CSR @c ids run. */
[[nodiscard]] __device__ inline u32_t contrastive_run_find_(u32r1_view_t ids, u32_t begin, u32_t end,
                                                            u32_t id) noexcept {
    u32_t const position = begin + cub::LowerBound(ids.data() + begin, end - begin, id);
    return position < end && ids[position] == id ? position : end;
}

/**
 *  @brief Resolve one cell of the @b [from_vertices_per_gpu,to_vertices_per_mesh] grid to how it
 *      acts and its weight, in the file-header precedence: PAD > ignore > self > attract > one
 *      item > repel > one source, one content or no entry > implicit negative.
 *
 *  Padding is read from the view's own effective-length columns — the label grid holds
 *  its whole state.
 *
 *  @param[in] relations The graph views, taken by value at kernel launch.
 *  @param[in] vertex_index Row in @c [0,from_vertices_per_gpu) .
 *  @param[in] neighbor_global Position on the @b global vertex axis.
 */
[[nodiscard]] __device__ inline contrastive_pair_relation_t contrastive_pair_relation(
    contrastive_relations_view_t const& relations, u32_t vertex_index, u32_t neighbor_global) noexcept {
    using relation_t = contrastive_pair_relation_t;
    using set_t = contrastive_edge_set_t;

    if (!relations.from_vertices.effective_length.empty() &&
        relations.from_vertices.effective_length[vertex_index] == 0u)
        return {};
    if (!relations.to_vertices.effective_length.empty() &&
        relations.to_vertices.effective_length[neighbor_global] == 0u)
        return {};
    if (!relations.ignore.offsets.empty()) {
        u32_t const begin = relations.ignore.offsets[vertex_index];
        u32_t const end = relations.ignore.offsets[vertex_index + 1];
        if (contrastive_run_find_(relations.ignore.ids, begin, end, neighbor_global) != end) return {};
    }
    bool const is_own_copy = static_cast<std::size_t>(neighbor_global) ==
                             relations.self_edge_base + static_cast<std::size_t>(vertex_index);
    if (relations.positives == contrastive_positives_t::own_copy_k)
        return is_own_copy ? relation_t {set_t::attract_k, 1.0f}
                           : relation_t::weighed(set_t::repel_k, relations.ambient_repulsion_weight);
    if (is_own_copy) return {}; // a vertex is never its own negative once cliques name positives
    // Attract lookup: an explicit positive edge, whose own weight a shared item would hide.
    {
        u32_t const begin = relations.attract.offsets[vertex_index];
        u32_t const end = relations.attract.offsets[vertex_index + 1];
        u32_t const position = contrastive_run_find_(relations.attract.ids, begin, end, neighbor_global);
        if (position != end) return relation_t::weighed(set_t::attract_k, relations.attract.weights[position]);
    }
    segment_relation_t const by_identity = relations.from_vertices.identity.empty()
                                               ? segment_relation_t::unrelated_k
                                               : relate_identities(relations.from_vertices.identity[vertex_index],
                                                                   relations.to_vertices.identity[neighbor_global]);
    if (by_identity == segment_relation_t::attract_k) return {set_t::attract_k, 1.0f};
    // Repel lookup: an explicit hard negative carrying its own weight.
    {
        u32_t const begin = relations.repel.offsets[vertex_index];
        u32_t const end = relations.repel.offsets[vertex_index + 1];
        u32_t const position = contrastive_run_find_(relations.repel.ids, begin, end, neighbor_global);
        if (position != end) return relation_t::weighed(set_t::repel_k, relations.repel.weights[position]);
    }
    if (by_identity == segment_relation_t::ignore_k) return {};
    return relation_t::weighed(set_t::repel_k, relations.ambient_repulsion_weight);
}

#endif // defined(__CUDACC__)

/** The live edges of @p set over @b [3,rows+1] offsets, @b [3,capacity] IDs and @b [2,capacity]
 *  weights. A plain function, as nvcc's front end miscompiles a multidimensional subscript inside
 *  a class template. */
[[nodiscard]] inline contrastive_edges_view_t contrastive_edges_live_(u32r2_view_t offsets, u32r2_view_t ids,
                                                                      f32r2_view_t weights,
                                                                      contrastive_edge_set_t set) noexcept {
    std::size_t const index = static_cast<std::size_t>(set);
    u32r1_view_t const row_offsets = offsets[index, nk::slice];
    u32_t const count = row_offsets[row_offsets.extent(0) - 1u];
    contrastive_edges_view_t view;
    view.offsets = row_offsets;
    view.ids = ids[index, nk::range(0, count), nk::slice];
    if (set != contrastive_edge_set_t::ignore_k) view.weights = weights[index, nk::range(0, count), nk::slice];
    return view;
}

/**
 *  @brief The host owner of one GPU's attract, repel and ignore sets, sized once at @ref make and
 *      refilled every step by @ref relate_roles or by an explicit edge list.
 *
 *  Each set's live edge count is the last entry of its offsets row, so nothing beside the
 *  columns counts it.
 *
 *  @tparam allocator_type_ A byte-typed host allocator handle, @c cuda_pinned_allocator_t for
 *      staging and @c nk::aligned_allocator for host-only use, rebound per element type inside.
 */
template <st::an_allocator<b8_t> allocator_type_>
struct contrastive_edges {

    /** @p allocator_type_ rebound to @p value_type_ , every column's allocator spelling. */
    template <typename value_type_>
    using rebound = typename std::allocator_traits<allocator_type_>::template rebind_alloc<value_type_>;

    /** Allocate @b [3,rows+1] offsets, @b [3,max_edges] IDs and @b [2,max_edges] weights,
     *  every set empty. */
    [[nodiscard]] static expected<contrastive_edges> make(u32_t rows, u32_t max_edges,
                                                          allocator_type_ allocator = {}) noexcept {
        using result_t = expected<contrastive_edges>;
        contrastive_edges edges;
        edges.offsets_ = nk::tensor<u32_t, rebound<u32_t>, 2>::zeros({3u, rows + 1u}, rebound<u32_t> {allocator}).value;
        edges.ids_ =
            nk::tensor<u32_t, rebound<u32_t>, 2>::uninitialized({3u, max_edges}, rebound<u32_t> {allocator}).value;
        edges.weights_ =
            nk::tensor<f32_t, rebound<f32_t>, 2>::uninitialized({2u, max_edges}, rebound<f32_t> {allocator}).value;
        if (!edges.offsets_ ||
            !allocate_uninitialized(edges.clique_chains_, {std::size_t {2}, rows}, rebound<u32_t> {allocator}) ||
            (max_edges != 0u && (!edges.ids_ || !edges.weights_)))
            return result_t::fail(status_code_t::out_of_memory_k,
                                  "edge sets of {} rows and {} edges failed to allocate", rows, max_edges);
        return result_t {std::move(edges)};
    }

    /** Vertex rows every set describes. */
    [[nodiscard]] u32_t rows() const noexcept { return static_cast<u32_t>(offsets_.extent(1) - 1u); }

    /** Edges each set holds at most. */
    [[nodiscard]] u32_t capacity() const noexcept { return static_cast<u32_t>(ids_.extent(1)); }

    /** The @b [rows+1] offsets row of @p set , to write. */
    [[nodiscard]] u32r1_span_t offsets(contrastive_edge_set_t set) noexcept {
        return offsets_.row(static_cast<std::size_t>(set)).template flatten<1>();
    }

    /** The @b [capacity] IDs of @p set , to write. */
    [[nodiscard]] u32r1_span_t ids(contrastive_edge_set_t set) noexcept {
        return ids_.row(static_cast<std::size_t>(set)).template flatten<1>();
    }

    /** The @b [capacity] weights of @p set , to write; empty for the ignore set. */
    [[nodiscard]] f32r1_span_t weights(contrastive_edge_set_t set) noexcept {
        if (set == contrastive_edge_set_t::ignore_k) return {};
        return weights_.row(static_cast<std::size_t>(set)).template flatten<1>();
    }

    /** @b [2,rows] scratch @ref relate_roles chains the cliques in. */
    [[nodiscard]] u32r2_span_t clique_chains() noexcept { return clique_chains_.span(); }

    /** The attract set over its live edges. */
    [[nodiscard]] contrastive_edges_view_t attract() const noexcept { return live_(contrastive_edge_set_t::attract_k); }

    /** The repel set over its live edges. */
    [[nodiscard]] contrastive_edges_view_t repel() const noexcept { return live_(contrastive_edge_set_t::repel_k); }

    /** The ignore set over its live edges. */
    [[nodiscard]] contrastive_edges_view_t ignore() const noexcept { return live_(contrastive_edge_set_t::ignore_k); }

  private:

    [[nodiscard]] contrastive_edges_view_t live_(contrastive_edge_set_t set) const noexcept {
        return contrastive_edges_live_(offsets_.view(), ids_.view(), weights_.view(), set);
    }

    /** @b [3,rows+1] , @b [3,capacity] and @b [2,capacity] columns in
     *  @ref contrastive_edge_set_t order. */
    nk::tensor<u32_t, rebound<u32_t>, 2> offsets_ {}, ids_ {};
    nk::tensor<f32_t, rebound<f32_t>, 2> weights_ {};

    /** Every clique's first segment, then every segment's next one in its clique. */
    nk::tensor<u32_t, rebound<u32_t>, 2> clique_chains_ {};
};

/** The pinned owner the trainer stages from. */
using contrastive_edges_pinned_t = contrastive_edges<cuda_pinned_allocator_t>;

/** Edges one GPU's relations hold per set: inside a clique a row names at most one partner
 *  per other segment of the clique, and a row may have one explicit edge when no loader
 *  groups role cliques. */
[[nodiscard]] constexpr u32_t relation_edges_capacity(u32_t segments, u32_t max_clique_segments) noexcept {
    return segments * (max_clique_segments > 2u ? max_clique_segments - 1u : 1u);
}

/** What two segments of one clique do, by the role of the row and then of its partner. */
inline constexpr contrastive_edge_set_t edge_set_of_roles_k[4][4] = {
    // partner: positive_anchor_k, negative_anchor_k, positive_target_k, negative_target_k
    {contrastive_edge_set_t::attract_k, contrastive_edge_set_t::ignore_k, // positive_anchor_k
     contrastive_edge_set_t::attract_k, contrastive_edge_set_t::repel_k},
    {contrastive_edge_set_t::ignore_k, contrastive_edge_set_t::ignore_k, // negative_anchor_k
     contrastive_edge_set_t::repel_k, contrastive_edge_set_t::ignore_k},
    {contrastive_edge_set_t::attract_k, contrastive_edge_set_t::repel_k, // positive_target_k
     contrastive_edge_set_t::attract_k, contrastive_edge_set_t::ignore_k},
    {contrastive_edge_set_t::repel_k, contrastive_edge_set_t::ignore_k, // negative_target_k
     contrastive_edge_set_t::ignore_k, contrastive_edge_set_t::ignore_k},
};
static_assert(
    [] {
        for (u32_t row = 0; row != 4u; ++row)
            for (u32_t partner = 0; partner != row; ++partner)
                if (edge_set_of_roles_k[row][partner] != edge_set_of_roles_k[partner][row]) return false;
        return true;
    }(),
    "two segments of one clique see one relation from either side");

/**
 *  @brief One GPU's relation graph from its cliques, a pure host function over the mixed columns,
 *      which the mixer lands whole on one GPU, its segments anywhere in the columns.
 *
 *  A clique's segments chain in ascending position, as each set keeps a row's IDs sorted.
 *
 *  Inside a clique, positive anchors and positive targets attract each other, a negative of one
 *  side repels the positives of the other at its own weight, and every other pair is ignored. An
 *  anchor whose positive siblings outnumber the positive targets splits its attract total evenly
 *  between the two, and every other attract weighs one. Identities relate across cliques through
 *  the resolver, never as edges, so a row names at most one partner per other segment of its
 *  clique. Every other pair stays ambient, and no vertex names itself.
 *
 *  @param[in] cliques The GPU's @b [segments] mixed clique column.
 *  @param[in] roles The GPU's @b [segments] mixed role column.
 *  @param[in] lengths The GPU's @b [segments] mixed length column; a zero length is PAD.
 *  @param[in] weights The GPU's @b [segments] column of repel weights, read for negatives alone;
 *      empty means unit weights.
 *  @param[in] vertex_base The global vertex of the GPU's segment 0, its world coordinate
 *      times the segments.
 *  @param[out] edges The three sets, refilled over the @b [segments] rows.
 *
 *  @par Statuses:
 *  - @c status_code_t::invalid_argument_k Columns of other extents, a live segment's clique past
 *    the rows, or more edges than a set holds.
 */
template <st::an_allocator<b8_t> allocator_type_>
[[nodiscard]] expected_t relate_roles(u32r1_view_t cliques, nk::tensor_view<segment_role_t, 1> roles,
                                      u32r1_view_t lengths, f32r1_view_t weights, u32_t vertex_base,
                                      contrastive_edges<allocator_type_>& edges) noexcept {
    using set_t = contrastive_edge_set_t;
    u32_t const segments = static_cast<u32_t>(lengths.extent(0));
    if (cliques.extent(0) != segments || roles.extent(0) != segments || edges.rows() != segments ||
        (!weights.empty() && weights.extent(0) != segments))
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "{} cliques, {} roles, {} lengths, {} weights and {} rows disagree", cliques.extent(0),
                                roles.extent(0), segments, weights.extent(0), edges.rows());
    u32r2_span_t const chains = edges.clique_chains();
    u32r1_span_t const first_of = chains[0, nk::slice], next_of = chains[1, nk::slice];
    std::fill_n(first_of.data(), segments, segments);
    for (u32_t segment = segments; segment-- != 0u;) {
        if (lengths[segment] == 0u) continue;
        if (cliques[segment] >= segments)
            return expected_t::fail(status_code_t::invalid_argument_k, "segment {} names clique {} of {}", segment,
                                    cliques[segment], segments);
        next_of[segment] = first_of[cliques[segment]], first_of[cliques[segment]] = segment;
    }
    u32_t written[3] = {};
    for (set_t const set : {set_t::attract_k, set_t::repel_k, set_t::ignore_k}) {
        u32r1_span_t const offsets = edges.offsets(set);
        offsets[0] = 0u;
    }
    for (u32_t segment = 0; segment != segments; ++segment) {
        u32_t const first = lengths[segment] != 0u ? first_of[cliques[segment]] : segments;
        segment_role_t const role = roles[segment];
        u32_t anchors = 0, targets = 0; // the positives of either side
        for (u32_t member = first; member != segments; member = next_of[member]) {
            anchors += roles[member] == segment_role_t::positive_anchor_k;
            targets += roles[member] == segment_role_t::positive_target_k;
        }
        // Captions of one item read alike, so each keeps at least half its pull on the targets.
        bool const splits = role == segment_role_t::positive_anchor_k && targets != 0u && anchors > targets + 1u;
        f32_t const half = splits ? 0.5f * static_cast<f32_t>(anchors + targets - 1u) : 0.0f;
        f32_t const target_weight = splits ? half / static_cast<f32_t>(targets) : 1.0f;
        f32_t const sibling_weight = splits ? half / static_cast<f32_t>(anchors - 1u) : 1.0f;
        for (u32_t partner_segment = first; partner_segment != segments; partner_segment = next_of[partner_segment]) {
            if (partner_segment == segment) continue;
            u32_t const partner = vertex_base + partner_segment;
            segment_role_t const partner_role = roles[partner_segment];
            set_t const set = edge_set_of_roles_k[std::to_underlying(role)][std::to_underlying(partner_role)];
            f32_t weight = 1.0f;
            switch (set) {
            case set_t::attract_k:
                weight = partner_role == segment_role_t::positive_anchor_k ? sibling_weight : target_weight;
                break;
            case set_t::repel_k: {
                // One of the two is negative, and the weight is that segment's.
                bool const row_is_negative = role == segment_role_t::negative_target_k ||
                                             role == segment_role_t::negative_anchor_k;
                weight = weights.empty() ? 1.0f : weights[row_is_negative ? segment : partner_segment];
                break;
            }
            case set_t::ignore_k: break;
            }
            u32_t& count = written[static_cast<u32_t>(set)];
            if (count == edges.capacity())
                return expected_t::fail(status_code_t::invalid_argument_k,
                                        "a GPU's cliques name over {} edges in one set", edges.capacity());
            u32r1_span_t const ids = edges.ids(set);
            ids[count] = partner;
            if (set != set_t::ignore_k) {
                f32r1_span_t const weights_of_set = edges.weights(set);
                weights_of_set[count] = weight;
            }
            ++count;
        }
        for (set_t const set : {set_t::attract_k, set_t::repel_k, set_t::ignore_k}) {
            u32r1_span_t const offsets = edges.offsets(set);
            offsets[segment + 1u] = written[static_cast<u32_t>(set)];
        }
    }
    return {};
}

/**
 *  @brief The host owner of the relation graph — one memory-owning NumKong tensor per column,
 *      allocated through @c cuda_arena_allocator at fixed capacity, re-uploaded per step, and
 *      viewed by kernels through @ref contrastive_relations_view_t windows over the live extents.
 *
 *  Each edge set owns an offsets row @b [max_vertices+1] and an ID run @b [max_edges] , and all but
 *  the ignore set a weight run @b [max_edges] . Addresses never change after @ref make — the
 *  capture-stability contract — so a replayed graph reads whatever @ref upload staged last. Uploads
 *  run @b outside any capture.
 *
 *  Ownership is deliberately split: the CSR columns are @b owned (they are staged copies of host
 *  data with no other home), while the per-vertex columns are device @b views — the batch pipeline
 *  owns them and re-fills them per step at capture-stable addresses; copying them here would
 *  duplicate per-step state. Both arrive through @ref upload / @ref upload_self_edges , the single
 *  staging entry points.
 */
struct contrastive_relations_t {

    /**
     *  @brief Allocate the edge columns off @p arena at their worst-case capacity; every upload
     *      @c resize s them to the step's live extents without moving an address — the columns' own
     *      shapes are the single source of the live counts.
     *  @param[in,out] arena The arena the columns are allocated from.
     *  @param[in] max_vertices Most local vertex rows any step will hold.
     *  @param[in] max_edges Most explicit edges any step will hold, per edge set.
     */
    [[nodiscard]] static expected<contrastive_relations_t> make(cuda_arena_t& arena, u32_t max_vertices,
                                                                u32_t max_edges) noexcept {
        if (max_vertices == 0)
            return expected<contrastive_relations_t>::fail(status_code_t::invalid_argument_k,
                                                           "Relations need at least one vertex row");
        contrastive_relations_t relations;
        cuda_arena_allocator<u32_t> index_allocator {arena};
        cuda_arena_allocator<f32_t> weight_allocator {arena};
        std::size_t const offsets_count = max_vertices + 1u;
        bool allocated = true;
        for (edges_t* set : {&relations.attract_, &relations.repel_, &relations.ignore_}) {
            allocated = allocated && allocate_uninitialized(set->offsets, {offsets_count}, index_allocator);
            if (max_edges == 0) continue;
            allocated = allocated && allocate_uninitialized(set->ids, {max_edges}, index_allocator);
            if (set == &relations.ignore_) continue;
            allocated = allocated && allocate_uninitialized(set->weights, {max_edges}, weight_allocator);
        }
        if (!allocated)
            return expected<contrastive_relations_t>::fail(
                status_code_t::out_of_memory_k,
                "relations column allocation failed (max_vertices={} max_edges={} arena_used={})", max_vertices,
                max_edges, arena.used());
        return expected<contrastive_relations_t> {std::move(relations)};
    }

    /**
     *  @brief Validate a host CSR and stage it into the device columns on @p stream —
     *      @b outside capture.
     *
     *  Every invariant is checked here, where the data is still host-resident, and every violation
     *  is a named failure: capacity overflow, offset rows of the wrong length, non-monotone or
     *  non-zero-based offsets, edges without a weight each, unsorted or duplicate IDs within a run,
     *  IDs outside @c [0,to_vertices_per_mesh) , negative weights. There is no silent fallback.
     *
     *  @param[in] attract The attract set; its offsets span @c from_vertices_per_gpu+1 .
     *  @param[in] repel The repel set over the same rows.
     *  @param[in] ignore The ignore set over the same rows, its weights unread; empty offsets
     *      mean no ignores.
     *  @param[in] from_vertices The rows' per-step columns, each empty or
     *      @b [from_vertices_per_gpu] .
     *  @param[in] to_vertices The candidates' per-step columns by global vertex ID, each empty or
     *      @b [to_vertices_per_mesh] ; identities and modalities come on both sides or neither.
     *  @param[in] to_vertices_per_mesh How many global vertices the to-side columns span.
     *  @param[in] self_edge_base Global ID of local vertex 0's own copy, the base of
     *      the implicit self-edges.
     *  @param[in] ambient_repulsion_weight Weight of every unnamed cell; 0
     *      removes in-batch negatives.
     *  @param[in] stream The stream the host CSR is staged on.
     */
    [[nodiscard]] expected_t upload(contrastive_edges_view_t attract, contrastive_edges_view_t repel,
                                    contrastive_edges_view_t ignore, contrastive_vertices_view_t from_vertices,
                                    contrastive_vertices_view_t to_vertices, std::size_t to_vertices_per_mesh,
                                    std::size_t self_edge_base, f32_t ambient_repulsion_weight,
                                    executor_stream_t& stream) noexcept {

        if (attract.offsets.extent(0) < 2 || attract.offsets.extent(0) != repel.offsets.extent(0))
            return expected_t::fail( //
                status_code_t::invalid_argument_k,
                "attract and repel offset rows must both span from_vertices_per_gpu+1 (got {} and {})",
                attract.offsets.extent(0), repel.offsets.extent(0));
        u32_t const from_vertices_per_gpu = static_cast<u32_t>(attract.offsets.extent(0) - 1u);
        if (from_vertices.identity.empty() != to_vertices.identity.empty() ||
            (!from_vertices.identity.empty() && (from_vertices.identity.extent(0) != from_vertices_per_gpu ||
                                                 to_vertices.identity.extent(0) != to_vertices_per_mesh)))
            return expected_t::fail(status_code_t::invalid_argument_k,
                                    "identities span {} rows and {} vertices, expected both empty or {} and {}",
                                    from_vertices.identity.extent(0), to_vertices.identity.extent(0),
                                    from_vertices_per_gpu, to_vertices_per_mesh);
        if (from_vertices.modality.empty() != to_vertices.modality.empty() ||
            (!from_vertices.modality.empty() && (from_vertices.modality.extent(0) != from_vertices_per_gpu ||
                                                 to_vertices.modality.extent(0) != to_vertices_per_mesh)))
            return expected_t::fail(status_code_t::invalid_argument_k,
                                    "modalities span {} rows and {} vertices, expected both empty or {} and {}",
                                    from_vertices.modality.extent(0), to_vertices.modality.extent(0),
                                    from_vertices_per_gpu, to_vertices_per_mesh);
        bool const has_ignores = !ignore.offsets.empty();
        if (has_ignores && ignore.offsets.extent(0) != attract.offsets.extent(0))
            return expected_t::fail( //
                status_code_t::invalid_argument_k,
                "ignore offsets must span from_vertices_per_gpu+1 like the others (got {}, expected {})",
                ignore.offsets.extent(0), attract.offsets.extent(0));
        if (attract.weights.extent(0) != attract.ids.extent(0) || repel.weights.extent(0) != repel.ids.extent(0))
            return expected_t::fail(status_code_t::invalid_argument_k,
                                    "{} attract and {} repel edges have {} and {} weights, and each needs its own",
                                    attract.ids.extent(0), repel.ids.extent(0), attract.weights.extent(0),
                                    repel.weights.extent(0));
        ignore.weights = {};

        expected_t checked = validate_edges_("attract", attract, to_vertices_per_mesh);
        if (checked) checked = validate_edges_("repel", repel, to_vertices_per_mesh);
        if (checked && has_ignores) checked = validate_edges_("ignore", ignore, to_vertices_per_mesh);
        if (!checked) return checked;

        if (!attract_.resize(attract) || !repel_.resize(repel) || !ignore_.resize(ignore))
            return expected_t::fail( //
                status_code_t::unsupported_k,
                "relations exceed the reserved capacities (vertices={}/{} attract={}/{} repel={}/{} ignore={}/{})",
                from_vertices_per_gpu + 1u, attract_.offsets.capacity(), attract.ids.extent(0), attract_.ids.capacity(),
                repel.ids.extent(0), repel_.ids.capacity(), ignore.ids.extent(0), ignore_.ids.capacity());

        auto crosses = [&](contrastive_edges_view_t edges) noexcept {
            return std::any_of(edges.ids.data(), edges.ids.data() + edges.ids.extent(0), [&](u32_t id) noexcept {
                return id < self_edge_base || id - self_edge_base >= from_vertices_per_gpu;
            });
        };
        expected_t copied = attract_.copy(attract, stream);
        if (copied) copied = repel_.copy(repel, stream);
        if (copied) copied = ignore_.copy(ignore, stream);
        if (!copied) return copied;
        view_ = {.attract = attract_.view(),
                 .repel = repel_.view(),
                 .ignore = ignore_.view(),
                 .from_vertices = from_vertices,
                 .to_vertices = to_vertices,
                 .crosses_gpus = crosses(attract) || crosses(repel) || crosses(ignore),
                 .positives = contrastive_positives_t::named_k,
                 .self_edge_base = self_edge_base,
                 .ambient_repulsion_weight = ambient_repulsion_weight};
        return {};
    }

    /** Stage the zero-edge self-edge default: every vertex attracts its own copy, over a zeroed
     *  offsets row that names no edge, and both sides' columns are adopted as in @ref upload . */
    [[nodiscard]] expected_t upload_self_edges(u32_t from_vertices_per_gpu, contrastive_vertices_view_t from_vertices,
                                               contrastive_vertices_view_t to_vertices, std::size_t self_edge_base,
                                               f32_t ambient_repulsion_weight, executor_stream_t& stream) noexcept {
        if (from_vertices_per_gpu == 0 || !nk::succeeded(attract_.offsets.resize({from_vertices_per_gpu + 1u})))
            return expected_t::fail(status_code_t::unsupported_k,
                                    "self-edge relations for {} vertices exceed the column capacity of {}",
                                    from_vertices_per_gpu, attract_.offsets.capacity());
        if (expected_t reset = zero_async(attract_.offsets.span(), stream); !reset) return reset;
        view_ = {.attract = {.offsets = attract_.offsets.view()},
                 .from_vertices = from_vertices,
                 .to_vertices = to_vertices,
                 .positives = contrastive_positives_t::own_copy_k,
                 .self_edge_base = self_edge_base,
                 .ambient_repulsion_weight = ambient_repulsion_weight};
        return {};
    }

    /** The graph the last successful upload staged; kernels take it by value. */
    [[nodiscard]] contrastive_relations_view_t view() const noexcept { return view_; }

  private:

    /** All host-side invariants of one edge set (attract / repel / ignore); every violation names
     *  the @p edge_kind and the row. */
    [[nodiscard]] expected_t validate_edges_(sz::string_view_t edge_kind, contrastive_edges_view_t edges,
                                             std::size_t to_vertices_per_mesh) const noexcept {
        auto const [offsets, ids, weights] = edges;
        std::size_t const rows = offsets.extent(0) - 1u;
        std::size_t const edge_count = ids.extent(0);
        if (offsets[0] != 0u)
            return expected_t::fail(status_code_t::invalid_argument_k, "{} offsets must start at 0 (got {})", edge_kind,
                                    offsets[0]);
        if (offsets[rows] != edge_count)
            return expected_t::fail(status_code_t::invalid_argument_k,
                                    "{} offsets must end at the edge count {} (got {})", edge_kind, edge_count,
                                    offsets[rows]);
        for (std::size_t row = 0; row != rows; ++row) {
            if (offsets[row] > offsets[row + 1])
                return expected_t::fail(status_code_t::invalid_argument_k, "{} offsets decrease at row {} ({} > {})",
                                        edge_kind, row, offsets[row], offsets[row + 1]);
            for (u32_t edge = offsets[row]; edge < offsets[row + 1]; ++edge) {
                u32_t const id = ids[edge];
                if (id >= to_vertices_per_mesh)
                    return expected_t::fail(status_code_t::invalid_argument_k,
                                            "{} id {} at row {} is outside [0,{}) — ids are global", edge_kind, id, row,
                                            to_vertices_per_mesh);
                if (edge > offsets[row] && ids[edge - 1] >= id)
                    return expected_t::fail( //
                        status_code_t::invalid_argument_k,
                        "{} run of row {} is not strictly ascending ({} then {}) — the kernel's binary search " //
                        "would silently mis-score",
                        edge_kind, row, ids[edge - 1], id);
                if (!weights.empty() && weights[edge] < 0.0f)
                    return expected_t::fail(status_code_t::invalid_argument_k, "{} weight {} at row {} is negative",
                                            edge_kind, weights[edge], row);
            }
        }
        return {};
    }

    /** One owned edge set, allocated once at its worst-case capacity and resized per upload: each
     *  column's own shape IS the live extent, and its <tt>capacity()</tt> the staging ceiling. */
    struct edges_t {
        u32r1_tensor_arena_t offsets {}, ids {};
        f32r1_tensor_arena_t weights {};

        /** Whether the capacity holds @p edges , now the columns' extents. */
        [[nodiscard]] bool resize(contrastive_edges_view_t edges) noexcept {
            return nk::succeeded(offsets.resize({edges.offsets.extent(0)})) &&
                   nk::succeeded(ids.resize({edges.ids.extent(0)})) &&
                   nk::succeeded(weights.resize({edges.weights.extent(0)}));
        }

        /** Stage @p edges , host columns of the extents @ref resize took, on @p stream . */
        [[nodiscard]] expected_t copy(contrastive_edges_view_t edges, executor_stream_t& stream) noexcept {
            expected_t copied = copy_host_to_device(edges.offsets, offsets.span(), stream);
            if (copied) copied = copy_host_to_device(edges.ids, ids.span(), stream);
            if (copied) copied = copy_host_to_device(edges.weights, weights.span(), stream);
            return copied;
        }

        [[nodiscard]] contrastive_edges_view_t view() const noexcept {
            return {offsets.view(), ids.view(), weights.view()};
        }
    };

    edges_t attract_ {}, repel_ {}, ignore_ {};

    /** The graph over the columns above and the batch's, whole as the last upload left it. */
    contrastive_relations_view_t view_ {};
};

} // namespace unum::uform::train
