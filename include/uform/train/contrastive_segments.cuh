/**
 *  @file include/uform/train/contrastive_segments.cuh
 *  @author Ash Vardanian
 *  @date July 2, 2026
 *  @brief Sharded sigmoid-pairwise (SigLIP-BCE) contrastive loss over pooled @b segment embeddings
 *      — the Embedder objective, as a function object with owned scratch and tensor-core matmuls.
 *
 *  The loss is best read as a @b force-directed @b graph @b layout relaxing in embedding space:
 *  every pooled embedding is a vertex, the relation graph's attract edges are springs pulling
 *  matched pairs together on the cosine sphere, repel edges and the ambient repulsion push
 *  everything else apart, and one call evaluates the potential (the weighted sigmoid-BCE on the
 *  Matryoshka cosine) and its forces (the gradients). Because the potential is a plain @b sum over
 *  independent vertex pairs (no softmax / InfoNCE normalisation), it distributes trivially: the
 *  global vertex axis partitions into @b per-GPU @b subgraphs and the call loops them, scoring
 *  each against the rank-owned vertices and accumulating. No @b [global_batch,hidden] embedding
 *  block ever materialises.
 *
 *  @section gemms The heavy passes are tensor-core matmuls
 *
 *  The nested prefixes decompose into disjoint @b segments @c [D_{p-1},D_p) , and every O(R² · H)
 *  pass is a BFloat16 → Float32 NumKong product over segments, its B operand packed at call time:
 *
 *      - scores: @c raw_p = V_seg·N_segᵀ + raw_{p-1} per segment (owned vertices × subgraph vertices), so
 *        prefix @c p 's raw dot builds on prefix @c p-1 's — the nesting costs one full-width product, not
 *        @c K ;
 *      - from-vertex forces: @c from_vertices_grad[:,seg] += G_seg·N_seg , with @c G_seg the suffix sum of
 *        the per-prefix @c d(raw) blocks over the prefixes containing the segment;
 *      - to-vertex forces, unless @c contrastive_forces_t::whole_rows_k leaves none:
 *        @c subgraph.to_vertices_grad[:,seg] += G_segᵀ × V_seg .
 *
 *  Hand-rolled kernels keep only the O(R² · K) and O(R · H · K) epilogues: norms, the scaled-cosine
 *  scaling, the pair loss with the relation resolution, the @c d(raw) build and its suffix
 *  accumulation, the cosine self-coefficient folds, the finalise, and the casts. Determinism holds
 *  through the products: NumKong has no split-K, so every run and every replay sums in the same
 *  order; the packs and transposes are owned arena tensors, so no allocation hides inside a call —
 *  the capture guard of @c gpu_replay_graph_t::make would name it if it did.
 *
 *  @section gpu_subgraphs The force grid as a per-GPU subgraph loop
 *
 *  The global force grid is @b [from_vertices_per_gpu,to_vertices_per_mesh] . Each GPU's subgraph
 *  owns a contiguous run of the global vertex axis starting at its @c global_offset ; the subgraphs
 *  tile the axis in order, without gap or overlap. The mesh is homogeneous, so @b every subgraph is
 *  @b [to_vertices_per_gpu,hidden] — the shape is baked at construction and ragged reality is PAD
 *  in the relation view, never a shape change. A subgraph's @c to_vertices view may point at:
 *
 *      - this rank's own vertices — the single-GPU case, or several local tiles of one clique;
 *      - a peer GPU's vertices inside this host_domain, reachable over NVLink peer mappings;
 *      - a @b landed copy of a remote multimem_domain's vertices, delivered into a gather handle's
 *        symmetric heap by @ref infiniband_all_gather — the cross-cluster case. The math is
 *        placement-blind: the transport fills subgraphs, the loss never knows the difference.
 *
 *  @section labels Edges come from the relation graph
 *
 *  Every pair's edge set and weight resolve through @c contrastive_pair_relation against the
 *  @ref unum::uform::train::contrastive_relations_view_t taken by value at launch: PAD > ignore >
 *  self > attract > item > repel > source, content or no entry > ambient repulsion, with the
 *  self-edge default when no explicit edges or identities are staged.
 *
 *  @section balanced Score, loss and force passes
 *
 *  A call scores every subgraph into a @b [prefixes,subgraphs,rows,neighbors] stash of scaled
 *  cosines, hands the whole rows to @c contrastive_pair_loss_t , which rewrites them into logit
 *  gradients, and then turns each subgraph's gradients into forces. Under the balanced form,
 *  attractive and repulsive contributions are normalised @b separately by their own per-vertex
 *  weight totals @c Σw⁺(i) / @c Σw⁻(i) and averaged over the @b live global vertex count, PAD
 *  excluded: @c loss = Σ_i (pos_i/Σw⁺(i) + neg_i/Σw⁻(i)) / live_vertices_per_mesh . The ranked form
 *  couples each row's positives with its negatives instead, as @c contrastive_pair_loss_t states.
 *
 *  @section distributed Distributed contract — rank-local object, collectives at the boundaries
 *
 *  A call computes the rank-local contribution: @c loss_out is this rank's per-vertex-mean
 *  potential summand (one all-reduce-sum yields the global mean), @c from_vertices_grad is the full
 *  force on the rank-owned vertices, and each subgraph's @c to_vertices_grad is this rank's Float32
 *  force contribution to that subgraph's vertices (reduce-scatter-summed across ranks by the caller
 *  — @c infiniband_all_reduce across domains — then cast). Ordering is the caller's; no rank writes
 *  memory another rank reads during the loss.
 *
 *  Under @c contrastive_forces_t::whole_rows_k the ranks share four scalars a row before the loss
 *  and no force after it. The cosine is symmetric, so the two gradients of a pair add before the
 *  product: @c d(raw)[i,j] = (β_i × g[i,j] + β_j × g[j,i]) / (‖i‖ × ‖j‖) , and @c g[j,i] needs
 *  the weights of row @c j , its bias, and the relation of @c j to @c i .
 *
 *  @section traffic What the distributed case actually moves
 *
 *  With @c D multimem_domains, @c R vertex rows per domain and @c H hidden, one loss step exchanges
 *  per domain, each way, under @c contrastive_forces_t::rows_and_columns_k :
 *
 *      - vertex all-gather: @c (D-1)·R·H·2 bytes — recursive doubling sends @c 2^r subgraphs in round
 *        @c r , summing to every other domain's BFloat16 vertices exactly once;
 *      - force all-reduce-sum: @c log2(D)·R·H·4 bytes — the Float32 contribution to each remote
 *        subgraph, once per round;
 *      - loss / β / bias reduces: @c O(D) scalars — noise.
 *
 *  Total ≈ @c (2 · (D-1)+4 · log2(D)) · R · H bytes per domain per step — @b linear in the
 *  domain's own vertex count and independent of the global batch beyond it: doubling the world
 *  doubles the repulsors every vertex feels while each domain's traffic grows by one more
 *  subgraph, not by the whole world.
 *
 *  @section ownership Owned scratch, baked shapes
 *
 *  @c contrastive_segments_t owns every scratch tensor (arena-backed NumKong tensors, like
 *  @ref unum::uform::train::contrastive_relations_t owns its columns) and every product's packing
 *  buffer. Construction is the validation and the sizing; a call is a pure enqueue. A different
 *  shape is a different object — exactly the capture contract of
 *  @ref unum::uform::train::multimodal_batch_shape_t .
 */
#pragma once

#include <cstddef> // `std::size_t`, `std::byte`
#include <cmath>   // `sqrtf`, `expf`, `log1pf`, `fabsf`, `fmaxf`, `isfinite`

#include <span> // `std::span` — per-rank object lists

#include <cuda.h>      // `cuMemsetD8Async`, `cuMemcpyDtoDAsync`
#include <cuda_bf16.h> // `__nv_bfloat16`

#include <numkong/tensor.hpp> // `nk::tensor_view`, `nk::tensor_span`, `nk::tensor`

#include "uform/train/contrastive_relations.cuh"      // `contrastive_relations_view_t`, `contrastive_recipe_t`
#include "uform/utilities/infiniband_collectives.cuh" // `colocated_domain_t`, `infiniband_all_reduce/all_gather` — level-2
#include "uform/utilities/multimem_collectives.cuh" // `multimem_domain_t` — the main-owned level-1 force surface
#include "uform/utilities/vram_nvidia_schedule.cuh" // `executor_stream_t`, `launch_kernel`
#include "uform/utilities/types.hpp" // `expected_t`, `status_t`, `warp_size_k`, `kernel_block_size_default_k`
#include "uform/train/numerics.cuh"  // `gpu_numerics_t`, the NumKong products

namespace unum::uform::train {
using namespace unum::uform::utilities;

/** Most Matryoshka prefix widths one loss supports; the dims travel to every kernel by value
 *  inside @ref matryoshka_prefixes_t , so the bound keeps the kernel-argument footprint fixed. */
inline constexpr u32_t max_matryoshka_prefixes_k = 8u;

/**
 *  @brief Denominator floor for cosine normalisation @c ‖q‖ · ‖c‖ .
 *
 *  A pair whose norm product is at or below the floor scores a cosine of zero and takes no
 *  gradient, like any constant. A pair above it keeps its exact gradient, whose gain on an
 *  embedding stays under @c β · ‖partner‖/floor .
 */
inline constexpr f32_t cosine_denominator_floor_k = 1.0e-2f;

/** Which pair loss turns an anchor row's scores into logit gradients. */
enum class contrastive_pair_loss_form_t : u32_t {

    /** The sigmoid BCE of every cell, its attract and repel halves normalized apart. */
    balanced_k = 0,

    /** The sigmoid BCE of every positive's score over every negative's, where the bias cancels. */
    ranked_k = 1,

    /** SigLIP's sigmoid BCE of every cell, each repel weighed like an attract, so the negatives sum
     *  instead of sharing one half of the row's loss. A row without an attract trains nothing. */
    sigmoid_k = 2,
};

/** Which forces a GPU computes from the pairs of its rows. */
enum class contrastive_forces_t : u32_t {

    /** The force of every pair on its row and on its column. A column belongs to any GPU, so the
     *  GPUs sum the column forces of the whole world. Serves every loss, and three cases need it:
     *  the ranked form, where the gradient of a pair depends on every score of its row; edges that
     *  name a vertex of another GPU, as those of a caller's own items may; and a world of more than
     *  one multimem domain, where the row terms are not shared yet. */
    rows_and_columns_k = 0,

    /** The whole force on its own rows, adding to every pair the gradient that the other vertex's
     *  row has for it, so no force leaves the GPU. The GPUs share the @ref row_term_t of every
     *  row instead. Serves the balanced and sigmoid forms over self-edges and over cliques that
     *  stay on one GPU, as those of a dataset do. */
    whole_rows_k = 1,
};

/** What the gradient of a pair in one row takes besides its score and relation, in the columns of
 *  a table of rows. */
enum class row_term_t : u32_t {
    attract_k = 0,
    repel_k,
    inverse_temperature_k,
    bias_k,
    count_k,
};

/** Floor on a per-vertex @c Σw denominator so a fully-masked row yields a finite zero loss and
 *  zero gradient instead of a divide-by-zero. */
inline constexpr f32_t weight_sum_floor_k = 1.0e-12f;

/** The three rows of the pair loss's @b [3,rows] accumulator, in storage order. */
enum class pair_loss_row_t : u32_t {
    loss_k = 0,
    bias_grad_k = 1,
    log_inverse_temperature_grad_k = 2,
};

/** The per-row sums of a retrieval evaluation, in the columns of its table. Ranked rows hold a
 *  positive and a negative; a hit ranks its best positive first, or within the top five; chance is
 *  the share of positives among the scored cells; the cosine and hard-negative columns count the
 *  scored cells; the last two hold the row's squared norm and its squared products with every live
 *  vertex once the world's mean unit vector is subtracted, for the effective rank. */
enum class retrieval_column_t : u32_t {
    ranked_k = 0,
    hit_at_1_k,
    hit_at_5_k,
    chance_k,
    attract_cosine_k,
    attracts_k,
    ambient_cosine_k,
    ambients_k,
    hard_above_k,
    hards_k,
    centred_norm_k,
    centred_products_k,
    count_k,
};

/** The positives one pass over a ranked row's negatives sums at once: the register tile of their
 *  per-positive totals. */
inline constexpr u32_t ranked_positives_per_pass_k = 8u;

/** One GPU's subgraph of the force layout: its contiguous run of the global vertex axis — always
 *  @b [to_vertices_per_gpu,hidden] , wherever the transport put it (local tile, NVLink peer
 *  memory, or a landed remote copy). Vertex existence (PAD) is state of the relation view, not
 *  of the subgraph. */
struct gpu_subgraph_t {

    /** @b [to_vertices_per_gpu,hidden] BFloat16 to-vertex (column) tower of
     *  this block, row-major. */
    bf16r2_view_t to_vertices {};

    /** Global vertex id of this subgraph's row 0 — shifts its local rows onto the global vertex
     *  axis. */
    std::size_t global_offset = 0;

    /** @b [to_vertices_per_gpu,hidden] Float32 output — this rank's force contribution
     *  to the subgraph's to-vertices; Float32 so the caller can reduce-scatter-sum
     *  without per-rank rounding. Empty under @c whole_rows_k . */
    f32r2_span_t to_vertices_grad {};

    /** @b [to_vertices_per_gpu,row_terms] what @ref contrastive_segments_t::write_row_terms wrote
     *  on this block's GPU, under @c whole_rows_k alone. */
    f32r2_view_t row_terms {};
};

/** The validated Matryoshka prefix widths — a fixed-capacity value type every kernel takes by
 *  value. Construction is the validation: @ref make rejects an empty, oversized, non-ascending, or
 *  over-wide ladder, so an instance is always well-formed. */
struct matryoshka_prefixes_t {

    /** Validate @p prefix_dims (strictly ascending, each @c >=1 and @c <=hidden , at most
     *  @ref max_matryoshka_prefixes_k entries) and adopt them. */
    [[nodiscard]] static expected<matryoshka_prefixes_t> make(u32r1_view_t prefix_dims, std::size_t hidden) noexcept;

    /** Number of nested prefixes. */
    [[nodiscard]] constexpr u32_t size() const noexcept { return count_; }

    /** Width of prefix @p index — strictly ascending in @p index . */
    [[nodiscard]] constexpr u32_t operator[](u32_t index) const noexcept { return dims_[index]; }

    /** First channel of segment @p index — the previous prefix's width, 0 for the first. */
    [[nodiscard]] constexpr u32_t segment_begin(u32_t index) const noexcept {
        return index != 0 ? dims_[index - 1] : 0u;
    }

    /** Channel count of segment @p index . */
    [[nodiscard]] constexpr u32_t segment_width(u32_t index) const noexcept {
        return dims_[index] - segment_begin(index);
    }

  private:
    u32_t dims_[max_matryoshka_prefixes_k] {};
    u32_t count_ = 0;
};

#if defined(__CUDACC__)

/** The per-vertex logit scale β: the device entry selected by the from-vertex's temperature group,
 *  or the host fallback when no device view is bound. */
[[nodiscard]] __device__ inline f32_t contrastive_from_vertex_beta_(contrastive_recipe_t const& recipe,
                                                                    u32_t vertex_index) noexcept {
    if (recipe.inverse_temperature_device.empty()) return recipe.inverse_temperature;
    temperature_group_t const temperature_group = recipe.from_vertex_temperature_group.empty()
                                                      ? temperature_group_t {0}
                                                      : recipe.from_vertex_temperature_group[vertex_index];
    return recipe.inverse_temperature_device[static_cast<u32_t>(temperature_group)];
}

/** The per-vertex additive logit bias — the sibling of @ref contrastive_from_vertex_beta_ . */
[[nodiscard]] __device__ inline f32_t contrastive_from_vertex_bias_(contrastive_recipe_t const& recipe,
                                                                    u32_t vertex_index) noexcept {
    if (recipe.bias_device.empty()) return recipe.bias;
    temperature_group_t const temperature_group = recipe.from_vertex_temperature_group.empty()
                                                      ? temperature_group_t {0}
                                                      : recipe.from_vertex_temperature_group[vertex_index];
    return recipe.bias_device[static_cast<u32_t>(temperature_group)];
}

/** What gives a pair the gradient that its other vertex's row has for it: the graph over every row
 *  of this GPU, and the @b [to_vertices_per_mesh,row_terms] table of the world's rows. An empty
 *  table leaves each pair the gradient of its own row alone. */
struct contrastive_other_rows_t {
    contrastive_relations_view_t relations {};
    f32r2_view_t row_terms {};
};

/**
 *  @brief The pair loss over whole anchor rows, the component every contrastive loss owns: it turns
 *      a stash of scaled scores into logit gradients in place, then folds the loss and the
 *      temperature summands.
 *
 *  Row @c r is local vertex @c r , and candidate @c s · per_subgraph+n of the stash is global
 *  vertex @c s · to_vertices_per_gpu+n , so every GPU's last vertices may stay out of it. Under
 *  @c balanced_k every cell is a sigmoid BCE on @c β · score+bias , its attract and repel halves
 *  normalized apart, and under @c sigmoid_k every repel is weighed on the attracts' scale instead.
 *  Under @c ranked_k , row @c i scores @c Σ_p Σ_n w_p · w_n · softplus(x_n−x_p)/(Σw_p · Σw_n) over
 *  the attract set @c P_i and the repel and ambient set @c N_i , where the bias cancels and its
 *  gradient is zero. All three average over the live anchors, and every fold runs in a fixed order.
 */
struct contrastive_pair_loss_t {

    /** Allocate the @b [3,rows] accumulator, and under @c ranked_k the
     *  @b [scores_per_tile] gradient stash the positives' scores must outlive. Zero
     *  @p scores_per_tile makes one tile of all the rows. */
    [[nodiscard]] static expected<contrastive_pair_loss_t> make(cuda_arena_t& arena, u32_t rows,
                                                                u32_t candidates_per_row,
                                                                contrastive_pair_loss_form_t form,
                                                                std::size_t scores_per_tile = 0) noexcept;

    /**
     *  @brief Rewrite @p logits from scaled scores into @c d(loss)/d(logit) and write the loss and
     *      the temperature summands, enqueue-only and capture-safe.
     *
     *  @param[in,out] logits @b [prefixes,subgraphs,rows,per_subgraph] Float32: @c β · score
     *      without the bias in, the logit gradient out.
     *  @param[in] relations The relation graph over the rows and the global candidates.
     *  @param[in] recipe β and bias, host scalars or per-temperature-group device entries.
     *  @param[in] live_anchors @b [1] the mean divisor, floored at one here.
     *  @param[out] loss_out @b [1] Float32 summand of the mean. Overwritten.
     *  @param[in] stream The stream every kernel is enqueued on.
     *  @param[out] log_inverse_temperature_grad Optional @b [temperature_group_count]
     *      summands; empty disables.
     *  @param[out] bias_grad Optional @b [temperature_group_count] summands, zero under the ranked
     *      form; empty disables.
     */
    [[nodiscard]] expected_t operator()(f32r4_span_t logits, contrastive_relations_view_t relations,
                                        contrastive_recipe_t recipe, f32r1_view_t live_anchors, f32r1_span_t loss_out,
                                        executor_stream_t& stream, f32r1_span_t log_inverse_temperature_grad = {},
                                        f32r1_span_t bias_grad = {}) noexcept;

    /** Clear every row's summands, which rows no tile covers keep. */
    [[nodiscard]] expected_t reset(executor_stream_t& stream) noexcept {
        return zero_async(from_vertex_accumulator_.span(), stream);
    }

    /** Rewrite the @p logits of a tile whose first row is @p row_begin and keep its rows' summands;
     *  @p relations and @p recipe describe the tile's rows alone. The @p other_rows add the
     *  gradient that each pair's other row has for the same score, but nothing to the summands. */
    [[nodiscard]] expected_t differentiate(f32r4_span_t logits, u32_t row_begin, contrastive_relations_view_t relations,
                                           contrastive_recipe_t recipe, f32r1_view_t live_anchors,
                                           contrastive_other_rows_t other_rows, executor_stream_t& stream) noexcept;

    /** Fold every row's summands into the outputs of a call. */
    [[nodiscard]] expected_t finalize(contrastive_recipe_t recipe, f32r1_span_t loss_out, executor_stream_t& stream,
                                      f32r1_span_t log_inverse_temperature_grad, f32r1_span_t bias_grad) noexcept;

  private:

    /** @b [3,rows] per-row loss, bias and log-β gradient summands, in
     *  @ref pair_loss_row_t order. */
    f32r2_tensor_arena_t from_vertex_accumulator_ {};

    /** @b [scores_per_tile] one prefix's ranked gradients, written while its scores are still read;
     *  empty unless @c ranked_k . */
    f32r1_tensor_arena_t ranked_grad_ {};

    /** Candidates of a row when every subgraph's vertices are scored, which number them. */
    u32_t candidates_per_row_ = 0;

    /** The pair loss baked at @ref make . */
    contrastive_pair_loss_form_t form_ = contrastive_pair_loss_form_t::balanced_k;
};

/** The baked geometry of one segments loss — every capacity a call may not exceed; a different
 *  config is a different object, exactly the capture contract of
 *  @ref unum::uform::train::multimodal_batch_shape_t . */
struct contrastive_segments_config_t {

    /** Owned (pooled) from-vertex rows this rank scores — the force grid's row count. */
    u32_t from_vertices_per_gpu = 0;

    /** Embedding width shared by both towers. */
    u32_t hidden = 0;

    /** To-vertex rows in every GPU's subgraph — world-uniform, the homogeneous-mesh guarantee. */
    u32_t to_vertices_per_gpu = 0;

    /** Subgraphs scored per step — the world's GPU count when fully gathered. */
    u32_t gpu_subgraphs_per_step = 0;

    /** Learnable β and bias entries the recipe selects by group, sizing the temperature grads. */
    u32_t temperature_groups = 1;

    /** The batches whose vertices one call scores, while its grids hold the pairs of one. */
    u32_t batches_per_step = 1;

    /** The pair loss over each anchor row. */
    contrastive_pair_loss_form_t pair_loss = contrastive_pair_loss_form_t::balanced_k;

    /** The forces a call computes; the default serves every loss and graph. */
    contrastive_forces_t forces = contrastive_forces_t::rows_and_columns_k;
};

/** The segments contrastive loss as a function object: shapes, Matryoshka prefixes, and every
 *  scratch tensor are baked at @ref make — a call is a pure enqueue, capture-safe and
 *  bit-reproducible (see the file header). */
struct contrastive_segments_t {

    /**
     *  @brief Bake everything static: validate the prefix ladder, and allocate every scratch
     *      tensor and the products' packing buffer off @p arena — so a constructed loss never
     *      sizes and never allocates.
     *
     *  @param[in] config The baked geometry (see @ref contrastive_segments_config_t ); @c hidden a
     *      multiple of 8.
     *  @param[in] prefix_dims Matryoshka prefix widths, validated through
     *      @ref matryoshka_prefixes_t , each a multiple of 8 so every segment's column band starts
     *      on NumKong's 16-byte boundary.
     *  @param[in] numerics The NumKong kernels every product calls.
     */
    [[nodiscard]] static expected<contrastive_segments_t> make(cuda_arena_t& arena,
                                                               contrastive_segments_config_t config,
                                                               u32r1_view_t prefix_dims,
                                                               gpu_numerics_t const& numerics) noexcept;

    /**
     *  @brief Rank-local forward + backward for one step — enqueue-only, capture-safe. Inputs and
     *      outputs are the only per-call state; every intermediate lives inside the object.
     *
     *  @param[in] from_vertices This rank's owned @b [rows,hidden] BFloat16 from-vertex tower.
     *  @param[in] gpu_subgraphs @b [gpu_subgraphs_per_step] descriptors, each
     *      @b [to_vertices_per_gpu,hidden] , tiling the global vertex axis in order.
     *  @param[in] relations The staged relation graph view; @c from_vertices_per_gpu() must equal
     *      the baked rows. Rows and columns past the live ends take no part, and a captured call
     *      replays the live ends it was recorded with.
     *  @param[in] recipe β / bias / ambient-repulsion weight, host scalars or
     *      per-temperature-group device entries.
     *  @param[out] loss_out @b [1] Float32 rank-local summand of the mean over the live vertices of
     *      the global axis, which the relations' to-vertex lengths count. Overwritten.
     *  @param[out] from_vertices_grad @b [rows,hidden] BFloat16 force on the
     *      owned from-vertices. Overwritten.
     *  @param[in] stream The stream every kernel and matmul is enqueued on.
     *  @param[out] log_inverse_temperature_grad Optional @b [temperature_group_count]
     *      summands; empty disables.
     *  @param[out] bias_grad Optional @b [temperature_group_count] summands; empty disables.
     */
    [[nodiscard]] expected_t operator()(bf16r2_view_t from_vertices, nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                        contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                        f32r1_span_t loss_out, bf16r2_span_t from_vertices_grad,
                                        executor_stream_t& stream, f32r1_span_t log_inverse_temperature_grad = {},
                                        f32r1_span_t bias_grad = {}) noexcept;

  private:
    friend struct distributed_contrastive_segments_t;

    /** Start a call as @ref operator() does: validate its views, lay out its tiles and zero what
     *  they add onto. The @ref tiles_ then follow through @ref differentiate_ , and @ref finalize_
     *  ends the call, so the tiles of several GPUs can be queued in turn. */
    [[nodiscard]] expected_t reset_(bf16r2_view_t from_vertices, nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                    contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                    f32r1_span_t loss_out, bf16r2_span_t from_vertices_grad, executor_stream_t& stream,
                                    f32r1_span_t log_inverse_temperature_grad, f32r1_span_t bias_grad) noexcept;

    /** The tiles of the call that @ref reset_ started over @p relations . */
    [[nodiscard]] u32_t tiles_(contrastive_relations_view_t relations) const noexcept {
        return divide_round_up(relations.from_vertices.scored(config_.from_vertices_per_gpu), rows_per_tile_());
    }

    /** Score tile @p tile of the rows against every subgraph, with its loss and its forces. */
    [[nodiscard]] expected_t differentiate_(u32_t tile, bf16r2_view_t from_vertices,
                                            nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                            contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                            executor_stream_t& stream) noexcept;

    /** Fold the tiles' summands into the outputs and the force onto @p from_vertices_grad . */
    [[nodiscard]] expected_t finalize_(contrastive_recipe_t recipe, f32r1_span_t loss_out,
                                       bf16r2_span_t from_vertices_grad, executor_stream_t& stream,
                                       f32r1_span_t log_inverse_temperature_grad, f32r1_span_t bias_grad) noexcept;

  public:
    /** Refuse @p relations that @c whole_rows_k cannot weigh, before any GPU waits for another. */
    [[nodiscard]] expected_t check(contrastive_relations_view_t relations) const noexcept;

    /** Write the @ref row_term_t of every row that a call scores as a column into @p row_terms ,
     *  @b [rows,row_terms] , which every GPU's next call reads under @c whole_rows_k . */
    [[nodiscard]] expected_t write_row_terms(contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                             f32r2_span_t row_terms, executor_stream_t& stream) noexcept;

    /** Score the vertices as a call does, at the full width and without the loss, then fold each
     *  row's retrieval into the @b [rows,retrieval_columns] table @ref retrieval reads. */
    [[nodiscard]] expected_t evaluate(bf16r2_view_t from_vertices, nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                      contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                      executor_stream_t& stream) noexcept;

    /** The @b [rows,retrieval_columns] table of the last @ref evaluate , in
     *  @ref retrieval_column_t order. */
    [[nodiscard]] f32r2_view_t retrieval() const noexcept { return retrieval_.view(); }

    /** Vertices of every subgraph the last call scored; those past them took no force. */
    [[nodiscard]] u32_t columns() const noexcept { return static_cast<u32_t>(logits_.extent(3)); }

  private:

    /** The vertices of every subgraph that a call over @p relations scores. */
    [[nodiscard]] u32_t scored_columns_(contrastive_relations_view_t relations) const noexcept {
        // Whole multiples of 8 keep every row of every grid on NumKong's 16-byte boundary.
        u32_t const live = fu::max_of(relations.to_vertices.scored(config_.to_vertices_per_gpu), 1u);
        return fu::min_of(config_.to_vertices_per_gpu, round_up_to_multiple(live, 8u));
    }

    /** Shape the grids of pairs for @p columns vertices of every subgraph. */
    [[nodiscard]] expected_t lay_out_(u32_t columns) noexcept;

    /** Validate a call's views and lay out the columns it scores, then write the live count and
     *  every vertex's prefix norms. */
    [[nodiscard]] expected_t prepare_(bf16r2_view_t from_vertices, nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                      contrastive_relations_view_t relations, executor_stream_t& stream) noexcept;

    /** Write the scaled cosines of the rows @c [begin,end) with every subgraph into the first rows
     *  of @ref logits_ ; @p recipe describes those rows alone. */
    [[nodiscard]] expected_t score_(bf16r2_view_t from_vertices, u32_t begin, u32_t end,
                                    nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs, contrastive_recipe_t recipe,
                                    executor_stream_t& stream) noexcept;

    /** Whether a call computes the forces on the columns too. */
    [[nodiscard]] bool computes_column_forces_() const noexcept {
        return config_.forces == contrastive_forces_t::rows_and_columns_k;
    }

    /** Add the forces of the rows @c [begin,end) with one subgraph onto the rows, and onto the
     *  subgraph's vertices if a call computes them, from the logit gradients in @ref logits_ . */
    [[nodiscard]] expected_t add_forces_(bf16r2_view_t from_vertices, u32_t begin, u32_t end, gpu_subgraph_t subgraph,
                                         std::size_t subgraph_index, contrastive_relations_view_t relations,
                                         contrastive_recipe_t recipe, executor_stream_t& stream) noexcept;

    /** Rows the last @ref lay_out_ made room for, the @c rows_per_tile of the tensors below. */
    [[nodiscard]] u32_t rows_per_tile_() const noexcept { return static_cast<u32_t>(logits_.extent(2)); }

    /** The baked geometry and the validated prefix ladder — every capacity a call
     *  is checked against. */
    matryoshka_prefixes_t prefixes_ {};
    contrastive_segments_config_t config_ {};

    /** The pairs the grids hold of every subgraph and prefix: @c hidden rows against the vertices
     *  of one batch. */
    std::size_t pairs_per_tile_ = 0;

    /** @b [rows,retrieval_columns] per-row retrieval sums of the last @ref evaluate . */
    f32r2_tensor_arena_t retrieval_ {};

    /** @b [hidden] sum of the world's live unit vertices, which @ref evaluate centres on, and the
     *  @b [rows] / @b [subgraphs,neighbors] products of every unit vertex with that sum. */
    f32r1_tensor_arena_t world_centre_ {}, from_vertex_alignment_ {};
    f32r2_tensor_arena_t to_vertex_alignment_ {};

    /** @b [prefixes,rows] per-row L2 norms of the from-vertex tower, and
     *  @b [subgraphs,prefixes,neighbors] those of every subgraph's to-vertex tower. */
    f32r2_tensor_arena_t from_vertex_norms_ {};
    f32r3_tensor_arena_t to_vertex_norms_ {};

    /** @b [prefixes,subgraphs,rows_per_tile,neighbors] per-prefix raw dot products of every
     *  subgraph, and the logits over the same cells: the scaled cosines (β · cos, no bias) the pair
     *  loss rewrites into logit gradients. A tile is @c hidden rows, or as many as
     *  @ref pairs_per_tile_ holds over the neighbors scored. */
    f32r4_tensor_arena_t raw_dot_ {}, logits_ {};

    /** @b [prefixes,rows_per_tile,neighbors] raw-dot gradient of one subgraph block. */
    f32r3_tensor_arena_t raw_dot_grad_ {};

    /** @b [prefixes,rows_per_tile,neighbors] BFloat16 cast of @ref raw_dot_grad_ — the gradient
     *  products' operand, its rows padded to 8 for NumKong's 16-byte stride rule. */
    bf16r3_tensor_arena_t raw_dot_grad_bf16_ {};

    /** The pair loss over whole rows, baked from the config's form. */
    contrastive_pair_loss_t pair_loss_ {};

    /** @b [to_vertices_per_mesh,row_terms] this GPU's copy of the terms of every scored row, by its
     *  global vertex; empty unless @c whole_rows_k . */
    f32r2_tensor_arena_t row_terms_ {};

    /** @b [1] live vertices of the global axis, counted every call — the mean divisor. */
    f32r1_tensor_arena_t live_vertices_ {};

    /** @b [prefixes,rows_per_tile] / @b [prefixes,neighbors] one tile's deterministic cosine
     *  self-coefficients, the second only where a call forces the columns. */
    f32r2_tensor_arena_t from_vertex_self_coefficients_ {}, to_vertex_self_coefficients_ {};

    /** @b [rows,hidden] Float32 owned-vertex force accumulator, cast to BFloat16 at the end. */
    f32r2_tensor_arena_t from_vertices_grad_f32_ {};

    /** @b [rows_per_tile,hidden] and @b [neighbors,hidden] one tile's segment products before they
     *  add onto either side's force — zeroed every call, since no prefix writes the channels past
     *  the last one. The second is empty under @c whole_rows_k . */
    f32r2_tensor_arena_t from_vertices_grad_products_ {}, to_vertices_grad_products_ {};

    /** @b [neighbors,rows_per_tile] BFloat16 transpose of one segment's gradient, its rows padded
     *  to 8: the to-vertex force's A operand, empty under @c whole_rows_k . */
    bf16r1_tensor_arena_t gradient_transposed_ {};

    /** The one NumKong pack every product's B operand passes through, sized for the largest. */
    b8r1_tensor_arena_t packed_ {};

    /** The NumKong kernels of the arena's device class, every product's. */
    gpu_numerics_t numerics_ {};
};

/** One GPU's inputs of a distributed segments step. */
struct gpu_segments_inputs_t {

    /** The GPU's staged relation graph over its segments and the world's. */
    contrastive_relations_view_t relations {};

    /** β and bias of the GPU's rows. */
    contrastive_recipe_t recipe {};
};

/**
 *  @brief The distributed sibling of @c contrastive_segments_t : one object owning a whole
 *      world's force evaluation.
 *
 *  It holds the per-rank loss objects, a reserved window of the main-owned @ref multimem_domain_t
 *  whose replicas @b are the column-force surfaces, and the cross-domain members wired through the
 *  main-owned @ref colocated_domain_t .
 *
 *  This signature expresses the self-scoring configuration: @c towers serves as both the owned rows
 *  and the subgraph columns of one global vertex axis, so the row-side and column-side forces of
 *  every vertex always fold — a bipartite mesh is a different signature, not a flag. One call runs:
 *  the world-tower staging and gather (when no process holds the whole world), then per rank the
 *  loss, with the row force straight into the caller's gradient, the round barrier and the switch
 *  reduce-scatter. Under @c rows_and_columns_k the column forces pass through the domain window,
 *  cross the domains and fold onto the gradient; under @c whole_rows_k the row terms pass through
 *  that window before the loss instead. A call is enqueue-only, deterministic, capture-friendly.
 */
struct distributed_contrastive_segments_t {

    /** How many Float32 payload scalars this consumer will @c reserve from the shared
     *  @ref multimem_domain_t over @p shape — for main's domain sizing. The column forces, or the
     *  row terms, and the temperature gradients share one window, and a world no single process
     *  holds whole also needs the BFloat16 world tower, staged in member 0's window. */
    [[nodiscard]] static constexpr std::size_t payload_scalars_needed(contrastive_segments_config_t config,
                                                                      mesh_shape_t const& shape) noexcept {
        std::size_t const window = shared_scalar_count_(config) + world_scalar_count_(config);
        if (shape.gpus_per_host_domain == shape.gpus_per_colocated_domain) return window;
        std::size_t const world_tower = static_cast<std::size_t>(config.gpu_subgraphs_per_step) *
                                        config.from_vertices_per_gpu * config.hidden;
        return multimem_domain_t::window_scalars(window) + world_tower * sizeof(bf16_t) / sizeof(f32_t);
    }

    /**
     *  @brief One construction absorbs the whole world: validates every arena's visibility, builds
     *      every rank's loss object, reserves this consumer's window of the shared @p domain , and
     *      wires its cross-domain members through @p colocated .
     *
     *  The caller, @c main , owns the infrastructure, which must outlive this object.
     *
     *  @param[in,out] domain The main-owned level-1 surface; one force window is reserved from it,
     *      and the world tower window when this process does not hold the whole world.
     *  @param[in,out] colocated The main-owned level-2 surface; reduce members are wired per rank
     *      and one gather member on the gateway — zero-round identities in single-domain worlds.
     *  @param[in] arenas @b [gpus] per-rank arenas, one per member this process drives (
     *      @c [domain.member_offset(),+gpus) ); loss scratch and member heaps allocate from
     *      each rank's own.
     *  @param[in] streams @b [gpus] per-rank streams; their contexts scope every per-device setup.
     *  @param[in] towers @b [gpus] per-rank pooled towers — capture-stable device views, baked here
     *      so the per-step slices have no host arguments.
     *  @param[in] from_vertices_grads @b [gpus] per-rank from-vertex-force outputs — baked
     *      like the towers.
     *  @param[in] config The per-rank geometry; @c gpu_subgraphs_per_step must equal the @b world
     *      GPU count and both row counts must agree (the self-scoring shape).
     *  @param[in] prefix_dims Matryoshka prefix widths, shared by every rank.
     *  @param[in] numerics The NumKong kernels every rank's products call.
     */
    [[nodiscard]] static expected<distributed_contrastive_segments_t> make(
        multimem_domain_t& domain, colocated_domain_t& colocated, std::span<cuda_arena_t> arenas,
        cuda_executor_t& streams, std::span<bf16r2_view_t const> towers,
        std::span<bf16r2_span_t const> from_vertices_grads, contrastive_segments_config_t config,
        u32r1_view_t prefix_dims, gpu_numerics_t const& numerics,
        f64_t timeout_seconds = peer_timeout_seconds_k) noexcept;

    /** The @b [gpus] rank-local loss summands of the last call — sum for the global mean. */
    [[nodiscard]] f32r1_view_t loss_outs() const noexcept { return loss_outs_.view(); }

    /** Local rank @p rank 's world-summed temperature gradients of the last call, on its device:
     *  @b [2·temperature_groups] , the log-β gradient of every group, then its bias gradient.
     *  Identical on every rank, so every replica takes the identical temperature step. */
    [[nodiscard]] f32r1_view_t temperature_grads(std::size_t rank) const noexcept {
        return world_scalars_[rank][nk::range(0, 2u * std::size_t {config_.temperature_groups}), nk::slice];
    }

    /** Local rank @p rank 's @b [1] world loss of the last call, every process's summands
     *  added, on its own device. */
    [[nodiscard]] f32r1_view_t world_loss(std::size_t rank) const noexcept {
        std::size_t const gradients = 2u * std::size_t {config_.temperature_groups};
        return world_scalars_[rank][nk::range(gradients, gradients + 1u), nk::slice];
    }

    /** How many multimem_domains this object spans — 1 means the members are identities. Derived
     *  from the retained @ref colocated_domain_t topology, never a stored copy. */
    [[nodiscard]] u32_t world_domains() const noexcept { return colocated_->multimem_domain_count(); }

    /** One step over every local GPU, enqueued phase by phase across @p inputs and @p streams ,
     *  after refusing what the loss cannot serve. The towers and forces are those of @ref make . */
    [[nodiscard]] expected_t operator()(std::span<gpu_segments_inputs_t const> inputs,
                                        cuda_executor_t& streams) noexcept;

    /** Every local GPU's evaluation of the world tower, without the loss and its forces, each
     *  GPU's tiles queued whole before the next GPU's. */
    [[nodiscard]] expected_t evaluate(std::span<gpu_segments_inputs_t const> inputs, cuda_executor_t& streams) noexcept;

    /** Local rank @p rank 's retrieval table of the last evaluation, on its device. */
    [[nodiscard]] f32r2_view_t retrieval(std::size_t rank) const noexcept { return losses_[rank].retrieval(); }

  private:

    /** One rank's share of a phase, which ends at a barrier. */
    using phase_t = expected_t (distributed_contrastive_segments_t::*)(std::size_t, gpu_segments_inputs_t const&,
                                                                       executor_stream_t&) noexcept;

    /** Enqueue every rank's share of a phase and its barrier before any rank's next phase. A rank
     *  whose full stream waits at a barrier then never keeps the host from a peer's arrival. */
    [[nodiscard]] expected_t enqueue_phases_(std::span<phase_t const> phases,
                                             std::span<gpu_segments_inputs_t const> inputs,
                                             cuda_executor_t& streams) noexcept;

    /** The scalars a GPU shares before the tail: its forces on the world's columns, or the terms
     *  of its own rows. */
    [[nodiscard]] static constexpr std::size_t shared_scalar_count_(contrastive_segments_config_t config) noexcept {
        std::size_t const rows = config.from_vertices_per_gpu;
        switch (config.forces) {
        case contrastive_forces_t::whole_rows_k: return rows * std::size_t(row_term_t::count_k);
        case contrastive_forces_t::rows_and_columns_k: break;
        }
        return rows * config.gpu_subgraphs_per_step * config.hidden;
    }

    /** The scalars riding the force window's tail into the world reduce: the log-β and bias
     *  gradients of every temperature group, then the loss summand. */
    [[nodiscard]] static constexpr std::size_t world_scalar_count_(contrastive_segments_config_t config) noexcept {
        return 2u * std::size_t {config.temperature_groups} + 1u;
    }

    /** Make the world tower readable at the phase's barrier: a whole world is read in place,
     *  otherwise rank @p rank stages its tower into member 0's window, and member 0 gathers the
     *  towers of the remote domains there. */
    [[nodiscard]] expected_t stage_world_tower_(std::size_t rank, gpu_segments_inputs_t const& inputs,
                                                executor_stream_t& stream) noexcept;

    /** Share the terms of the rank's rows, if the forces need them, and stage its tower. */
    [[nodiscard]] expected_t stage_(std::size_t rank, gpu_segments_inputs_t const& inputs,
                                    executor_stream_t& stream) noexcept;

    /** Score every rank's rows against the world with their loss and its forces, the ranks' tiles
     *  queued in turn, and end each rank at its barrier. */
    [[nodiscard]] expected_t differentiate_(std::span<gpu_segments_inputs_t const> inputs,
                                            cuda_executor_t& streams) noexcept;

    /** Sum the world's scalars and the column forces on the rank's rows. */
    [[nodiscard]] expected_t reduce_(std::size_t rank, gpu_segments_inputs_t const& inputs,
                                     executor_stream_t& stream) noexcept;

    /** Rank the rank's rows against the world, tile by tile. */
    [[nodiscard]] expected_t evaluate_(std::size_t rank, gpu_segments_inputs_t const& inputs,
                                       executor_stream_t& stream) noexcept;

    /** The rank's own tower: in the staging list when the world is staged, otherwise its own
     *  subgraph's table entry, as the subgraph index is the rank in a whole world. */
    [[nodiscard]] bf16r2_view_t own_tower_(std::size_t rank) const noexcept;

    /** Copy this domain's staged towers into the gather member's own block, all-gather the remote
     *  domains' blocks, and copy the world tower back into member 0's window. Gateway stream only,
     *  caller already inside its context. */
    [[nodiscard]] expected_t gather_world_tower_(executor_stream_t& stream) noexcept;

    /** Member 0's window as the @b [subgraphs,rows,hidden] BFloat16 world tower
     *  every member reads. */
    [[nodiscard]] bf16r3_span_t world_tower_() noexcept {
        std::size_t const subgraphs = config_.gpu_subgraphs_per_step, rows = config_.from_vertices_per_gpu;
        std::size_t const hidden = config_.hidden;
        bf16r1_span_t const window = nk::as_writable_values<bf16_t>(domain_->window_bytes(0, world_tower_window_));
        return window[nk::range(0, subgraphs * rows * hidden), nk::slice].reshape<3>({subgraphs, rows, hidden});
    }

    /** Member @p member 's replica of this consumer's window up to its scalar tail: the
     *  @b [rows,row_terms] terms of its rows, under @c whole_rows_k . */
    [[nodiscard]] f32r2_span_t window_row_terms_(std::size_t member) noexcept {
        f32r1_span_t const payload = domain_->payload(member);
        f32r1_span_t const window = payload[nk::range(window_.offset, window_.offset + window_.scalars), nk::slice];
        std::size_t const rows = config_.from_vertices_per_gpu, terms = std::size_t(row_term_t::count_k);
        return window[nk::range(0, rows * terms), nk::slice].reshape<2>({rows, terms});
    }

    /** Member @p member 's replica of this consumer's window up to its scalar tail: the
     *  @b [subgraphs,rows,hidden] column forces, under @c rows_and_columns_k . */
    [[nodiscard]] f32r3_span_t window_forces_(std::size_t member) noexcept {
        std::size_t const subgraphs = config_.gpu_subgraphs_per_step, rows = config_.from_vertices_per_gpu;
        std::size_t const hidden = config_.hidden;
        f32r1_span_t const payload = domain_->payload(member);
        f32r1_span_t const window = payload[nk::range(window_.offset, window_.offset + window_.scalars), nk::slice];
        return window[nk::range(0, subgraphs * rows * hidden), nk::slice].reshape<3>({subgraphs, rows, hidden});
    }

    /** The @ref world_scalar_count_ tail past the shared forces or terms: every temperature
     *  group's log-β summand, then its bias summand, then the loss. */
    [[nodiscard]] f32r1_span_t window_tail_(std::size_t member) noexcept {
        std::size_t const tail_begin = window_.offset + shared_scalar_count_(config_);
        f32r1_span_t const payload = domain_->payload(member);
        return payload[nk::range(tail_begin, window_.offset + window_.scalars), nk::slice];
    }

    /** Level-1 reduce of @p rank 's world columns — one switch-reduced window per domain into the
     *  rank's reduce member — then the level-2 recursive-doubling sum; @p column_force receives the
     *  rank's own reduced window. Caller holds the rank's context. */
    [[nodiscard]] expected_t reduce_world_columns_(std::size_t rank, executor_stream_t& stream,
                                                   f32r1_view_t& column_force) noexcept;

    /** The baked world geometry every capacity check keys on. */
    contrastive_segments_config_t config_ {};

    /** One loss object per local GPU — per-device by nature. */
    per_gpu_array<contrastive_segments_t> losses_ {};

    /** The level-1 surface @c main owns, which outlives this object; its replicas hold the column
     *  forces. */
    multimem_domain_t* domain_ = nullptr;

    /** The level-2 surface @c main owns, which outlives this object; retained so @ref world_domains
     *  derives the multimem_domain span from its topology rather than caching it as a fact. */
    colocated_domain_t* colocated_ = nullptr;

    /** This consumer's disjoint window of the domain payload, reserved at @ref make . */
    multimem_window_t window_ {};

    /** The world tower's window, read only in member 0's replica; empty when this process holds the
     *  whole world and reads the towers in place. */
    multimem_window_t world_tower_window_ {};

    /** @b [gpus] rank-local loss summands on the lead device, peer-written by each rank. */
    f32r1_tensor_arena_t loss_outs_ {};

    /** Per-rank world-summed window tails, @b [2·temperature_groups+1] on each rank's arena. */
    per_gpu_array<f32r1_tensor_arena_t> world_scalars_ {};

    /** This process's own multimem_domain coordinate — the recursive-doubling home index. Genuinely
     *  baked: not recoverable from the retained topology. */
    u32_t home_domain_index_ = 0;

    /** One cross-domain all-reduce buffer per local GPU — its typed payload is the
     *  rank's world-column shard. */
    per_gpu_array<infiniband_all_reduce<f32_t>> reduce_buffers_ {};

    /** The gateway's cross-domain all-gather buffer — its typed payload is the world tower. */
    infiniband_all_gather<bf16_t> gather_buffer_ {};

    /** Every rank's @b [subgraphs] subgraph table, baked at @ref make . */
    per_gpu_array<st::basic_vector<gpu_subgraph_t>> subgraph_tables_ {};

    /** @b [gpus] tower views each rank stages into the world tower — populated only with
     *  @ref world_tower_window_ ; otherwise the tables read the same views in place. */
    per_gpu_array<bf16r2_view_t> gather_sources_ {};

    /** @b [gpus] per-local-GPU from-vertex-force outputs, baked at @ref make . */
    per_gpu_array<bf16r2_span_t> from_vertices_grads_ {};
};

#endif // defined(__CUDACC__)

} // namespace unum::uform::train
