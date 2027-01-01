/**
 *  @file src/train/contrastive_segments.cu
 *  @author Ash Vardanian
 *  @date July 2, 2026
 *  @brief Device kernels and heavy method bodies of the sharded sigmoid-pairwise segments
 *      contrastive loss declared in @ref contrastive_segments.cuh — the one translation unit
 *      behind its consumers.
 */
#include <cmath> // `std::sqrt`, `std::fmax` — the prefix norms and their floored squares

#include <iterator> // `std::size` — the retrieval sums
#include <limits>   // `std::numeric_limits` — the empty maximum

#include <cub/block/block_scan.cuh> // `cub::BlockScan` — the ranked rows' positive ranks

#include "uform/train/contrastive_segments.cuh"

using namespace unum::uform::train;
namespace ut = unum::uform::train;
using namespace unum::uform::utilities;

expected<matryoshka_prefixes_t> matryoshka_prefixes_t::make(u32r1_view_t prefix_dims, std::size_t hidden) noexcept {
    std::size_t const count = prefix_dims.extent(0);
    if (count == 0 || count > max_matryoshka_prefixes_k)
        return expected<matryoshka_prefixes_t>::fail(
            status_code_t::unsupported_k, "need 1..{} Matryoshka prefixes (got {})", max_matryoshka_prefixes_k, count);
    matryoshka_prefixes_t prefixes;
    prefixes.count_ = static_cast<u32_t>(count);
    for (std::size_t prefix_index = 0; prefix_index != count; ++prefix_index) {
        u32_t const dim = prefix_dims[prefix_index];
        u32_t const previous = prefix_index != 0 ? prefix_dims[prefix_index - 1] : 0u;
        if (dim <= previous || dim > hidden)
            return expected<matryoshka_prefixes_t>::fail( //
                status_code_t::unsupported_k,
                "prefix dims must ascend strictly within hidden (prefix={} dim={} previous={} hidden={})", prefix_index,
                dim, previous, hidden);
        prefixes.dims_[prefix_index] = dim;
    }
    return expected<matryoshka_prefixes_t> {std::move(prefixes)};
}

/**
 *  @brief Count the live vertices of the global axis, the mean divisor: the nonzero entries of the
 *      relations' to-vertex lengths, or the whole @p to_vertices_per_mesh when every vertex is
 *      live, floored at one so an all-PAD step divides its zero sums by one.
 *
 *  __grid_size__ @c [1,1,1] ; one CTA stripes the axis; no dynamic shared memory.
 */
static __global__ void contrastive_live_vertices_kernel_(contrastive_relations_view_t relations,
                                                         std::size_t to_vertices_per_mesh, f32r1_span_t live_vertices) {
    u32r1_view_t const lengths = relations.to_vertices.effective_length;
    f32_t thread_live = 0.0f;
    for (std::size_t vertex = threadIdx.x; vertex < to_vertices_per_mesh; vertex += blockDim.x)
        thread_live += lengths.empty() || lengths[vertex] != 0u ? 1.0f : 0.0f;
    f32_t const live = block_reduce_broadcast<kernel_block_size_default_k>(thread_live);
    if (threadIdx.x == 0u) live_vertices[0] = std::fmax(live, 1.0f);
}

/**
 *  @brief Per-row L2 norms of every Matryoshka prefix in @b one pass over the hidden axis: the
 *      running sum-of-squares is block-reduced at each prefix boundary, so @c norms[prefix,row]
 *      = ‖row[:D_p]‖ .
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per row; @ref kernel_block_size_default_k threads stripe
 *  each prefix segment; no dynamic shared memory.
 */
static __global__ void contrastive_prefix_norms_kernel_(bf16r2_view_t embeddings, f32r2_span_t norms,
                                                        matryoshka_prefixes_t prefixes) {
    std::size_t const rows = embeddings.extent(0);
    std::size_t const row_index = blockIdx.x;
    if (row_index >= rows) return;
    f32_t running_sum_squares = 0.0f;
    for (u32_t prefix_index = 0u; prefix_index != prefixes.size(); ++prefix_index) {
        f32_t thread_partial = 0.0f;
        for (unsigned channel_index = prefixes.segment_begin(prefix_index) + threadIdx.x;
             channel_index < prefixes[prefix_index]; channel_index += blockDim.x) {
            f32_t const value = __bfloat162float(embeddings[row_index, channel_index]);
            thread_partial += value * value;
        }
        running_sum_squares += block_reduce_broadcast<kernel_block_size_default_k>(thread_partial);
        if (threadIdx.x == 0u) norms[prefix_index, row_index] = std::sqrt(running_sum_squares);
    }
}

/**
 *  @brief The scaled cosines of every subgraph: @c logits[p,s,v,n] = β_v · raw/(‖v‖ · ‖n‖) ,
 *      that is β · cos with @b no bias, and zero at or below the denominator floor — the
 *      epilogue of the tensor-core dot products.
 *
 *  __grid_size__ @c [K · S · R · Rc/block,1,1] rounded up; grid-stride over cells; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_scaled_cosine_kernel_(f32r4_view_t raw_dot, f32r2_view_t from_vertex_norms,
                                                         f32r3_view_t to_vertex_norms, contrastive_recipe_t recipe,
                                                         f32r4_span_t logits) {
    std::size_t const subgraphs = raw_dot.extent(1), num_vertices = raw_dot.extent(2);
    std::size_t const num_neighbors = raw_dot.extent(3);
    std::size_t const total = raw_dot.extent(0) * subgraphs * num_vertices * num_neighbors;
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; cell < total;
         cell += stride) {
        std::size_t const prefix_index = cell / (subgraphs * num_vertices * num_neighbors);
        std::size_t const subgraph_index = (cell / (num_vertices * num_neighbors)) % subgraphs;
        std::size_t const vertex_index = (cell / num_neighbors) % num_vertices;
        std::size_t const neighbor_index = cell % num_neighbors;
        f32_t const denominator = from_vertex_norms[prefix_index, vertex_index] *
                                  to_vertex_norms[subgraph_index, prefix_index, neighbor_index];
        f32_t const cosine = denominator > cosine_denominator_floor_k
                                 ? raw_dot[prefix_index, subgraph_index, vertex_index, neighbor_index] / denominator
                                 : 0.0f;
        logits[prefix_index, subgraph_index, vertex_index, neighbor_index] =
            contrastive_from_vertex_beta_(recipe, static_cast<u32_t>(vertex_index)) * cosine;
    }
}

/**
 *  @brief The raw-dot gradient of one subgraph block, @p logit_grad times β over the pair's norm
 *      product — the operand the gradient matmuls and the self-coefficient folds both consume.
 *
 *  A cell whose norm product is at or below the floor is zero, as is a vertex's cell against its
 *  own copy on the self-edge default.
 *
 *  __grid_size__ @c [ceil(K · R · Rc/block),1,1] ; grid-stride over cells; no
 *      dynamic shared memory.
 */
static __global__ void contrastive_raw_dot_grad_kernel_(f32r3_view_t logit_grad, f32r2_view_t from_vertex_norms,
                                                        f32r2_view_t to_vertex_norms, contrastive_recipe_t recipe,
                                                        contrastive_relations_view_t relations,
                                                        std::size_t global_offset, f32r3_span_t raw_dot_grad) {
    std::size_t const num_vertices = logit_grad.extent(1);
    std::size_t const num_neighbors = logit_grad.extent(2);
    std::size_t const total = logit_grad.extent(0) * num_vertices * num_neighbors;
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; cell < total;
         cell += stride) {
        std::size_t const prefix_index = cell / (num_vertices * num_neighbors);
        std::size_t const vertex_index = (cell / num_neighbors) % num_vertices;
        std::size_t const neighbor_index = cell % num_neighbors;
        f32_t const denominator = from_vertex_norms[prefix_index, vertex_index] *
                                  to_vertex_norms[prefix_index, neighbor_index];
        // Cosine 1 against its own copy has a zero gradient; skip the cancelling BF16 product.
        bool const own_copy = relations.positives == contrastive_positives_t::own_copy_k &&
                              global_offset + neighbor_index == relations.self_edge_base + vertex_index;
        // The scores hold a cosine under the floor at zero, so it has no gradient either.
        bool const constant = own_copy || !(denominator > cosine_denominator_floor_k);
        raw_dot_grad[prefix_index, vertex_index, neighbor_index] =
            constant ? 0.0f
                     : contrastive_from_vertex_beta_(recipe, static_cast<u32_t>(vertex_index)) *
                           logit_grad[prefix_index, vertex_index, neighbor_index] / denominator;
    }
}

/**
 *  @brief Deterministic per-vertex cosine self-coefficients of one subgraph block:
 *      @c coefficients[prefix,vertex] = Σ_j raw_dot_grad·raw_dot — a fixed-order block reduce per row.
 *
 *  __grid_size__ @c [num_vertices,num_prefixes,1] ; threads stripe the subgraph's rows; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_from_vertex_self_coefficients_kernel_(f32r3_view_t raw_dot_grad,
                                                                         f32r3_view_t raw_dot,
                                                                         f32r2_span_t from_vertex_self_coefficients) {
    std::size_t const num_vertices = raw_dot_grad.extent(1);
    std::size_t const num_neighbors = raw_dot_grad.extent(2);
    std::size_t const vertex_index = blockIdx.x;
    std::size_t const prefix_index = blockIdx.y;
    if (vertex_index >= num_vertices) return;
    f32_t thread_partial = 0.0f;
    for (std::size_t neighbor_local = threadIdx.x; neighbor_local < num_neighbors; neighbor_local += blockDim.x)
        thread_partial += raw_dot_grad[prefix_index, vertex_index, neighbor_local] *
                          raw_dot[prefix_index, vertex_index, neighbor_local];
    f32_t const total = block_reduce_broadcast<kernel_block_size_default_k>(thread_partial);
    if (threadIdx.x == 0u) from_vertex_self_coefficients[prefix_index, vertex_index] = total;
}

/**
 *  @brief Deterministic per-neighbor cosine self-coefficients — the column-sum sibling of
 *      @ref contrastive_from_vertex_self_coefficients_kernel_ .
 *
 *  __grid_size__ @c [count,num_prefixes,1] ; threads stripe the vertex rows; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_to_vertex_self_coefficients_kernel_(f32r3_view_t raw_dot_grad, f32r3_view_t raw_dot,
                                                                       f32r2_span_t to_vertex_self_coefficients) {
    std::size_t const num_vertices = raw_dot_grad.extent(1);
    std::size_t const num_neighbors = raw_dot_grad.extent(2);
    std::size_t const neighbor_local = blockIdx.x;
    std::size_t const prefix_index = blockIdx.y;
    if (neighbor_local >= num_neighbors) return;
    f32_t thread_partial = 0.0f;
    for (std::size_t vertex_index = threadIdx.x; vertex_index < num_vertices; vertex_index += blockDim.x)
        thread_partial += raw_dot_grad[prefix_index, vertex_index, neighbor_local] *
                          raw_dot[prefix_index, vertex_index, neighbor_local];
    f32_t const total = block_reduce_broadcast<kernel_block_size_default_k>(thread_partial);
    if (threadIdx.x == 0u) to_vertex_self_coefficients[prefix_index, neighbor_local] = total;
}

/**
 *  @brief Suffix-accumulate the per-prefix raw-dot gradients @b in @b place, turning plane @c p
 *      into @c G_p = Σ_{p'>=p} raw_dot_grad_{p'} — the per-segment matmul operand (segment @c s is
 *      contained in exactly the prefixes @c p>=s ).
 *
 *  __grid_size__ @c [ceil(R · Rn/block),1,1] ; each thread owns one (vertex, neighbor) pair and
 *      walks the prefixes high-to-low serially — fixed order, no atomics; no dynamic shared memory.
 */
static __global__ void contrastive_suffix_accumulate_kernel_(f32r3_span_t raw_dot_grad) {
    std::size_t const prefix_count = raw_dot_grad.extent(0);
    std::size_t const num_neighbors = raw_dot_grad.extent(2);
    std::size_t const cells_per_prefix = raw_dot_grad.extent(1) * num_neighbors;
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; cell < cells_per_prefix;
         cell += stride) {
        std::size_t const vertex_index = cell / num_neighbors;
        std::size_t const neighbor_index = cell % num_neighbors;
        for (std::size_t prefix_index = prefix_count - 1u; prefix_index != 0u; --prefix_index)
            raw_dot_grad[prefix_index - 1u, vertex_index, neighbor_index] +=
                raw_dot_grad[prefix_index, vertex_index, neighbor_index];
    }
}

/**
 *  @brief Add one tile's force from one subgraph onto its rows: @c from_vertices_grad_f32(q,ch) +=
 *      products(q,ch) - Σ_p 1{ch<D_p} · coefficients[p,q]/‖q‖² · q(q,ch) — the last term, the
 *      cosine self-fold, is what the cross-product matmuls cannot express on their own.
 *
 *  __grid_size__ @c [num_vertices,1,1] ; threads stripe the hidden channels, prefixes loop inside;
 *  no dynamic shared memory.
 */
static __global__ void contrastive_from_vertex_self_fold_kernel_(
    bf16r2_view_t owned_vertices, f32r2_view_t from_vertex_norms, f32r2_view_t from_vertex_self_coefficients,
    f32r2_view_t from_vertices_grad_products, f32r2_span_t from_vertices_grad_f32, matryoshka_prefixes_t prefixes) {
    std::size_t const num_vertices = owned_vertices.extent(0);
    std::size_t const hidden = owned_vertices.extent(1);
    std::size_t const vertex_index = blockIdx.x;
    if (vertex_index >= num_vertices) return;
    for (unsigned channel_index = threadIdx.x; channel_index < hidden; channel_index += blockDim.x) {
        f32_t fold = 0.0f;
        for (u32_t prefix_index = 0u; prefix_index != prefixes.size(); ++prefix_index) {
            if (channel_index >= prefixes[prefix_index]) continue;
            f32_t const vertex_norm = from_vertex_norms[prefix_index, vertex_index];
            f32_t const coefficient = from_vertex_self_coefficients[prefix_index, vertex_index];
            // A zero vertex has a zero coefficient, which must not divide by its norm.
            if (coefficient != 0.0f) fold += coefficient / (vertex_norm * vertex_norm);
        }
        f32_t& force = from_vertices_grad_f32[vertex_index, channel_index];
        force = force + from_vertices_grad_products[vertex_index, channel_index] -
                fold * __bfloat162float(owned_vertices[vertex_index, channel_index]);
    }
}

/**
 *  @brief Add one tile's force onto a subgraph's vertices, less their cosine self-fold — the
 *      column sibling of @ref contrastive_from_vertex_self_fold_kernel_ .
 *
 *  __grid_size__ @c [count,1,1] ; threads stripe the hidden channels, prefixes loop inside; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_to_vertex_self_fold_kernel_(bf16r2_view_t neighbors, f32r2_view_t to_vertex_norms,
                                                               f32r2_view_t to_vertex_self_coefficients,
                                                               f32r2_view_t to_vertices_grad_products,
                                                               f32r2_span_t to_vertices_grad,
                                                               matryoshka_prefixes_t prefixes) {
    std::size_t const count = neighbors.extent(0);
    std::size_t const hidden = neighbors.extent(1);
    std::size_t const neighbor_local = blockIdx.x;
    if (neighbor_local >= count) return;
    for (unsigned channel_index = threadIdx.x; channel_index < hidden; channel_index += blockDim.x) {
        f32_t fold = 0.0f;
        for (u32_t prefix_index = 0u; prefix_index != prefixes.size(); ++prefix_index) {
            if (channel_index >= prefixes[prefix_index]) continue;
            f32_t const neighbor_norm = to_vertex_norms[prefix_index, neighbor_local];
            f32_t const coefficient = to_vertex_self_coefficients[prefix_index, neighbor_local];
            // A zero vertex has a zero coefficient, which must not divide by its norm.
            if (coefficient != 0.0f) fold += coefficient / (neighbor_norm * neighbor_norm);
        }
        f32_t& force = to_vertices_grad[neighbor_local, channel_index];
        force = force + to_vertices_grad_products[neighbor_local, channel_index] -
                fold * __bfloat162float(neighbors[neighbor_local, channel_index]);
    }
}

/**
 *  @brief Elementwise Float32 → BFloat16 cast of a matrix into a same-shaped,
 *      possibly row-padded destination.
 *
 *  __grid_size__ @c [rows · columns/block,1,1] rounded up; grid-stride; no dynamic shared memory.
 */
static __global__ void contrastive_cast_f32_to_bf16_kernel_(f32r2_view_t source, bf16r2_span_t destination) {
    std::size_t const columns = source.extent(1), count = source.extent(0) * columns;
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
         index += stride)
        destination[index / columns, index % columns] = __float2bfloat16(source[index / columns, index % columns]);
}

/** The numerically stable logistic @c σ(value) . */
[[nodiscard]] static __device__ f32_t contrastive_sigmoid_(f32_t value) noexcept {
    if (value >= 0.0f) return 1.0f / (1.0f + std::exp(-value));
    f32_t const exp_value = std::exp(value);
    return exp_value / (1.0f + exp_value);
}

/** The numerically stable @c softplus(value)=log(1+e^value) . */
[[nodiscard]] static __device__ f32_t contrastive_softplus_(f32_t value) noexcept {
    return std::fmax(value, 0.0f) + std::log1p(std::exp(-std::fabs(value)));
}

/** Cell @c (prefix,row,candidate) of a @b [prefixes,subgraphs,rows,per_subgraph] stash
 *  by global candidate. */
[[nodiscard]] static __device__ f32_t& contrastive_stash_cell_(f32r4_span_t stash, std::size_t prefix, std::size_t row,
                                                               std::size_t candidate) noexcept {
    std::size_t const per_subgraph = stash.extent(3);
    return stash[prefix, candidate / per_subgraph, row, candidate % per_subgraph];
}

/** The global vertex of @p candidate among @p per_subgraph vertices of every GPU's
 *  @p to_vertices_per_gpu . */
[[nodiscard]] static __device__ u32_t contrastive_vertex_(std::size_t candidate, std::size_t per_subgraph,
                                                          u32_t to_vertices_per_gpu) noexcept {
    return static_cast<u32_t>(candidate / per_subgraph * to_vertices_per_gpu + candidate % per_subgraph);
}

/** What the attracts and the repels of one row are weighed by. */
struct contrastive_set_weights_t {
    f32_t attract = 0.0f, repel = 0.0f;
};

/** The weights of @p row under @p form , from its relations with @p per_subgraph vertices of every
 *  GPU; called by the whole block. */
[[nodiscard]] static __device__ contrastive_set_weights_t contrastive_set_weights_(
    contrastive_relations_view_t const& relations, u32_t row, std::size_t candidates, std::size_t per_subgraph,
    u32_t to_vertices_per_gpu, f32r1_view_t live_anchors, contrastive_pair_loss_form_t form) noexcept {
    f32_t thread_positive = 0.0f, thread_negative = 0.0f;
    for (std::size_t candidate = threadIdx.x; candidate < candidates; candidate += blockDim.x) {
        contrastive_pair_relation_t const relation = contrastive_pair_relation(
            relations, row, contrastive_vertex_(candidate, per_subgraph, to_vertices_per_gpu));
        if (relation.set == contrastive_edge_set_t::attract_k) thread_positive += relation.weight;
        else if (relation.set == contrastive_edge_set_t::repel_k) thread_negative += relation.weight;
    }
    f32_t const live = std::fmax(live_anchors[0], 1.0f);
    f32_t const positive_weight = block_reduce_broadcast<kernel_block_size_default_k>(thread_positive);
    f32_t const negative_weight = block_reduce_broadcast<kernel_block_size_default_k>(thread_negative);
    // A sigmoid row weighs cells like SigLIP's one positive, and repels alone train nothing.
    bool const sigmoid = form == contrastive_pair_loss_form_t::sigmoid_k;
    f32_t const attract = sigmoid && positive_weight == 0.0f
                              ? 0.0f
                              : 1.0f / (std::fmax(positive_weight, sigmoid ? 1.0f : weight_sum_floor_k) * live);
    return {attract, sigmoid ? attract : 1.0f / (std::fmax(negative_weight, weight_sum_floor_k) * live)};
}

/**
 *  @brief Write the @ref row_term_t of every row into @p row_terms , from its relations with
 *      @p per_subgraph vertices of each of @p subgraphs GPUs.
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per row, the threads stripe the candidates; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_row_terms_kernel_(contrastive_relations_view_t relations,
                                                     contrastive_recipe_t recipe, std::size_t subgraphs,
                                                     std::size_t per_subgraph, u32_t to_vertices_per_gpu,
                                                     f32r1_view_t live_anchors, contrastive_pair_loss_form_t form,
                                                     f32r2_span_t row_terms) {
    u32_t const row = blockIdx.x;
    if (row >= row_terms.extent(0)) return;
    contrastive_set_weights_t const weights = contrastive_set_weights_(
        relations, row, subgraphs * per_subgraph, per_subgraph, to_vertices_per_gpu, live_anchors, form);
    if (threadIdx.x != 0u) return;
    row_terms[row, u32_t(row_term_t::attract_k)] = weights.attract;
    row_terms[row, u32_t(row_term_t::repel_k)] = weights.repel;
    row_terms[row, u32_t(row_term_t::inverse_temperature_k)] = contrastive_from_vertex_beta_(recipe, row);
    row_terms[row, u32_t(row_term_t::bias_k)] = contrastive_from_vertex_bias_(recipe, row);
}

/** One row's side of a pair: its loss, and the gradient of that over the scaled score. */
struct contrastive_pair_side_t {
    f32_t loss = 0.0f, gradient = 0.0f;
};

/** The sigmoid BCE of a pair in one row, zero for an ignored pair, a row that trains nothing and a
 *  non-finite logit. */
[[nodiscard]] static __device__ contrastive_pair_side_t contrastive_sigmoid_side_(
    contrastive_pair_relation_t relation, f32_t scaled, f32_t bias, contrastive_set_weights_t weights) noexcept {
    bool const attracts = relation.set == contrastive_edge_set_t::attract_k;
    f32_t const signed_logit = attracts ? scaled + bias : -(scaled + bias);
    f32_t const weight = attracts ? weights.attract : weights.repel;
    if (relation.set == contrastive_edge_set_t::ignore_k || weight == 0.0f || !isfinite(signed_logit)) return {};
    f32_t const force = relation.weight * (contrastive_sigmoid_(signed_logit) - 1.0f) * weight;
    return {relation.weight * contrastive_softplus_(-signed_logit) * weight, attracts ? force : -force};
}

/**
 *  @brief The sigmoid BCE over whole anchor rows, all prefixes fused, in place: the row's weights
 *      first, then every cell's @c d(loss)/d(logit) over its scaled score, and the row's loss, bias
 *      and log-β summands.
 *
 *  The balanced @p form normalizes the attract and repel halves apart; the sigmoid form weighs
 *  every repel on the attracts' scale, so a row without an attract trains nothing.
 *
 *  A non-finite @c t · logit leaves the pair's gradient zero; an ignored pair is skipped in place.
 *
 *  With @p other_rows the cell also takes the gradient of the pair in the other vertex's row,
 *  rescaled from that row's β to this one's. Edges never leave the GPU then, so only the
 *  relations of its own vertices depend on which of the two is the row.
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per row, the threads stripe the candidates; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_sigmoid_bce_kernel_(f32r4_span_t logits, f32r2_span_t accumulator,
                                                       contrastive_relations_view_t relations,
                                                       contrastive_recipe_t recipe, f32r1_view_t live_anchors,
                                                       contrastive_pair_loss_form_t form, u32_t to_vertices_per_gpu,
                                                       contrastive_other_rows_t other_rows) {
    std::size_t const prefixes = logits.extent(0), rows = logits.extent(2), per_subgraph = logits.extent(3);
    std::size_t const candidates = logits.extent(1) * per_subgraph;
    u32_t const row = blockIdx.x;
    if (row >= rows) return;
    bool const adds_other_row = !other_rows.row_terms.empty();
    u32_t const own_begin = static_cast<u32_t>(other_rows.relations.self_edge_base);
    u32_t const own_vertex = static_cast<u32_t>(relations.self_edge_base) + row;
    auto const weights_of = [&](u32_t vertex) noexcept -> contrastive_set_weights_t {
        return {other_rows.row_terms[vertex, u32_t(row_term_t::attract_k)],
                other_rows.row_terms[vertex, u32_t(row_term_t::repel_k)]};
    };
    contrastive_set_weights_t const weights = adds_other_row
                                                  ? weights_of(own_vertex)
                                                  : contrastive_set_weights_(relations, row, candidates, per_subgraph,
                                                                             to_vertices_per_gpu, live_anchors, form);
    f32_t const bias = contrastive_from_vertex_bias_(recipe, row), beta = contrastive_from_vertex_beta_(recipe, row);
    f32_t thread_loss = 0.0f, thread_bias_grad = 0.0f, thread_log_inverse_temperature_grad = 0.0f;
    for (std::size_t prefix = 0; prefix != prefixes; ++prefix)
        for (std::size_t candidate = threadIdx.x; candidate < candidates; candidate += blockDim.x) {
            f32_t& cell = contrastive_stash_cell_(logits, prefix, row, candidate);
            u32_t const vertex = contrastive_vertex_(candidate, per_subgraph, to_vertices_per_gpu);
            contrastive_pair_relation_t relation = contrastive_pair_relation(relations, row, vertex);
            f32_t const scaled = cell;
            contrastive_pair_side_t const side = contrastive_sigmoid_side_(relation, scaled, bias, weights);
            cell = side.gradient;
            thread_loss += side.loss;
            thread_bias_grad += side.gradient;
            // A zero gradient may stand for a score that is not finite.
            if (side.gradient != 0.0f) thread_log_inverse_temperature_grad += side.gradient * scaled;
            if (!adds_other_row) continue;
            if (vertex >= own_begin && vertex - own_begin < to_vertices_per_gpu)
                relation = contrastive_pair_relation(other_rows.relations, vertex - own_begin, own_vertex);
            f32_t const ratio = other_rows.row_terms[vertex, u32_t(row_term_t::inverse_temperature_k)] / beta;
            f32_t const other_bias = other_rows.row_terms[vertex, u32_t(row_term_t::bias_k)];
            cell += ratio *
                    contrastive_sigmoid_side_(relation, ratio * scaled, other_bias, weights_of(vertex)).gradient;
        }
    f32_t const loss = block_reduce_broadcast<kernel_block_size_default_k>(thread_loss);
    f32_t const bias_grad = block_reduce_broadcast<kernel_block_size_default_k>(thread_bias_grad);
    f32_t const log_inverse_temperature_grad = block_reduce_broadcast<kernel_block_size_default_k>(
        thread_log_inverse_temperature_grad);
    if (threadIdx.x != 0u) return;
    accumulator[static_cast<u32_t>(pair_loss_row_t::loss_k), row] = loss;
    accumulator[static_cast<u32_t>(pair_loss_row_t::bias_grad_k), row] = bias_grad;
    accumulator[static_cast<u32_t>(pair_loss_row_t::log_inverse_temperature_grad_k), row] =
        log_inverse_temperature_grad;
}

/** Score one negative of @p negative_score and @p negative_weight against each live positive of
 *  the pass, adding the positives' pulls and the pair losses; returns the negative's push. */
[[nodiscard]] static __device__ f32_t contrastive_ranked_push_(
    f32_t negative_score, f32_t negative_weight, f32_t const (&positive_scores)[ranked_positives_per_pass_k],
    f32_t const (&positive_weights)[ranked_positives_per_pass_k], f32_t (&thread_pulls)[ranked_positives_per_pass_k],
    f32_t& thread_loss) noexcept {
    f32_t pushed = 0.0f;
    for (u32_t entry = 0; entry != ranked_positives_per_pass_k; ++entry) {
        f32_t const margin = negative_score - positive_scores[entry];
        if (positive_weights[entry] == 0.0f || !isfinite(margin)) continue;
        f32_t const sigmoid = contrastive_sigmoid_(margin);
        pushed += positive_weights[entry] * sigmoid;
        thread_pulls[entry] += negative_weight * sigmoid;
        thread_loss += positive_weights[entry] * negative_weight * contrastive_softplus_(margin);
    }
    return pushed;
}

/**
 *  @brief The ranked BCE of one prefix over whole anchor rows: every positive's scaled score
 *      against every negative's, written into @p gradients while @p logits keeps the scores the
 *      other cells read.
 *
 *  Row @c i 's positives are the cells the resolver attracts, by edge, by shared item or as its own
 *  copy on the self-edge default, ranked in a fixed order by a block scan. Each pass over the
 *  negatives sums @ref ranked_positives_per_pass_k positives at once: a negative's gradient
 *  accumulates across the passes in its own cell, and each positive's total folds once at the
 *  pass's end in a fixed order. The first prefix assigns the row's summands and every later one
 *  adds; the bias cancels, so its summand stays zero.
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per row, the threads stripe the candidates; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_ranked_bce_kernel_(f32r4_view_t logits, f32r2_span_t gradients,
                                                      f32r2_span_t accumulator, contrastive_relations_view_t relations,
                                                      f32r1_view_t live_anchors, u32_t prefix,
                                                      u32_t to_vertices_per_gpu) {
    std::size_t const rows = logits.extent(2), per_subgraph = logits.extent(3);
    std::size_t const candidates = logits.extent(1) * per_subgraph;
    u32_t const row = blockIdx.x;
    if (row >= rows) return;
    auto const relate = [&](std::size_t candidate) noexcept -> contrastive_pair_relation_t {
        return contrastive_pair_relation(relations, row,
                                         contrastive_vertex_(candidate, per_subgraph, to_vertices_per_gpu));
    };
    auto const score = [&](std::size_t candidate) noexcept -> f32_t {
        return logits[prefix, candidate / per_subgraph, row, candidate % per_subgraph];
    };
    f32_t thread_positive = 0.0f, thread_negative = 0.0f;
    u32_t thread_positives = 0;
    for (std::size_t candidate = threadIdx.x; candidate < candidates; candidate += blockDim.x) {
        contrastive_pair_relation_t const relation = relate(candidate);
        if (relation.set == contrastive_edge_set_t::attract_k) thread_positive += relation.weight, ++thread_positives;
        else if (relation.set == contrastive_edge_set_t::repel_k) thread_negative += relation.weight;
    }
    using positive_scan_t = cub::BlockScan<u32_t, kernel_block_size_default_k>;
    __shared__ typename positive_scan_t::TempStorage positive_scan;
    __shared__ u32_t pass_ids[ranked_positives_per_pass_k];
    __shared__ f32_t pass_weights[ranked_positives_per_pass_k];
    u32_t first_rank = 0, positives = 0;
    positive_scan_t {positive_scan}.ExclusiveSum(thread_positives, first_rank, positives);
    f32_t const positive_weight = block_reduce_broadcast<kernel_block_size_default_k>(thread_positive);
    f32_t const negative_weight = block_reduce_broadcast<kernel_block_size_default_k>(thread_negative);
    f32_t const scale = 1.0f / (std::fmax(positive_weight * negative_weight, weight_sum_floor_k) *
                                std::fmax(live_anchors[0], 1.0f));

    f32_t thread_loss = 0.0f, thread_log_inverse_temperature_grad = 0.0f;
    u32_t const passes = positives != 0u ? divide_round_up(positives, ranked_positives_per_pass_k) : 1u;
    for (u32_t pass = 0; pass != passes; ++pass) {
        // The pass takes the positives ranked [pass·k, pass·k+k), each thread's in
        // its stride order.
        u32_t const first_of_pass = pass * ranked_positives_per_pass_k;
        u32_t const end_of_pass = first_of_pass + ranked_positives_per_pass_k;
        __syncthreads();
        if (threadIdx.x < ranked_positives_per_pass_k) pass_weights[threadIdx.x] = 0.0f;
        __syncthreads();
        u32_t rank = first_rank;
        for (std::size_t candidate = threadIdx.x;
             candidate < candidates && rank < end_of_pass && first_rank + thread_positives > first_of_pass;
             candidate += blockDim.x) {
            contrastive_pair_relation_t const relation = relate(candidate);
            if (relation.set != contrastive_edge_set_t::attract_k) continue;
            if (rank >= first_of_pass) {
                pass_ids[rank - first_of_pass] = u32_t(candidate);
                pass_weights[rank - first_of_pass] = relation.weight;
            }
            ++rank;
        }
        __syncthreads();
        f32_t positive_scores[ranked_positives_per_pass_k] = {}, positive_weights[ranked_positives_per_pass_k] = {};
        u32_t positive_ids[ranked_positives_per_pass_k] = {};
        for (u32_t entry = 0; entry != ranked_positives_per_pass_k; ++entry) {
            positive_weights[entry] = pass_weights[entry];
            if (positive_weights[entry] == 0.0f) continue;
            positive_ids[entry] = pass_ids[entry];
            positive_scores[entry] = score(positive_ids[entry]);
        }
        f32_t thread_pulls[ranked_positives_per_pass_k] = {};
        for (std::size_t candidate = threadIdx.x; candidate < candidates; candidate += blockDim.x) {
            contrastive_pair_relation_t const relation = relate(candidate);
            bool const negative = relation.set == contrastive_edge_set_t::repel_k;
            f32_t cell_grad = pass != 0u && negative ? gradients[row, candidate] : 0.0f;
            if (negative) {
                f32_t const negative_score = score(candidate);
                f32_t const pushed = contrastive_ranked_push_(negative_score, relation.weight, positive_scores,
                                                              positive_weights, thread_pulls, thread_loss);
                f32_t const pass_grad = relation.weight * pushed * scale;
                cell_grad += pass_grad;
                thread_log_inverse_temperature_grad += pass_grad * negative_score;
            }
            if (pass == 0u || negative) gradients[row, candidate] = cell_grad;
        }
        for (u32_t entry = 0; entry != ranked_positives_per_pass_k; ++entry) {
            f32_t const pull = block_reduce_broadcast<kernel_block_size_default_k>(thread_pulls[entry]);
            if (threadIdx.x != 0u || positive_weights[entry] == 0.0f) continue;
            f32_t const positive_grad = -positive_weights[entry] * pull * scale;
            gradients[row, positive_ids[entry]] = positive_grad;
            thread_log_inverse_temperature_grad += positive_grad * positive_scores[entry];
        }
    }
    f32_t const loss = block_reduce_broadcast<kernel_block_size_default_k>(thread_loss) * scale;
    f32_t const log_inverse_temperature_grad = block_reduce_broadcast<kernel_block_size_default_k>(
        thread_log_inverse_temperature_grad);
    if (threadIdx.x != 0u) return;
    u32_t const loss_row = static_cast<u32_t>(pair_loss_row_t::loss_k);
    u32_t const bias_row = static_cast<u32_t>(pair_loss_row_t::bias_grad_k);
    u32_t const beta_row = static_cast<u32_t>(pair_loss_row_t::log_inverse_temperature_grad_k);
    accumulator[loss_row, row] = (prefix != 0u ? accumulator[loss_row, row] : 0.0f) + loss;
    accumulator[bias_row, row] = 0.0f;
    accumulator[beta_row, row] = (prefix != 0u ? accumulator[beta_row, row] : 0.0f) + log_inverse_temperature_grad;
}

/**
 *  @brief Copy one prefix's ranked @p gradients back into its @b [subgraphs,rows,per_subgraph]
 *      plane of the stash.
 *
 *  __grid_size__ grid-stride over the plane; no dynamic shared memory.
 */
static __global__ void contrastive_ranked_copy_kernel_(f32r2_view_t gradients, f32r3_span_t plane) {
    std::size_t const rows = plane.extent(1), per_subgraph = plane.extent(2);
    std::size_t const cells = plane.extent(0) * rows * per_subgraph;
    f32r3_view_t const row_planes = gradients.reshape<3>({rows, plane.extent(0), per_subgraph});
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; cell < cells;
         cell += stride) {
        std::size_t const subgraph = cell / (rows * per_subgraph), row = (cell / per_subgraph) % rows;
        std::size_t const column = cell % per_subgraph;
        plane[subgraph, row, column] = row_planes[row, subgraph, column];
    }
}

/**
 *  @brief The pair loss's finalise: the rank-local loss summand and the optional temperature
 *      gradient summands of every group, in fixed-order block reduces over the per-row accumulator.
 *
 *  __grid_size__ @c [1,1,1] ; one CTA, threads stripe the rows once per group; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_pair_loss_finalize_kernel_(f32r2_view_t accumulator, contrastive_recipe_t recipe,
                                                              f32r1_span_t loss_out, f32r1_span_t bias_grad,
                                                              f32r1_span_t log_inverse_temperature_grad) {
    std::size_t const rows = accumulator.extent(1);
    u32_t const loss_row = static_cast<u32_t>(pair_loss_row_t::loss_k);
    u32_t const bias_row = static_cast<u32_t>(pair_loss_row_t::bias_grad_k);
    u32_t const beta_row = static_cast<u32_t>(pair_loss_row_t::log_inverse_temperature_grad_k);
    f32_t thread_loss = 0.0f;
    for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x) thread_loss += accumulator[loss_row, row];
    f32_t const total_loss = block_reduce_broadcast<kernel_block_size_default_k>(thread_loss);
    if (threadIdx.x == 0u) loss_out[0] = total_loss;

    bool const wants_bias = !bias_grad.empty();
    bool const wants_log_inverse_temperature = !log_inverse_temperature_grad.empty();
    if (!wants_bias && !wants_log_inverse_temperature) return;
    for (u32_t temperature_group = 0; temperature_group != recipe.temperature_group_count(); ++temperature_group) {
        f32_t thread_bias_grad = 0.0f, thread_log_inverse_temperature_grad = 0.0f;
        for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x) {
            u32_t const resolved_temperature_group =
                recipe.from_vertex_temperature_group.empty()
                    ? 0u
                    : static_cast<u32_t>(recipe.from_vertex_temperature_group[static_cast<u32_t>(row)]);
            if (resolved_temperature_group != temperature_group) continue;
            thread_bias_grad += accumulator[bias_row, row];
            thread_log_inverse_temperature_grad += accumulator[beta_row, row];
        }
        f32_t const group_bias_grad = block_reduce_broadcast<kernel_block_size_default_k>(thread_bias_grad);
        f32_t const group_log_inverse_temperature_grad = block_reduce_broadcast<kernel_block_size_default_k>(
            thread_log_inverse_temperature_grad);
        if (threadIdx.x == 0u) {
            if (wants_bias) bias_grad[temperature_group] = group_bias_grad;
            if (wants_log_inverse_temperature)
                log_inverse_temperature_grad[temperature_group] = group_log_inverse_temperature_grad;
        }
    }
}

/** The CTA-wide maximum of @p value , broadcast to every thread; the identity
 *  is negative infinity. */
[[nodiscard]] static __device__ f32_t contrastive_block_max_(f32_t value) noexcept {
    __shared__ f32_t warp_maxima[kernel_block_size_default_k / warp_size_k];
    __shared__ f32_t block_maximum;
    for (unsigned delta = warp_size_k / 2u; delta != 0u; delta /= 2u)
        value = std::fmax(value, __shfl_xor_sync(0xffffffffu, value, delta));
    if (threadIdx.x % warp_size_k == 0u) warp_maxima[threadIdx.x / warp_size_k] = value;
    __syncthreads();
    if (threadIdx.x == 0u) {
        f32_t maximum = warp_maxima[0];
        for (unsigned warp = 1; warp != kernel_block_size_default_k / warp_size_k; ++warp)
            maximum = std::fmax(maximum, warp_maxima[warp]);
        block_maximum = maximum;
    }
    __syncthreads();
    return block_maximum;
}

/**
 *  @brief Add one subgraph's live unit vertices into the world's centre sum over its width,
 *      @c centre[k]+=Σ_j v[j,k]/‖v_j‖ , each thread walking the rows of its channel in order.
 *
 *  __grid_size__ @c [ceil(width/block),1,1] ; no dynamic shared memory.
 */
static __global__ void contrastive_centre_add_kernel_(bf16r2_view_t vertices, f32r1_view_t norms, u32r1_view_t lengths,
                                                      f32r1_span_t centre) {
    std::size_t const channel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= centre.extent(0)) return;
    f32_t sum = centre[channel];
    for (std::size_t row = 0; row != vertices.extent(0); ++row)
        if ((lengths.empty() || lengths[row] != 0u) && norms[row] != 0.0f)
            sum += __bfloat162float(vertices[row, channel]) / norms[row];
    centre[channel] = sum;
}

/**
 *  @brief Every row's unit vertex against the world's centre sum,
 *      @c alignment[j]=(v_j/‖v_j‖) · centre , over the centre's width.
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per row; no dynamic shared memory.
 */
static __global__ void contrastive_centre_alignment_kernel_(bf16r2_view_t vertices, f32r1_view_t norms,
                                                            f32r1_view_t centre, f32r1_span_t alignment) {
    std::size_t const row = blockIdx.x;
    if (row >= vertices.extent(0)) return;
    f32_t thread_partial = 0.0f;
    for (std::size_t channel = threadIdx.x; channel < centre.extent(0); channel += blockDim.x)
        thread_partial += __bfloat162float(vertices[row, channel]) * centre[channel];
    f32_t const total = block_reduce_broadcast<kernel_block_size_default_k>(thread_partial);
    if (threadIdx.x == 0u) alignment[row] = norms[row] != 0.0f ? total / norms[row] : 0.0f;
}

/**
 *  @brief One row's retrieval over the full-width scaled cosines: the rank of its best positive, of
 *      another modality when it has one, among the scored cells of that positive's modality, and
 *      the mean cosines of its attract and ambient cells of that modality.
 *
 *  It also counts the row's hard negatives above that positive, and forms its products with every
 *  live vertex once each unit vertex has the world's mean unit vector @c m subtracted, @c cos − a_i
 *  − a_j+‖m‖² with @c a_j=û_j · m , per cell so no sum of near-unit cosines cancels.
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per row, the threads stripe the candidates; no
 *  dynamic shared memory.
 */
static __global__ void contrastive_retrieval_kernel_(f32r4_view_t logits, f32r2_span_t table,
                                                     contrastive_relations_view_t relations,
                                                     contrastive_recipe_t recipe, f32r1_view_t centre,
                                                     f32r1_view_t from_vertex_alignment,
                                                     f32r2_view_t to_vertex_alignment, f32r1_view_t live_vertices,
                                                     u32_t to_vertices_per_gpu) {
    std::size_t const prefix = logits.extent(0) - 1u, rows = logits.extent(2), per_subgraph = logits.extent(3);
    std::size_t const candidates = logits.extent(1) * per_subgraph;
    u32_t const row = blockIdx.x;
    if (row >= rows) return;
    auto const vertex_of = [&](std::size_t candidate) noexcept -> u32_t {
        return contrastive_vertex_(candidate, per_subgraph, to_vertices_per_gpu);
    };
    u32r1_view_t const row_lengths = relations.from_vertices.effective_length;
    u32r1_view_t const lengths = relations.to_vertices.effective_length;
    bool const live = row_lengths.empty() || row_lengths[row] != 0u;
    f32_t const beta = contrastive_from_vertex_beta_(recipe, row);
    u32_t const repel_begin = relations.repel.offsets.empty() ? 0u : relations.repel.offsets[row];
    u32_t const repel_end = relations.repel.offsets.empty() ? 0u : relations.repel.offsets[row + 1u];
    auto const score = [&](std::size_t candidate) noexcept -> f32_t {
        return logits[prefix, candidate / per_subgraph, row, candidate % per_subgraph];
    };
    f32_t const world = live_vertices[0];
    f32_t thread_centre = 0.0f;
    for (std::size_t channel = threadIdx.x; channel < centre.extent(0); channel += blockDim.x)
        thread_centre += centre[channel] * centre[channel];
    f32_t const centre_norm = block_reduce_broadcast<kernel_block_size_default_k>(thread_centre) / (world * world);
    f32_t const row_alignment = from_vertex_alignment[row] / world;
    // A caption ranks its image among images, never among the sibling captions that read alike, so
    // a row takes its best positive of another modality when it has one.
    modality_view_t const modalities = relations.to_vertices.modality;
    f32_t const own_modality = modalities.empty() || !live ? -1.0f
                                                           : static_cast<f32_t>(relations.from_vertices.modality[row]);
    auto const across = [&](std::size_t candidate) noexcept {
        return !modalities.empty() && static_cast<f32_t>(modalities[vertex_of(candidate)]) != own_modality;
    };
    f32_t best_positive = -std::numeric_limits<f32_t>::infinity(), best_across = best_positive;
    f32_t centred_products = 0.0f;
    for (std::size_t candidate = threadIdx.x; live && candidate < candidates; candidate += blockDim.x) {
        if (!lengths.empty() && lengths[vertex_of(candidate)] == 0u) continue;
        f32_t const cosine = score(candidate) / beta;
        f32_t const candidate_alignment = to_vertex_alignment[candidate / per_subgraph, candidate % per_subgraph] /
                                          world;
        f32_t const centred = cosine - row_alignment - candidate_alignment + centre_norm;
        centred_products += centred * centred;
        contrastive_pair_relation_t const relation = contrastive_pair_relation(relations, row, vertex_of(candidate));
        if (relation.set != contrastive_edge_set_t::attract_k) continue;
        best_positive = std::fmax(best_positive, score(candidate));
        if (across(candidate)) best_across = std::fmax(best_across, score(candidate));
    }
    best_positive = contrastive_block_max_(best_positive);
    best_across = contrastive_block_max_(best_across);
    bool const crosses = isfinite(best_across);
    if (crosses) best_positive = best_across;
    f32_t best_modality = -1.0f;
    for (std::size_t candidate = threadIdx.x; live && !modalities.empty() && candidate < candidates;
         candidate += blockDim.x) {
        contrastive_pair_relation_t const relation = contrastive_pair_relation(relations, row, vertex_of(candidate));
        if (relation.set == contrastive_edge_set_t::attract_k && score(candidate) == best_positive &&
            (!crosses || across(candidate)))
            best_modality = std::fmax(best_modality, static_cast<f32_t>(modalities[vertex_of(candidate)]));
    }
    best_modality = contrastive_block_max_(best_modality);
    auto const ranked_against = [&](std::size_t candidate) noexcept {
        return modalities.empty() || static_cast<f32_t>(modalities[vertex_of(candidate)]) == best_modality;
    };
    f32_t positives = 0.0f, attract_cosine = 0.0f, negatives = 0.0f, above = 0.0f, ambient_cosine = 0.0f,
          ambients = 0.0f, hard_above = 0.0f, hards = 0.0f;
    for (std::size_t candidate = threadIdx.x; live && candidate < candidates; candidate += blockDim.x) {
        contrastive_pair_relation_t const relation = contrastive_pair_relation(relations, row, vertex_of(candidate));
        if (relation.set == contrastive_edge_set_t::ignore_k || !ranked_against(candidate)) continue;
        f32_t const scored = score(candidate);
        if (relation.set == contrastive_edge_set_t::attract_k) {
            positives += 1.0f, attract_cosine += scored / beta;
            continue;
        }
        // A tie counts against the row; otherwise a collapsed tower, whose vertices coincide, would
        // score as perfect.
        bool const outranks = scored >= best_positive;
        negatives += 1.0f, above += outranks ? 1.0f : 0.0f;
        bool const hard = contrastive_run_find_(relations.repel.ids, repel_begin, repel_end, vertex_of(candidate)) !=
                          repel_end;
        if (hard) hards += 1.0f, hard_above += outranks ? 1.0f : 0.0f;
        else ambients += 1.0f, ambient_cosine += scored / beta;
    }
    f32_t const sums[] = {positives, negatives,  above, attract_cosine,  ambient_cosine,
                          ambients,  hard_above, hards, centred_products};
    f32_t totals[std::size(sums)];
    for (std::size_t index = 0; index != std::size(sums); ++index)
        totals[index] = block_reduce_broadcast<kernel_block_size_default_k>(sums[index]);
    if (threadIdx.x != 0u) return;
    auto const column = [&](retrieval_column_t which) noexcept -> f32_t& { return table[row, std::size_t(which)]; };
    bool const ranked = totals[0] != 0.0f && totals[1] != 0.0f;
    column(retrieval_column_t::ranked_k) = ranked ? 1.0f : 0.0f;
    column(retrieval_column_t::hit_at_1_k) = ranked && totals[2] == 0.0f ? 1.0f : 0.0f;
    column(retrieval_column_t::hit_at_5_k) = ranked && totals[2] < 5.0f ? 1.0f : 0.0f;
    column(retrieval_column_t::chance_k) = ranked ? totals[0] / (totals[0] + totals[1]) : 0.0f;
    column(retrieval_column_t::attract_cosine_k) = totals[3];
    column(retrieval_column_t::attracts_k) = totals[0];
    column(retrieval_column_t::ambient_cosine_k) = totals[4];
    column(retrieval_column_t::ambients_k) = totals[5];
    column(retrieval_column_t::hard_above_k) = totals[6];
    column(retrieval_column_t::hards_k) = totals[7];
    column(retrieval_column_t::centred_norm_k) = live ? 1.0f - 2.0f * row_alignment + centre_norm : 0.0f;
    column(retrieval_column_t::centred_products_k) = totals[8];
}

/** Whether a call's outputs hold the loss and an entry per temperature group of @p recipe . */
[[nodiscard]] static expected_t check_outputs_(contrastive_recipe_t const& recipe, f32r1_view_t loss_out,
                                               f32r1_view_t log_inverse_temperature_grad,
                                               f32r1_view_t bias_grad) noexcept {
    if (loss_out.empty()) return expected_t::fail(status_code_t::invalid_argument_k, "The loss must be non-empty");
    u32_t const groups = recipe.temperature_group_count();
    if ((!bias_grad.empty() && bias_grad.extent(0) < groups) ||
        (!log_inverse_temperature_grad.empty() && log_inverse_temperature_grad.extent(0) < groups))
        return expected_t::fail(status_code_t::unsupported_k, "temperature gradients must span the {} groups", groups);
    return {};
}

expected<contrastive_pair_loss_t> contrastive_pair_loss_t::make(cuda_arena_t& arena, u32_t rows,
                                                                u32_t candidates_per_row,
                                                                contrastive_pair_loss_form_t form,
                                                                std::size_t scores_per_tile) noexcept {
    using result_t = expected<contrastive_pair_loss_t>;
    if (rows == 0 || candidates_per_row == 0)
        return result_t::fail(status_code_t::unsupported_k, "a pair loss needs rows and candidates ({}x{})", rows,
                              candidates_per_row);
    contrastive_pair_loss_t loss;
    loss.candidates_per_row_ = candidates_per_row;
    loss.form_ = form;
    cuda_arena_allocator<f32_t> f32_allocator {arena};
    bool allocated = allocate_uninitialized(loss.from_vertex_accumulator_, {3u, rows}, f32_allocator);
    if (form == contrastive_pair_loss_form_t::ranked_k)
        allocated = allocated &&
                    allocate_uninitialized(
                        loss.ranked_grad_,
                        {scores_per_tile ? scores_per_tile : std::size_t {rows} * candidates_per_row}, f32_allocator);
    if (!allocated)
        return result_t::fail(status_code_t::out_of_memory_k,
                              "pair loss scratch allocation failed ({}x{}, arena_used={})", rows, candidates_per_row,
                              arena.used());
    return result_t {std::move(loss)};
}

expected_t contrastive_pair_loss_t::operator()(f32r4_span_t logits, contrastive_relations_view_t relations,
                                               contrastive_recipe_t recipe, f32r1_view_t live_anchors,
                                               f32r1_span_t loss_out, executor_stream_t& stream,
                                               f32r1_span_t log_inverse_temperature_grad,
                                               f32r1_span_t bias_grad) noexcept {
    if (logits.extent(2) != from_vertex_accumulator_.extent(1))
        return expected_t::fail(status_code_t::unsupported_k, "{} logit rows, {} baked", logits.extent(2),
                                from_vertex_accumulator_.extent(1));
    expected_t launched = check_outputs_(recipe, loss_out, log_inverse_temperature_grad, bias_grad);
    if (launched) launched = differentiate(logits, 0u, relations, recipe, live_anchors, {}, stream);
    if (launched) launched = finalize(recipe, loss_out, stream, log_inverse_temperature_grad, bias_grad);
    return launched;
}

expected_t contrastive_pair_loss_t::differentiate(f32r4_span_t logits, u32_t row_begin,
                                                  contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                                  f32r1_view_t live_anchors, contrastive_other_rows_t other_rows,
                                                  executor_stream_t& stream) noexcept {
    std::size_t const rows = logits.extent(2), candidates = logits.extent(1) * logits.extent(3);
    if (relations.from_vertices_per_gpu() != rows || row_begin + rows > from_vertex_accumulator_.extent(1))
        return expected_t::fail(status_code_t::unsupported_k,
                                "{} logit rows from row {} and {} relation rows, {} baked", rows, row_begin,
                                relations.from_vertices_per_gpu(), from_vertex_accumulator_.extent(1));
    if (logits.extent(1) == 0 || candidates > candidates_per_row_)
        return expected_t::fail(status_code_t::unsupported_k, "{} candidates per row, {} baked", candidates,
                                candidates_per_row_);
    if (form_ == contrastive_pair_loss_form_t::ranked_k && rows * candidates > ranked_grad_.numel())
        return expected_t::fail(status_code_t::unsupported_k, "{} scores at once, {} baked", rows * candidates,
                                ranked_grad_.numel());
    if (live_anchors.empty())
        return expected_t::fail(status_code_t::invalid_argument_k, "The live count must be non-empty");
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    dim3 const row_grid {static_cast<u32_t>(rows), 1u, 1u};
    f32r2_span_t const accumulator =
        from_vertex_accumulator_[nk::all, nk::range(std::size_t {row_begin}, row_begin + rows), nk::slice];
    u32_t const to_vertices_per_gpu = candidates_per_row_ / static_cast<u32_t>(logits.extent(1));
    expected_t launched {};
    switch (form_) {
    case contrastive_pair_loss_form_t::balanced_k:
    case contrastive_pair_loss_form_t::sigmoid_k:
        launched = launch_kernel(&contrastive_sigmoid_bce_kernel_, row_grid, block_shape, stream, logits, accumulator,
                                 relations, recipe, live_anchors, form_, to_vertices_per_gpu, other_rows);
        break;
    case contrastive_pair_loss_form_t::ranked_k: {
        if (!other_rows.row_terms.empty())
            return expected_t::fail(status_code_t::unsupported_k,
                                    "A ranked row's terms give no other row its gradient");
        f32r2_span_t const ranked {ranked_grad_.data(), rows, candidates};
        for (u32_t prefix = 0; launched && prefix != logits.extent(0); ++prefix) {
            launched = launch_kernel(&contrastive_ranked_bce_kernel_, row_grid, block_shape, stream,
                                     f32r4_view_t {logits}, ranked, accumulator, relations, live_anchors, prefix,
                                     to_vertices_per_gpu);
            f32r3_span_t const plane = logits[prefix, nk::slice];
            if (launched)
                launched = launch_kernel(&contrastive_ranked_copy_kernel_, dim3 {grid_size_for(plane.numel()), 1u, 1u},
                                         block_shape, stream, f32r2_view_t {ranked}, plane);
        }
        break;
    }
    }
    return launched;
}

expected_t contrastive_pair_loss_t::finalize(contrastive_recipe_t recipe, f32r1_span_t loss_out,
                                             executor_stream_t& stream, f32r1_span_t log_inverse_temperature_grad,
                                             f32r1_span_t bias_grad) noexcept {
    if (expected_t checked = check_outputs_(recipe, loss_out, log_inverse_temperature_grad, bias_grad); !checked)
        return checked;
    return launch_kernel(&contrastive_pair_loss_finalize_kernel_, dim3 {1u, 1u, 1u},
                         dim3 {kernel_block_size_default_k, 1u, 1u}, stream, from_vertex_accumulator_.view(), recipe,
                         loss_out, bias_grad, log_inverse_temperature_grad);
}

expected<contrastive_segments_t> contrastive_segments_t::make(cuda_arena_t& arena, contrastive_segments_config_t config,
                                                              u32r1_view_t prefix_dims,
                                                              ut::gpu_numerics_t const& numerics) noexcept {
    if (config.from_vertices_per_gpu == 0 || config.hidden == 0)
        return expected<contrastive_segments_t>::fail(status_code_t::unsupported_k,
                                                      "the segments loss scores pooled rows (vertices={} hidden={})",
                                                      config.from_vertices_per_gpu, config.hidden);
    if (config.to_vertices_per_gpu == 0 || config.gpu_subgraphs_per_step == 0)
        return expected<contrastive_segments_t>::fail(status_code_t::invalid_argument_k,
                                                      "Need subgraphs of at least one vertex");
    if (config.batches_per_step == 0 || config.batches_per_step > config.hidden / 8u)
        return expected<contrastive_segments_t>::fail(status_code_t::unsupported_k,
                                                      "{} batches a step, where a width of {} scores 1 to {}",
                                                      config.batches_per_step, config.hidden, config.hidden / 8u);
    if (config.forces == contrastive_forces_t::whole_rows_k &&
        config.pair_loss == contrastive_pair_loss_form_t::ranked_k)
        return expected<contrastive_segments_t>::fail(
            status_code_t::unsupported_k,
            "the ranked form needs the column forces, as a pair's gradient depends on every score of its row");
    if (config.forces == contrastive_forces_t::whole_rows_k &&
        config.to_vertices_per_gpu != config.from_vertices_per_gpu)
        return expected<contrastive_segments_t>::fail(
            status_code_t::unsupported_k, "whole rows need every vertex on both sides, not {} rows against {} columns",
            config.from_vertices_per_gpu, config.to_vertices_per_gpu);
    auto [prefixes, make_prefixes_status] = matryoshka_prefixes_t::make(prefix_dims, config.hidden);
    if (!make_prefixes_status) return expected<contrastive_segments_t>::fail(std::move(make_prefixes_status));
    bool aligned = config.hidden % 8u == 0u;
    for (u32_t segment = 0; segment != prefixes.size(); ++segment)
        aligned = aligned && prefixes.segment_begin(segment) % 8u == 0u;
    if (!aligned)
        return expected<contrastive_segments_t>::fail(
            status_code_t::unsupported_k, "hidden and every prefix must be multiples of 8 (hidden={})", config.hidden);

    contrastive_segments_t loss;
    loss.prefixes_ = prefixes;
    loss.config_ = config;
    loss.numerics_ = numerics;

    // Scratch tensors — the former "workspace", owned like the relation columns are: plain
    // `uninitialized` allocations, checked in named groups so a failure names the arena pressure.

    std::size_t const rows = config.from_vertices_per_gpu, hidden = config.hidden;
    u32_t const to_vertices_per_gpu = config.to_vertices_per_gpu;
    std::size_t const prefix_count = loss.prefixes_.size(), subgraphs = config.gpu_subgraphs_per_step;
    std::size_t const padded_neighbors = round_up_to_multiple(to_vertices_per_gpu, std::size_t {8});
    // `hidden` rows against one batch's vertices, as summing the columns' forces once a tile then
    // reads no more than one plane of the scores. Not capped at the rows, so memory grows along the
    // line that the trainer's row fit extrapolates.
    std::size_t const pairs = hidden * padded_neighbors / config.batches_per_step;
    loss.pairs_per_tile_ = pairs;
    cuda_arena_allocator<f32_t> f32_allocator {arena};
    cuda_arena_allocator<bf16_t> bf16_allocator {arena};
    cuda_arena_allocator<b8_t> byte_allocator {arena};
    bool scratch_allocated =
        allocate_uninitialized(loss.from_vertex_norms_, {prefix_count, rows}, f32_allocator) &&
        allocate_uninitialized(loss.to_vertex_norms_, {subgraphs, prefix_count, to_vertices_per_gpu}, f32_allocator) &&
        allocate_uninitialized(loss.raw_dot_, {prefix_count, subgraphs, 1, pairs}, f32_allocator) &&
        allocate_uninitialized(loss.logits_, {prefix_count, subgraphs, 1, pairs}, f32_allocator) &&
        allocate_uninitialized(loss.raw_dot_grad_, {prefix_count, 1, pairs}, f32_allocator) &&
        allocate_uninitialized(loss.raw_dot_grad_bf16_, {prefix_count, 1, pairs}, bf16_allocator) &&
        allocate_uninitialized(loss.live_vertices_, {1}, f32_allocator) &&
        allocate_uninitialized(loss.from_vertex_self_coefficients_, {prefix_count, hidden}, f32_allocator) &&
        allocate_uninitialized(loss.from_vertices_grad_f32_, {rows, hidden}, f32_allocator) &&
        allocate_uninitialized(loss.from_vertices_grad_products_, {hidden, hidden}, f32_allocator);
    switch (config.forces) {
    case contrastive_forces_t::rows_and_columns_k:
        scratch_allocated = scratch_allocated &&
                            allocate_uninitialized(loss.to_vertex_self_coefficients_,
                                                   {prefix_count, to_vertices_per_gpu}, f32_allocator) &&
                            allocate_uninitialized(loss.to_vertices_grad_products_, {to_vertices_per_gpu, hidden},
                                                   f32_allocator) &&
                            allocate_uninitialized(loss.gradient_transposed_, {pairs}, bf16_allocator);
        break;
    case contrastive_forces_t::whole_rows_k:
        scratch_allocated = scratch_allocated &&
                            allocate_uninitialized(loss.row_terms_,
                                                   {subgraphs * to_vertices_per_gpu, std::size_t(row_term_t::count_k)},
                                                   f32_allocator);
        break;
    }
    if (!scratch_allocated)
        return expected<contrastive_segments_t>::fail(status_code_t::out_of_memory_k,
                                                      "loss scratch allocation failed ({} pairs a tile, arena_used={})",
                                                      subgraphs * pairs, arena.used());
    bool const retrieval_allocated =
        allocate_uninitialized(loss.retrieval_, {rows, std::size_t(retrieval_column_t::count_k)}, f32_allocator) &&
        allocate_uninitialized(loss.world_centre_, {hidden}, f32_allocator) &&
        allocate_uninitialized(loss.from_vertex_alignment_, {rows}, f32_allocator) &&
        allocate_uninitialized(loss.to_vertex_alignment_, {subgraphs, to_vertices_per_gpu}, f32_allocator);
    if (!retrieval_allocated)
        return expected<contrastive_segments_t>::fail(status_code_t::out_of_memory_k,
                                                      "No room for the retrieval table");
    auto [pair_loss, make_pair_loss_status] = contrastive_pair_loss_t::make(
        arena, config.from_vertices_per_gpu, static_cast<u32_t>(subgraphs * to_vertices_per_gpu), config.pair_loss,
        subgraphs * pairs);
    if (!make_pair_loss_status) return expected<contrastive_segments_t>::fail(std::move(make_pair_loss_status));
    loss.pair_loss_ = std::move(pair_loss);

    std::size_t packed_bytes = 0;
    for (u32_t segment = 0; segment != prefix_count; ++segment) {
        std::size_t const width = loss.prefixes_.segment_width(segment);
        std::size_t const pack_shapes[][2] = {{to_vertices_per_gpu, width},
                                              {width, to_vertices_per_gpu},
                                              {width, hidden}};
        for (auto const& [columns, depth] : pack_shapes) {
            auto [shape_bytes, measure_status] = ut::pack_bytes_bf16(columns, depth, loss.numerics_);
            if (!measure_status) return expected<contrastive_segments_t>::fail(std::move(measure_status));
            packed_bytes = fu::max_of(packed_bytes, shape_bytes);
        }
    }
    if (!allocate_uninitialized(loss.packed_, {packed_bytes}, byte_allocator))
        return expected<contrastive_segments_t>::fail(status_code_t::out_of_memory_k,
                                                      "product pack allocation failed ({} bytes)", packed_bytes);
    return expected<contrastive_segments_t> {std::move(loss)};
}

expected_t contrastive_segments_t::lay_out_(u32_t columns) noexcept {
    std::size_t const prefix_count = prefixes_.size(), subgraphs = config_.gpu_subgraphs_per_step;
    std::size_t const padded_columns = round_up_to_multiple(fu::max_of(columns, 1u), 8u);
    std::size_t const rows = fu::min_of(std::size_t {config_.hidden}, pairs_per_tile_ / padded_columns / 8u * 8u);
    bool const resized = nk::succeeded(raw_dot_.resize({prefix_count, subgraphs, rows, columns})) &&
                         nk::succeeded(logits_.resize({prefix_count, subgraphs, rows, columns})) &&
                         nk::succeeded(raw_dot_grad_.resize({prefix_count, rows, columns})) &&
                         nk::succeeded(raw_dot_grad_bf16_.resize({prefix_count, rows, padded_columns}));
    return resized ? expected_t {}
                   : expected_t::fail(status_code_t::internal_k, "{} columns pass the baked {}", columns,
                                      config_.to_vertices_per_gpu);
}

expected_t contrastive_segments_t::prepare_(bf16r2_view_t vertices, nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                            contrastive_relations_view_t relations,
                                            executor_stream_t& stream) noexcept {
    if (vertices.extent(0) != config_.from_vertices_per_gpu || vertices.extent(1) != config_.hidden)
        return expected_t::fail(status_code_t::unsupported_k, "vertex tower [{}x{}] disagrees with the baked [{}x{}]",
                                vertices.extent(0), vertices.extent(1), config_.from_vertices_per_gpu, config_.hidden);
    if (gpu_subgraphs.extent(0) != config_.gpu_subgraphs_per_step)
        return expected_t::fail(status_code_t::unsupported_k, "{} gpu_subgraphs staged, {} baked",
                                gpu_subgraphs.extent(0), config_.gpu_subgraphs_per_step);
    if (relations.from_vertices_per_gpu() != config_.from_vertices_per_gpu)
        return expected_t::fail(status_code_t::unsupported_k,
                                "the relation graph describes {} vertices, the loss was baked for {}",
                                relations.from_vertices_per_gpu(), config_.from_vertices_per_gpu);
    std::size_t const to_vertices_per_mesh = static_cast<std::size_t>(config_.to_vertices_per_gpu) *
                                             config_.gpu_subgraphs_per_step;
    for (std::size_t subgraph_index = 0; subgraph_index != gpu_subgraphs.extent(0); ++subgraph_index) {
        gpu_subgraph_t const subgraph = gpu_subgraphs[subgraph_index];
        f32r2_span_t const forces = subgraph.to_vertices_grad;
        f32r2_view_t const terms = subgraph.row_terms;
        if (subgraph.to_vertices.extent(0) != config_.to_vertices_per_gpu ||
            subgraph.to_vertices.extent(1) != config_.hidden ||
            (computes_column_forces_()
                 ? forces.extent(0) != config_.to_vertices_per_gpu || forces.extent(1) != config_.hidden
                 : terms.extent(0) != config_.to_vertices_per_gpu ||
                       terms.extent(1) != std::size_t(row_term_t::count_k)))
            return expected_t::fail(status_code_t::unsupported_k, "subgraph {} disagrees with the baked [{}x{}]",
                                    subgraph_index, config_.to_vertices_per_gpu, config_.hidden);
        if (subgraph.global_offset != subgraph_index * static_cast<std::size_t>(config_.to_vertices_per_gpu))
            return expected_t::fail(status_code_t::unsupported_k,
                                    "subgraphs must tile the global vertex axis in order (offset={} expected={})",
                                    subgraph.global_offset,
                                    subgraph_index * static_cast<std::size_t>(config_.to_vertices_per_gpu));
    }
    if (relations.positives == contrastive_positives_t::own_copy_k &&
        to_vertices_per_mesh < relations.self_edge_base + config_.from_vertices_per_gpu)
        return expected_t::fail( //
            status_code_t::unsupported_k,
            "self-edges need to_vertices_per_mesh>=self_edge_base+from_vertices_per_gpu " //
            "(neighbors={} base={} vertices={})",
            to_vertices_per_mesh, relations.self_edge_base, config_.from_vertices_per_gpu);

    if (expected_t laid_out = lay_out_(scored_columns_(relations)); !laid_out) return laid_out;

    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    expected_t launched = launch_kernel(&contrastive_live_vertices_kernel_, dim3 {1u, 1u, 1u}, block_shape, stream,
                                        relations, to_vertices_per_mesh, live_vertices_.span());
    u32_t const live_rows = relations.from_vertices.scored(config_.from_vertices_per_gpu);
    if (launched && live_rows != 0u)
        launched = launch_kernel(&contrastive_prefix_norms_kernel_, dim3 {live_rows, 1u, 1u}, block_shape, stream,
                                 vertices, from_vertex_norms_.span(), prefixes_);
    for (std::size_t subgraph_index = 0; launched && subgraph_index != gpu_subgraphs.extent(0); ++subgraph_index)
        launched = launch_kernel(&contrastive_prefix_norms_kernel_, dim3 {columns(), 1u, 1u}, block_shape, stream,
                                 gpu_subgraphs[subgraph_index].to_vertices,
                                 f32r2_span_t {to_vertex_norms_[subgraph_index, nk::slice]}, prefixes_);
    return launched;
}

expected_t contrastive_segments_t::check(contrastive_relations_view_t relations) const noexcept {
    if (config_.forces == contrastive_forces_t::whole_rows_k && relations.crosses_gpus)
        return expected_t::fail(status_code_t::unsupported_k,
                                "an edge names a vertex of another GPU, whose row this GPU cannot weigh; such edges " //
                                "need the column forces");
    return {};
}

expected_t contrastive_segments_t::write_row_terms(contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                                   f32r2_span_t row_terms, executor_stream_t& stream) noexcept {
    if (expected_t checked = check(relations); !checked) return checked;
    u32_t const rows = config_.from_vertices_per_gpu, columns = scored_columns_(relations);
    if (relations.from_vertices_per_gpu() != rows || row_terms.extent(0) != rows)
        return expected_t::fail(status_code_t::unsupported_k, "{} rows of relations and {} of terms, not {}",
                                relations.from_vertices_per_gpu(), row_terms.extent(0), rows);
    std::size_t const subgraphs = config_.gpu_subgraphs_per_step;
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    expected_t launched = launch_kernel(&contrastive_live_vertices_kernel_, dim3 {1u, 1u, 1u}, block_shape, stream,
                                        relations, subgraphs * config_.to_vertices_per_gpu, live_vertices_.span());
    if (launched)
        launched = launch_kernel(&contrastive_row_terms_kernel_, dim3 {columns, 1u, 1u}, block_shape, stream, relations,
                                 recipe, subgraphs, std::size_t {columns}, config_.to_vertices_per_gpu,
                                 live_vertices_.view(), config_.pair_loss, row_terms);
    return launched;
}

expected_t contrastive_segments_t::score_(bf16r2_view_t vertices, u32_t begin, u32_t end,
                                          nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs, contrastive_recipe_t recipe,
                                          executor_stream_t& stream) noexcept {
    auto const tile = nk::range(0u, end - begin);
    std::size_t const cells_per_prefix = std::size_t {end - begin} * columns();
    bf16r2_view_t const rows = vertices[nk::range(begin, end), nk::slice];
    // Every subgraph's raw dots per segment, over that segment's band of the full-width towers.
    // Each plane adds the previous one, so plane p is prefix p's raw dot.
    for (std::size_t subgraph_index = 0; subgraph_index != gpu_subgraphs.extent(0); ++subgraph_index)
        for (u32_t segment = 0; segment != prefixes_.size(); ++segment) {
            u32_t const segment_begin = prefixes_.segment_begin(segment);
            auto const band = nk::range(segment_begin, segment_begin + prefixes_.segment_width(segment));
            bf16r2_view_t const neighbors =
                gpu_subgraphs[subgraph_index].to_vertices[nk::range(0u, columns()), band, nk::slice];
            f32r2_span_t const raw_dot_plane = raw_dot_[segment, subgraph_index, tile, nk::slice];
            expected_t product = ut::pack_bf16(neighbors, packed_.span(), numerics_, stream);
            if (product)
                product = ut::multiply_bf16(rows[nk::all, band, nk::slice], packed_.view(), raw_dot_plane,
                                            b8r1_span_t {}, numerics_, stream);
            if (product && segment != 0) {
                f32r2_view_t const previous_plane = raw_dot_[segment - 1u, subgraph_index, tile, nk::slice];
                product = numkong_result(
                    numerics_.sum_f32(raw_dot_plane.data(), previous_plane.data(), cells_per_prefix,
                                      raw_dot_plane.data(), numkong_stream(stream)),
                    "prefix dot nesting");
            }
            if (!product) return product;
        }
    // The scaled cosines of every subgraph in one pass, which the pair loss or
    // the evaluation reads.
    f32r4_span_t const logits = logits_[nk::all, nk::all, tile, nk::slice];
    return launch_kernel(
        &contrastive_scaled_cosine_kernel_, dim3 {grid_size_for(logits.numel()), 1u, 1u},
        dim3 {kernel_block_size_default_k, 1u, 1u}, stream, f32r4_view_t {raw_dot_[nk::all, nk::all, tile, nk::slice]},
        f32r2_view_t {from_vertex_norms_[nk::all, nk::range(begin, end), nk::slice]},
        f32r3_view_t {to_vertex_norms_[nk::all, nk::all, nk::range(0u, columns()), nk::slice]}, recipe, logits);
}

expected_t contrastive_segments_t::evaluate(bf16r2_view_t vertices, nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                            contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                            executor_stream_t& stream) noexcept {
    if (expected_t prepared = prepare_(vertices, gpu_subgraphs, relations, stream); !prepared) return prepared;
    // The world's centre over the full-width prefix, summed subgraph by subgraph in order, and
    // every unit vertex's alignment with it.
    u32_t const prefix = prefixes_.size() - 1u;
    f32r1_span_t const centre = world_centre_[nk::range(0, prefixes_[prefix]), nk::slice];
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    expected_t launched = zero_async(centre, stream);
    for (std::size_t subgraph_index = 0; launched && subgraph_index != gpu_subgraphs.extent(0); ++subgraph_index) {
        gpu_subgraph_t const subgraph = gpu_subgraphs[subgraph_index];
        u32r1_view_t const lengths =
            relations.to_vertices.effective_length.empty()
                ? u32r1_view_t {}
                : relations.to_vertices
                      .effective_length[nk::range(subgraph.global_offset, subgraph.global_offset + columns()),
                                        nk::slice];
        launched = launch_kernel(&contrastive_centre_add_kernel_, dim3 {grid_size_for(centre.extent(0)), 1u, 1u},
                                 block_shape, stream,
                                 bf16r2_view_t {subgraph.to_vertices[nk::range(0u, columns()), nk::slice]},
                                 f32r1_view_t {to_vertex_norms_[subgraph_index, prefix, nk::slice]}, lengths, centre);
    }
    for (std::size_t subgraph_index = 0; launched && subgraph_index != gpu_subgraphs.extent(0); ++subgraph_index)
        launched = launch_kernel(&contrastive_centre_alignment_kernel_, dim3 {columns(), 1u, 1u}, block_shape, stream,
                                 gpu_subgraphs[subgraph_index].to_vertices,
                                 f32r1_view_t {to_vertex_norms_[subgraph_index, prefix, nk::slice]},
                                 f32r1_view_t {centre}, to_vertex_alignment_[subgraph_index, nk::slice]);
    u32_t const live_rows = relations.from_vertices.scored(config_.from_vertices_per_gpu);
    if (launched && live_rows != 0u)
        launched = launch_kernel(&contrastive_centre_alignment_kernel_, dim3 {live_rows, 1u, 1u}, block_shape, stream,
                                 vertices, f32r1_view_t {from_vertex_norms_[prefix, nk::slice]}, f32r1_view_t {centre},
                                 from_vertex_alignment_.span());
    if (launched) launched = zero_async(retrieval_.span(), stream);
    for (u32_t begin = 0; launched && begin < live_rows; begin += rows_per_tile_()) {
        u32_t const end = fu::min_of(begin + rows_per_tile_(), live_rows);
        contrastive_recipe_t const tile_recipe = recipe.slice_rows(begin, end);
        launched = score_(vertices, begin, end, gpu_subgraphs, tile_recipe, stream);
        if (launched)
            launched = launch_kernel(&contrastive_retrieval_kernel_, dim3 {end - begin, 1u, 1u}, block_shape, stream,
                                     f32r4_view_t {logits_[nk::all, nk::all, nk::range(0u, end - begin), nk::slice]},
                                     f32r2_span_t {retrieval_[nk::range(begin, end), nk::slice]},
                                     relations.slice_rows(begin, end), tile_recipe, f32r1_view_t {centre},
                                     f32r1_view_t {from_vertex_alignment_[nk::range(begin, end), nk::slice]},
                                     to_vertex_alignment_.view(), live_vertices_.view(), config_.to_vertices_per_gpu);
    }
    return launched;
}

expected_t contrastive_segments_t::add_forces_(bf16r2_view_t vertices, u32_t begin, u32_t end, gpu_subgraph_t subgraph,
                                               std::size_t subgraph_index, contrastive_relations_view_t relations,
                                               contrastive_recipe_t recipe, executor_stream_t& stream) noexcept {
    u32_t const prefix_count = prefixes_.size(), rows = end - begin;
    std::size_t const num_neighbors = columns(), hidden = config_.hidden;
    std::size_t const cells_per_prefix = rows * num_neighbors;
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};
    dim3 const vertex_grid {rows, 1u, 1u}, neighbor_grid {columns(), 1u, 1u};
    dim3 const block_grid {grid_size_for(prefix_count * cells_per_prefix), 1u, 1u};
    auto const tile = nk::range(0u, rows), row_range = nk::range(begin, end);
    auto const scored = nk::range(0u, columns());
    bf16r2_view_t const owned = vertices[row_range, nk::slice];
    f32r2_view_t const from_vertex_norms = from_vertex_norms_[nk::all, row_range, nk::slice];
    f32r2_view_t const to_vertex_norms = to_vertex_norms_[subgraph_index, nk::slice];
    f32r2_span_t const from_vertex_self = from_vertex_self_coefficients_[nk::all, tile, nk::slice];
    f32r3_view_t const raw_dot = raw_dot_[nk::all, subgraph_index, tile, nk::slice];
    f32r3_view_t const logit_grad = logits_[nk::all, subgraph_index, tile, nk::slice];
    f32r3_span_t const raw_dot_grad = raw_dot_grad_[nk::all, tile, nk::slice];
    f32r2_span_t const from_vertices_grad = from_vertices_grad_f32_[row_range, nk::slice];

    expected_t launched = launch_kernel(&contrastive_raw_dot_grad_kernel_, block_grid, block_shape, stream, logit_grad,
                                        from_vertex_norms, to_vertex_norms, recipe, relations, subgraph.global_offset,
                                        raw_dot_grad);
    if (launched)
        launched = launch_kernel(&contrastive_from_vertex_self_coefficients_kernel_, dim3 {rows, prefix_count, 1u},
                                 block_shape, stream, f32r3_view_t {raw_dot_grad}, raw_dot, from_vertex_self);
    if (launched && computes_column_forces_())
        launched = launch_kernel(&contrastive_to_vertex_self_coefficients_kernel_, dim3 {columns(), prefix_count, 1u},
                                 block_shape, stream, f32r3_view_t {raw_dot_grad}, raw_dot,
                                 to_vertex_self_coefficients_.span());
    if (launched && prefix_count > 1u)
        launched = launch_kernel(&contrastive_suffix_accumulate_kernel_, dim3 {grid_size_for(cells_per_prefix), 1u, 1u},
                                 block_shape, stream, raw_dot_grad);
    // Gradients per segment: G_seg lives at the suffix-accumulated plane s, and each force fills
    // its band of a full-width tile of products, which the self-folds add onto the accumulators.
    f32r2_span_t const from_products = from_vertices_grad_products_[tile, nk::slice];
    auto multiply_transposed = [&](bf16r2_view_t a, bf16r2_view_t b_transposed, f32r2_span_t c) noexcept {
        expected_t multiplied = ut::pack_transposed_bf16(b_transposed, packed_.span(), numerics_, stream);
        if (multiplied) multiplied = ut::multiply_bf16(a, packed_.view(), c, b8r1_span_t {}, numerics_, stream);
        return multiplied;
    };
    for (u32_t segment = 0; launched && segment != prefix_count; ++segment) {
        u32_t const segment_begin = prefixes_.segment_begin(segment);
        auto const band = nk::range(segment_begin, segment_begin + prefixes_.segment_width(segment));
        bf16r2_span_t const gradient =
            raw_dot_grad_bf16_[segment, tile, nk::range(std::size_t {0}, num_neighbors), nk::slice];
        launched = launch_kernel(&contrastive_cast_f32_to_bf16_kernel_, dim3 {grid_size_for(cells_per_prefix), 1u, 1u},
                                 block_shape, stream, f32r2_view_t {raw_dot_grad[segment, nk::slice]}, gradient);
        if (launched)
            launched = multiply_transposed(gradient, subgraph.to_vertices[scored, band, nk::slice],
                                           from_products[nk::all, band, nk::slice]);
        if (!launched || !computes_column_forces_()) continue;
        std::size_t const padded_rows = round_up_to_multiple(std::size_t {rows_per_tile_()}, std::size_t {8});
        bf16r2_span_t const gradient_padded {gradient_transposed_.data(), num_neighbors, padded_rows};
        bf16r2_span_t const gradient_transposed = gradient_padded[nk::all, tile, nk::slice];
        launched = transpose_bf16(gradient, gradient_transposed, stream);
        if (launched)
            launched = multiply_transposed(gradient_transposed, owned[nk::all, band, nk::slice],
                                           to_vertices_grad_products_[scored, band, nk::slice]);
    }
    if (launched)
        launched = launch_kernel(&contrastive_from_vertex_self_fold_kernel_, vertex_grid, block_shape, stream, owned,
                                 from_vertex_norms, f32r2_view_t {from_vertex_self}, f32r2_view_t {from_products},
                                 from_vertices_grad, prefixes_);
    if (!launched || !computes_column_forces_()) return launched;
    return launch_kernel(&contrastive_to_vertex_self_fold_kernel_, neighbor_grid, block_shape, stream,
                         subgraph.to_vertices, to_vertex_norms, to_vertex_self_coefficients_.view(),
                         to_vertices_grad_products_.view(), subgraph.to_vertices_grad, prefixes_);
}

expected_t contrastive_segments_t::operator()(bf16r2_view_t vertices, nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                              contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                              f32r1_span_t loss_out, bf16r2_span_t from_vertices_grad,
                                              executor_stream_t& stream, f32r1_span_t log_inverse_temperature_grad,
                                              f32r1_span_t bias_grad) noexcept {
    expected_t launched = reset_(vertices, gpu_subgraphs, relations, recipe, loss_out, from_vertices_grad, stream,
                                 log_inverse_temperature_grad, bias_grad);
    for (u32_t tile = 0; launched && tile != tiles_(relations); ++tile)
        launched = differentiate_(tile, vertices, gpu_subgraphs, relations, recipe, stream);
    if (launched)
        launched = finalize_(recipe, loss_out, from_vertices_grad, stream, log_inverse_temperature_grad, bias_grad);
    return launched;
}

expected_t contrastive_segments_t::reset_(bf16r2_view_t vertices, nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                          contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                          f32r1_span_t loss_out, bf16r2_span_t from_vertices_grad,
                                          executor_stream_t& stream, f32r1_span_t log_inverse_temperature_grad,
                                          f32r1_span_t bias_grad) noexcept {
    if (expected_t checked = check_outputs_(recipe, loss_out, log_inverse_temperature_grad, bias_grad); !checked)
        return checked;
    if (from_vertices_grad.extent(0) != config_.from_vertices_per_gpu || from_vertices_grad.extent(1) != config_.hidden)
        return expected_t::fail(status_code_t::unsupported_k,
                                "from_vertices_grad shape disagrees with the baked [{}x{}]",
                                config_.from_vertices_per_gpu, config_.hidden);
    expected_t launched = prepare_(vertices, gpu_subgraphs, relations, stream);
    if (launched) launched = pair_loss_.reset(stream);
    // Every tile adds onto the forces, and no prefix writes the channels past the last one, nor any
    // tile the PAD rows, so all of them start at zero.
    for (f32r2_tensor_arena_t* const zeroed : {&from_vertices_grad_f32_, &from_vertices_grad_products_})
        if (launched) launched = zero_async(zeroed->span(), stream);
    if (launched && computes_column_forces_()) launched = zero_async(to_vertices_grad_products_.span(), stream);
    for (std::size_t subgraph_index = 0; launched && subgraph_index != gpu_subgraphs.extent(0); ++subgraph_index)
        switch (config_.forces) {
        case contrastive_forces_t::rows_and_columns_k:
            launched = zero_async(gpu_subgraphs[subgraph_index].to_vertices_grad, stream);
            break;
        case contrastive_forces_t::whole_rows_k: {
            std::size_t const first = gpu_subgraphs[subgraph_index].global_offset;
            f32r2_view_t const shared = gpu_subgraphs[subgraph_index].row_terms;
            launched = copy_device_to_device(shared[nk::range(0u, columns()), nk::slice].flatten<1>(),
                                             row_terms_[nk::range(first, first + columns()), nk::slice].flatten<1>(),
                                             stream);
            break;
        }
        }
    return launched;
}

expected_t contrastive_segments_t::differentiate_(u32_t tile, bf16r2_view_t vertices,
                                                  nk::tensor_view<gpu_subgraph_t, 1> gpu_subgraphs,
                                                  contrastive_relations_view_t relations, contrastive_recipe_t recipe,
                                                  executor_stream_t& stream) noexcept {
    u32_t const live_rows = relations.from_vertices.scored(config_.from_vertices_per_gpu);
    u32_t const begin = tile * rows_per_tile_(), end = fu::min_of(begin + rows_per_tile_(), live_rows);
    contrastive_relations_view_t const tile_relations = relations.slice_rows(begin, end);
    contrastive_recipe_t const tile_recipe = recipe.slice_rows(begin, end);
    contrastive_other_rows_t other_rows;
    if (!computes_column_forces_()) other_rows = {relations, row_terms_.view()};
    expected_t launched = score_(vertices, begin, end, gpu_subgraphs, tile_recipe, stream);
    if (launched)
        launched = pair_loss_.differentiate(logits_[nk::all, nk::all, nk::range(0u, end - begin), nk::slice], begin,
                                            tile_relations, tile_recipe, live_vertices_.view(), other_rows, stream);
    for (std::size_t subgraph_index = 0; launched && subgraph_index != gpu_subgraphs.extent(0); ++subgraph_index)
        launched = add_forces_(vertices, begin, end, gpu_subgraphs[subgraph_index], subgraph_index, tile_relations,
                               tile_recipe, stream);
    return launched;
}

expected_t contrastive_segments_t::finalize_(contrastive_recipe_t recipe, f32r1_span_t loss_out,
                                             bf16r2_span_t from_vertices_grad, executor_stream_t& stream,
                                             f32r1_span_t log_inverse_temperature_grad,
                                             f32r1_span_t bias_grad) noexcept {
    if (expected_t folded = pair_loss_.finalize(recipe, loss_out, stream, log_inverse_temperature_grad, bias_grad);
        !folded)
        return folded;
    dim3 const block_shape {kernel_block_size_default_k, 1u, 1u};

    // Cast the owned-vertex force to BFloat16 — every vertex is owned by exactly one rank.
    if (from_vertices_grad.is_contiguous())
        return numkong_result(numerics_.cast(from_vertices_grad_f32_.data(), nk_f32_k, from_vertices_grad.data(),
                                             nk_bf16_k, from_vertices_grad_f32_.numel(), numkong_stream(stream)),
                              "vertex force narrowing");
    return launch_kernel(&contrastive_cast_f32_to_bf16_kernel_,
                         dim3 {grid_size_for(from_vertices_grad_f32_.numel()), 1u, 1u}, block_shape, stream,
                         from_vertices_grad_f32_.view(), from_vertices_grad);
}

/**
 *  @brief Fold a reduced Float32 column force into the caller's BFloat16 gradient in
 *      place: @c destination[i] = bf16(f32(destination[i]) + column[i]) — the row force
 *      already lives there.
 *
 *  __grid_size__ grid-stride over the flattened tower; no dynamic shared memory.
 */
static __global__ void contrastive_column_fold_kernel_(bf16r1_span_t destination, f32r1_view_t column_force) {
    std::size_t const scalars = destination.extent(0);
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < scalars;
         index += stride)
        destination[index] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(destination[index]), column_force[index]));
}

expected<distributed_contrastive_segments_t> distributed_contrastive_segments_t::make(
    multimem_domain_t& domain, colocated_domain_t& colocated, std::span<cuda_arena_t> arenas, cuda_executor_t& streams,
    std::span<bf16r2_view_t const> towers, std::span<bf16r2_span_t const> from_vertices_grads,
    contrastive_segments_config_t config, u32r1_view_t prefix_dims, ut::gpu_numerics_t const& numerics,
    f64_t timeout_seconds) noexcept {
    using result_t = expected<distributed_contrastive_segments_t>;
    std::size_t const gpus = arenas.size();
    std::size_t const members = domain.member_count();
    u32_t const domains = colocated.multimem_domain_count();
    if (gpus == 0 || streams.size() != gpus || domain.local_member_count() != gpus || towers.size() != gpus ||
        from_vertices_grads.size() != gpus)
        return result_t::fail(status_code_t::invalid_argument_k,
                              "every rank needs an arena, stream, tower, gradient, " //
                              "and local domain member ({} ranks, {} local members)",
                              gpus, domain.local_member_count());
    if (config.gpu_subgraphs_per_step != members * domains ||
        config.to_vertices_per_gpu != config.from_vertices_per_gpu)
        return result_t::fail(status_code_t::unsupported_k,
                              "the self-scoring world scores one subgraph per GPU " //
                              "(subgraphs={} members={} domains={} neighbors={} vertices={})",
                              config.gpu_subgraphs_per_step, members, domains, config.to_vertices_per_gpu,
                              config.from_vertices_per_gpu);

    if (config.forces == contrastive_forces_t::whole_rows_k && domains != 1u)
        return result_t::fail(status_code_t::unsupported_k,
                              "the terms of the rows are not shared between {} multimem domains yet, which need the " //
                              "column forces",
                              domains);

    distributed_contrastive_segments_t distributed;
    distributed.config_ = config;
    distributed.domain_ = &domain;
    distributed.colocated_ = &colocated;
    distributed.home_domain_index_ = domains > 1 ? colocated.topology().multimem_domain_index() : 0;
    std::size_t const subgraphs = config.gpu_subgraphs_per_step;
    std::size_t const tower_scalars = static_cast<std::size_t>(config.from_vertices_per_gpu) * config.hidden;
    if (distributed.losses_.resize(gpus) != status_code_t::success_k ||
        distributed.reduce_buffers_.resize(gpus) != status_code_t::success_k ||
        distributed.subgraph_tables_.resize(gpus) != status_code_t::success_k ||
        distributed.from_vertices_grads_.resize(gpus) != status_code_t::success_k ||
        distributed.world_scalars_.resize(gpus) != status_code_t::success_k)
        return result_t::fail(status_code_t::out_of_memory_k, "rank table allocation failed ({} ranks)", gpus);
    for (std::size_t rank = 0; rank != gpus; ++rank) distributed.from_vertices_grads_[rank] = from_vertices_grads[rank];
    // The caller's tower views are stored once: in the subgraph tables when this process holds the
    // whole world, in the staging list otherwise — never both.
    bool const whole_world = gpus == subgraphs;
    if (!whole_world) {
        if (distributed.gather_sources_.resize(gpus) != status_code_t::success_k)
            return result_t::fail(status_code_t::out_of_memory_k, "gather source table allocation failed ({} ranks)",
                                  gpus);
        for (std::size_t rank = 0; rank != gpus; ++rank) distributed.gather_sources_[rank] = towers[rank];
    }

    // Level-1 precondition: every arena readable by every device — visibility is the arenas'
    // construction-time configuration, validated here, never granted here.
    for (std::size_t rank = 0; rank != gpus; ++rank)
        for (std::size_t peer = 0; peer != gpus; ++peer)
            if (!arenas[rank].is_visible_to(static_cast<int>(peer)))
                return result_t::fail(status_code_t::invalid_argument_k,
                                      "rank {}'s arena is not visible to device {} — " //
                                      "construct it with `visible_to`",
                                      rank, peer);
    std::size_t const world_scalars = world_scalar_count_(config);
    auto [window, reserve_status] = domain.reserve(shared_scalar_count_(config) + world_scalars);
    if (!reserve_status) return result_t::fail(std::move(reserve_status));
    distributed.window_ = window;
    if (!whole_world) {
        auto [tower_window,
              reserve_tower_status] = domain.reserve(subgraphs * tower_scalars * sizeof(bf16_t) / sizeof(f32_t));
        if (!reserve_tower_status) return result_t::fail(std::move(reserve_tower_status));
        distributed.world_tower_window_ = tower_window;
    }

    // Every rank: the loss object and the cross-domain reduce member, both on its own device —
    // entered through the context the rank's stream already owns.
    for (std::size_t rank = 0; rank != gpus; ++rank) {
        [[maybe_unused]] status_t const gpu_scope = (streams.stream(rank)).bind();
        if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "context entry failed (rank={})", rank);
        auto [loss, make_loss_status] = contrastive_segments_t::make(arenas[rank], config, prefix_dims, numerics);
        if (!make_loss_status) return result_t::fail(std::move(make_loss_status));
        distributed.losses_[rank] = std::move(loss);
        if (!allocate_uninitialized(distributed.world_scalars_[rank], {world_scalars},
                                    cuda_arena_allocator<f32_t> {arenas[rank]}))
            return result_t::fail(status_code_t::out_of_memory_k, "world scalars allocation failed (rank={})", rank);
        u32_t const member = static_cast<u32_t>(domain.member_offset() + rank);
        auto [reduce_buffer, make_reduce_buffer_status] = infiniband_all_reduce<f32_t>::make(
            colocated, member, arenas[rank], domains * tower_scalars + world_scalars, streams.stream(rank),
            timeout_seconds);
        if (!make_reduce_buffer_status) return result_t::fail(std::move(make_reduce_buffer_status));
        distributed.reduce_buffers_[rank] = std::move(reduce_buffer);
    }

    // The gather member, wired only where member 0 lives, and the per-rank loss summands on
    // the lead device.
    {
        [[maybe_unused]] status_t const gpu_scope = (streams.stream(0)).bind();
        if (gpu_scope.failed()) return result_t::fail(status_code_t::device_k, "Context entry failed (rank=0)");
        auto [gather_buffer, make_status] = infiniband_all_gather<bf16_t>::make(
            colocated, 0, arenas[0], members * tower_scalars, streams.stream(0), timeout_seconds);
        if (!make_status) return result_t::fail(std::move(make_status));
        distributed.gather_buffer_ = std::move(gather_buffer);
        cuda_arena_allocator<f32_t> f32_allocator {arenas[0]};
        if (!allocate_uninitialized(distributed.loss_outs_, {gpus}, f32_allocator))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the scalar bookkeeping");
    }

    // Bake every rank's subgraph table once — all the addresses are capture-stable by contract:
    // caller towers/grads and the domain windows never move after construction.
    bf16r3_span_t const world_tower = whole_world ? bf16r3_span_t {} : distributed.world_tower_();
    for (std::size_t rank = 0; rank != gpus; ++rank) {
        st::basic_vector<gpu_subgraph_t>& table = distributed.subgraph_tables_[rank];
        if (st::failed(table.resize(subgraphs)))
            return result_t::fail(status_code_t::out_of_memory_k, "subgraph table allocation failed (rank={})", rank);
        for (std::size_t subgraph = 0; subgraph != subgraphs; ++subgraph) {
            table[subgraph].to_vertices = whole_world ? towers[subgraph]
                                                      : bf16r2_view_t {world_tower[subgraph, nk::slice]};
            table[subgraph].global_offset = subgraph * static_cast<std::size_t>(config.from_vertices_per_gpu);
            switch (config.forces) {
            case contrastive_forces_t::rows_and_columns_k:
                table[subgraph].to_vertices_grad = distributed.window_forces_(domain.member_offset() +
                                                                              rank)[subgraph, nk::slice];
                break;
            case contrastive_forces_t::whole_rows_k:
                table[subgraph].row_terms = distributed.window_row_terms_(subgraph);
                break;
            }
        }
    }
    return result_t {std::move(distributed)};
}

expected_t distributed_contrastive_segments_t::enqueue_phases_(std::span<phase_t const> phases,
                                                               std::span<gpu_segments_inputs_t const> inputs,
                                                               cuda_executor_t& streams) noexcept {
    for (phase_t const phase : phases)
        for (std::size_t rank = 0; rank != inputs.size(); ++rank) {
            executor_stream_t& stream = streams.stream(rank);
            if (stream.bind().failed())
                return expected_t::fail(status_code_t::device_k, "context entry failed ({})", rank);
            if (expected_t staged = (this->*phase)(rank, inputs[rank], stream); !staged) return staged;
            if (expected_t met = domain_->barrier(domain_->member_offset() + rank, stream); !met) return met;
        }
    return {};
}

expected_t distributed_contrastive_segments_t::operator()(std::span<gpu_segments_inputs_t const> inputs,
                                                          cuda_executor_t& streams) noexcept {
    std::size_t const gpus = losses_.size();
    if (streams.size() != gpus || inputs.size() != gpus)
        return expected_t::fail(status_code_t::invalid_argument_k, "every rank needs its inputs and stream ({} ranks)",
                                gpus);
    // A rank refused after others were staged would leave them at the barrier.
    for (gpu_segments_inputs_t const& rank_inputs : inputs) {
        if (expected_t checked = losses_[0].check(rank_inputs.relations); !checked) return checked;
        if (rank_inputs.recipe.temperature_group_count() > config_.temperature_groups)
            return expected_t::fail(status_code_t::unsupported_k, "the recipe selects {} temperature groups of {}",
                                    rank_inputs.recipe.temperature_group_count(), config_.temperature_groups);
    }
    phase_t const stage[] = {&distributed_contrastive_segments_t::stage_};
    phase_t const reduce[] = {&distributed_contrastive_segments_t::reduce_};
    expected_t queued = enqueue_phases_(stage, inputs, streams);
    if (queued) queued = differentiate_(inputs, streams);
    if (queued) queued = enqueue_phases_(reduce, inputs, streams);
    return queued;
}

expected_t distributed_contrastive_segments_t::evaluate(std::span<gpu_segments_inputs_t const> inputs,
                                                        cuda_executor_t& streams) noexcept {
    std::size_t const gpus = losses_.size();
    if (streams.size() != gpus || inputs.size() != gpus)
        return expected_t::fail(status_code_t::invalid_argument_k, "every rank needs its inputs and stream ({} ranks)",
                                gpus);
    phase_t const phases[] = {&distributed_contrastive_segments_t::stage_world_tower_,
                              &distributed_contrastive_segments_t::evaluate_};
    return enqueue_phases_(phases, inputs, streams);
}

bf16r2_view_t distributed_contrastive_segments_t::own_tower_(std::size_t rank) const noexcept {
    return world_tower_window_.scalars != 0 ? gather_sources_[rank] : subgraph_tables_[rank][rank].to_vertices;
}

expected_t distributed_contrastive_segments_t::stage_world_tower_(std::size_t rank, gpu_segments_inputs_t const&,
                                                                  executor_stream_t& stream) noexcept {
    // A whole world is read in place from the peers' towers, once the barrier lands every forward.
    if (world_tower_window_.scalars == 0) return {};
    // Overwrites member 0's window, whose last readers passed the last barrier of the call before.
    std::size_t const member = domain_->member_offset() + rank;
    std::size_t const world_gpu = home_domain_index_ * domain_->member_count() + member;
    bf16r3_span_t const world_tower = world_tower_();
    expected_t staged = copy_device_to_device(gather_sources_[rank].flatten<1>(),
                                              world_tower[world_gpu, nk::slice].flatten<1>(), stream);
    if (staged && world_domains() > 1u) staged = domain_->barrier(member, stream);
    if (staged && member == 0 && world_domains() > 1u) staged = gather_world_tower_(stream);
    return staged;
}

expected_t distributed_contrastive_segments_t::evaluate_(std::size_t rank, gpu_segments_inputs_t const& inputs,
                                                         executor_stream_t& stream) noexcept {
    return losses_[rank].evaluate(own_tower_(rank), std::span<gpu_subgraph_t const> {subgraph_tables_[rank]},
                                  inputs.relations, inputs.recipe, stream);
}

expected_t distributed_contrastive_segments_t::stage_(std::size_t rank, gpu_segments_inputs_t const& inputs,
                                                      executor_stream_t& stream) noexcept {
    if (config_.forces == contrastive_forces_t::whole_rows_k)
        if (expected_t shared = losses_[rank].write_row_terms(
                inputs.relations, inputs.recipe, window_row_terms_(domain_->member_offset() + rank), stream);
            !shared)
            return shared;
    return stage_world_tower_(rank, inputs, stream);
}

expected_t distributed_contrastive_segments_t::differentiate_(std::span<gpu_segments_inputs_t const> inputs,
                                                              cuda_executor_t& streams) noexcept {
    std::size_t const ranks = inputs.size(), groups = config_.temperature_groups, gradients = 2u * groups;
    u32_t most_tiles = 0;
    for (std::size_t rank = 0; rank != ranks; ++rank) {
        executor_stream_t& stream = streams.stream(rank);
        if (stream.bind().failed()) return expected_t::fail(status_code_t::device_k, "context entry failed ({})", rank);
        // The window's tail holds a rank's log-β, bias and loss summands, which one reduce sums
        // across the whole world.
        f32r1_span_t const tail = window_tail_(domain_->member_offset() + rank);
        if (expected_t started = losses_[rank].reset_(
                own_tower_(rank), std::span<gpu_subgraph_t const> {subgraph_tables_[rank]}, inputs[rank].relations,
                inputs[rank].recipe, tail[nk::range(gradients, gradients + 1), nk::slice], from_vertices_grads_[rank],
                stream, tail[nk::range(0, groups), nk::slice], tail[nk::range(groups, gradients), nk::slice]);
            !started)
            return started;
        most_tiles = fu::max_of(most_tiles, losses_[rank].tiles_(inputs[rank].relations));
    }
    // Tile by tile in turn: a rank's whole loop fills its stream and holds the host until it
    // drains, so its peers would start only then, and it would wait for them at the next barrier.
    for (u32_t tile = 0; tile != most_tiles; ++tile)
        for (std::size_t rank = 0; rank != ranks; ++rank) {
            if (tile >= losses_[rank].tiles_(inputs[rank].relations)) continue;
            executor_stream_t& stream = streams.stream(rank);
            if (stream.bind().failed())
                return expected_t::fail(status_code_t::device_k, "context entry failed ({})", rank);
            if (expected_t scored = losses_[rank].differentiate_(
                    tile, own_tower_(rank), std::span<gpu_subgraph_t const> {subgraph_tables_[rank]},
                    inputs[rank].relations, inputs[rank].recipe, stream);
                !scored)
                return scored;
        }
    for (std::size_t rank = 0; rank != ranks; ++rank) {
        executor_stream_t& stream = streams.stream(rank);
        if (stream.bind().failed()) return expected_t::fail(status_code_t::device_k, "context entry failed ({})", rank);
        f32r1_span_t const tail = window_tail_(domain_->member_offset() + rank);
        f32r1_span_t const window_loss = tail[nk::range(gradients, gradients + 1), nk::slice];
        expected_t ended = losses_[rank].finalize_(inputs[rank].recipe, window_loss, from_vertices_grads_[rank], stream,
                                                   tail[nk::range(0, groups), nk::slice],
                                                   tail[nk::range(groups, gradients), nk::slice]);
        if (ended) ended = copy_device_to_device(window_loss, loss_outs_[nk::range(rank, rank + 1), nk::slice], stream);
        if (!ended) return ended;
    }
    // Only now the barriers, so a rank refused above leaves no peer waiting at one alone.
    for (std::size_t rank = 0; rank != ranks; ++rank) {
        executor_stream_t& stream = streams.stream(rank);
        if (stream.bind().failed()) return expected_t::fail(status_code_t::device_k, "context entry failed ({})", rank);
        if (expected_t met = domain_->barrier(domain_->member_offset() + rank, stream); !met) return met;
    }
    return {};
}

expected_t distributed_contrastive_segments_t::reduce_(std::size_t rank, gpu_segments_inputs_t const&,
                                                       executor_stream_t& stream) noexcept {
    std::size_t const member = domain_->member_offset() + rank;
    std::size_t const tail_offset = window_.offset + shared_scalar_count_(config_);
    if (config_.forces == contrastive_forces_t::whole_rows_k)
        return domain_->reduce_scatter(member, world_scalars_[rank].span(), tail_offset, stream);
    // Level-1 reduce: in one domain, in place into this rank's own window shard (shards are
    // disjoint across ranks); across domains, into the rank's reduce member — one switch-reduced
    // window per domain, its own global shard in each — then the level-2 recursive-doubling sum.
    std::size_t const tower_scalars = static_cast<std::size_t>(config_.from_vertices_per_gpu) * config_.hidden;
    f32r1_view_t column_force {};
    expected_t reduced {};
    if (world_domains() == 1u) {
        f32r3_span_t const forces = window_forces_(member);
        f32r1_span_t const own_shard = forces[member, nk::range(0u, losses_[rank].columns()), nk::slice].flatten<1>();
        reduced = domain_->reduce_scatter(member, own_shard, window_.offset + member * tower_scalars, stream);
        if (reduced) reduced = domain_->reduce_scatter(member, world_scalars_[rank].span(), tail_offset, stream);
        column_force = f32r1_view_t {own_shard};
    }
    else reduced = reduce_world_columns_(rank, stream, column_force);
    // Vertices past the scored columns took no force, so no reduce of one domain moves them.
    std::size_t const scored_scalars = std::size_t {losses_[rank].columns()} * config_.hidden;
    bf16r1_span_t const grad_flat = from_vertices_grads_[rank].flatten<1>();
    if (reduced)
        reduced = launch_kernel(&contrastive_column_fold_kernel_, dim3 {grid_size_for(scored_scalars), 1u, 1u},
                                dim3 {kernel_block_size_default_k, 1u, 1u}, stream,
                                grad_flat[nk::range(0, scored_scalars), nk::slice], column_force);
    return reduced;
}

expected_t distributed_contrastive_segments_t::gather_world_tower_(executor_stream_t& stream) noexcept {
    bf16r1_span_t const own_block = gather_buffer_.own_block();
    bf16r1_span_t const world_tower = world_tower_().flatten<1>();
    bf16r2_span_t const world_tower_rows = world_tower.reshape<2>({std::size_t {world_domains()}, own_block.extent(0)});
    expected_t staged = copy_device_to_device(world_tower_rows[home_domain_index_, nk::slice], own_block, stream);
    if (staged) staged = gather_buffer_(stream);
    if (staged) staged = copy_device_to_device(gather_buffer_.payload(), world_tower, stream);
    return staged;
}

expected_t distributed_contrastive_segments_t::reduce_world_columns_(std::size_t rank, executor_stream_t& stream,
                                                                     f32r1_view_t& column_force) noexcept {
    std::size_t const members = domain_->member_count();
    std::size_t const member = domain_->member_offset() + rank;
    std::size_t const tower_scalars = static_cast<std::size_t>(config_.from_vertices_per_gpu) * config_.hidden;
    f32r1_span_t const shard = reduce_buffers_[rank].payload();
    std::size_t const world_columns = world_domains() * tower_scalars;
    f32r2_span_t const shard_rows = shard[nk::range(0, world_columns), nk::slice].reshape<2>(
        {std::size_t {world_domains()}, tower_scalars});
    for (u32_t domain = 0; domain != world_domains(); ++domain) {
        std::size_t const grid_offset = window_.offset +
                                        (static_cast<std::size_t>(domain) * members + member) * tower_scalars;
        if (expected_t reduced = domain_->reduce_scatter(member, shard_rows[domain, nk::slice], grid_offset, stream);
            !reduced)
            return reduced;
    }
    std::size_t const force_scalars = static_cast<std::size_t>(config_.gpu_subgraphs_per_step) * tower_scalars;
    f32r1_span_t const scalars_shard =
        shard[nk::range(world_columns, world_columns + world_scalar_count_(config_)), nk::slice];
    if (expected_t reduced = domain_->reduce_scatter(member, scalars_shard, window_.offset + force_scalars, stream);
        !reduced)
        return reduced;
    if (expected_t summed = reduce_buffers_[rank](stream); !summed) return summed;
    if (expected_t copied = copy_device_to_device(scalars_shard, world_scalars_[rank].span(), stream); !copied)
        return copied;
    column_force = shard_rows[home_domain_index_, nk::slice];
    return {};
}
