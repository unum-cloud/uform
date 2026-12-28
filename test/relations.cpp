/**
 *  @file test/relations.cpp
 *  @author Ash Vardanian
 *  @date October 19, 2026
 *  @brief Conformance test of the world relations: every process of a simulated mesh builds its
 *      GPUs' clique relations over the global vertex axis, and every slice must equal the
 *      single-process construction of the whole world. Host-only, no GPU.
 *
 *  One case per mesh, @c {1,1,1} , @c {2,8,16} and @c {4,8,16} , each over keyed cliques with PAD
 *  rows: a process numbers its vertices from its first GPU, so a partner's ID lands on the GPU
 *  that holds it, inside the world axis the loss reads, and the attract graph stays symmetric.
 *  More cases pin the role rules of one clique, the edge capacity those rules derive, and how
 *  identities relate segments across cliques.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "uform/train/contrastive_relations.cuh" // `relate_roles`, `contrastive_edges`
#include "uform/utilities/mesh.hpp"              // `mesh_shape_t`, `mesh_topology_t`, `make_mesh_shape`

#include "harness.hpp"

using namespace unum::uform::train;
using namespace unum::uform::utilities;
using namespace unum::uform::test;

/** Segments per GPU, and the most GPUs a simulated world spans. */
static constexpr u32_t segments_k = 12u, max_world_gpus_k = 16u;

/** The cap of attract edges one GPU's cliques name: a segment in a clique of three attracts two. */
static constexpr u32_t max_edges_k = 2u * segments_k;

/** The host-only edge owner the cases build into. */
using host_edges_t = contrastive_edges<nk::aligned_allocator<b8_t>>;

/** One GPU's attract rows by global vertex ID. */
struct gpu_relations_t {
    u32_t offsets[segments_k + 1] = {};
    u32_t ids[max_edges_k] = {};
    u32_t edges = 0;
};

/** The world's keyed mixed columns: runs of one to three segments per clique, some segments PAD,
 *  and an unclaimed PAD tail tagged with no clique. */
struct world_columns_t {
    u32_t cliques[max_world_gpus_k][segments_k] = {};
    u32_t lengths[max_world_gpus_k][segments_k] = {};
};

[[nodiscard]] static u64_t mix_(u64_t seed, u64_t value) noexcept {
    u64_t mixed = seed ^ (value * 0x9e3779b97f4a7c15ull);
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ull;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebull;
    return mixed ^ (mixed >> 31);
}

static void fill_world_(world_columns_t& world, u32_t world_gpus, u64_t seed) noexcept {
    for (u32_t gpu = 0; gpu != world_gpus; ++gpu) {
        u32_t segment = 0, clique = 0;
        u32_t const tail = segments_k - static_cast<u32_t>(mix_(seed, gpu) % 3u);
        while (segment != tail) {
            u32_t const run = 1u + static_cast<u32_t>(mix_(seed, gpu * 1000u + segment) % 3u);
            for (u32_t member = 0; member != run && segment != tail; ++member, ++segment) {
                world.cliques[gpu][segment] = clique;
                world.lengths[gpu][segment] = mix_(seed, gpu * 7919u + segment) % 5u == 0u ? 0u : 3u;
            }
            ++clique;
        }
        for (; segment != segments_k; ++segment) {
            world.cliques[gpu][segment] = ~0u;
            world.lengths[gpu][segment] = 0u;
        }
    }
}

/** Build the relations of every GPU @p topology drives into @p relations , indexed by world GPU:
 *  every clique's first segment anchors it and the rest are its positive targets. */
[[nodiscard]] static bool relate_process_(mesh_topology_t const& topology, world_columns_t const& world,
                                          gpu_relations_t* relations) noexcept {
    auto [edges, status] = host_edges_t::make(segments_k, max_edges_k);
    if (!status) return false;
    for (u32_t member = 0; member != topology.shape.gpus_per_host_domain; ++member) {
        u32_t const gpu = topology.first_gpu_index() + member;
        segment_role_t roles[segments_k];
        for (u32_t segment = 0; segment != segments_k; ++segment)
            roles[segment] = segment != 0 && world.cliques[gpu][segment - 1] == world.cliques[gpu][segment]
                                 ? segment_role_t::positive_target_k
                                 : segment_role_t::positive_anchor_k;
        expected_t related = relate_roles(u32r1_view_t {world.cliques[gpu], segments_k}, {roles, segments_k},
                                          u32r1_view_t {world.lengths[gpu], segments_k}, {}, gpu * segments_k, edges);
        if (!related || edges.repel().ids.extent(0) != 0 || edges.ignore().ids.extent(0) != 0) return false;
        contrastive_edges_view_t const attract = edges.attract();
        gpu_relations_t& into = relations[gpu];
        into.edges = static_cast<u32_t>(attract.ids.extent(0));
        for (u32_t row = 0; row != segments_k + 1; ++row) into.offsets[row] = attract.offsets[row];
        for (u32_t edge = 0; edge != into.edges; ++edge) into.ids[edge] = attract.ids[edge];
    }
    return true;
}

/** Every process of the @p host , @p multimem , @p colocated mesh against the whole world. */
static void test_slices_match_world(u32_t host, u32_t multimem, u32_t colocated) {
    auto [shape, status] = make_mesh_shape(host, multimem, colocated);
    if (!expect_true(status, "mesh shape: {}", status.description_)) return;
    world_columns_t world;
    fill_world_(world, colocated, test_run.settings.seed);

    mesh_topology_t whole;
    whole.shape = mesh_shape_t {colocated, colocated, colocated};
    gpu_relations_t global[max_world_gpus_k], sliced[max_world_gpus_k];
    expect_true(relate_process_(whole, world, global), "the single-process world should relate");
    for (u32_t process = 0; process != shape.host_domain_count(); ++process) {
        mesh_topology_t topology;
        topology.shape = shape;
        topology.host_domain_index = process;
        expect_true(relate_process_(topology, world, sliced), "process {} should relate", process);
    }

    u32_t const world_vertices = colocated * segments_k;
    for (u32_t gpu = 0; gpu != colocated; ++gpu) {
        gpu_relations_t const &expected_rows = global[gpu], &rows = sliced[gpu];
        bool same = rows.edges == expected_rows.edges;
        for (u32_t row = 0; row != segments_k + 1 && same; ++row)
            same = rows.offsets[row] == expected_rows.offsets[row];
        for (u32_t edge = 0; edge != rows.edges && same; ++edge) same = rows.ids[edge] == expected_rows.ids[edge];
        expect_true(same, "GPU {}'s slice should equal the world construction", gpu);
        for (u32_t row = 0; row != segments_k; ++row)
            for (u32_t edge = rows.offsets[row]; edge != rows.offsets[row + 1]; ++edge) {
                u32_t const partner = rows.ids[edge];
                expect_true(partner < world_vertices && partner / segments_k == gpu,
                            "GPU {} row {} names vertex {}, off its own GPU's run of the {}-vertex world", gpu, row,
                            partner, world_vertices);
                bool mirrored = false;
                gpu_relations_t const& back = sliced[partner / segments_k];
                u32_t const partner_row = partner % segments_k;
                for (u32_t back_edge = back.offsets[partner_row]; back_edge != back.offsets[partner_row + 1];
                     ++back_edge)
                    mirrored = mirrored || back.ids[back_edge] == gpu * segments_k + row;
                expect_true(mirrored, "vertex {} attracts {} but not back", gpu * segments_k + row, partner);
                expect_true(world.lengths[gpu][row] != 0u && world.lengths[partner / segments_k][partner_row] != 0u,
                            "PAD vertex {} or {} has an edge", gpu * segments_k + row, partner);
            }
    }
}

/** The run of @p row in @p set as one comparable list of global IDs and weights. */
[[nodiscard]] static bool row_is_(contrastive_edges_view_t set, u32_t row, std::initializer_list<u32_t> ids,
                                  std::initializer_list<f32_t> weights) noexcept {
    u32_t const begin = set.offsets[row], end = set.offsets[row + 1];
    if (end - begin != ids.size()) return false;
    u32_t const* const expected_ids = ids.begin();
    f32_t const* const expected_weights = weights.begin();
    for (u32_t index = 0; index != ids.size(); ++index) {
        if (set.ids[begin + index] != expected_ids[index]) return false;
        if (weights.size() != 0 && set.weights[begin + index] != expected_weights[index]) return false;
    }
    return true;
}

/** One clique of an anchor, two positive targets and two weighted negative ones, then a PAD and a
 *  singleton, from vertex 100: the anchor and positive targets attract each other, the anchor and
 *  each negative target repel each other at the negative's weight, every other pair inside the
 *  clique is ignored, and no vertex ever names itself. */
static void test_clique_roles() {
    constexpr u32_t segments = 7, base = 100;
    using role_t = segment_role_t;
    u32_t const cliques[segments] = {0, 0, 0, 0, 0, 1, 2};
    u32_t const lengths[segments] = {4, 3, 2, 5, 1, 0, 6};
    role_t const roles[segments] = {role_t::positive_anchor_k, role_t::positive_target_k, role_t::positive_target_k,
                                    role_t::negative_target_k, role_t::negative_target_k, role_t::positive_anchor_k,
                                    role_t::positive_anchor_k};
    f32_t const weights[segments] = {1.0f, 1.0f, 1.0f, 2.0f, 0.5f, 1.0f, 1.0f};
    auto [edges, status] = host_edges_t::make(segments, 16);
    if (!expect_true(status, "edges: {}", status.description_)) return;
    expected_t related = relate_roles(u32r1_view_t {cliques, segments}, {roles, segments},
                                      u32r1_view_t {lengths, segments}, f32r1_view_t {weights, segments}, base, edges);
    if (!expect_true(related, "relate: {}", related.description_)) return;
    contrastive_edges_view_t const attract = edges.attract(), repel = edges.repel(), ignore = edges.ignore();
    expect_true(row_is_(attract, 0, {101, 102}, {1, 1}) && row_is_(repel, 0, {103, 104}, {2.0f, 0.5f}) &&
                    row_is_(ignore, 0, {}, {}),
                "the anchor attracts its positive targets and repels the negative ones at their weights");
    expect_true(
        row_is_(attract, 1, {100, 102}, {1, 1}) && row_is_(repel, 1, {}, {}) && row_is_(ignore, 1, {103, 104}, {}),
        "a positive target attracts the anchor and the other one and ignores the negative targets");
    expect_true(
        row_is_(attract, 3, {}, {}) && row_is_(repel, 3, {100}, {2.0f}) && row_is_(ignore, 3, {101, 102, 104}, {}),
        "a negative target repels the anchor at its own weight and ignores the rest of its clique");
    bool const inert = row_is_(attract, 5, {}, {}) && row_is_(repel, 5, {}, {}) && row_is_(ignore, 5, {}, {}) &&
                       row_is_(attract, 6, {}, {}) && row_is_(repel, 6, {}, {}) && row_is_(ignore, 6, {}, {});
    expect_true(inert, "a PAD vertex and a singleton clique name no edge");
}

/** Three cliques from vertex 100: a target of either truth, three captions and a negative one
 *  across the bands, then a clique whose positive target is PAD, so its captions keep unit weights
 *  and name no edge to it, and a clique of two positive targets and two captions, which all
 *  attract at one. */
static void test_caption_cliques() {
    constexpr u32_t segments = 15, base = 100;
    using role_t = segment_role_t;
    u32_t const cliques[segments] = {0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2};
    u32_t const lengths[segments] = {8, 8, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3};
    role_t const roles[segments] = {role_t::positive_target_k, role_t::negative_target_k, role_t::positive_target_k,
                                    role_t::positive_anchor_k, role_t::positive_anchor_k, role_t::positive_anchor_k,
                                    role_t::negative_anchor_k, role_t::positive_anchor_k, role_t::positive_anchor_k,
                                    role_t::negative_anchor_k, role_t::positive_anchor_k, role_t::positive_target_k,
                                    role_t::positive_target_k, role_t::positive_anchor_k, role_t::positive_anchor_k};
    f32_t const weights[segments] = {1, 3, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1};
    auto [edges, status] = host_edges_t::make(segments, relation_edges_capacity(segments, 6));
    if (!expect_true(status, "edges: {}", status.description_)) return;
    expected_t related = relate_roles(u32r1_view_t {cliques, segments}, {roles, segments},
                                      u32r1_view_t {lengths, segments}, f32r1_view_t {weights, segments}, base, edges);
    if (!expect_true(related, "relate: {}", related.description_)) return;
    contrastive_edges_view_t const attract = edges.attract(), repel = edges.repel(), ignore = edges.ignore();
    expect_true(row_is_(attract, 0, {103, 104, 105}, {1, 1, 1}) && row_is_(repel, 0, {106}, {2}) &&
                    row_is_(ignore, 0, {101}, {}),
                "a positive target attracts every caption at one and repels the negative one at its weight");
    expect_true(row_is_(attract, 1, {}, {}) && row_is_(repel, 1, {103, 104, 105}, {3, 3, 3}) &&
                    row_is_(ignore, 1, {100, 106}, {}),
                "a negative target repels every caption and ignores the negative one");
    expect_true(row_is_(attract, 3, {100, 104, 105}, {1.5f, 0.75f, 0.75f}) && row_is_(repel, 3, {101}, {3}) &&
                    row_is_(ignore, 3, {106}, {}),
                "a caption of three keeps half its total of three on the positive target");
    expect_true(
        row_is_(attract, 6, {}, {}) && row_is_(repel, 6, {100}, {2}) && row_is_(ignore, 6, {101, 103, 104, 105}, {}),
        "a negative caption repels the positive target alone");
    expect_true(row_is_(attract, 2, {}, {}) && row_is_(repel, 2, {}, {}) && row_is_(ignore, 2, {}, {}) &&
                    row_is_(attract, 7, {108, 110}, {1, 1}) && row_is_(repel, 7, {}, {}) &&
                    row_is_(ignore, 7, {109}, {}) && row_is_(repel, 9, {}, {}) &&
                    row_is_(ignore, 9, {107, 108, 110}, {}),
                "a PAD target takes no edge and splits none of its captions' weights");
    expect_true(row_is_(attract, 11, {112, 113, 114}, {1, 1, 1}) && row_is_(attract, 12, {111, 113, 114}, {1, 1, 1}) &&
                    row_is_(attract, 13, {111, 112, 114}, {1, 1, 1}) &&
                    row_is_(attract, 14, {111, 112, 113}, {1, 1, 1}),
                "two positive targets and two captions all attract at one");
}

/** The mixer's order: two pairs' media lead, their captions follow by offset, one clique's inside
 *  the other's, then PAD, from vertex 100. Each caption still attracts its own pair's media and its
 *  sibling, in ascending vertex order, and a live segment of no clique is refused. */
static void test_scattered_cliques() {
    constexpr u32_t segments = 6, base = 100;
    using role_t = segment_role_t;
    u32_t const cliques[segments] = {0, 1, 0, 1, 0, 7};
    u32_t const lengths[segments] = {2048, 2048, 12, 9, 4, 0};
    role_t const roles[segments] = {role_t::positive_target_k, role_t::positive_target_k, role_t::positive_anchor_k,
                                    role_t::positive_anchor_k, role_t::positive_anchor_k, role_t::positive_anchor_k};
    auto [edges, status] = host_edges_t::make(segments, 8);
    if (!expect_true(status, "edges: {}", status.description_)) return;
    expected_t related = relate_roles(u32r1_view_t {cliques, segments}, {roles, segments},
                                      u32r1_view_t {lengths, segments}, {}, base, edges);
    if (!expect_true(related, "relate: {}", related.description_)) return;
    contrastive_edges_view_t const attract = edges.attract();
    expect_true(row_is_(attract, 0, {102, 104}, {1, 1}) && row_is_(attract, 1, {103}, {1}) &&
                    row_is_(attract, 2, {100, 104}, {1, 1}) && row_is_(attract, 3, {101}, {1}) &&
                    row_is_(attract, 4, {100, 102}, {1, 1}) && row_is_(attract, 5, {}, {}),
                "a clique whose segments stand apart relates whole, and PAD names nothing");
    u32_t const live[segments] = {2048, 2048, 12, 9, 4, 1};
    expect_true(!relate_roles(u32r1_view_t {cliques, segments}, {roles, segments}, u32r1_view_t {live, segments}, {},
                              base, edges),
                "a live segment past the cliques is refused");
}

/** The derived capacity is exact: four cliques of an anchor and two positive targets
 *  fill the attract set of @ref relation_edges_capacity to the last edge, and one edge
 *  less is refused loudly. */
static void test_clique_capacity() {
    constexpr u32_t segments = 12, clique_segments = 3;
    using role_t = segment_role_t;
    u32_t cliques[segments], lengths[segments];
    role_t roles[segments];
    for (u32_t segment = 0; segment != segments; ++segment) {
        cliques[segment] = segment / clique_segments, lengths[segment] = 2;
        roles[segment] = segment % clique_segments == 0 ? role_t::positive_anchor_k : role_t::positive_target_k;
    }
    u32_t const capacity = relation_edges_capacity(segments, clique_segments);
    auto [exact, make_exact_status] = host_edges_t::make(segments, capacity);
    auto [short_by_one, make_short_by_one_status] = host_edges_t::make(segments, capacity - 1u);
    if (!expect_true(make_exact_status && make_short_by_one_status, "edges: {}", make_exact_status.description_))
        return;
    expected_t related = relate_roles(u32r1_view_t {cliques, segments}, {roles, segments},
                                      u32r1_view_t {lengths, segments}, {}, 0, exact);
    expect_true(related && exact.attract().ids.extent(0) == capacity,
                "cliques of three fill the derived {} attract edges exactly", capacity);
    expect_true(!relate_roles(u32r1_view_t {cliques, segments}, {roles, segments}, u32r1_view_t {lengths, segments}, {},
                              0, short_by_one),
                "one edge short of the derived capacity is refused");
}

/** Identities relate two segments of different cliques by what each belongs to: one item attracts,
 *  one source or one content is ignored, a label that names no entry is no one's negative, and two
 *  entries that share nothing repel. */
static void test_identity_relations() {
    using relation_t = segment_relation_t;
    constexpr uuid128_t image {{0x0BAD'CAFE, 7}}, other_image {{0x0FED'CBA8, 7}};
    constexpr uuid128_t album {{0x0DEC'0DE0, 7}}, other_album {{0x0ACE'0FF0, 7}};
    constexpr u64_t caption = 0x1234'5677, other_caption = 0x89AB'CDEF;
    constexpr segment_identity_t picture {.item = image, .source = album, .content = caption};
    constexpr segment_identity_t captioned {.item = image, .source = album, .content = caption};
    constexpr segment_identity_t recaptioned {.item = image, .source = album, .content = other_caption};
    constexpr segment_identity_t other {.item = other_image, .source = other_album, .content = other_caption};
    constexpr segment_identity_t negative {.source = album, .content = 0x7654'3210}, label {.content = caption};
    expect_true(relate_identities(captioned, recaptioned) == relation_t::attract_k &&
                    relate_identities(picture, recaptioned) == relation_t::attract_k,
                "one picture under two captions attracts");
    expect_true(relate_identities(recaptioned, other) == relation_t::ignore_k,
                "one caption of two pictures is ignored against itself");
    expect_true(relate_identities(picture, other) == relation_t::unrelated_k &&
                    relate_identities(other, picture) == relation_t::unrelated_k,
                "a caption still repels a picture that holds it as a later caption alone");
    expect_true(relate_identities(picture, {.item = other_image, .source = other_album, .content = caption}) ==
                    relation_t::ignore_k,
                "a caption ignores another picture whose first caption it equals");
    expect_true(relate_identities(negative, picture) == relation_t::ignore_k &&
                    relate_identities(negative, other) == relation_t::unrelated_k,
                "a negative caption ignores its own picture and repels every other");
    expect_true(relate_identities(label, other) == relation_t::ignore_k &&
                    relate_identities(other, label) == relation_t::ignore_k &&
                    relate_identities(label, {.content = other_caption}) == relation_t::ignore_k,
                "a label ignores every entry and every label, whichever side it is on");

    constexpr segment_identity_t section {.item = image, .source = album}, next {.item = other_image, .source = album};
    expect_true(relate_identities(section, next) == relation_t::ignore_k &&
                    relate_identities({.source = album}, next) == relation_t::ignore_k,
                "two sections of one article are ignored, one of them listed as a negative too");
    constexpr uuid128_t far_bit {{image.words[0] ^ 1ull << 40, image.words[1]}};
    constexpr uuid128_t far_word {{image.words[0], image.words[1] ^ 1ull << 40}};
    expect_true(
        relate_identities({.item = image}, {.item = far_bit}) == relation_t::unrelated_k &&
            relate_identities({.item = image}, {.item = far_word}) == relation_t::unrelated_k &&
            relate_identities({.item = image, .content = caption},
                              {.item = other_image, .content = caption ^ 1ull << 40}) == relation_t::unrelated_k,
        "names that differ only above bit 32 are not one");
}

int main(int argc, char** argv) {
    start_test_run(argc, argv);
    run_test_case("test_slices_match_world(1, 1, 1)", test_slices_match_world, 1u, 1u, 1u);
    run_test_case("test_slices_match_world(2, 8, 16)", test_slices_match_world, 2u, 8u, 16u);
    run_test_case("test_slices_match_world(4, 8, 16)", test_slices_match_world, 4u, 8u, 16u);
    run_test_case("test_clique_roles", test_clique_roles);
    run_test_case("test_caption_cliques", test_caption_cliques);
    run_test_case("test_scattered_cliques", test_scattered_cliques);
    run_test_case("test_clique_capacity", test_clique_capacity);
    run_test_case("test_identity_relations", test_identity_relations);
    return finish_test_run();
}
