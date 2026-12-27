/**
 *  @file src/encoder_specializations.hpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The one place encoder variants are enumerated: the towers a class spells its variant
 *      with, the static bodies each variant's verb table points at, and the class tables a class
 *      unit instantiates once for all block precisions.
 *
 *  Only class units include it. A host class picks its kits from NumKong's mask for the class, and
 *  a device class from its generation's mask. A class whose kits match its parent's answers no
 *  table, so the ladder falls to the parent.
 */
#pragma once

#include <cstddef> // `std::size_t` — a refusal note's length

#include <array>       // `std::array` — a refusal note
#include <string_view> // `std::string_view` — a refusal note's parts
#include <type_traits> // `std::is_same_v`

#include "uform/encoder/ram_tower.hpp"  // `ram_tower`
#include "uform/encoder/vram_tower.hpp" // `vram_tower`

#include "encoder_kits.hpp"   // `products_kit_of`, `vram_products_kit_of` and the other picks
#include "encoder_punned.hpp" // `encoder_verbs`, `encoder_class_tables`, `entries_kit_of`

namespace unum::uform {

#pragma region Residencies

/** The products, attention and element-wise kits @p class_ runs in @p precision_ , on a host: the
 *  BFloat16 products and attention its entries, pool and heads take, and the block precision's. */
template <vendored_residency_t residency_, auto class_, encoder::a_block_precision precision_>
struct class_kits {
    using products_t = products_kit_of<nk_bf16_t, class_>;
    using attention_t = attention_kit_of<nk_bf16_t, class_>;
    using block_products_t = products_kit_of<typename precision_::scalar_t, class_>;
    using block_attention_t = attention_kit_of<typename precision_::scalar_t, class_>;
    using elementwise_t = elementwise_kit_of<class_>;
};

/** The same kits on a device, picked under the GPU class's mask. */
template <vendored_residency_t residency_, auto class_, encoder::a_block_precision precision_>
    requires(residency_ != vendored_residency_t::ram_k)
struct class_kits<residency_, class_, precision_> {
    using products_t = vram_products_kit_of<nk_bf16_t, class_>;
    using attention_t = vram_attention_kit_of<nk_bf16_t, class_>;
    using block_products_t = vram_products_kit_of<typename precision_::scalar_t, class_>;
    using block_attention_t = vram_attention_kit_of<typename precision_::scalar_t, class_>;
    using elementwise_t = vram_elementwise_kit_of<class_>;
};

/** The five kits of one class, @ref encoder::uncompiled_kit_t where the class has no rung. */
template <typename kits_type_>
concept a_class_kits = requires {
    typename kits_type_::products_t;
    typename kits_type_::attention_t;
    typename kits_type_::block_products_t;
    typename kits_type_::block_attention_t;
    typename kits_type_::elementwise_t;
};

/** The host tower one CPU class runs in @p precision_ , over its @ref class_kits and its own
 *  atomic reference. */
template <encoder::a_block_precision precision_, cpu_class_t cpu_class_,
          a_class_kits kits_type_ = class_kits<vendored_residency_t::ram_k, cpu_class_, precision_>>
using ram_tower_of =
    encoder::ram_tower<typename kits_type_::products_t, typename kits_type_::attention_t,
                       typename kits_type_::block_products_t, typename kits_type_::block_attention_t,
                       typename kits_type_::elementwise_t, atomic_ref_for_cpu_class<cpu_class_>::template type>;

/** The device tower one GPU class runs in @p precision_ , over its @ref class_kits . Its load
 *  stages through the element-wise kit of the build's CPU floor, so a monoversioned build links
 *  no other host kit. */
template <encoder::a_block_precision precision_, vendored_residency_t residency_, gpu_class_t gpu_class_,
          a_class_kits kits_type_ = class_kits<residency_, gpu_class_, precision_>>
using vram_tower_of = encoder::vram_tower<typename kits_type_::products_t, typename kits_type_::attention_t,
                                          typename kits_type_::block_products_t, typename kits_type_::block_attention_t,
                                          typename kits_type_::elementwise_t, entries_kit_of<residency_>,
                                          elementwise_kit_of<cpu_ladder_floor_k>>;

/** The nearest ancestor of host class @p cpu_class the build compiled, or @c unknown_k where it
 *  compiled none, as a monoversioned build's one class. */
consteval cpu_class_t compiled_parent_of(cpu_class_t cpu_class) noexcept {
    for (cpu_class_t parent = parent_class_of(cpu_class); parent != cpu_class_t::serial_k;
         parent = parent_class_of(parent))
        if (cpu_class_compiled(parent)) return parent;
    return cpu_class_compiled(cpu_class_t::serial_k) ? cpu_class_t::serial_k : cpu_class_t::unknown_k;
}

/** Whether any kit of @p kits_type_ differs from the one of @p parent_type_ . */
template <a_class_kits kits_type_, a_class_kits parent_type_>
consteval bool kits_differ() noexcept {
    return !std::is_same_v<typename kits_type_::products_t, typename parent_type_::products_t> ||
           !std::is_same_v<typename kits_type_::attention_t, typename parent_type_::attention_t> ||
           !std::is_same_v<typename kits_type_::block_products_t, typename parent_type_::block_products_t> ||
           !std::is_same_v<typename kits_type_::block_attention_t, typename parent_type_::block_attention_t> ||
           !std::is_same_v<typename kits_type_::elementwise_t, typename parent_type_::elementwise_t>;
}

/** The nearest ancestor of GPU class @p gpu_class the build compiled, or @c unknown_k where it
 *  compiled none, as for the oldest class of a vendor. */
consteval gpu_class_t compiled_parent_of(gpu_class_t gpu_class) noexcept {
    for (gpu_class_t parent = parent_class_of(gpu_class); parent != gpu_class_t::unknown_k;
         parent = parent_class_of(parent))
        if (gpu_class_compiled(parent)) return parent;
    return gpu_class_t::unknown_k;
}

/** Whether host class @p cpu_class starts its ladder in this build: the serial floor, or a class
 *  without a compiled ancestor, like a monoversioned build's one class. */
consteval bool starts_its_ladder(cpu_class_t cpu_class) noexcept {
    return cpu_class == cpu_class_t::serial_k || compiled_parent_of(cpu_class) == cpu_class_t::unknown_k;
}

/** Whether GPU class @p gpu_class starts its ladder in this build, with no compiled ancestor. */
consteval bool starts_its_ladder(gpu_class_t gpu_class) noexcept {
    return compiled_parent_of(gpu_class) == gpu_class_t::unknown_k;
}

/** Whether a class picks kits in @p precision_ its nearest compiled ancestor does not, as every
 *  class starting its ladder does. */
template <vendored_residency_t residency_, auto class_, encoder::a_block_precision precision_>
consteval bool variant_advances() noexcept {
    if constexpr (starts_its_ladder(class_)) return true;
    else
        return kits_differ<class_kits<residency_, class_, precision_>,
                           class_kits<residency_, compiled_parent_of(class_), precision_>>();
}

/** Whether every kit of class @p class_ in @p precision_ is a rung the build compiled; a hardware
 *  class with no rung for a scalar picks @ref encoder::uncompiled_kit_t , never the serial kits,
 *  and refuses the precision. */
template <vendored_residency_t residency_, auto class_, encoder::a_block_precision precision_>
consteval bool class_runs() noexcept {
    using kits_t = class_kits<residency_, class_, precision_>;
    return !std::is_same_v<typename kits_t::products_t, encoder::uncompiled_kit_t> &&
           !std::is_same_v<typename kits_t::attention_t, encoder::uncompiled_kit_t> &&
           !std::is_same_v<typename kits_t::block_products_t, encoder::uncompiled_kit_t> &&
           !std::is_same_v<typename kits_t::block_attention_t, encoder::uncompiled_kit_t> &&
           !std::is_same_v<typename kits_t::elementwise_t, encoder::uncompiled_kit_t>;
}

/** The spelling a refusal note names a class by. */
constexpr char const* class_name(cpu_class_t cpu_class) noexcept {
    return cpu_class_name(static_cast<uform_cpu_class_t>(cpu_class));
}
constexpr char const* class_name(gpu_class_t gpu_class) noexcept {
    return gpu_class_name(static_cast<uform_gpu_class_t>(gpu_class));
}

/** The parts of the note a load answers when class @p class_ has no kits for @p precision_ . */
template <auto class_, encoder::a_block_precision precision_>
inline constexpr std::string_view refusal_parts[] = {"The ", class_name(class_), " class has no kernels for ",
                                                     scalar_name(quantization_of<precision_>), " blocks"};

/** The length of @ref refusal_parts joined. */
template <auto class_, encoder::a_block_precision precision_>
consteval std::size_t refusal_length() noexcept {
    std::size_t length = 0;
    for (std::string_view const part : refusal_parts<class_, precision_>) length += part.size();
    return length;
}

/** The note @ref refusal_parts join to, with its terminator. */
template <auto class_, encoder::a_block_precision precision_>
consteval std::array<char, refusal_length<class_, precision_>() + 1> joined_refusal() noexcept {
    std::array<char, refusal_length<class_, precision_>() + 1> note {};
    std::size_t length = 0;
    for (std::string_view const part : refusal_parts<class_, precision_>)
        for (char const letter : part) note[length++] = letter;
    return note;
}

/** The note itself, joined once at compile time, as the C outcome keeps only static messages. */
template <auto class_, encoder::a_block_precision precision_>
inline constexpr std::array<char, refusal_length<class_, precision_>() + 1> refusal_note =
    joined_refusal<class_, precision_>();

/** Whether a host class runs and advances past its nearest compiled ancestor in any block
 *  precision. */
template <cpu_class_t cpu_class_>
consteval bool host_class_advances() noexcept {
    bool advances = false;
    encoder::block_precisions<>::for_each([&]<encoder::a_block_precision precision_>() noexcept {
        advances = advances || (class_runs<vendored_residency_t::ram_k, cpu_class_, precision_>() &&
                                variant_advances<vendored_residency_t::ram_k, cpu_class_, precision_>());
    });
    return advances;
}

#pragma endregion Residencies

#pragma region Bodies

/** The verbs of one host tower type, every one a static member of a template over that type, so no
 *  body compiled in one class unit merges into another's. */
template <typename tower_type_>
    requires encoder::a_tower_steps<typename tower_type_::template steps<fu::pool_t>>
struct ram_bodies {
    static util::expected<void*> create(util::checkpoint_to_load_t const& checkpoint,
                                        encoder::geometry_t const& geometry,
                                        encoder::ram_placement_t placement) noexcept {
        auto [tower, status] = tower_type_::make(checkpoint, geometry, std::move(placement));
        if (!status) return util::expected<void*>::fail(std::move(status));
        util::allocated_pointer<tower_type_, st::default_allocator_t> handle = util::allocate_unique<tower_type_>(
            st::default_allocator_t {}, std::move(tower));
        if (!handle) return util::expected<void*>::fail(util::status_code_t::out_of_memory_k, "No room for the tower");
        return util::expected<void*> {handle.release()};
    }

    static void destroy(void* tower) noexcept {
        util::allocated_pointer<tower_type_, st::default_allocator_t> {static_cast<tower_type_*>(tower)}.reset();
    }

    static util::expected<std::size_t> scratch_bytes(void const* tower, std::size_t tokens, std::size_t segments,
                                                     fu::pool_t& pool) noexcept {
        return static_cast<tower_type_ const*>(tower)->scratch_bytes(tokens, segments, pool.threads_count());
    }

    static util::expected_t encode(void const* tower, encoder::multimodal_batch_view_t batch,
                                   encoder::outputs_t outputs, util::bytes_span_t scratch, fu::pool_t& pool) noexcept {
        return static_cast<tower_type_ const*>(tower)->encode(batch, outputs, scratch, pool);
    }
};

/** The verbs of one device tower type, packing in memory its vendor's entries kit allocates on the
 *  stream they are handed, and returning once the packs landed. */
template <typename tower_type_>
    requires encoder::a_tower_steps<typename tower_type_::steps_t>
struct vram_bodies {
    using entries_kit_t = typename tower_type_::steps_t::entries_kit_t;
    using stream_t = typename entries_kit_t::stream_t;

    static util::expected<void*> create(util::checkpoint_to_load_t const& checkpoint,
                                        encoder::geometry_t const& geometry, stream_t& stream) noexcept {
        nk_allocator_t const policy = entries_kit_t::policy(stream);
        if (!policy.allocate)
            return util::expected<void*>::fail(util::status_code_t::device_k,
                                               "Tower memory setup failed: no device allocator");
        auto [tower, status] = tower_type_::make(checkpoint, geometry, policy, stream);
        if (!status) return util::expected<void*>::fail(std::move(status));
        util::allocated_pointer<tower_type_, st::default_allocator_t> handle = util::allocate_unique<tower_type_>(
            st::default_allocator_t {}, std::move(tower));
        if (!handle) return util::expected<void*>::fail(util::status_code_t::out_of_memory_k, "No room for the tower");
        return util::expected<void*> {handle.release()};
    }

    static void destroy(void* tower) noexcept {
        util::allocated_pointer<tower_type_, st::default_allocator_t> {static_cast<tower_type_*>(tower)}.reset();
    }

    static util::expected<std::size_t> scratch_bytes(void const* tower, std::size_t tokens, std::size_t segments,
                                                     stream_t&) noexcept {
        return static_cast<tower_type_ const*>(tower)->scratch_bytes(tokens, segments);
    }

    static util::expected_t encode(void const* tower, encoder::multimodal_batch_view_t batch,
                                   encoder::outputs_t outputs, util::bytes_span_t scratch, stream_t& stream) noexcept {
        return static_cast<tower_type_ const*>(tower)->encode(batch, outputs, scratch, stream);
    }
};

template <vendored_residency_t residency_, auto class_>
util::expected<encoder_verbs<residency_> const*> encoder_class_tables<residency_, class_>::find(
    uform_scalar_t quantization) noexcept {
    encoder_verbs<residency_> const* picked = nullptr;
    util::status_t status {};
    encoder::block_precisions<>::for_each([&]<encoder::a_block_precision precision_>() noexcept {
        if (quantization != quantization_of<precision_>) return;
        if constexpr (!encoder_dtype_compiled(quantization_of<precision_>)) return;
        else if constexpr (!class_runs<residency_, class_, precision_>())
            status = {util::status_code_t::unsupported_k, refusal_note<class_, precision_>.data()};
        else if constexpr (!variant_advances<residency_, class_, precision_>()) return;
        else if constexpr (residency_ == vendored_residency_t::ram_k) {
            using bodies_t = ram_bodies<ram_tower_of<precision_, class_>>;
            static constexpr encoder_verbs<residency_> verbs_k {
                .cpu_class = class_,
                .gpu_class = gpu_class_t::unknown_k,
                .create = &bodies_t::create,
                .destroy = &bodies_t::destroy,
                .scratch_bytes = &bodies_t::scratch_bytes,
                .encode = &bodies_t::encode,
            };
            picked = &verbs_k;
        }
        else {
            using bodies_t = vram_bodies<vram_tower_of<precision_, residency_, class_>>;
            static constexpr encoder_verbs<residency_> verbs_k {
                .cpu_class = cpu_class_t::unknown_k,
                .gpu_class = class_,
                .create = &bodies_t::create,
                .destroy = &bodies_t::destroy,
                .scratch_bytes = &bodies_t::scratch_bytes,
                .encode = &bodies_t::encode,
            };
            picked = &verbs_k;
        }
    });
    return {std::move(picked), status};
}

/** Returns @p word as soon as it differs from @p seen , reading it through the atomic reference of
 *  @p cpu_class_ and waiting between reads through its waiter. */
template <cpu_class_t cpu_class_, util::an_enumeration value_type_>
value_type_ wait_while_holds(value_type_ const& word, value_type_ seen) noexcept {
    typename atomic_ref_for_cpu_class<cpu_class_>::template type<value_type_ const> const watched {word};
    value_type_ read = watched.load(std::memory_order_acquire);
    for (; read == seen; read = watched.load(std::memory_order_acquire))
        waiter_of<cpu_class_> {}(&word, seen, std::size_t {0}, fu::wait_capped_k);
    return read;
}

template <cpu_class_t cpu_class_>
host_verbs_t const* host_class_tables<cpu_class_>::find() noexcept {
    constexpr cpu_class_t parent_k = parent_class_of(cpu_class_);
    static_assert(host_class_advances<cpu_class_>() || !std::is_same_v<waiter_of<cpu_class_>, waiter_of<parent_k>> ||
                      !std::is_same_v<typename atomic_ref_for_cpu_class<cpu_class_>::template type<util::u64_t>,
                                      typename atomic_ref_for_cpu_class<parent_k>::template type<util::u64_t>>,
                  "A compiled class no longer advances past the one below");
    static constexpr host_verbs_t verbs_k {
        [](uform_outcome_t const* outcome) noexcept {
            return wait_while_holds<cpu_class_>(outcome->status, uform_status_deferred_k);
        },
        [](call_claim_t const* claim) noexcept { wait_while_holds<cpu_class_>(*claim, call_claim_t::held_k); },
    };
    return &verbs_k;
}

#pragma endregion Bodies

} // namespace unum::uform
