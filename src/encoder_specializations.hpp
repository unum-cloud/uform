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

#include "uform/encoder/ram_kits.hpp"   // `products_ladder`, `attention_ladder`, `elementwise_ladder`
#include "uform/encoder/ram_tower.hpp"  // `ram_tower`
#include "uform/encoder/vram_kits.hpp"  // `vram_*_ladder`
#include "uform/encoder/vram_tower.hpp" // `vram_tower`

#include "encoder_punned.hpp" // `encoder_verbs`, `encoder_class_tables`, `entries_kit_of`

namespace unum::uform {

#pragma region Residencies

/** The host tower one CPU class runs in @p precision_ : the BFloat16 products and attention its
 *  entries, pool and heads take, the block precision's, and the element-wise kit, each the pick
 *  of its own ladder under the mask of @p kits_class_ , and the atomic reference of
 *  @p atomics_class_ . */
template <typename precision_, cpu_class_t kits_class_, cpu_class_t atomics_class_ = kits_class_>
using ram_tower_of = encoder::ram_tower<
    typename encoder::products_ladder<nk_bf16_t, numkong_capabilities_of(kits_class_)>::kit_t,
    typename encoder::attention_ladder<nk_bf16_t, numkong_capabilities_of(kits_class_)>::kit_t,
    typename encoder::products_ladder<typename precision_::scalar_t, numkong_capabilities_of(kits_class_)>::kit_t,
    typename encoder::attention_ladder<typename precision_::scalar_t, numkong_capabilities_of(kits_class_)>::kit_t,
    typename encoder::elementwise_ladder<numkong_capabilities_of(kits_class_)>::kit_t,
    atomic_ref_for_cpu_class<atomics_class_>::template type>;

/** The device tower one GPU class runs in @p precision_ , its kits picked as the host tower's are.
 *  Its load stages through the element-wise kit of the build's CPU floor, so a monoversioned build
 *  links no other host kit. */
template <typename precision_, vendored_residency_t residency_, gpu_class_t gpu_class_>
using vram_tower_of = encoder::vram_tower<
    typename encoder::vram_products_ladder<nk_bf16_t, numkong_capabilities_of(gpu_class_)>::kit_t,
    typename encoder::vram_attention_ladder<nk_bf16_t, numkong_capabilities_of(gpu_class_)>::kit_t,
    typename encoder::vram_products_ladder<typename precision_::scalar_t, numkong_capabilities_of(gpu_class_)>::kit_t,
    typename encoder::vram_attention_ladder<typename precision_::scalar_t, numkong_capabilities_of(gpu_class_)>::kit_t,
    typename encoder::vram_elementwise_ladder<numkong_capabilities_of(gpu_class_)>::kit_t, entries_kit_of<residency_>,
    typename encoder::elementwise_ladder<numkong_capabilities_of(cpu_ladder_floor_k)>::kit_t>;

/** The nearest ancestor of host class @p cpu_class the build compiled, or @c unknown_k where it
 *  compiled none, as a monoversioned build's one class. */
consteval cpu_class_t compiled_parent_of(cpu_class_t cpu_class) noexcept {
    for (cpu_class_t parent = parent_class_of(cpu_class); parent != cpu_class_t::serial_k;
         parent = parent_class_of(parent))
        if (cpu_class_compiled(parent)) return parent;
    return cpu_class_compiled(cpu_class_t::serial_k) ? cpu_class_t::serial_k : cpu_class_t::unknown_k;
}

/** Whether a class picks kits in @p precision_ its nearest compiled ancestor does not; the serial
 *  floor always does, and so does a class without a compiled ancestor, like the oldest GPU class or
 *  a monoversioned build's one class. A host class takes its own atomic reference on both sides, as
 *  each names it through an alias template of its own. */
template <vendored_residency_t residency_, auto class_, typename precision_>
consteval bool class_advances() noexcept {
    if constexpr (residency_ == vendored_residency_t::ram_k) {
        constexpr cpu_class_t parent_k = compiled_parent_of(class_);
        return class_ == cpu_class_t::serial_k || parent_k == cpu_class_t::unknown_k ||
               !std::is_same_v<ram_tower_of<precision_, class_>, ram_tower_of<precision_, parent_k, class_>>;
    }
    else if constexpr (!gpu_class_compiled(parent_class_of(class_))) return true;
    else
        return !std::is_same_v<vram_tower_of<precision_, residency_, class_>,
                               vram_tower_of<precision_, residency_, parent_class_of(class_)>>;
}

/** Whether every products and attention kit of host class @p class_ 's tower in @p precision_ is a
 *  rung the build compiled; a hardware class with no rung for a scalar picks
 *  @ref encoder::missing_kit_t , never the serial kits, and refuses the precision.
 *  A device class without a kernel refuses through the kernel's status instead. */
template <vendored_residency_t residency_, auto class_, typename precision_>
consteval bool class_runs() noexcept {
    if constexpr (residency_ != vendored_residency_t::ram_k) return true;
    else {
        constexpr nk_capability_t capabilities = numkong_capabilities_of(class_);
        using scalar_t = typename precision_::scalar_t;
        return encoder::products_ladder<nk_bf16_t, capabilities>::kit_t::compiled_k &&
               encoder::attention_ladder<nk_bf16_t, capabilities>::kit_t::compiled_k &&
               encoder::products_ladder<scalar_t, capabilities>::kit_t::compiled_k &&
               encoder::attention_ladder<scalar_t, capabilities>::kit_t::compiled_k;
    }
}

/** The parts of the note a load answers when host class @p class_ has no kits for
 *  @p precision_ . */
template <cpu_class_t class_, typename precision_>
inline constexpr std::string_view refusal_parts[] = {"The ", cpu_class_name(static_cast<uform_cpu_class_t>(class_)),
                                                     " class has no kernels for ",
                                                     scalar_name(quantization_of<precision_>), " blocks"};

/** The length of @ref refusal_parts joined. */
template <cpu_class_t class_, typename precision_>
consteval std::size_t refusal_length() noexcept {
    std::size_t length = 0;
    for (std::string_view const part : refusal_parts<class_, precision_>) length += part.size();
    return length;
}

/** The note @ref refusal_parts join to, with its terminator. */
template <cpu_class_t class_, typename precision_>
consteval std::array<char, refusal_length<class_, precision_>() + 1> joined_refusal() noexcept {
    std::array<char, refusal_length<class_, precision_>() + 1> note {};
    std::size_t length = 0;
    for (std::string_view const part : refusal_parts<class_, precision_>)
        for (char const letter : part) note[length++] = letter;
    return note;
}

/** The note itself, joined once at compile time, as the C outcome keeps only static messages. */
template <auto class_, typename precision_>
inline constexpr std::array<char, refusal_length<class_, precision_>() + 1> refusal_note =
    joined_refusal<class_, precision_>();

/** Whether a host class runs and advances past its nearest compiled ancestor in any block
 *  precision. */
template <cpu_class_t cpu_class_>
consteval bool host_class_advances() noexcept {
    bool advances = false;
    encoder::block_precisions<>::for_each([&]<typename precision_>() noexcept {
        advances = advances || (class_runs<vendored_residency_t::ram_k, cpu_class_, precision_>() &&
                                class_advances<vendored_residency_t::ram_k, cpu_class_, precision_>());
    });
    return advances;
}

#pragma endregion Residencies

#pragma region Bodies

/** The verbs of one host tower type, every one a static member of a template over that type, so no
 *  body compiled in one class unit merges into another's. */
template <typename tower_type_>
struct ram_bodies {
    static util::expected<void*> create(util::checkpoint_to_load_t const& checkpoint,
                                        encoder::geometry_t const& geometry, fu::pool_t&) noexcept {
        auto [tower, status] = tower_type_::make(checkpoint, geometry);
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
    encoder::block_precisions<>::for_each([&]<typename precision_>() noexcept {
        if (quantization != quantization_of<precision_>) return;
        if constexpr (!encoder_dtype_compiled(quantization_of<precision_>)) return;
        else if constexpr (!class_runs<residency_, class_, precision_>())
            status = {util::status_code_t::unsupported_k, refusal_note<class_, precision_>.data()};
        else if constexpr (!class_advances<residency_, class_, precision_>()) return;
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
template <cpu_class_t cpu_class_, typename value_type_>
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
