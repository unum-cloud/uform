/**
 *  @file src/encoder_punned.hpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The verbs one encoder variant compiles in its class unit, as function pointers over its
 *      tower passed as @c void*, and the ladder walks that pick a variant at load.
 *
 *  Only @c encoder_specializations.hpp , which the class units alone include, defines the tables a
 *  class answers; the dispatch unit sees their declarations and asks only the classes the build
 *  compiled, so no body compiled for a class reaches a caller of another.
 */
#pragma once

#include <span>        // `std::span` — the scratch a call writes, owned by its caller
#include <type_traits> // `std::conditional_t`
#include <utility>     // `std::move`

#include "uform/encoder/vram_kits.hpp" // `vram_nvidia_entries_kit_t`, `vram_amd_entries_kit_t`, `vram_apple_entries_kit_t`

#include "lib.hpp" // `vendored_residency_t`, `cpu_class_t`, `gpu_class_t`, the ladders

namespace unum::uform {

/**
 *  @brief The verbs one encoder variant compiles in its class unit, over its tower passed as
 *      @c void* , which only these entries cast back to its type.
 *
 *  A host tower's @c create packs on the calling thread where its placement names; a device tower's
 *  queues its packs on the stream and returns once they landed, whether it succeeded or failed.
 */
template <vendored_residency_t residency_>
struct encoder_verbs {
    using executor_t = typename vendored_residency_executor<residency_>::type;

    /** What a tower packs into: a host one's placement, or the stream of a device. */
    using placement_t =
        std::conditional_t<residency_ == vendored_residency_t::ram_k, encoder::ram_placement_t, executor_t>;

    /** The CPU class a host variant's kits compile for; @c unknown_k on a device. */
    cpu_class_t cpu_class;

    /** The GPU class a device variant's kits compile for; unknown on the host. */
    gpu_class_t gpu_class;

    util::expected<void*> (*create)(util::checkpoint_to_load_t const& checkpoint, encoder::geometry_t const& geometry,
                                    placement_t placement) noexcept;
    void (*destroy)(void* tower) noexcept;
    util::expected<std::size_t> (*scratch_bytes)(void const* tower, std::size_t tokens, std::size_t segments,
                                                 executor_t executor) noexcept;
    util::expected_t (*encode)(void const* tower, encoder::multimodal_batch_view_t batch, encoder::outputs_t outputs,
                               util::bytes_span_t scratch, executor_t executor) noexcept;
};

/** The variants one class unit compiles. A precision left out of the build or shared with the
 *  parent answers null. A class missing a kit refuses the precision with its own note. */
template <vendored_residency_t residency_, auto class_>
struct encoder_class_tables {
    static util::expected<encoder_verbs<residency_> const*> find(uform_scalar_t quantization) noexcept;
};

/** The vendor's capability group a device residency runs on. */
constexpr nk_capability_t vendor_of(vendored_residency_t residency) noexcept {
    switch (residency) {
    case vendored_residency_t::vram_amd_k: return nk_cap_rocm_k;
    case vendored_residency_t::vram_apple_k: return nk_cap_metal_k;
    default: return nk_cap_cuda_k;
    }
}

/** The entries kit of a device residency's vendor: the steps and copies every class of the vendor
 *  shares, declared in every build and defined only in one compiling the vendor, so a caller first
 *  asks @ref gpu_vendor_compiled . */
template <vendored_residency_t residency_>
struct vendored_entries;
template <>
struct vendored_entries<vendored_residency_t::vram_nvidia_k> {
    using type = encoder::vram_nvidia_entries_kit_t;
};
template <>
struct vendored_entries<vendored_residency_t::vram_amd_k> {
    using type = encoder::vram_amd_entries_kit_t;
};
template <>
struct vendored_entries<vendored_residency_t::vram_apple_k> {
    using type = encoder::vram_apple_entries_kit_t;
};

template <vendored_residency_t residency_>
using entries_kit_of = typename vendored_entries<residency_>::type;

/** The vendor executor whose streams the device verbs of @p residency_ queue on. */
template <vendored_residency_t residency_>
using executor_of = typename entries_kit_of<residency_>::executor_t;

/** The newest class under @p ceiling that runs @p quantization . Duplicate kits pass the walk
 *  to the parent. Missing kits end it with a refusal. */
template <cpu_class_t... classes_>
util::expected<encoder_verbs<vendored_residency_t::ram_k> const*> pick_cpu_variant(cpu_ladder<classes_...>,
                                                                                   uform_scalar_t quantization,
                                                                                   cpu_ceiling_t ceiling) noexcept {
    encoder_verbs<vendored_residency_t::ram_k> const* picked = nullptr;
    util::status_t status {};
    auto rung = [&]<cpu_class_t class_>() noexcept {
        if constexpr (cpu_class_compiled(class_))
            if (!picked && status.succeeded() && cpu_rung_fits(class_, ceiling)) {
                using tables_t = encoder_class_tables<vendored_residency_t::ram_k, class_>;
                auto [verbs, rung_status] = tables_t::find(quantization);
                picked = verbs;
                status = rung_status;
            }
    };
    (rung.template operator()<classes_>(), ...);
    return {std::move(picked), status};
}

/** No variant in a build without the residency's vendor. */
template <vendored_residency_t residency_, gpu_class_t... classes_>
util::expected<encoder_verbs<residency_> const*> pick_gpu_variant(gpu_ladder<classes_...>, uform_scalar_t,
                                                                  uform_gpu_class_t, nk_capability_t) noexcept {
    return nullptr;
}

/** The newest class under @p ceiling that runs @p quantization on @p device_capabilities . */
template <vendored_residency_t residency_, gpu_class_t... classes_>
    requires(gpu_vendor_compiled(vendor_of(residency_)))
util::expected<encoder_verbs<residency_> const*> pick_gpu_variant(gpu_ladder<classes_...>, uform_scalar_t quantization,
                                                                  uform_gpu_class_t ceiling,
                                                                  nk_capability_t device_capabilities) noexcept {
    if (!(device_capabilities & vendor_of(residency_))) return nullptr;
    encoder_verbs<residency_> const* picked = nullptr;
    util::status_t status {};
    nk_capability_t const capped = ceiling == uform_gpu_class_unknown_k
                                       ? device_capabilities
                                       : numkong_capabilities_of(static_cast<gpu_class_t>(ceiling));
    nk_capability_t const usable = device_capabilities & capped;
    auto rung = [&]<gpu_class_t class_>() noexcept {
        constexpr nk_capability_t wanted = numkong_capabilities_of(class_);
        if constexpr (gpu_class_compiled(class_))
            if (!picked && status.succeeded() && (usable & wanted) == wanted) {
                using tables_t = encoder_class_tables<residency_, class_>;
                auto [verbs, rung_status] = tables_t::find(quantization);
                picked = verbs;
                status = rung_status;
            }
    };
    (rung.template operator()<classes_>(), ...);
    return {std::move(picked), status};
}

/** Calls @p visitor with the VRAM residency and the class ladder of the vendor
 *  @p device_capabilities names, so the C verbs never name a vendor. */
template <typename visitor_type_>
bool visit_vram_residency(nk_capability_t device_capabilities, visitor_type_&& visitor) noexcept {
    if (device_capabilities & nk_cap_rocm_k)
        return visitor.template operator()<vendored_residency_t::vram_amd_k, amd_ladder_t>();
    if (device_capabilities & nk_cap_metal_k)
        return visitor.template operator()<vendored_residency_t::vram_apple_k, apple_ladder_t>();
    return visitor.template operator()<vendored_residency_t::vram_nvidia_k, nvidia_ladder_t>();
}

} // namespace unum::uform
