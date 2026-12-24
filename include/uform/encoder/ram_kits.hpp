/**
 *  @file include/uform/encoder/ram_kits.hpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The CPU kits the encoder tower runs on: NumKong's packed products, its packed
 *      attention and its element-wise steps, one kit per capability that changes any of them,
 *      and a ladder per family picking the highest kit a capability mask runs.
 *
 *  A kit names NumKong's per-capability kernels directly, never a @c _best dispatcher, so the class
 *  unit that instantiates a tower compiles its calls once, for its class. A products or attention
 *  kit holds one dtype's kernels of one capability, named @c <dtype>_<capability>_*_kit_t , with
 *  @c capability_k that capability's bit; a capability without a dtype's kernels has no kit for it,
 *  so that dtype's ladder falls to an older rung. Only the serial class's mask reaches the serial
 *  kits; a hardware class with no rung for a dtype picks @ref uncompiled_kit_t and refuses that
 *  dtype's blocks. An element-wise kit takes the kernels its capability lacks from its lineage, and
 *  its @c capability_k is the union of every bit it calls, so a ladder admits it only on a mask
 *  holding them all. A kit this build's NumKong did not compile keeps its name as an alias of
 *  @ref uncompiled_kit_t , so every ladder stays one list.
 *
 *  Where a whole ISA family lacks an element-wise kernel, its kits compose the operation from the
 *  family's own kernels, as @c mrope rotates without @c rope_bf16 , or, with nothing to compose
 *  from, reuse the serial kit's row, the only place a @c _serial kernel is named. Where it lacks
 *  BFloat16 attention, @ref composed_bf16_attention builds one over the family's dot products.
 *
 *  The host entries close the file as @c inline @c static function templates over the element-wise
 *  kit: each works one row or one segment in Float32 through the kit's casts, reductions and
 *  rotations, and every class unit compiles its own copy under its own flags, so the linker never
 *  hands one class the copy another compiled.
 */
#pragma once

#include <cmath>   // `std::fmax` — the E4M3 scale floor; `std::sqrt`, `std::exp`, `std::exp2` — the composed steps
#include <cstring> // `std::memcpy` — byte rows, angle rows and the composed attention's pack

#include <bit>     // `std::bit_cast` — the composed attention's BFloat16 rounding and widening
#include <limits>  // `std::numeric_limits` — the composed softmax's floor
#include <numbers> // `std::numbers::log2e_v`, `std::numbers::ln2_v` — the composed softmax's base

#include <type_traits> // `std::is_same_v`

#include <numkong/attention.h>    // `nk_attention_pack_*`, `nk_attention_packed_*`, `nk_attention_rope_bf16_*`
#include <numkong/cast.h>         // `nk_cast_*`
#include <numkong/dot.h>          // `nk_dot_f32_*` — the composed norms' sums of squares
#include <numkong/dots.h>         // `nk_dots_pack_*`, `nk_dots_packed_*`
#include <numkong/each.h>         // `nk_each_sum_f32_*`, `nk_each_scale_f32_*`, `nk_each_rmsnorm_bf16_*`, ...
#include <numkong/reduce.h>       // `nk_reduce_minmax_f32_*`
#include <numkong/trigonometry.h> // `nk_trig_sin_f32_*`, `nk_trig_cos_f32_*`

#include "uform/encoder/entries.hpp"           // `segment_layout_t`, `rope_grids_t`, `e4m3_range_k`
#include "uform/encoder/product_epilogues.hpp" // `rescale` — the fused products' E4M3 scales
#include "uform/utilities/ram_device.hpp"      // `fu::dispatched_status`, the pools the integer entries split across

namespace unum::uform::encoder {

/** Whether an element-wise kit has NumKong's rotation; @c mrope composes one without it. */
template <typename elementwise_kit_type_>
concept a_rope_rotating_kit = requires { elementwise_kit_type_::rope_bf16; };

#pragma region Products

/** The BFloat16 packed products every CPU runs. */
struct bf16_serial_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_serial;
    static constexpr auto pack = nk_dots_pack_bf16_serial;
    static constexpr auto multiply = nk_dots_packed_bf16_serial;
};

/** The E4M3 packed products every CPU runs. */
struct e4m3_serial_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_serial;
    static constexpr auto pack = nk_dots_pack_e4m3_serial;
    static constexpr auto multiply = nk_dots_packed_e4m3_serial;
};

#if NUMKONG_TARGET_HASWELL
struct bf16_haswell_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_haswell;
    static constexpr auto pack = nk_dots_pack_bf16_haswell;
    static constexpr auto multiply = nk_dots_packed_bf16_haswell;
};
#else
using bf16_haswell_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_HASWELL
struct e4m3_haswell_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_haswell;
    static constexpr auto pack = nk_dots_pack_e4m3_haswell;
    static constexpr auto multiply = nk_dots_packed_e4m3_haswell;
};
#else
using e4m3_haswell_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
struct bf16_skylake_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_skylake;
    static constexpr auto pack = nk_dots_pack_bf16_skylake;
    static constexpr auto multiply = nk_dots_packed_bf16_skylake;
};
#else
using bf16_skylake_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_SKYLAKE
struct e4m3_skylake_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_skylake;
    static constexpr auto pack = nk_dots_pack_e4m3_skylake;
    static constexpr auto multiply = nk_dots_packed_e4m3_skylake;
};
#else
using e4m3_skylake_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_GENOA
struct bf16_genoa_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_genoa;
    static constexpr auto pack = nk_dots_pack_bf16_genoa;
    static constexpr auto multiply = nk_dots_packed_bf16_genoa;
};
#else
using bf16_genoa_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_GENOA
struct e4m3_genoa_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_genoa;
    static constexpr auto pack = nk_dots_pack_e4m3_genoa;
    static constexpr auto multiply = nk_dots_packed_e4m3_genoa;
};
#else
using e4m3_genoa_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_SAPPHIREAMX
struct bf16_sapphireamx_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_sapphireamx;
    static constexpr auto pack = nk_dots_pack_bf16_sapphireamx;
    static constexpr auto multiply = nk_dots_packed_bf16_sapphireamx;
};
#else
using bf16_sapphireamx_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SAPPHIREAMX

#if NUMKONG_TARGET_SAPPHIREAMX
struct e4m3_sapphireamx_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_sapphireamx;
    static constexpr auto pack = nk_dots_pack_e4m3_sapphireamx;
    static constexpr auto multiply = nk_dots_packed_e4m3_sapphireamx;
};
#else
using e4m3_sapphireamx_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SAPPHIREAMX

#if NUMKONG_TARGET_DIAMOND

/** Diamond Rapids' FP8 products, its BFloat16 ones Sapphire Rapids' tiles. */
struct e4m3_diamond_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_diamond_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_diamond;
    static constexpr auto pack = nk_dots_pack_e4m3_diamond;
    static constexpr auto multiply = nk_dots_packed_e4m3_diamond;
};
#else
using e4m3_diamond_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_NEON

/** The NEON floor's BFloat16 products, as NumKong's FP8 products start at FHM. */
struct bf16_neon_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_neon;
    static constexpr auto pack = nk_dots_pack_bf16_neon;
    static constexpr auto multiply = nk_dots_packed_bf16_neon;
};
#else
using bf16_neon_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONBFDOT

/** Armv8.6's BFloat16 dot products. */
struct bf16_neonbfdot_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonbfdot_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_neonbfdot;
    static constexpr auto pack = nk_dots_pack_bf16_neonbfdot;
    static constexpr auto multiply = nk_dots_packed_bf16_neonbfdot;
};
#else
using bf16_neonbfdot_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONFHM

/** The FP8 products that widen through the FP16 fused multiplies. */
struct e4m3_neonfhm_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_neonfhm;
    static constexpr auto pack = nk_dots_pack_e4m3_neonfhm;
    static constexpr auto multiply = nk_dots_packed_e4m3_neonfhm;
};
#else
using e4m3_neonfhm_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONFP8

/** Vera's native FP8 dot products. */
struct e4m3_neonfp8_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_neonfp8;
    static constexpr auto pack = nk_dots_pack_e4m3_neonfp8;
    static constexpr auto multiply = nk_dots_packed_e4m3_neonfp8;
};
#else
using e4m3_neonfp8_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_SME
struct bf16_sme_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_sme;
    static constexpr auto pack = nk_dots_pack_bf16_sme;
    static constexpr auto multiply = nk_dots_packed_bf16_sme;
};
#else
using bf16_sme_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SME

#if NUMKONG_TARGET_SME
struct e4m3_sme_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_sme;
    static constexpr auto pack = nk_dots_pack_e4m3_sme;
    static constexpr auto multiply = nk_dots_packed_e4m3_sme;
};
#else
using e4m3_sme_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SME

#if NUMKONG_TARGET_RVV
struct bf16_rvv_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_rvv;
    static constexpr auto pack = nk_dots_pack_bf16_rvv;
    static constexpr auto multiply = nk_dots_packed_bf16_rvv;
};
#else
using bf16_rvv_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_RVV
struct e4m3_rvv_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_rvv;
    static constexpr auto pack = nk_dots_pack_e4m3_rvv;
    static constexpr auto multiply = nk_dots_packed_e4m3_rvv;
};
#else
using e4m3_rvv_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_LOONGSONASX
struct bf16_loongsonasx_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_loongsonasx;
    static constexpr auto pack = nk_dots_pack_bf16_loongsonasx;
    static constexpr auto multiply = nk_dots_packed_bf16_loongsonasx;
};
#else
using bf16_loongsonasx_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_LOONGSONASX

#if NUMKONG_TARGET_V128

/** WebAssembly's fixed-width SIMD BFloat16 products, as NumKong's FP8 products need
 *  relaxed SIMD. */
struct bf16_v128_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_v128;
    static constexpr auto pack = nk_dots_pack_bf16_v128;
    static constexpr auto multiply = nk_dots_packed_bf16_v128;
};
#else
using bf16_v128_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128RELAXED
struct bf16_v128relaxed_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_v128relaxed;
    static constexpr auto pack = nk_dots_pack_bf16_v128relaxed;
    static constexpr auto multiply = nk_dots_packed_bf16_v128relaxed;
};
#else
using bf16_v128relaxed_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_V128RELAXED
struct e4m3_v128relaxed_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_v128relaxed;
    static constexpr auto pack = nk_dots_pack_e4m3_v128relaxed;
    static constexpr auto multiply = nk_dots_packed_e4m3_v128relaxed;
};
#else
using e4m3_v128relaxed_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX
struct bf16_powervsx_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_powervsx;
    static constexpr auto pack = nk_dots_pack_bf16_powervsx;
    static constexpr auto multiply = nk_dots_packed_bf16_powervsx;
};
#else
using bf16_powervsx_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_POWERMMA
struct bf16_powermma_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_powermma;
    static constexpr auto pack = nk_dots_pack_bf16_powermma;
    static constexpr auto multiply = nk_dots_packed_bf16_powermma;
};
#else
using bf16_powermma_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERMMA

#if NUMKONG_TARGET_POWERMMA
struct e4m3_powermma_products_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_powermma;
    static constexpr auto pack = nk_dots_pack_e4m3_powermma;
    static constexpr auto multiply = nk_dots_packed_e4m3_powermma;
};
#else
using e4m3_powermma_products_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERMMA

/** The products kit for one scalar and one capability ceiling; a capability without products of
 *  the scalar falls to an older rung, and a hardware mask with none to @ref uncompiled_kit_t . */
template <typename scalar_type_, nk_capability_t caps_>
struct products_ladder;

template <nk_capability_t caps_>
struct products_ladder<nk_bf16_t, caps_> {
    using kit_t =
        typename highest_kit<caps_, serial_floor<caps_, bf16_serial_products_kit_t>, bf16_sapphireamx_products_kit_t,
                             bf16_genoa_products_kit_t, bf16_skylake_products_kit_t, bf16_haswell_products_kit_t,
                             bf16_sme_products_kit_t, bf16_neonbfdot_products_kit_t, bf16_neon_products_kit_t,
                             bf16_rvv_products_kit_t, bf16_loongsonasx_products_kit_t, bf16_powermma_products_kit_t,
                             bf16_powervsx_products_kit_t, bf16_v128relaxed_products_kit_t,
                             bf16_v128_products_kit_t>::type;
};

template <nk_capability_t caps_>
struct products_ladder<nk_e4m3_t, caps_> {
    using kit_t =
        typename highest_kit<caps_, serial_floor<caps_, e4m3_serial_products_kit_t>, e4m3_diamond_products_kit_t,
                             e4m3_sapphireamx_products_kit_t, e4m3_genoa_products_kit_t, e4m3_skylake_products_kit_t,
                             e4m3_haswell_products_kit_t, e4m3_sme_products_kit_t, e4m3_neonfp8_products_kit_t,
                             e4m3_neonfhm_products_kit_t, e4m3_rvv_products_kit_t, e4m3_powermma_products_kit_t,
                             e4m3_v128relaxed_products_kit_t>::type;
};

#pragma endregion Products

#pragma region Attention

/** The BFloat16 packed attention every CPU runs. */
struct bf16_serial_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_serial;
    static constexpr auto pack = nk_attention_pack_bf16_serial;
    static constexpr auto attend = nk_attention_packed_bf16_serial;
};

/** The E4M3 packed attention every CPU runs. */
struct e4m3_serial_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_serial;
    static constexpr auto pack = nk_attention_pack_e4m3_serial;
    static constexpr auto attend = nk_attention_packed_e4m3_serial;
};

#if NUMKONG_TARGET_HASWELL
struct bf16_haswell_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_haswell;
    static constexpr auto pack = nk_attention_pack_bf16_haswell;
    static constexpr auto attend = nk_attention_packed_bf16_haswell;
};
#else
using bf16_haswell_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_HASWELL
struct e4m3_haswell_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_haswell;
    static constexpr auto pack = nk_attention_pack_e4m3_haswell;
    static constexpr auto attend = nk_attention_packed_e4m3_haswell;
};
#else
using e4m3_haswell_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
struct bf16_skylake_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_skylake;
    static constexpr auto pack = nk_attention_pack_bf16_skylake;
    static constexpr auto attend = nk_attention_packed_bf16_skylake;
};
#else
using bf16_skylake_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_SKYLAKE
struct e4m3_skylake_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_skylake;
    static constexpr auto pack = nk_attention_pack_e4m3_skylake;
    static constexpr auto attend = nk_attention_packed_e4m3_skylake;
};
#else
using e4m3_skylake_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_GENOA
struct bf16_genoa_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_genoa;
    static constexpr auto pack = nk_attention_pack_bf16_genoa;
    static constexpr auto attend = nk_attention_packed_bf16_genoa;
};
#else
using bf16_genoa_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_GENOA
struct e4m3_genoa_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_genoa;
    static constexpr auto pack = nk_attention_pack_e4m3_genoa;
    static constexpr auto attend = nk_attention_packed_e4m3_genoa;
};
#else
using e4m3_genoa_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_SAPPHIREAMX
struct bf16_sapphireamx_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_sapphireamx;
    static constexpr auto pack = nk_attention_pack_bf16_sapphireamx;
    static constexpr auto attend = nk_attention_packed_bf16_sapphireamx;
};
#else
using bf16_sapphireamx_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SAPPHIREAMX

#if NUMKONG_TARGET_SAPPHIREAMX
struct e4m3_sapphireamx_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_sapphireamx;
    static constexpr auto pack = nk_attention_pack_e4m3_sapphireamx;
    static constexpr auto attend = nk_attention_packed_e4m3_sapphireamx;
};
#else
using e4m3_sapphireamx_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SAPPHIREAMX

#if NUMKONG_TARGET_DIAMONDAMX
struct e4m3_diamondamx_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_diamondamx_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_diamondamx;
    static constexpr auto pack = nk_attention_pack_e4m3_diamondamx;
    static constexpr auto attend = nk_attention_packed_e4m3_diamondamx;
};
#else
using e4m3_diamondamx_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_DIAMONDAMX

#if NUMKONG_TARGET_NEON
struct bf16_neon_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_neon;
    static constexpr auto pack = nk_attention_pack_bf16_neon;
    static constexpr auto attend = nk_attention_packed_bf16_neon;
};
#else
using bf16_neon_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEON
struct e4m3_neon_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_neon;
    static constexpr auto pack = nk_attention_pack_e4m3_neon;
    static constexpr auto attend = nk_attention_packed_e4m3_neon;
};
#else
using e4m3_neon_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONBFDOT

/** Armv8.6's BFloat16 attention. */
struct bf16_neonbfdot_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonbfdot_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_neonbfdot;
    static constexpr auto pack = nk_attention_pack_bf16_neonbfdot;
    static constexpr auto attend = nk_attention_packed_bf16_neonbfdot;
};
#else
using bf16_neonbfdot_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONFHM

/** The FP8 attention that widens through the FP16 fused multiplies. */
struct e4m3_neonfhm_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_neonfhm;
    static constexpr auto pack = nk_attention_pack_e4m3_neonfhm;
    static constexpr auto attend = nk_attention_packed_e4m3_neonfhm;
};
#else
using e4m3_neonfhm_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_SME
struct bf16_sme_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_sme;
    static constexpr auto pack = nk_attention_pack_bf16_sme;
    static constexpr auto attend = nk_attention_packed_bf16_sme;
};
#else
using bf16_sme_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SME

#if NUMKONG_TARGET_SME
struct e4m3_sme_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_sme;
    static constexpr auto pack = nk_attention_pack_e4m3_sme;
    static constexpr auto attend = nk_attention_packed_e4m3_sme;
};
#else
using e4m3_sme_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SME

#if NUMKONG_TARGET_RVV
struct bf16_rvv_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_rvv;
    static constexpr auto pack = nk_attention_pack_bf16_rvv;
    static constexpr auto attend = nk_attention_packed_bf16_rvv;
};
#else
using bf16_rvv_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_RVV
struct e4m3_rvv_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_rvv;
    static constexpr auto pack = nk_attention_pack_e4m3_rvv;
    static constexpr auto attend = nk_attention_packed_e4m3_rvv;
};
#else
using e4m3_rvv_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_V128RELAXED
struct bf16_v128relaxed_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk_bf16_t;
    static constexpr auto pack_size = nk_attention_pack_size_bf16_v128relaxed;
    static constexpr auto pack = nk_attention_pack_bf16_v128relaxed;
    static constexpr auto attend = nk_attention_packed_bf16_v128relaxed;
};
#else
using bf16_v128relaxed_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_V128RELAXED
struct e4m3_v128relaxed_attention_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk_e4m3_t;
    static constexpr auto pack_size = nk_attention_pack_size_e4m3_v128relaxed;
    static constexpr auto pack = nk_attention_pack_e4m3_v128relaxed;
    static constexpr auto attend = nk_attention_packed_e4m3_v128relaxed;
};
#else
using e4m3_v128relaxed_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/** BFloat16 attention, over the full band, for a capability NumKong has dot products but no
 *  attention for: @p dot_ scores a query row against a pack of plain key and value rows, and
 *  Float32 loops the class unit's flags vectorize run the softmax over panels of keys and add the
 *  value rows, each weight rounded once to BFloat16 as NumKong's BFloat16 attention reads them. */
template <nk_capability_t capability_, auto dot_>
struct composed_bf16_attention {
    static constexpr nk_capability_t capability_k = capability_;
    using scalar_t = nk_bf16_t;

    /** Keys one panel scores at a time, as NumKong's WebAssembly attention sweeps them. */
    static constexpr nk_size_t panel_k = 512;

    /** Scores @p panel key rows against @p query in base 2 into @p scores , raising @p max2 to
     *  their maximum. */
    static nk_status_t score_panel(nk_bf16_t const* query, nk_bf16_t const* key_rows, nk_size_t panel, nk_size_t depth,
                                   nk_f32_t scale2, nk_f32_t* scores, nk_f32_t& max2) noexcept {
        for (nk_size_t position = 0; position != panel; ++position) {
            if (nk_status_t const scored = dot_(query, key_rows + position * depth, depth, scores + position, nullptr);
                scored != nk_success_k)
                return scored;
            scores[position] *= scale2, max2 = std::fmax(max2, scores[position]);
        }
        return nk_success_k;
    }

    /** Adds to @p row the BFloat16 @p value times @p weight , rounded once to BFloat16. */
    static void add_value(nk_f32_t* row, nk_bf16_t const* value, nk_f32_t weight, nk_size_t depth) noexcept {
        nk_u32_t const bits = std::bit_cast<nk_u32_t>(weight);
        nk_f32_t const rounded = std::bit_cast<nk_f32_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u);
        for (nk_size_t channel = 0; channel != depth; ++channel)
            row[channel] += rounded * std::bit_cast<nk_f32_t>(nk_u32_t {std::bit_cast<nk_u16_t>(value[channel])} << 16);
    }

    /** The bytes ahead of the rows: the segment and token counts, then the keys' offsets and
     *  lengths, padded to a vector. */
    static constexpr nk_size_t directory_bytes(nk_size_t segments) noexcept {
        return ((3 + 2 * segments) * sizeof(nk_u32_t) + 15) / 16 * 16;
    }

    static nk_status_t pack_size(nk_size_t key_value_head_count, nk_size_t depth, nk_size_t token_count,
                                 nk_size_t segment_count, nk_size_t* bytes) noexcept {
        *bytes = directory_bytes(segment_count) + 2 * key_value_head_count * token_count * depth * sizeof(nk_bf16_t);
        return nk_success_k;
    }

    static nk_status_t pack(nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const* key_offsets,
                            nk_u32_t const* key_lengths, nk_size_t segment_count, nk_bf16_t const* keys,
                            nk_size_t key_stride, nk_bf16_t const* values, nk_size_t value_stride,
                            void* key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                            nk_stream_t stream) noexcept {
        if (stream) return nk_device_memory_mismatch_k;
        nk_u32_t* const directory = static_cast<nk_u32_t*>(key_value_packed);
        nk_u32_t* const lengths = directory + 3 + segment_count;
        nk_size_t const tokens = key_offsets[segment_count], row_bytes = depth * sizeof(nk_bf16_t);
        if (tasks_begin == 0) {
            directory[0] = static_cast<nk_u32_t>(segment_count), directory[1] = static_cast<nk_u32_t>(tokens);
            std::memcpy(directory + 2, key_offsets, (segment_count + 1) * sizeof(nk_u32_t));
            for (nk_size_t segment = 0; segment != segment_count; ++segment)
                lengths[segment] = key_lengths ? key_lengths[segment] : key_offsets[segment + 1] - key_offsets[segment];
        }
        nk_bf16_t* const rows = reinterpret_cast<nk_bf16_t*>(static_cast<nk_byte_t*>(key_value_packed) +
                                                             directory_bytes(segment_count));
        for (nk_size_t task = tasks_begin; task < tasks_end && task < segment_count * key_value_head_count; ++task) {
            nk_size_t const segment = task / key_value_head_count, head = task % key_value_head_count;
            nk_size_t const first = key_offsets[segment];
            nk_size_t const length = key_lengths ? key_lengths[segment] : key_offsets[segment + 1] - first;
            for (nk_size_t key = first; key != first + length; ++key) {
                std::memcpy(rows + (head * tokens + key) * depth,
                            reinterpret_cast<nk_byte_t const*>(keys) + key * key_stride + head * row_bytes, row_bytes);
                std::memcpy(rows + ((key_value_head_count + head) * tokens + key) * depth,
                            reinterpret_cast<nk_byte_t const*>(values) + key * value_stride + head * row_bytes,
                            row_bytes);
            }
        }
        return nk_success_k;
    }

    static nk_status_t attend(nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
                              nk_u32_t const* query_offsets, nk_size_t query_token_count, nk_f32_t scale,
                              nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const* queries,
                              nk_size_t query_stride, void const* key_value_packed, nk_f32_t* output,
                              nk_size_t output_stride, nk_f32_t* log_sum_exp, nk_size_t tasks_begin,
                              nk_size_t tasks_end, void*, nk_size_t, nk_stream_t stream) noexcept {
        if (stream) return nk_device_memory_mismatch_k;
        if (keys_before != NUMKONG_SIZE_MAX || keys_after != NUMKONG_SIZE_MAX) return nk_unsupported_k;
        nk_u32_t const* const directory = static_cast<nk_u32_t const*>(key_value_packed);
        nk_size_t const segments = directory[0], tokens = directory[1];
        nk_u32_t const* const key_offsets = directory + 2;
        nk_u32_t const* const key_lengths = key_offsets + segments + 1;
        if (!key_value_head_count || head_count % key_value_head_count || query_offsets[segments] != query_token_count)
            return nk_unexpected_dimensions_k;
        nk_bf16_t const* const rows = reinterpret_cast<nk_bf16_t const*>(
            static_cast<nk_byte_t const*>(key_value_packed) + directory_bytes(segments));
        nk_size_t const head_group = head_count / key_value_head_count;
        nk_f32_t const scale2 = scale * std::numbers::log2e_v<nk_f32_t>;
        nk_f32_t scores[panel_k];
        nk_size_t segment = 0;
        for (nk_size_t task = query_offsets[0] * head_count > tasks_begin ? query_offsets[0] * head_count : tasks_begin;
             task < tasks_end && task < query_token_count * head_count; ++task) {
            nk_size_t const token = task / head_count, head = task % head_count;
            while (query_offsets[segment + 1] <= token) ++segment;
            nk_size_t const key_value_head = head / head_group, key_count = key_lengths[segment];
            nk_bf16_t const* const query = reinterpret_cast<nk_bf16_t const*>(
                                               reinterpret_cast<nk_byte_t const*>(queries) + token * query_stride) +
                                           head * depth;
            nk_bf16_t const* const key_rows = rows + (key_value_head * tokens + key_offsets[segment]) * depth;
            nk_bf16_t const* const value_rows = key_rows + key_value_head_count * tokens * depth;
            nk_f32_t* const row = reinterpret_cast<nk_f32_t*>(reinterpret_cast<nk_byte_t*>(output) +
                                                              token * output_stride) +
                                  head * depth;
            for (nk_size_t channel = 0; channel != depth; ++channel) row[channel] = 0;
            nk_f32_t max2 = std::numeric_limits<nk_f32_t>::lowest(), sum = 0;
            for (nk_size_t panel_begin = 0; panel_begin < key_count; panel_begin += panel_k) {
                nk_size_t const panel = key_count - panel_begin < panel_k ? key_count - panel_begin : panel_k;
                nk_f32_t panel_max2 = max2;
                if (nk_status_t const scored = score_panel(query, key_rows + panel_begin * depth, panel, depth, scale2,
                                                           scores, panel_max2);
                    scored != nk_success_k)
                    return scored;
                nk_f32_t const correction = std::exp2(max2 - panel_max2);
                max2 = panel_max2, sum *= correction;
                for (nk_size_t channel = 0; channel != depth; ++channel) row[channel] *= correction;
                for (nk_size_t position = 0; position != panel; ++position) {
                    nk_f32_t const weight = std::exp2(scores[position] - max2);
                    sum += weight;
                    add_value(row, value_rows + (panel_begin + position) * depth, weight, depth);
                }
            }
            nk_f32_t const inverse_sum = sum > 0 ? 1 / sum : 0;
            for (nk_size_t channel = 0; channel != depth; ++channel) row[channel] *= inverse_sum;
            if (log_sum_exp)
                log_sum_exp[task] = sum > 0 ? max2 * std::numbers::ln2_v<nk_f32_t> + std::log(sum)
                                            : -std::numeric_limits<nk_f32_t>::infinity();
        }
        return nk_success_k;
    }
};

#if NUMKONG_TARGET_V128

/** WebAssembly's fixed-width SIMD BFloat16 attention, as NumKong's needs relaxed SIMD. */
using bf16_v128_attention_kit_t = composed_bf16_attention<nk_cap_v128_k, nk_dot_bf16_v128>;
#else
using bf16_v128_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_POWERVSX

/** IBM POWER's VSX BFloat16 attention, which NumKong has no kernel for. */
using bf16_powervsx_attention_kit_t = composed_bf16_attention<nk_cap_powervsx_k, nk_dot_bf16_powervsx>;
#else
using bf16_powervsx_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_LOONGSONASX

/** Loongson's LASX BFloat16 attention, which NumKong has no kernel for. */
using bf16_loongsonasx_attention_kit_t = composed_bf16_attention<nk_cap_loongsonasx_k, nk_dot_bf16_loongsonasx>;
#else
using bf16_loongsonasx_attention_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_LOONGSONASX

/** The attention kit for one scalar and one capability ceiling; a capability without attention over
 *  the scalar falls to an older rung, and a hardware mask with none to @ref uncompiled_kit_t . */
template <typename scalar_type_, nk_capability_t caps_>
struct attention_ladder;

template <nk_capability_t caps_>
struct attention_ladder<nk_bf16_t, caps_> {
    using kit_t =
        typename highest_kit<caps_, serial_floor<caps_, bf16_serial_attention_kit_t>, bf16_sapphireamx_attention_kit_t,
                             bf16_genoa_attention_kit_t, bf16_skylake_attention_kit_t, bf16_haswell_attention_kit_t,
                             bf16_sme_attention_kit_t, bf16_neonbfdot_attention_kit_t, bf16_neon_attention_kit_t,
                             bf16_rvv_attention_kit_t, bf16_loongsonasx_attention_kit_t, bf16_powervsx_attention_kit_t,
                             bf16_v128relaxed_attention_kit_t, bf16_v128_attention_kit_t>::type;
};

template <nk_capability_t caps_>
struct attention_ladder<nk_e4m3_t, caps_> {
    using kit_t =
        typename highest_kit<caps_, serial_floor<caps_, e4m3_serial_attention_kit_t>, e4m3_diamondamx_attention_kit_t,
                             e4m3_sapphireamx_attention_kit_t, e4m3_genoa_attention_kit_t, e4m3_skylake_attention_kit_t,
                             e4m3_haswell_attention_kit_t, e4m3_sme_attention_kit_t, e4m3_neonfhm_attention_kit_t,
                             e4m3_neon_attention_kit_t, e4m3_rvv_attention_kit_t,
                             e4m3_v128relaxed_attention_kit_t>::type;
};

#pragma endregion Attention

#pragma region Elementwise

/** The casts, element-wise arithmetic, reductions, rotations, norms and gates every CPU runs. */
struct serial_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto cast = nk_cast_serial;
    static constexpr auto sum_f32 = nk_each_sum_f32_serial;
    static constexpr auto scale_f32 = nk_each_scale_f32_serial;
    static constexpr auto blend_f32 = nk_each_blend_f32_serial;
    static constexpr auto fma_f32 = nk_each_fma_f32_serial;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_serial;
    static constexpr auto sine_f32 = nk_trig_sin_f32_serial;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_serial;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_serial;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_serial;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_serial;
    static constexpr auto rmsnorm_f32 = nk_each_rmsnorm_f32_serial;
    static constexpr auto rope_f32 = nk_attention_rope_f32_serial;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_serial;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_serial;
};

#if NUMKONG_TARGET_HASWELL
struct haswell_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    static constexpr auto cast = nk_cast_haswell;
    static constexpr auto sum_f32 = nk_each_sum_f32_haswell;
    static constexpr auto scale_f32 = nk_each_scale_f32_haswell;
    static constexpr auto blend_f32 = nk_each_blend_f32_haswell;
    static constexpr auto fma_f32 = nk_each_fma_f32_haswell;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_haswell;
    static constexpr auto sine_f32 = nk_trig_sin_f32_haswell;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_haswell;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_haswell;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_haswell;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_haswell;
    static constexpr auto rmsnorm_f32 = nk_each_rmsnorm_f32_haswell;
    static constexpr auto rope_f32 = nk_attention_rope_f32_haswell;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_haswell;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_haswell;
};
#else
using haswell_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
struct skylake_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    static constexpr auto cast = nk_cast_skylake;
    static constexpr auto sum_f32 = nk_each_sum_f32_skylake;
    static constexpr auto scale_f32 = nk_each_scale_f32_skylake;
    static constexpr auto blend_f32 = nk_each_blend_f32_skylake;
    static constexpr auto fma_f32 = nk_each_fma_f32_skylake;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_skylake;
    static constexpr auto sine_f32 = nk_trig_sin_f32_skylake;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_skylake;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_skylake;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_skylake;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_skylake;
    static constexpr auto rmsnorm_f32 = nk_each_rmsnorm_f32_skylake;
    static constexpr auto rope_f32 = nk_attention_rope_f32_skylake;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_skylake;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_skylake;
};
#else
using skylake_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_SKYLAKE && NUMKONG_TARGET_ICELAKE

/** Icelake's casts over Skylake's arithmetic. */
struct icelake_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k | nk_cap_icelake_k;
    static constexpr auto cast = nk_cast_icelake;
    static constexpr auto sum_f32 = nk_each_sum_f32_skylake;
    static constexpr auto scale_f32 = nk_each_scale_f32_skylake;
    static constexpr auto blend_f32 = nk_each_blend_f32_skylake;
    static constexpr auto fma_f32 = nk_each_fma_f32_skylake;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_skylake;
    static constexpr auto sine_f32 = nk_trig_sin_f32_skylake;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_skylake;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_skylake;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_skylake;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_skylake;
    static constexpr auto rmsnorm_f32 = nk_each_rmsnorm_f32_skylake;
    static constexpr auto rope_f32 = nk_attention_rope_f32_skylake;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_skylake;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_skylake;
};
#else
using icelake_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE && NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_SKYLAKE && NUMKONG_TARGET_ICELAKE && NUMKONG_TARGET_GENOA

/** Genoa's BFloat16 norms over Icelake's casts and Skylake's arithmetic. */
struct genoa_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k | nk_cap_icelake_k | nk_cap_genoa_k;
    static constexpr auto cast = nk_cast_icelake;
    static constexpr auto sum_f32 = nk_each_sum_f32_skylake;
    static constexpr auto scale_f32 = nk_each_scale_f32_skylake;
    static constexpr auto blend_f32 = nk_each_blend_f32_skylake;
    static constexpr auto fma_f32 = nk_each_fma_f32_skylake;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_skylake;
    static constexpr auto sine_f32 = nk_trig_sin_f32_skylake;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_skylake;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_skylake;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_skylake;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_genoa;
    static constexpr auto rmsnorm_f32 = nk_each_rmsnorm_f32_skylake;
    static constexpr auto rope_f32 = nk_attention_rope_f32_skylake;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_skylake;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_skylake;
};
#else
using genoa_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE && NUMKONG_TARGET_ICELAKE && NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_SKYLAKE && NUMKONG_TARGET_GENOA && NUMKONG_TARGET_SAPPHIRE

/** Sapphire Rapids' FP16 casts over Genoa's norms and Skylake's arithmetic. */
struct sapphire_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k | nk_cap_genoa_k | nk_cap_sapphire_k;
    static constexpr auto cast = nk_cast_sapphire;
    static constexpr auto sum_f32 = nk_each_sum_f32_skylake;
    static constexpr auto scale_f32 = nk_each_scale_f32_skylake;
    static constexpr auto blend_f32 = nk_each_blend_f32_skylake;
    static constexpr auto fma_f32 = nk_each_fma_f32_skylake;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_skylake;
    static constexpr auto sine_f32 = nk_trig_sin_f32_skylake;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_skylake;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_skylake;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_skylake;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_genoa;
    static constexpr auto rmsnorm_f32 = nk_each_rmsnorm_f32_skylake;
    static constexpr auto rope_f32 = nk_attention_rope_f32_skylake;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_skylake;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_skylake;
};
#else
using sapphire_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE && NUMKONG_TARGET_GENOA && NUMKONG_TARGET_SAPPHIRE

#if NUMKONG_TARGET_NEON
struct neon_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    static constexpr auto cast = nk_cast_neon;
    static constexpr auto sum_f32 = nk_each_sum_f32_neon;
    static constexpr auto scale_f32 = nk_each_scale_f32_neon;
    static constexpr auto blend_f32 = nk_each_blend_f32_neon;
    static constexpr auto fma_f32 = nk_each_fma_f32_neon;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_neon;
    static constexpr auto sine_f32 = nk_trig_sin_f32_neon;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_neon;
    static constexpr auto rope_bf16 = nk_attention_rope_bf16_neon;
    static constexpr auto rmscast_bf16 = nk_each_rmscast_bf16_neon;
    static constexpr auto rmsnorm_bf16 = nk_each_rmsnorm_bf16_neon;
    static constexpr auto rmsnorm_f32 = nk_each_rmsnorm_f32_neon;
    static constexpr auto rope_f32 = nk_attention_rope_f32_neon;
    static constexpr auto swiglu_f32 = nk_each_swiglu_f32_neon;
    static constexpr auto swiglu_bf16 = nk_each_swiglu_bf16_neon;
};
#else
using neon_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

/** RMSNorm over BFloat16 rows, its Float32-input twin and its all-Float32 twin, for classes NumKong
 *  ships no fused kernel for: each group widens a stack chunk at a time through @p cast_ , sums its
 *  squares through @p dot_f32_ , and takes the inverse RMS and the gain through @p scale_f32_ or
 *  @p fma_f32_ before storing, with NumKong's signature and a null gain meaning one. */
template <auto cast_, auto dot_f32_, auto scale_f32_, auto fma_f32_>
struct composed_norms {

    /** Scalars one stack chunk widens at a time. */
    static constexpr nk_size_t chunk_k = 256;

    static nk_status_t rmsnorm_bf16(nk_bf16_t const* x, nk_f32_t const* gamma, nk_bf16_t* y,
                                    nk_size_t rows, // vendor-boundary
                                    nk_size_t groups, nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                    nk_f32_t epsilon, nk_stream_t stream) noexcept {
        return normalize_(x, nk_bf16_k, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream);
    }

    static nk_status_t rmscast_bf16(nk_f32_t const* x, nk_f32_t const* gamma, nk_bf16_t* y,
                                    nk_size_t rows, // vendor-boundary
                                    nk_size_t groups, nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                    nk_f32_t epsilon, nk_stream_t stream) noexcept {
        return normalize_(x, nk_f32_k, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream);
    }

    static nk_status_t rmsnorm_f32(nk_f32_t const* x, nk_f32_t const* gamma, nk_f32_t* y,
                                   nk_size_t rows, // vendor-boundary
                                   nk_size_t groups, nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                   nk_f32_t epsilon, nk_stream_t stream) noexcept {
        return normalize_(x, nk_f32_k, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream);
    }

  private:
    template <typename input_type_, typename output_type_>
    static nk_status_t normalize_(input_type_ const* x, nk_dtype_t dtype, nk_f32_t const* gamma, output_type_* y,
                                  nk_size_t rows, nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                  nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) noexcept {
        std::array<std::size_t, 2> const extents {rows, groups * columns};
        nk::tensor_view<input_type_, 2> const x_rows {x, extents, {static_cast<std::ptrdiff_t>(x_stride), sizeof(*x)}};
        nk::tensor_span<output_type_, 2> const y_rows {y, extents, {static_cast<std::ptrdiff_t>(y_stride), sizeof(*y)}};
        for (nk_size_t row = 0; row != rows; ++row) {
            input_type_ const* const x_row = x_rows[row, nk::slice].data();
            output_type_* const y_row = y_rows[row, nk::slice].data();
            for (nk_size_t group = 0; group != groups; ++group)
                if (nk_status_t const status = normalize_group_(x_row + group * columns, dtype, gamma,
                                                                y_row + group * columns, columns, epsilon, stream);
                    status != nk_success_k)
                    return status;
        }
        return nk_success_k;
    }

    /** Normalizes one group of @p columns from @p source into @p target , a chunk at a time. */
    template <typename input_type_, typename output_type_>
    static nk_status_t normalize_group_(input_type_ const* source, nk_dtype_t dtype, nk_f32_t const* gamma,
                                        output_type_* target, nk_size_t columns, nk_f32_t epsilon,
                                        nk_stream_t stream) noexcept {
        nk_f32_t chunk[chunk_k];
        nk_f32_t const zero = 0.0f;
        nk_f64_t sum_of_squares = 0;
        for (nk_size_t first = 0; first < columns; first += chunk_k) {
            nk_size_t const count = columns - first < chunk_k ? columns - first : chunk_k;
            nk_f64_t squares = 0;
            nk_f32_t const* widened = chunk;
            if constexpr (std::is_same_v<input_type_, nk_f32_t>) widened = source + first;
            else if (nk_status_t const cast = cast_(source + first, dtype, chunk, nk_f32_k, count, stream);
                     cast != nk_success_k)
                return cast;
            if (nk_status_t const status = dot_f32_(widened, widened, count, &squares, stream); status != nk_success_k)
                return status;
            sum_of_squares += squares;
        }
        nk_f32_t const inverse_rms = 1.0f / std::sqrt(static_cast<nk_f32_t>(sum_of_squares / columns) + epsilon);
        for (nk_size_t first = 0; first < columns; first += chunk_k) {
            nk_size_t const count = columns - first < chunk_k ? columns - first : chunk_k;
            nk_f32_t const* widened = chunk;
            if constexpr (std::is_same_v<input_type_, nk_f32_t>) widened = source + first;
            else if (nk_status_t const cast = cast_(source + first, dtype, chunk, nk_f32_k, count, stream);
                     cast != nk_success_k)
                return cast;
            nk_f32_t* scaled = chunk;
            if constexpr (std::is_same_v<output_type_, nk_f32_t>) scaled = target + first;
            nk_status_t status = gamma ? fma_f32_(widened, gamma + first, widened, count, &inverse_rms, &zero, scaled,
                                                  stream)
                                       : scale_f32_(widened, count, &inverse_rms, &zero, scaled, stream);
            if constexpr (!std::is_same_v<output_type_, nk_f32_t>)
                if (status == nk_success_k) status = cast_(chunk, nk_f32_k, target + first, nk_bf16_k, count, stream);
            if (status != nk_success_k) return status;
        }
        return nk_success_k;
    }
};

/** SwiGLU, @c silu(gate·gate_scale)·up·output_scale , as a Float32 loop the class unit's flags
 *  vectorize, for classes NumKong has no exponential for; BFloat16 rows widen a stack chunk at a
 *  time through @p cast_ , and a null @c up leaves the plain SiLU. */
template <auto cast_>
struct composed_swiglu {

    /** Scalars one stack chunk widens at a time. */
    static constexpr nk_size_t chunk_k = 256;

    static nk_status_t swiglu_f32(nk_f32_t const* gate, nk_f32_t const* up, nk_f32_t* y,
                                  nk_size_t rows, // vendor-boundary
                                  nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride, nk_size_t y_stride,
                                  nk_f32_t gate_scale, nk_f32_t output_scale, nk_stream_t) noexcept {
        std::array<std::size_t, 2> const extents {rows, columns};
        nk::tensor_view<nk_f32_t, 2> const gates {gate,
                                                  extents,
                                                  {static_cast<std::ptrdiff_t>(gate_stride), sizeof(*gate)}};
        nk::tensor_view<nk_f32_t, 2> const ups {up, extents, {static_cast<std::ptrdiff_t>(up_stride), sizeof(*up)}};
        nk::tensor_span<nk_f32_t, 2> const outputs {y, extents, {static_cast<std::ptrdiff_t>(y_stride), sizeof(*y)}};
        for (nk_size_t row = 0; row != rows; ++row)
            gate_row_(
                {gates[row, nk::slice].data(), columns},
                up ? std::span<nk_f32_t const> {ups[row, nk::slice].data(), columns} : std::span<nk_f32_t const> {},
                {outputs[row, nk::slice].data(), columns}, gate_scale, output_scale);
        return nk_success_k;
    }

    static nk_status_t swiglu_bf16(nk_bf16_t const* gate, nk_bf16_t const* up, nk_bf16_t* y,
                                   nk_size_t rows, // vendor-boundary
                                   nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride, nk_size_t y_stride,
                                   nk_f32_t gate_scale, nk_f32_t output_scale, nk_stream_t stream) noexcept {
        nk_f32_t gates[chunk_k], ups[chunk_k];
        std::array<std::size_t, 2> const extents {rows, columns};
        nk::tensor_view<nk_bf16_t, 2> const gate_rows {gate,
                                                       extents,
                                                       {static_cast<std::ptrdiff_t>(gate_stride), sizeof(*gate)}};
        nk::tensor_view<nk_bf16_t, 2> const up_rows {up,
                                                     extents,
                                                     {static_cast<std::ptrdiff_t>(up_stride), sizeof(*up)}};
        nk::tensor_span<nk_bf16_t, 2> const y_rows {y, extents, {static_cast<std::ptrdiff_t>(y_stride), sizeof(*y)}};
        for (nk_size_t row = 0; row != rows; ++row) {
            nk_bf16_t const* const gate_row = gate_rows[row, nk::slice].data();
            nk_bf16_t const* const up_row = up ? up_rows[row, nk::slice].data() : nullptr;
            nk_bf16_t* const y_row = y_rows[row, nk::slice].data();
            for (nk_size_t first = 0; first < columns; first += chunk_k) {
                nk_size_t const count = columns - first < chunk_k ? columns - first : chunk_k;
                nk_status_t status = cast_(gate_row + first, nk_bf16_k, gates, nk_f32_k, count, stream);
                if (status == nk_success_k && up_row)
                    status = cast_(up_row + first, nk_bf16_k, ups, nk_f32_k, count, stream);
                if (status != nk_success_k) return status;
                gate_row_({gates, count},
                          up_row ? std::span<nk_f32_t const> {ups, count} : std::span<nk_f32_t const> {},
                          {gates, count}, gate_scale, output_scale);
                if (status = cast_(gates, nk_f32_k, y_row + first, nk_bf16_k, count, stream); status != nk_success_k)
                    return status;
            }
        }
        return nk_success_k;
    }

  private:

    /** One row of @c silu(gate·gate_scale)·up·output_scale into @p y ; an empty @p up gates by
     *  one. */
    static void gate_row_(std::span<nk_f32_t const> gate, std::span<nk_f32_t const> up, std::span<nk_f32_t> y,
                          nk_f32_t gate_scale, nk_f32_t output_scale) noexcept {
        for (nk_size_t column = 0; column != gate.size(); ++column) {
            nk_f32_t const scaled = gate[column] * gate_scale;
            nk_f32_t const gated = scaled / (1.0f + std::exp(-scaled)) * (up.empty() ? 1.0f : up[column]);
            y[column] = gated * output_scale;
        }
    }
};

#if NUMKONG_TARGET_RVV

/** RISC-V vectors' casts, arithmetic, reductions and trigonometry, which also rotate as @c mrope
 *  composes them, with the norms and gates composed from them, since NumKong has no RISC-V kernel
 *  for those. */
struct rvv_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    static constexpr auto cast = nk_cast_rvv;
    static constexpr auto sum_f32 = nk_each_sum_f32_rvv;
    static constexpr auto scale_f32 = nk_each_scale_f32_rvv;
    static constexpr auto blend_f32 = nk_each_blend_f32_rvv;
    static constexpr auto fma_f32 = nk_each_fma_f32_rvv;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_rvv;
    static constexpr auto sine_f32 = nk_trig_sin_f32_rvv;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_rvv;
    using norms_t = composed_norms<nk_cast_rvv, nk_dot_f32_rvv, nk_each_scale_f32_rvv, nk_each_fma_f32_rvv>;
    using gates_t = composed_swiglu<nk_cast_rvv>;
    static constexpr auto rmscast_bf16 = norms_t::rmscast_bf16;
    static constexpr auto rmsnorm_bf16 = norms_t::rmsnorm_bf16;
    static constexpr auto rmsnorm_f32 = norms_t::rmsnorm_f32;
    static constexpr auto swiglu_f32 = gates_t::swiglu_f32;
    static constexpr auto swiglu_bf16 = gates_t::swiglu_bf16;
};
#else
using rvv_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_V128

/** WebAssembly's fixed-width sums over the serial rest: NumKong runs the casts, arithmetic,
 *  reductions and trigonometry only under relaxed SIMD, so fixed-width SIMD has nothing to compose
 *  them from. */
struct v128_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    static constexpr auto cast = serial_elementwise_kit_t::cast;
    static constexpr auto sum_f32 = nk_each_sum_f32_v128;
    static constexpr auto scale_f32 = serial_elementwise_kit_t::scale_f32;
    static constexpr auto blend_f32 = serial_elementwise_kit_t::blend_f32;
    static constexpr auto fma_f32 = serial_elementwise_kit_t::fma_f32;
    static constexpr auto reduce_f32 = serial_elementwise_kit_t::reduce_f32;
    static constexpr auto sine_f32 = serial_elementwise_kit_t::sine_f32;
    static constexpr auto cosine_f32 = serial_elementwise_kit_t::cosine_f32;
    static constexpr auto rope_bf16 = serial_elementwise_kit_t::rope_bf16;
    static constexpr auto rmscast_bf16 = serial_elementwise_kit_t::rmscast_bf16;
    static constexpr auto rmsnorm_bf16 = serial_elementwise_kit_t::rmsnorm_bf16;
    static constexpr auto rmsnorm_f32 = serial_elementwise_kit_t::rmsnorm_f32;
    static constexpr auto rope_f32 = serial_elementwise_kit_t::rope_f32;
    static constexpr auto swiglu_f32 = serial_elementwise_kit_t::swiglu_f32;
    static constexpr auto swiglu_bf16 = serial_elementwise_kit_t::swiglu_bf16;
};
#else
using v128_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128 && NUMKONG_TARGET_V128RELAXED

/** Relaxed SIMD's casts, arithmetic, reductions and trigonometry, which also rotate as @c mrope
 *  composes them, over the fixed-width sums, with the norms and gates composed from them, since
 *  NumKong has no WebAssembly kernel for those. */
struct v128relaxed_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k | nk_cap_v128relaxed_k;
    static constexpr auto cast = nk_cast_v128relaxed;
    static constexpr auto sum_f32 = nk_each_sum_f32_v128;
    static constexpr auto scale_f32 = nk_each_scale_f32_v128relaxed;
    static constexpr auto blend_f32 = nk_each_blend_f32_v128relaxed;
    static constexpr auto fma_f32 = nk_each_fma_f32_v128relaxed;
    static constexpr auto reduce_f32 = nk_reduce_minmax_f32_v128relaxed;
    static constexpr auto sine_f32 = nk_trig_sin_f32_v128relaxed;
    static constexpr auto cosine_f32 = nk_trig_cos_f32_v128relaxed;
    using norms_t = composed_norms<nk_cast_v128relaxed, nk_dot_f32_v128relaxed, nk_each_scale_f32_v128relaxed,
                                   nk_each_fma_f32_v128relaxed>;
    using gates_t = composed_swiglu<nk_cast_v128relaxed>;
    static constexpr auto rmscast_bf16 = norms_t::rmscast_bf16;
    static constexpr auto rmsnorm_bf16 = norms_t::rmsnorm_bf16;
    static constexpr auto rmsnorm_f32 = norms_t::rmsnorm_f32;
    static constexpr auto swiglu_f32 = gates_t::swiglu_f32;
    static constexpr auto swiglu_bf16 = gates_t::swiglu_bf16;
};
#else
using v128relaxed_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128 && NUMKONG_TARGET_V128RELAXED

/** The element-wise kit for one capability ceiling. */
template <nk_capability_t caps_>
struct elementwise_ladder {
    using kit_t = typename highest_kit<caps_, serial_elementwise_kit_t, sapphire_elementwise_kit_t,
                                       genoa_elementwise_kit_t, icelake_elementwise_kit_t, skylake_elementwise_kit_t,
                                       haswell_elementwise_kit_t, neon_elementwise_kit_t, rvv_elementwise_kit_t,
                                       v128relaxed_elementwise_kit_t, v128_elementwise_kit_t>::type;
};

#pragma endregion Elementwise

#pragma region Entries

/** Rows @c [t,:] of @p rows for each text segment's cells, copied from @c table[token] ; other rows
 *  stay as they are. Token IDs are trusted: every ID is below the vocabulary the load proved. */
template <typename pool_type_>
[[nodiscard]] inline static fu::status_t gather_bytes(segment_layout_t const& layout,
                                                      nk::tensor_view<token_id_t, 1> grid_tokens, bf16r2_view_t table,
                                                      bf16r2_span_t rows, pool_type_& pool) noexcept {
    std::size_t const row_bytes = rows.extent(1) * sizeof(nk_bf16_t);
    return fu::dispatched_status(pool.for_n(layout.lengths.extent(0), [&](std::size_t segment, std::size_t) noexcept {
        if (layout.modality[segment] != modality_t::text_k) return;
        for (u32_t cell = 0; cell != layout.lengths[segment]; ++cell) {
            std::size_t const token = grid_tokens[layout.grid_offsets[segment] + cell];
            std::memcpy(rows.row(layout.packed_offsets[segment] + cell).data(), table.row(token).data(), row_bytes);
        }
    }));
}

/** The gain and bias rows of @p affine @b [2,spatial·channels] , channels innermost, that turn a
 *  widened pixel row into @c (byte/255−mean)·inverse_std in one fused multiply-add. */
inline static void fill_patch_affine(f32r1_view_t mean, f32r1_view_t inverse_std, f32r2_span_t affine) noexcept {
    std::size_t const channels = mean.extent(0), width = affine.extent(1);
    f32_t *const gain = affine.row(0).data(), *const bias = affine.row(1).data();
    for (std::size_t scalar = 0; scalar != width; ++scalar) {
        std::size_t const channel = scalar % channels;
        gain[scalar] = inverse_std[channel] / 255.0f;
        bias[scalar] = -mean[channel] * inverse_std[channel];
    }
}

/** Segment @p segment 's pixel cells @b [cells,spatial,channels] , when it is @p target , into
 *  patch rows @b [rows,spatial·channels] : each cell widens into @p wide , takes the gain and bias
 *  of @c fill_patch_affine , and narrows into its row. */
template <a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t stage_patches(segment_layout_t const& layout, std::size_t segment,
                                                      modality_t target, nk::tensor_view<pixel_t, 3> grid_pixels,
                                                      f32r2_view_t affine, f32r1_span_t wide,
                                                      bf16r2_span_t patches) noexcept {
    if (layout.modality[segment] != target) return nk_success_k;
    std::size_t const width = affine.extent(1);
    f32_t const one = 1.0f;
    nk_status_t status = nk_success_k;
    for (u32_t cell = 0; status == nk_success_k && cell != layout.lengths[segment]; ++cell) {
        pixel_t const* const pixels = grid_pixels.row(layout.grid_offsets[segment] + cell).data();
        status = elementwise_kit_type_::cast(pixels, nk_u8_k, wide.data(), nk_f32_k, width, nullptr);
        if (status == nk_success_k)
            status = elementwise_kit_type_::fma_f32(wide.data(), affine.row(0).data(), affine.row(1).data(), width,
                                                    &one, &one, wide.data(), nullptr);
        if (status == nk_success_k)
            status = elementwise_kit_type_::cast(wide.data(), nk_f32_k,
                                                 patches.row(layout.packed_offsets[segment] + cell).data(), nk_bf16_k,
                                                 width, nullptr);
    }
    return status;
}

/** Segment @p segment 's raw frames @b [cells,chunk_samples] , when it is audio, narrowed into its
 *  rows in one cast, as both sides keep its cells back to back. */
template <a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t stage_frames(segment_layout_t const& layout, std::size_t segment,
                                                     nk::tensor_view<f32_t, 2> grid_samples,
                                                     bf16r2_span_t frames) noexcept {
    std::size_t const cells = layout.lengths[segment];
    if (layout.modality[segment] != modality_t::audio_k || cells == 0) return nk_success_k;
    return elementwise_kit_type_::cast(grid_samples.row(layout.grid_offsets[segment]).data(), nk_f32_k,
                                       frames.row(layout.packed_offsets[segment]).data(), nk_bf16_k,
                                       cells * grid_samples.extent(1), nullptr);
}

/** Every packed row's @c (t,h,w) into @p coords @b [rows,3] : text and audio @c (k,0,0) , image
 *  @c (0,k/cols,k%cols) , video <tt>(group · tube_frames,r,c)</tt> , PAD rows untouched. */
template <typename pool_type_>
[[nodiscard]] inline static fu::status_t fill_coords(segment_layout_t const& layout,
                                                     nk::tensor_view<u16_t, 2> image_shapes,
                                                     nk::tensor_view<u16_t, 2> video_shapes, u32_t tube_frames,
                                                     i16r2_span_t coords, pool_type_& pool) noexcept {
    return fu::dispatched_status(pool.for_n(layout.lengths.extent(0), [&](std::size_t segment, std::size_t) noexcept {
        modality_t const modality = layout.modality[segment];
        for (u32_t cell = 0; cell != layout.lengths[segment]; ++cell) {
            u32_t temporal = 0, height = 0, width = 0;
            switch (modality) {
            case modality_t::text_k:
            case modality_t::audio_k: temporal = cell; break;
            case modality_t::image_k: {
                u32_t const columns = image_shapes[segment, 1];
                if (columns == 0u) continue;
                height = cell / columns, width = cell % columns;
                break;
            }
            case modality_t::video_k: {
                u32_t const columns = video_shapes[segment, 2];
                u32_t const groups_per_frame = static_cast<u32_t>(video_shapes[segment, 1]) * columns;
                if (groups_per_frame == 0u) continue;
                u32_t const planar = cell % groups_per_frame;
                temporal = cell / groups_per_frame * tube_frames;
                height = planar / columns, width = planar % columns;
                break;
            }
            }
            std::size_t const row = layout.packed_offsets[segment] + cell;
            coords[row, 0] = static_cast<i16_t>(temporal);
            coords[row, 1] = static_cast<i16_t>(height);
            coords[row, 2] = static_cast<i16_t>(width);
        }
    }));
}

/** The angles of row @p row 's @p pairs rotary pairs into @p angle , each coordinate clamped into
 *  its grid, temporal pairs first, with their cosines and sines behind them. */
template <a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t rope_turns(std::size_t row, std::size_t pairs, i16r2_view_t coords,
                                                   rope_grids_t angles, f32_t* angle) noexcept {
    f32_t *const cosine = angle + pairs, *const sine = cosine + pairs;
    f32r2_view_t const grids[3] = {angles.temporal, angles.height, angles.width};
    std::size_t gathered = 0;
    for (std::size_t axis = 0; axis != 3; ++axis) {
        i16_t const coordinate = coords[row, axis];
        std::size_t position = coordinate > 0 ? static_cast<std::size_t>(coordinate) : 0;
        if (position >= grids[axis].extent(0)) position = grids[axis].extent(0) - 1u;
        std::memcpy(angle + gathered, grids[axis].row(position).data(), grids[axis].extent(1) * sizeof(f32_t));
        gathered += grids[axis].extent(1);
    }
    nk_status_t const status = elementwise_kit_type_::cosine_f32(angle, pairs, cosine, nullptr);
    return status == nk_success_k ? elementwise_kit_type_::sine_f32(angle, pairs, sine, nullptr) : status;
}

/** Rotate row @p row 's @p heads head vectors from column @p role_offset in place: the NeoX
 *  split-half pair @c (k,k+head_width/2) turns by its angle at the row's @c (t,h,w) , each
 *  coordinate clamped into its grid. The row's angles gather into @p wide , temporal pairs first,
 *  their cosines and sines follow them, and every head turns by both. A kit without NumKong's
 *  rotation widens each head behind them and turns its halves with two fused multiplies each. */
template <a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t mrope(bf16r2_span_t values, std::size_t row, u32_t role_offset, u32_t heads,
                                              u32_t head_width, i16r2_view_t coords, rope_grids_t angles,
                                              f32r1_span_t wide) noexcept {
    std::size_t const pairs = head_width / 2u;
    f32_t *const angle = wide.data(), *const cosine = angle + pairs, *const sine = cosine + pairs;
    nk_status_t status = rope_turns<elementwise_kit_type_>(row, pairs, coords, angles, angle);
    nk_bf16_t* const rotated = values.row(row).data() + role_offset;
    if constexpr (a_rope_rotating_kit<elementwise_kit_type_>) {
        std::size_t const stride = values.extent(1) * sizeof(nk_bf16_t);
        if (status == nk_success_k)
            status = elementwise_kit_type_::rope_bf16(rotated, cosine, sine, rotated, 1, heads, head_width, stride,
                                                      stride, nullptr);
    }
    else {
        f32_t *const low = sine + pairs, *const high = low + pairs, *const turned = high + pairs;
        f32_t const one = 1.0f, zero = 0.0f, minus_one = -1.0f;
        for (u32_t head = 0; status == nk_success_k && head != heads; ++head) {
            nk_bf16_t* const vector = rotated + static_cast<std::size_t>(head) * head_width;
            status = elementwise_kit_type_::cast(vector, nk_bf16_k, low, nk_f32_k, head_width, nullptr);
            if (status == nk_success_k) // turned = low·sine + high·cosine
                status = elementwise_kit_type_::fma_f32(low, sine, low, pairs, &one, &zero, turned, nullptr);
            if (status == nk_success_k)
                status = elementwise_kit_type_::fma_f32(high, cosine, turned, pairs, &one, &one, turned, nullptr);
            if (status == nk_success_k) // low = low·cosine − high·sine
                status = elementwise_kit_type_::fma_f32(high, sine, high, pairs, &one, &zero, high, nullptr);
            if (status == nk_success_k)
                status = elementwise_kit_type_::fma_f32(low, cosine, high, pairs, &one, &minus_one, low, nullptr);
            if (status == nk_success_k)
                status = elementwise_kit_type_::cast(low, nk_f32_k, vector, nk_bf16_k, pairs, nullptr);
            if (status == nk_success_k)
                status = elementwise_kit_type_::cast(turned, nk_f32_k, vector + pairs, nk_bf16_k, pairs, nullptr);
        }
    }
    return status;
}

/** Quantize row @p row of @p values by its own @c max_abs/240 into @p shadow , keeping the scale in
 *  @p token_scales : a BFloat16 row widens into @p wide first, a Float32 one is read in place, and
 *  the scaled row lands in @p wide before it narrows. */
template <a_host_elementwise_kit elementwise_kit_type_, typename value_type_>
[[nodiscard]] inline static nk_status_t quantize_tokens_e4m3(nk::tensor_view<value_type_, 2> values, std::size_t row,
                                                             e4m3r2_span_t shadow, f32r1_span_t token_scales,
                                                             f32r1_span_t wide) noexcept {
    std::size_t const width = values.extent(1);
    f32_t const* source = wide.data();
    nk_status_t status = nk_success_k;
    if constexpr (std::is_same_v<value_type_, f32_t>) source = values.row(row).data();
    else status = elementwise_kit_type_::cast(values.row(row).data(), nk_bf16_k, wide.data(), nk_f32_k, width, nullptr);
    f32_t lowest = 0.0f, highest = 0.0f;
    nk_size_t lowest_index = 0, highest_index = 0;
    if (status == nk_success_k)
        status = elementwise_kit_type_::reduce_f32(source, width, sizeof(f32_t), &lowest, &lowest_index, &highest,
                                                   &highest_index, nullptr);
    f32_t const scale = std::fmax(std::fmax(-lowest, highest) / e4m3_range_k, e4m3_descale_floor_k);
    f32_t const inverse = 1.0f / scale, shift = 0.0f;
    token_scales[row] = scale;
    if (status == nk_success_k)
        status = elementwise_kit_type_::scale_f32(source, width, &inverse, &shift, wide.data(), nullptr);
    if (status == nk_success_k)
        status = elementwise_kit_type_::cast(wide.data(), nk_f32_k, shadow.row(row).data(), nk_e4m3_k, width, nullptr);
    return status;
}

/** Row @p row of @c values=products·weight_descale·token_scales+residual , narrowed: the
 *  residual widens into @p wide and the products blend into it there; an empty @p residual drops
 *  its term. */
template <a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t rescale_tokens(f32r2_view_t products, std::size_t row,
                                                       f32r1_view_t token_scales, f32_t weight_descale,
                                                       bf16r2_view_t residual, bf16r2_span_t values,
                                                       f32r1_span_t wide) noexcept {
    std::size_t const width = values.extent(1);
    f32_t const weight = weight_descale * token_scales[row], one = 1.0f, zero = 0.0f;
    f32_t const* const product = products.row(row).data();
    nk_status_t status = nk_success_k;
    if (residual.empty())
        status = elementwise_kit_type_::scale_f32(product, width, &weight, &zero, wide.data(), nullptr);
    else {
        status = elementwise_kit_type_::cast(residual.row(row).data(), nk_bf16_k, wide.data(), nk_f32_k, width,
                                             nullptr);
        if (status == nk_success_k)
            status = elementwise_kit_type_::blend_f32(product, wide.data(), width, &weight, &one, wide.data(), nullptr);
    }
    if (status == nk_success_k)
        status = elementwise_kit_type_::cast(wide.data(), nk_f32_k, values.row(row).data(), nk_bf16_k, width, nullptr);
    return status;
}

/** The host spellings @ref rescale takes its arithmetic through. */
struct host_scalars_t {
    static f32_t fma(f32_t a, f32_t b, f32_t c) noexcept { return std::fma(a, b, c); }
    static f32_t frexp(f32_t value, int* exponent) noexcept { return std::frexp(value, exponent); }
    static f32_t power_of_two(int exponent) noexcept {
        return std::bit_cast<f32_t>(static_cast<u32_t>(exponent + 127) << 23);
    }
};

/** One token's rescale of its E4M3 sums on a host. */
using host_rescale_t = rescale<host_scalars_t>;

/** Row @p sums of @p columns rescaled by @p rescaled , plus the Float32 @p addend where it is not
 *  null: one pass through the kit where the three factors multiply to a normal Float32, one per
 *  factor at the edges, so no partial product leaves Float32 if the result is finite. */
template <a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t rescale_row(f32_t* sums, std::size_t columns, host_rescale_t rescaled,
                                                    f32_t const* addend) noexcept {
    f32_t const one = 1.0f, zero = -0.0f, weight = rescaled.first * rescaled.second * rescaled.third;
    auto const last = [&](f32_t const& factor) noexcept {
        return addend ? elementwise_kit_type_::blend_f32(sums, addend, columns, &factor, &one, sums, nullptr)
                      : elementwise_kit_type_::scale_f32(sums, columns, &factor, &zero, sums, nullptr);
    };
    if (std::isnormal(weight)) return last(weight);
    nk_status_t status = elementwise_kit_type_::scale_f32(sums, columns, &rescaled.first, &zero, sums, nullptr);
    if (status == nk_success_k)
        status = elementwise_kit_type_::scale_f32(sums, columns, &rescaled.second, &zero, sums, nullptr);
    return status == nk_success_k ? last(rescaled.third) : status;
}

/** Whether an element-wise kit has NumKong's Float32 rotation; a fused product composes one
 *  without it. */
template <typename elementwise_kit_type_>
concept a_rope_f32_rotating_kit = requires { elementwise_kit_type_::rope_f32; };

/** Turn @p heads Float32 head vectors of @p head_width from @p rotated in place by the NeoX
 *  split-half @p cosine and @p sine , with two fused multiplies per half, through @p turned . */
template <a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t turn_heads_f32(f32_t* rotated, std::size_t heads, std::size_t head_width,
                                                       f32_t const* cosine, f32_t const* sine, f32_t* turned) noexcept {
    std::size_t const pairs = head_width / 2;
    f32_t const one = 1.0f, zero = 0.0f, minus_one = -1.0f;
    nk_status_t status = nk_success_k;
    for (std::size_t head = 0; status == nk_success_k && head != heads; ++head) {
        f32_t *const low = rotated + head * head_width, *const high = low + pairs;
        // turned = low × sine + high × cosine, then low = low × cosine − high × sine
        status = elementwise_kit_type_::fma_f32(low, sine, sine, pairs, &one, &zero, turned, nullptr);
        if (status == nk_success_k)
            status = elementwise_kit_type_::fma_f32(high, cosine, turned, pairs, &one, &one, turned, nullptr);
        if (status == nk_success_k)
            status = elementwise_kit_type_::fma_f32(high, sine, sine, pairs, &one, &zero, high, nullptr);
        if (status == nk_success_k)
            status = elementwise_kit_type_::fma_f32(low, cosine, high, pairs, &one, &minus_one, low, nullptr);
        if (status == nk_success_k) std::memcpy(high, turned, pairs * sizeof(f32_t));
    }
    return status;
}

/** The Float32 sums of rows @c [first,first+count) of @p a against @p packed into @p tile , each
 *  E4M3 row rescaled by its token's scale and the pack's descale; BFloat16 sums stay unscaled. */
template <a_products_kit products_kit_type_, a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t product_tile(scaled_rows_view<typename products_kit_type_::scalar_t> a,
                                                     scaled_pack_view_t packed, std::size_t first, std::size_t count,
                                                     std::size_t columns, f32r2_span_t tile) noexcept {
    if (nk_status_t const multiplied = products_kit_type_::multiply(
            a.values.row(first).data(), packed.bytes.data(), tile.data(), count, columns, a.values.extent(1),
            a.values.stride_bytes(0), tile.stride_bytes(0), nullptr, 0, nullptr);
        multiplied != nk_success_k)
        return multiplied;
    nk_status_t status = nk_success_k;
    if constexpr (std::is_same_v<typename products_kit_type_::scalar_t, nk_e4m3_t>)
        for (std::size_t row = 0; status == nk_success_k && row != count; ++row)
            status = rescale_row<elementwise_kit_type_>(tile.row(row).data(), columns,
                                                        {packed.descale[0], a.scales[first + row], 0}, nullptr);
    return status;
}

/** Rows @c [first,first+count) of the SwiGLU product: @c silu(gate) · up of @p a against the
 *  @c [gate|up] pack @p packed , finished in @p tile and rounded once into @p silu_up . */
template <a_products_kit products_kit_type_, a_host_elementwise_kit elementwise_kit_type_>
[[nodiscard]] inline static nk_status_t swiglu_product_tile(scaled_rows_view<typename products_kit_type_::scalar_t> a,
                                                            scaled_pack_view_t packed, std::size_t first,
                                                            std::size_t count, f32r2_span_t tile,
                                                            bf16r2_span_t silu_up) noexcept {
    std::size_t const features = silu_up.extent(1), stride = tile.stride_bytes(0);
    nk_status_t status = product_tile<products_kit_type_, elementwise_kit_type_>(a, packed, first, count, 2 * features,
                                                                                 tile);
    f32_t* const sums = tile.data();
    if (status == nk_success_k)
        status = elementwise_kit_type_::swiglu_f32(sums, sums + features, sums, count, features, stride, stride, stride,
                                                   1.0f, 1.0f, nullptr);
    for (std::size_t row = 0; status == nk_success_k && row != count; ++row)
        status = elementwise_kit_type_::cast(tile.row(row).data(), nk_f32_k, silu_up.row(first + row).data(), nk_bf16_k,
                                             features, nullptr);
    return status;
}

/** Rows @c [first,first+count) of the residual product, @c a · Bᵀ plus @p residual : a BFloat16
 *  product adds its Float32 residual into Float32 @p output , an E4M3 one widens its BFloat16
 *  residual into @p wide , folds it into the rescale and rounds once into BFloat16 @p output . */
template <a_products_kit products_kit_type_, a_host_elementwise_kit elementwise_kit_type_, typename residual_type_>
[[nodiscard]] inline static nk_status_t residual_product_tile(scaled_rows_view<typename products_kit_type_::scalar_t> a,
                                                              scaled_pack_view_t packed, std::size_t first,
                                                              std::size_t count, f32r2_span_t tile,
                                                              nk::tensor_view<residual_type_, 2> residual,
                                                              nk::tensor_span<residual_type_, 2> output,
                                                              f32r1_span_t wide) noexcept {
    std::size_t const columns = output.extent(1);
    if constexpr (std::is_same_v<residual_type_, f32_t>) {
        nk_status_t status = product_tile<products_kit_type_, elementwise_kit_type_>(a, packed, first, count, columns,
                                                                                     tile);
        for (std::size_t row = 0; status == nk_success_k && row != count; ++row)
            status = elementwise_kit_type_::sum_f32(tile.row(row).data(), residual.row(first + row).data(), columns,
                                                    output.row(first + row).data(), nullptr);
        return status;
    }
    else {
        if (nk_status_t const multiplied = products_kit_type_::multiply(
                a.values.row(first).data(), packed.bytes.data(), tile.data(), count, columns, a.values.extent(1),
                a.values.stride_bytes(0), tile.stride_bytes(0), nullptr, 0, nullptr);
            multiplied != nk_success_k)
            return multiplied;
        nk_status_t status = nk_success_k;
        for (std::size_t row = 0; status == nk_success_k && row != count; ++row) {
            f32_t* const sums = tile.row(row).data();
            status = elementwise_kit_type_::cast(residual.row(first + row).data(), nk_bf16_k, wide.data(), nk_f32_k,
                                                 columns, nullptr);
            if (status == nk_success_k)
                status = rescale_row<elementwise_kit_type_>(sums, columns,
                                                            {packed.descale[0], a.scales[first + row], 0}, wide.data());
            if (status == nk_success_k)
                status = elementwise_kit_type_::cast(sums, nk_f32_k, output.row(first + row).data(), nk_bf16_k, columns,
                                                     nullptr);
        }
        return status;
    }
}

/** Rows @c [first,first+count) of the Q|K|V product: every Q and K head of @p head_width
 *  RMS-normalized with @p epsilon and turned by M-RoPE at the row's coordinates, in Float32, then
 *  the whole row rounded once into @p qkv , BFloat16 or E4M3; @p wide holds one row's angles and,
 *  for a kit without NumKong's Float32 rotation, its turned halves. */
template <a_products_kit products_kit_type_, a_host_elementwise_kit elementwise_kit_type_, typename qkv_type_>
    requires std::same_as<qkv_type_, nk_bf16_t> || std::same_as<qkv_type_, nk_e4m3_t>
[[nodiscard]] inline static nk_status_t qk_norm_rope_product_tile(
    scaled_rows_view<typename products_kit_type_::scalar_t> a, scaled_pack_view_t packed, std::size_t first,
    std::size_t count, f32r2_span_t tile, rope_grids_t angles, i16r2_view_t coords, std::size_t head_width,
    f32_t epsilon, nk::tensor_span<qkv_type_, 2> qkv, f32r1_span_t wide) noexcept {
    constexpr nk_dtype_t qkv_dtype_k = std::same_as<qkv_type_, nk_bf16_t> ? nk_bf16_k : nk_e4m3_k;
    std::size_t const columns = qkv.extent(1), heads = columns / (3 * head_width), pairs = head_width / 2;
    std::size_t const stride = tile.stride_bytes(0);
    nk_status_t status = product_tile<products_kit_type_, elementwise_kit_type_>(a, packed, first, count, columns,
                                                                                 tile);
    if (status == nk_success_k)
        status = elementwise_kit_type_::rmsnorm_f32(tile.data(), nullptr, tile.data(), count, 2 * heads, head_width,
                                                    stride, stride, epsilon, nullptr);
    f32_t *const angle = wide.data(), *const cosine = angle + pairs, *const sine = cosine + pairs;
    for (std::size_t row = 0; status == nk_success_k && row != count; ++row) {
        f32_t* const rotated = tile.row(row).data();
        status = rope_turns<elementwise_kit_type_>(first + row, pairs, coords, angles, angle);
        if constexpr (a_rope_f32_rotating_kit<elementwise_kit_type_>) {
            if (status == nk_success_k)
                status = elementwise_kit_type_::rope_f32(rotated, cosine, sine, rotated, 1, 2 * heads, head_width,
                                                         stride, stride, nullptr);
        }
        else if (status == nk_success_k)
            status = turn_heads_f32<elementwise_kit_type_>(rotated, 2 * heads, head_width, cosine, sine, sine + pairs);
        if (status == nk_success_k)
            status = elementwise_kit_type_::cast(rotated, nk_f32_k, qkv.row(first + row).data(), qkv_dtype_k, columns,
                                                 nullptr);
    }
    return status;
}

#pragma endregion Entries

} // namespace unum::uform::encoder
