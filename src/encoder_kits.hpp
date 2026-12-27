/**
 *  @file src/encoder_kits.hpp
 *  @author Ash Vardanian
 *  @date December 21, 2026
 *  @brief The kits each CPU and GPU class runs a scalar on: the pick of each family's ladder under
 *      the class's NumKong mask, named once for the class units and the tests.
 */
#pragma once

#include "uform/encoder/ram_kits.hpp"  // `products_ladder`, `attention_ladder`, `elementwise_ladder`
#include "uform/encoder/vram_kits.hpp" // `vram_products_ladder`, `vram_attention_ladder`, `vram_elementwise_ladder`

#include "lib.hpp" // `cpu_class_t`, `gpu_class_t`, `numkong_capabilities_of`

namespace unum::uform {

template <encoder::a_product_scalar scalar_, cpu_class_t cpu_class_>
using products_kit_of = typename encoder::products_ladder<scalar_, numkong_capabilities_of(cpu_class_)>::kit_t;
template <encoder::a_product_scalar scalar_, cpu_class_t cpu_class_>
using attention_kit_of = typename encoder::attention_ladder<scalar_, numkong_capabilities_of(cpu_class_)>::kit_t;
template <cpu_class_t cpu_class_>
using elementwise_kit_of = typename encoder::elementwise_ladder<numkong_capabilities_of(cpu_class_)>::kit_t;

template <encoder::a_product_scalar scalar_, gpu_class_t gpu_class_>
using vram_products_kit_of =
    typename encoder::vram_products_ladder<scalar_, numkong_capabilities_of(gpu_class_)>::kit_t;
template <encoder::a_product_scalar scalar_, gpu_class_t gpu_class_>
using vram_attention_kit_of =
    typename encoder::vram_attention_ladder<scalar_, numkong_capabilities_of(gpu_class_)>::kit_t;
template <gpu_class_t gpu_class_>
using vram_elementwise_kit_of = typename encoder::vram_elementwise_ladder<numkong_capabilities_of(gpu_class_)>::kit_t;

} // namespace unum::uform
