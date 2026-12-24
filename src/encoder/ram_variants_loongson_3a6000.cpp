/**
 *  @file src/encoder/ram_variants_loongson_3a6000.cpp
 *  @author Ash Vardanian
 *  @date December 22, 2026
 *  @brief The loongson_3a6000 unit: its encoder variant runs the LASX BFloat16 kits, or answers no
 *      table where they match its parent's.
 */

#include "encoder_specializations.hpp"

template struct uf::encoder_class_tables<uf::vendored_residency_t::ram_k, uf::cpu_class_t::loongson_3a6000_k>;
template struct uf::host_class_tables<uf::cpu_class_t::loongson_3a6000_k>;
