/**
 *  @file src/encoder/vram_entries_nvidia.cpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The NVIDIA entries kit @ref vram_nvidia_entries_kit_t : copies and fills through the CUDA
 *      driver, and launches by name of the kernels @c vram_kernels_nvidia.cu and
 *      @c vram_products_nvidia.cu compile device-only.
 *
 *  Compiled host-only, so no NVCC host pass registers a fatbin with the CUDA runtime, and every
 *  call goes through the driver table this unit loads at its first entry, so nothing links
 *  @c libcuda . Each device loads the bundle once, into its primary context at the first launch on
 *  it, and keeps it for the life of the process, as the runtime keeps a registered fatbin, while
 *  the fused products' bundle loads into tables its caller owns and unloads with them. Every entry
 *  runs in the current context, the primary context of the device the executor selected, where the
 *  executor also opened or adopted its stream for that device, and every allocation the executor's
 *  policies make or free lands on that device too.
 */
#include <cstdint> // `std::uintptr_t` — the operands' alignment

#include <bit> // `std::bit_cast` — device addresses

#include <numkong/capabilities.h> // `nk_capabilities_detected_cuda`, `nk_capabilities_compiled_cuda`
#include <numkong/dots/serial.h>  // `nk_cross_packed_buffer_header_t` — the packed operands' sizes

#include "uform/encoder/vram_kits.hpp" // `vram_nvidia_entries_kit_t`, `segment_layout_t`, `entries_block_threads_k`

#include "encoder/vram_records_nvidia.hpp" // `blackwell_record`, datacenter Blackwell's launch records

#include "lib.hpp" // `gpu_runtime` - the driver and the bundle's tables

namespace fu = ashvardanian::forkunion;
namespace ue = unum::uform::encoder;
namespace util = unum::uform::utilities;
using namespace ue;
using util::b8_t;
using util::bytes_span_t;
using util::bytes_view_t;
using util::cuda_api_t;
using util::cuda_device_address_t;
using util::cuda_function_handle_t;
using util::cuda_result_t;
using util::cuda_stream_handle_t;
using util::divide_round_up;
using util::u8_t;

/** The bundle's bytes, linked in by the assembler stub @c uform_gpu_bundle writes. */
extern "C" b8_t const uform_encoder_nvidia_bundle_start[], uform_encoder_nvidia_bundle_end[];

/** The bundle's kernels, in the order of @ref kernel_names_k . */
enum class kernel_t : std::size_t {
    fill_layout_k,
    fill_coords_k,
    gather_bytes_k,
    stage_patches_k,
    stage_frames_k,
    mrope_k,
    choose_bytes_k,
    quantize_bf16_tokens_k,
    quantize_f32_tokens_k,
    rescale_tokens_k,
    count_k,
};

static char const* const kernel_names_k[] = {
    "uform_fill_layout_kernel",    "uform_fill_coords_kernel",          "uform_gather_bytes_kernel",
    "uform_stage_patches_kernel",  "uform_stage_frames_kernel",         "uform_mrope_kernel",
    "uform_choose_bytes_kernel",   "uform_quantize_bf16_tokens_kernel", "uform_quantize_f32_tokens_kernel",
    "uform_rescale_tokens_kernel",
};

/** The leading kernels of @ref kernel_names_k the bundle carries, the E4M3 ones only when kept. */
static constexpr std::size_t bundled_kernels_k = uf::encoder_dtype_compiled(uform_scalar_e4m3_k)
                                                     ? std::size(kernel_names_k)
                                                     : static_cast<std::size_t>(kernel_t::quantize_bf16_tokens_k);

/** The driver every entry calls through, the GPU runtime's; empty without one. */
[[nodiscard]] static cuda_api_t const& driver_() noexcept { return uf::gpu_drivers().cuda; }

using stream_t = vram_nvidia_entries_kit_t::stream_t;

/** Run @p enqueue on @p stream in the current context, the bound device's, and report its
 *  result. */
template <typename enqueue_type_>
[[nodiscard]] static nk_status_t in_context_(stream_t& stream, enqueue_type_ const& enqueue) noexcept {
    cuda_api_t const& driver = stream.handle.api();
    if (!driver) return nk_device_code_mismatch_k;
    return enqueue(driver, static_cast<cuda_stream_handle_t>(stream.handle)) == util::cuda_success_k
               ? nk_success_k
               : nk_device_code_mismatch_k;
}

/** Load @p bundle on @p device into @p module , and the function of each of @p names into
 *  @p into . */
[[nodiscard]] static util::status_t load_bundle_(cuda_api_t const& driver, int device, bytes_view_t bundle,
                                                 std::span<char const* const> names, util::cuda_module_t& module,
                                                 std::span<cuda_function_handle_t> into) noexcept {
    if (names.size() > into.size())
        return util::status_t {util::status_code_t::internal_k, "The bundle lists more kernels than fit"};
    auto [loaded, status] = util::cuda_module_t::load(driver, device, bundle);
    if (status.failed()) return util::status_t {status};
    module = std::move(loaded);
    for (std::size_t index = 0; index != names.size(); ++index)
        if (!(into[index] = module.function(names[index])))
            return util::status_t {util::status_code_t::device_k, "The bundle lacks a kernel"};
    return util::status_t {};
}

/** The functions of the bundle on @p stream 's device, which its kernel tables load there on first
 *  use. */
[[nodiscard]] static cuda_result_t functions_of_(stream_t& stream,
                                                 std::span<cuda_function_handle_t const>& functions) noexcept {
    cuda_api_t const& driver = stream.handle.api();
    int const device = static_cast<int>(stream.ordinal);
    auto const load = [&](util::cuda_module_t& module, std::span<cuda_function_handle_t> into) noexcept {
        bytes_view_t const bundle {uform_encoder_nvidia_bundle_start, uform_encoder_nvidia_bundle_end};
        return load_bundle_(driver, device, bundle, std::span {kernel_names_k}.first(bundled_kernels_k), module, into);
    };
    if (!stream.kernels || stream.kernels->on(stream.ordinal, load, functions).failed())
        return util::cuda_error_no_binary_for_gpu_k;
    return util::cuda_success_k;
}

/** Launch @p kernel over @p blocks blocks of @p threads on @p stream ; each argument is passed as
 *  the exact type of the kernel's parameter, as the driver copies its bytes. */
template <a_trivially_copyable... argument_types_>
[[nodiscard]] static nk_status_t launch_(kernel_t kernel, unsigned blocks, unsigned threads, stream_t& stream,
                                         argument_types_... arguments) noexcept {
    void* addresses[] = {static_cast<void*>(&arguments)...}; // vendor-boundary: the launch takes argument addresses
    return in_context_(stream, [&](cuda_api_t const& driver, cuda_stream_handle_t native) {
        std::span<cuda_function_handle_t const> functions;
        if (cuda_result_t const result = functions_of_(stream, functions); result != util::cuda_success_k)
            return result;
        util::cuda_launch_config_t config;
        config.grid_x = blocks, config.block_x = threads, config.stream = native;
        return driver.launch_kernel(&config, functions[std::size_t(kernel)], addresses, nullptr);
    });
}

/** The products bundle's bytes, linked in by the assembler stub @c uform_gpu_bundle writes. */
extern "C" b8_t const uform_products_nvidia_bundle_start[], uform_products_nvidia_bundle_end[];

/** The products bundle's kernels, in the order of @ref product_names_k . */
enum class product_t : std::size_t {
    swiglu_k,
    swiglu_stash_k,
    residual_k,
    qk_norm_rope_k,
    qk_norm_rope_stash_k,
    swiglu_backward_k,
    swiglu_e4m3_k,
    residual_e4m3_k,
    qk_norm_rope_e4m3_k,
};

static char const* const product_names_k[] = {"uform_swiglu_product_bf16_ampere_kernel",
                                              "uform_swiglu_product_stash_bf16_ampere_kernel",
                                              "uform_residual_product_bf16_ampere_kernel",
                                              "uform_qk_norm_rope_product_bf16_ampere_kernel",
                                              "uform_qk_norm_rope_product_stash_bf16_ampere_kernel",
                                              "uform_swiglu_backward_product_bf16_ampere_kernel",
                                              "uform_swiglu_product_e4m3_ampere_kernel",
                                              "uform_residual_product_e4m3_ampere_kernel",
                                              "uform_qk_norm_rope_product_e4m3_ampere_kernel"};

/** The datacenter Blackwell twins of @ref product_names_k , in the same order, which only that
 *  family's code object of the bundle carries. */
static char const* const blackwell_product_names_k[] = {"uform_swiglu_product_bf16_blackwell_kernel",
                                                        "uform_swiglu_product_stash_bf16_blackwell_kernel",
                                                        "uform_residual_product_bf16_blackwell_kernel",
                                                        "uform_qk_norm_rope_product_bf16_blackwell_kernel",
                                                        "uform_qk_norm_rope_product_stash_bf16_blackwell_kernel",
                                                        "uform_swiglu_backward_product_bf16_blackwell_kernel",
                                                        "uform_swiglu_product_e4m3_blackwell_kernel",
                                                        "uform_residual_product_e4m3_blackwell_kernel",
                                                        "uform_qk_norm_rope_product_e4m3_blackwell_kernel"};

static_assert(std::size(product_names_k) == std::size(blackwell_product_names_k) &&
                  2 * std::size(product_names_k) == vram_nvidia_entries_kit_t::products_t::count_k,
              "Every fused product has one entry per tier in a tower's table");

/** The leading products of @ref product_names_k the bundle carries, with E4M3 only when kept. */
static constexpr std::size_t bundled_products_k = uf::encoder_dtype_compiled(uform_scalar_e4m3_k)
                                                      ? std::size(product_names_k)
                                                      : static_cast<std::size_t>(product_t::swiglu_e4m3_k);

/** Columns of one output tile of the fused products, which every tier walks. */
static constexpr std::size_t product_tile_k = 128;

/** Threads of a block of the Ampere tier, NumKong's four warps, and of the Hopper one, its two
 *  warpgroups. */
static constexpr unsigned ampere_threads_k = 128, hopper_threads_k = 256;

/** Blocks of a fused product over @p rows rows and @p columns columns, one per output tile. */
[[nodiscard]] static unsigned product_blocks_(std::size_t rows, std::size_t columns) noexcept {
    return static_cast<unsigned>(divide_round_up(rows, product_tile_k) * (columns / product_tile_k));
}

/** Whether a packed B operand of @p packed bytes holds at least NumKong's header, and every one of
 *  @p views starts and strides its rows on 16 bytes, as the products' copies need. */
template <nk::a_readable_tensor... view_types_>
[[nodiscard]] static nk_status_t product_operands_(util::b8r1_view_t packed, view_types_ const&... views) noexcept {
    if (packed.extent(0) < sizeof(nk_cross_packed_buffer_header_t)) return nk_unexpected_dimensions_k;
    std::uintptr_t const addresses = (std::bit_cast<std::uintptr_t>(packed.data()) | ... |
                                      (std::bit_cast<std::uintptr_t>(views.data()) | views.stride_bytes(0)));
    return addresses & 15 ? nk_misaligned_k : nk_success_k;
}

/** Launch @p function on @p stream 's device over @p blocks blocks of @p threads , with
 *  @p shared_bytes of dynamic shared memory, each argument passed as the exact type of its
 *  kernel parameter, whose bytes the driver copies. */
template <a_trivially_copyable... argument_types_>
[[nodiscard]] static nk_status_t launch_function_(cuda_function_handle_t function, unsigned blocks, unsigned threads,
                                                  unsigned shared_bytes, stream_t& stream,
                                                  argument_types_... arguments) noexcept {
    if (!function) return nk_missing_kernel_k;
    void* addresses[] = {static_cast<void*>(&arguments)...}; // vendor-boundary: the launch takes argument addresses
    return in_context_(stream, [&](cuda_api_t const& driver, cuda_stream_handle_t native) {
        util::cuda_launch_config_t config;
        config.grid_x = blocks, config.block_x = threads, config.shared_bytes = shared_bytes, config.stream = native;
        return driver.launch_kernel(&config, function, addresses, nullptr);
    });
}

/** Launch product @p product of @p products over the @p columns rows of @p packed against @p a ,
 *  one block per output tile, then @p arguments : its datacenter Blackwell @c tcgen05 twin where
 *  the table holds one, its record built by the host with the maps of both operands, else the
 *  Ampere tile, which also takes an empty depth, as the twin would commit no sums to drain. */
template <a_product_scalar scalar_type_, a_trivially_copyable... argument_types_>
[[nodiscard]] static nk_status_t launch_product_(vram_nvidia_entries_kit_t::products_t const& products,
                                                 product_t product, std::size_t columns, stream_t& stream,
                                                 nk::tensor_view<scalar_type_, 2> a, util::b8r1_view_t packed,
                                                 argument_types_... arguments) noexcept {
    unsigned const blocks = product_blocks_(a.extent(0), columns);
    cuda_function_handle_t const blackwell = products.functions[std::size(product_names_k) + std::size_t(product)];
    if (!blackwell || a.extent(1) == 0)
        return launch_function_(products.functions[std::size_t(product)], blocks, products.threads, 0, stream, a,
                                packed, arguments...);
    blackwell_record_t record;
    if (nk_status_t const built = blackwell_record(record, a.data(), a.extent(0), a.stride_bytes(0), packed.data(),
                                                   columns, a.extent(1), sizeof(scalar_type_));
        built != nk_success_k)
        return built;
    return launch_function_(blackwell, blocks, blackwell_threads_k, blackwell_shared_bytes_k, stream, a, record,
                            arguments...);
}

/** Blocks for a grid-stride walk over @p total items. */
[[nodiscard]] static unsigned stride_blocks_(std::size_t total) noexcept {
    std::size_t const blocks = divide_round_up(total, entries_block_threads_k);
    return static_cast<unsigned>(blocks == 0                          ? 1
                                 : blocks < entries_grid_blocks_max_k ? blocks
                                                                      : entries_grid_blocks_max_k);
}

nk_allocator_t ue::vram_nvidia_entries_kit_t::policy(stream_t&) noexcept {
    if (!driver_()) return {};
    // Weights live as long as their model, on no stream: a blocking allocation with the device
    // bound, and the blocking free that pairs with it
    nk_allocator_t policy {};
    policy.allocate = [](nk_size_t bytes, void*, nk_stream_t) noexcept -> void* {
        cuda_device_address_t address = 0;
        return driver_().allocate(&address, bytes) == util::cuda_success_k ? std::bit_cast<void*>(address) : nullptr;
    };
    policy.free = [](void* pointer, nk_size_t, void*, nk_stream_t) noexcept {
        [[maybe_unused]] cuda_result_t const freed = driver_().free(std::bit_cast<cuda_device_address_t>(pointer));
    };
    return policy;
}

void ue::vram_nvidia_entries_kit_t::bind(std::size_t vendor_ordinal) noexcept {
    [[maybe_unused]] cuda_result_t const bound = util::cuda_set_device(driver_(), static_cast<int>(vendor_ordinal));
}

nk_capability_t ue::vram_nvidia_entries_kit_t::capabilities_compiled(util::gpu_device_t const& device) noexcept {
    cuda_api_t& driver = uf::gpu_drivers().cuda;
    int const ordinal = static_cast<int>(device.vendor_ordinal);
    util::cuda_caller_context_t const caller {driver};
    // NumKong selects the current device again after probing, which is device 0 with none bound
    if (driver.retain_device(ordinal) != util::cuda_success_k ||
        util::cuda_set_device(driver, ordinal) != util::cuda_success_k)
        return 0;
    nk_capability_t compiled = 0;
    return nk_capabilities_compiled_cuda(device.vendor_ordinal, &compiled) == nk_success_k ? compiled : 0;
}

nk_status_t ue::vram_nvidia_entries_kit_t::copy(bytes_span_t target, bytes_view_t source, stream_t& stream) noexcept {
    return in_context_(stream, [&](cuda_api_t const& driver, cuda_stream_handle_t native) {
        return driver.copy_async(std::bit_cast<cuda_device_address_t>(target.data()),
                                 std::bit_cast<cuda_device_address_t>(source.data()), source.size(), native);
    });
}

nk_status_t ue::vram_nvidia_entries_kit_t::zero(bytes_span_t target, stream_t& stream) noexcept {
    return in_context_(stream, [&](cuda_api_t const& driver, cuda_stream_handle_t native) {
        return driver.fill_async(std::bit_cast<cuda_device_address_t>(target.data()), 0, target.size(), native);
    });
}

nk_status_t ue::vram_nvidia_entries_kit_t::fill_layout(u32r1_view_t lengths, u32r1_span_t packed_offsets,
                                                       u32r1_span_t pool_offsets, stream_t& stream) noexcept {
    return launch_(kernel_t::fill_layout_k, 1, 1, stream, lengths, packed_offsets, pool_offsets);
}

nk_status_t ue::vram_nvidia_entries_kit_t::fill_coords(segment_layout_t layout, nk::tensor_view<u16_t, 2> image_shapes,
                                                       nk::tensor_view<u16_t, 2> video_shapes, u32_t tube_frames,
                                                       u32_t positions, i16r2_span_t coords,
                                                       stream_t& stream) noexcept {
    return launch_(kernel_t::fill_coords_k, static_cast<unsigned>(layout.lengths.extent(0)), entries_block_threads_k,
                   stream, layout, image_shapes, video_shapes, tube_frames, positions, coords);
}

nk_status_t ue::vram_nvidia_entries_kit_t::gather_bytes(segment_layout_t layout, nk::tensor_view<token_id_t, 1> tokens,
                                                        bf16r2_view_t table, bf16r2_span_t rows,
                                                        stream_t& stream) noexcept {
    return launch_(kernel_t::gather_bytes_k, static_cast<unsigned>(layout.lengths.extent(0)), entries_block_threads_k,
                   stream, layout, tokens, table, rows);
}

nk_status_t ue::vram_nvidia_entries_kit_t::stage_patches(segment_layout_t layout, modality_t target,
                                                         nk::tensor_view<pixel_t, 3> pixels, f32r1_view_t mean,
                                                         f32r1_view_t inverse_std, bf16r2_span_t patches,
                                                         stream_t& stream) noexcept {
    nk::tensor_span<nk_bf16_t, 3> const cells {patches.data(), {patches.extent(0), pixels.extent(1), pixels.extent(2)}};
    return launch_(kernel_t::stage_patches_k, static_cast<unsigned>(layout.lengths.extent(0)), entries_block_threads_k,
                   stream, layout, target, pixels, mean, inverse_std, cells);
}

nk_status_t ue::vram_nvidia_entries_kit_t::stage_frames(segment_layout_t layout, nk::tensor_view<f32_t, 2> samples,
                                                        bf16r2_span_t frames, stream_t& stream) noexcept {
    return launch_(kernel_t::stage_frames_k, static_cast<unsigned>(layout.lengths.extent(0)), entries_block_threads_k,
                   stream, layout, samples, frames);
}

nk_status_t ue::vram_nvidia_entries_kit_t::mrope(bf16r2_span_t values, u32_t role_offset, u32_t heads, u32_t head_width,
                                                 i16r2_view_t coords, rope_grids_t angles, stream_t& stream) noexcept {
    return launch_(kernel_t::mrope_k, stride_blocks_(values.extent(0) * (head_width / 2u)), entries_block_threads_k,
                   stream, values, angles, coords, heads, head_width, role_offset);
}

nk_status_t ue::vram_nvidia_entries_kit_t::choose_bytes(f32r2_view_t logits, offered_choices_t choices,
                                                        f32r1_span_t probabilities, stream_t& stream) noexcept {
    return launch_(kernel_t::choose_bytes_k, stride_blocks_(logits.extent(0)), entries_block_threads_k, stream, logits,
                   choices, probabilities);
}

nk_status_t ue::vram_nvidia_entries_kit_t::quantize_tokens_e4m3(bf16r2_view_t values, e4m3r2_span_t shadow,
                                                                f32r1_span_t token_scales, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    return launch_(kernel_t::quantize_bf16_tokens_k, static_cast<unsigned>(values.extent(0)), entries_block_threads_k,
                   stream, values, shadow, token_scales);
}

nk_status_t ue::vram_nvidia_entries_kit_t::quantize_tokens_e4m3(f32r2_view_t values, e4m3r2_span_t shadow,
                                                                f32r1_span_t token_scales, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    return launch_(kernel_t::quantize_f32_tokens_k, static_cast<unsigned>(values.extent(0)), entries_block_threads_k,
                   stream, values, shadow, token_scales);
}

nk_status_t ue::vram_nvidia_entries_kit_t::rescale_tokens(f32r2_view_t products, f32r1_view_t token_scales,
                                                          f32_t weight_descale, bf16r2_view_t residual,
                                                          bf16r2_span_t values, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    return launch_(kernel_t::rescale_tokens_k, stride_blocks_(values.extent(0) * values.extent(1)),
                   entries_block_threads_k, stream, products, token_scales, weight_descale, residual, values);
}

nk_status_t ue::vram_nvidia_entries_kit_t::load_products(products_t& products, stream_t const& stream) noexcept {
    cuda_api_t const& driver = stream.handle.api();
    if (!driver) return nk_device_code_mismatch_k;
    bytes_view_t const bundle {uform_products_nvidia_bundle_start, uform_products_nvidia_bundle_end};
    util::status_t const loaded = load_bundle_(driver, static_cast<int>(stream.ordinal), bundle,
                                               std::span {product_names_k}.first(bundled_products_k), products.module,
                                               products.functions);
    products.threads = ampere_threads_k;
    return loaded.failed() ? nk_device_code_mismatch_k : nk_success_k;
}

nk_status_t ue::vram_nvidia_entries_kit_t::load_hopper_products(products_t& products, stream_t const& stream) noexcept {
    cuda_api_t const& driver = stream.handle.api();
    if (!driver) return nk_device_code_mismatch_k;
    // The BFloat16 products, in the order of their Ampere twins in `product_names_k`
    static char const* const names[] = {"uform_swiglu_product_bf16_hopper_kernel",
                                        "uform_swiglu_product_stash_bf16_hopper_kernel",
                                        "uform_residual_product_bf16_hopper_kernel",
                                        "uform_qk_norm_rope_product_bf16_hopper_kernel",
                                        "uform_qk_norm_rope_product_stash_bf16_hopper_kernel",
                                        "uform_swiglu_backward_product_bf16_hopper_kernel"};
    static_assert(std::size(names) == static_cast<std::size_t>(product_t::swiglu_e4m3_k),
                  "Each Hopper product takes the place of its Ampere twin, so the entries launch either alike");
    bytes_view_t const bundle {uform_products_nvidia_bundle_start, uform_products_nvidia_bundle_end};
    util::status_t const loaded = load_bundle_(driver, static_cast<int>(stream.ordinal), bundle, names, products.module,
                                               products.functions);
    products.threads = hopper_threads_k;
    return loaded.failed() ? nk_device_code_mismatch_k : nk_success_k;
}

nk_status_t ue::vram_nvidia_entries_kit_t::load_blackwell_products(products_t& products,
                                                                   stream_t const& stream) noexcept {
    products_t loaded;
    if (nk_status_t const status = load_products(loaded, stream); status != nk_success_k) return status;
    cuda_api_t const& driver = stream.handle.api();
    util::cuda_caller_context_t const caller {driver};
    // A function's attributes are set in its device's context
    bool configured = util::cuda_set_device(driver, static_cast<int>(stream.ordinal)) == util::cuda_success_k;
    for (std::size_t index = 0; configured && index != bundled_products_k; ++index) {
        cuda_function_handle_t& function = loaded.functions[std::size(product_names_k) + index];
        configured = (function = loaded.module.function(blackwell_product_names_k[index])) &&
                     driver.function_set_attribute(function, util::cuda_function_max_dynamic_shared_bytes_k,
                                                   static_cast<int>(blackwell_shared_bytes_k)) == util::cuda_success_k;
    }
    if (!configured) return nk_device_code_mismatch_k;
    products = std::move(loaded);
    return nk_success_k;
}

nk_status_t ue::vram_nvidia_entries_kit_t::swiglu_product_bf16(products_t const& products,
                                                               ue::scaled_rows_view<nk_bf16_t> a,
                                                               ue::scaled_pack_view_t packed, bf16r2_span_t silu_up,
                                                               f32r2_span_t gate_up, stream_t& stream) noexcept {
    std::size_t const tokens = a.values.extent(0), features = silu_up.extent(1);
    bool const stashed = !gate_up.empty();
    if (silu_up.extent(0) != tokens ||
        (stashed && (gate_up.extent(0) != tokens || gate_up.extent(1) != 2 * features)) ||
        (2 * features) % product_tile_k != 0 || !a.scales.empty() || !packed.descale.empty())
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || features == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed.bytes, a.values, silu_up, gate_up);
        checked != nk_success_k)
        return checked;
    if (!stashed)
        return launch_product_(products, product_t::swiglu_k, 2 * features, stream, a.values, packed.bytes, silu_up);
    return launch_product_(products, product_t::swiglu_stash_k, 2 * features, stream, a.values, packed.bytes, silu_up,
                           gate_up);
}

nk_status_t ue::vram_nvidia_entries_kit_t::residual_product_bf16(products_t const& products,
                                                                 ue::scaled_rows_view<nk_bf16_t> a,
                                                                 ue::scaled_pack_view_t packed, f32r2_view_t residual,
                                                                 f32r2_span_t output, stream_t& stream) noexcept {
    std::size_t const tokens = a.values.extent(0), columns = output.extent(1);
    if (output.extent(0) != tokens || residual.extent(0) != tokens || residual.extent(1) != columns ||
        columns % product_tile_k != 0 || !a.scales.empty() || !packed.descale.empty())
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || columns == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed.bytes, a.values, residual, output);
        checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::residual_k, columns, stream, a.values, packed.bytes, residual, output);
}

nk_status_t ue::vram_nvidia_entries_kit_t::qk_norm_rope_product_bf16(
    products_t const& products, ue::scaled_rows_view<nk_bf16_t> a, ue::scaled_pack_view_t packed,
    f32r2_view_t temporal_angles, f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
    f32_t epsilon, bf16r2_span_t qkv, f32r2_span_t inverse_rms, stream_t& stream) noexcept {
    std::size_t const tokens = a.values.extent(0), heads = qkv.extent(1) / (3 * product_tile_k);
    bool const stashed = !inverse_rms.empty();
    if (qkv.extent(0) != tokens || qkv.extent(1) != 3 * heads * product_tile_k ||
        (stashed && (inverse_rms.extent(0) != tokens || inverse_rms.extent(1) != 2 * heads)) ||
        coords.extent(0) < tokens || coords.extent(1) < 3 || !a.scales.empty() || !packed.descale.empty())
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || heads == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed.bytes, a.values, qkv); checked != nk_success_k)
        return checked;
    rope_grids_t const grids {temporal_angles, height_angles, width_angles};
    if (!stashed)
        return launch_product_(products, product_t::qk_norm_rope_k, qkv.extent(1), stream, a.values, packed.bytes,
                               grids, coords, epsilon, qkv);
    return launch_product_(products, product_t::qk_norm_rope_stash_k, qkv.extent(1), stream, a.values, packed.bytes,
                           grids, coords, epsilon, qkv, inverse_rms);
}

nk_status_t ue::vram_nvidia_entries_kit_t::swiglu_backward_product_bf16(
    products_t const& products, ue::scaled_rows_view<nk_bf16_t> a, ue::scaled_pack_view_t packed, f32r2_view_t gate_up,
    bf16r2_span_t gate_up_grad, stream_t& stream) noexcept {
    std::size_t const tokens = a.values.extent(0), features = gate_up.extent(1) / 2;
    if (gate_up.extent(0) != tokens || gate_up_grad.extent(0) != tokens || gate_up_grad.extent(1) != 2 * features ||
        features % product_tile_k != 0 || !a.scales.empty() || !packed.descale.empty())
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || features == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed.bytes, a.values, gate_up, gate_up_grad);
        checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::swiglu_backward_k, features, stream, a.values, packed.bytes, gate_up,
                           gate_up_grad);
}

nk_status_t ue::vram_nvidia_entries_kit_t::swiglu_product_e4m3(products_t const& products,
                                                               ue::scaled_rows_view<nk_e4m3_t> a,
                                                               ue::scaled_pack_view_t packed, bf16r2_span_t silu_up,
                                                               f32r2_span_t gate_up, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    std::size_t const tokens = a.values.extent(0), features = silu_up.extent(1);
    if (silu_up.extent(0) != tokens || a.scales.extent(0) < tokens || packed.descale.extent(0) != 1 ||
        (2 * features) % product_tile_k != 0 || !gate_up.empty())
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || features == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed.bytes, a.values, silu_up); checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::swiglu_e4m3_k, 2 * features, stream, a.values, packed.bytes, a.scales,
                           packed.descale, silu_up);
}

nk_status_t ue::vram_nvidia_entries_kit_t::residual_product_e4m3(products_t const& products,
                                                                 ue::scaled_rows_view<nk_e4m3_t> a,
                                                                 ue::scaled_pack_view_t packed, bf16r2_view_t residual,
                                                                 bf16r2_span_t output, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    std::size_t const tokens = a.values.extent(0), columns = output.extent(1);
    if (output.extent(0) != tokens || residual.extent(0) != tokens || residual.extent(1) != columns ||
        a.scales.extent(0) < tokens || packed.descale.extent(0) != 1 || columns % product_tile_k != 0)
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || columns == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed.bytes, a.values, residual, output);
        checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::residual_e4m3_k, columns, stream, a.values, packed.bytes, a.scales,
                           packed.descale, residual, output);
}

nk_status_t ue::vram_nvidia_entries_kit_t::qk_norm_rope_product_e4m3(
    products_t const& products, ue::scaled_rows_view<nk_e4m3_t> a, ue::scaled_pack_view_t packed,
    f32r2_view_t temporal_angles, f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
    f32_t epsilon, e4m3r2_span_t qkv, f32r2_span_t inverse_rms, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    std::size_t const tokens = a.values.extent(0), heads = qkv.extent(1) / (3 * product_tile_k);
    if (qkv.extent(0) != tokens || qkv.extent(1) != 3 * heads * product_tile_k || a.scales.extent(0) < tokens ||
        packed.descale.extent(0) != 1 || coords.extent(0) < tokens || coords.extent(1) < 3 || !inverse_rms.empty())
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || heads == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed.bytes, a.values, qkv); checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::qk_norm_rope_e4m3_k, qkv.extent(1), stream, a.values, packed.bytes,
                           a.scales, packed.descale, rope_grids_t {temporal_angles, height_angles, width_angles},
                           coords, epsilon, qkv);
}
