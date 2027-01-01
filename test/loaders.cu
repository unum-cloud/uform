/**
 *  @file test/loaders.cu
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Conformance suite for the media data-loaders and the batch's coordinate adapter — one
 *      binary, four tiers.
 *
 *  Tier A is host-only: the keyed draw and the weighted file pick. Tier B is a host oracle of the
 *  multi-segment-per-row packing cursor. Tier C is on-device with no external media: a fabricated
 *  mixed row driven through @ref fill_coords and checked against a per-modality coordinate oracle.
 *  Tier D is on-device and env-driven: audio / image / video decoded into a real
 *  @ref multimodal_batch_on_gpu_t and read back against the segment contract, plus decode
 *  fault-isolation and a real mixed packet.
 *
 *  Every decode tier takes its media through an environment variable ( @c UFORM_TEST_AUDIO ,
 *  @c UFORM_TEST_IMAGE , @c UFORM_TEST_VIDEO ), each a comma-separated path list, so CI can point
 *  the same suite at arbitrarily-shaped real media: the decode assertions are @b shape-agnostic —
 *  the modality tag, the segment geometry, the factorization products, and finite content — never a
 *  baked resolution. With no fixture set, a decode tier simply skips; the suite embeds only the few
 *  bytes of media a loader must drop. The paired fill reads the image entries of every
 *  @c UFORM_TEST_MIXTURE mixture the same way.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstddef> // `std::size_t`
#include <cstdlib> // `std::getenv`
#include <cstdio>  // `std::fopen` — reading an optional media fixture
#include <cstring> // `std::memcmp` — a fill against its replay
#include <cmath>   // `std::isfinite`, `std::sqrt`

#include <fcntl.h>    // `open`, `posix_fadvise` — a file out of the page cache
#include <sched.h>    // `sched_yield`
#include <sys/mman.h> // `mincore` — the pages the cache holds
#include <sys/stat.h> // `mkdir` — the glob fixture
#include <unistd.h>   // `symlink`

#include <algorithm>        // `std::count_if`
#include <initializer_list> // `std::initializer_list`
#include <set>              // `std::multiset`, the rows two stripes laid
#include <span>             // `std::span`
#include <string>           // `std::string`, a fabricated footer
#include <string_view>      // `std::string_view`, the Parquet fixtures' rows
#include <utility>          // `std::move`
#include <vector>           // `std::vector`, one flag per page

#include <cuda.h> // `cuInit`, `cuStreamSynchronize`

#include <forkunion/forkunion.hpp> // `fu::pool_t`, `fu::topology_t` — the CPU decode pool
#include <stringzilla/find.hpp>    // `sz::split`
#include <stringzilla/hash.hpp>    // `sz::hash` — a caption's text name

#include "uform/utilities/array.hpp"              // `stack_array` — the host-oracle and staging scratch
#include "uform/utilities/vram_nvidia_memory.hpp" // `cuda_arena_t`, `cuda_arena_allocator_t`, `cuda_pinned_allocator`, the tensor aliases
#include "uform/utilities/mesh.hpp"               // `mesh_topology_t`, `host_domain_index_from_environment`
#include "uform/encoder/multimodal_batch.cuh"     // `multimodal_batch_on_gpu_t`, the shape, `fill_coords`, `modality_t`
#include "uform/utilities/vram_nvidia_schedule.cuh" // `executor_stream_t`, `copy_host_to_device`, `copy_device_to_host`
#include "uform/utilities/types.hpp"        // `splitmix64_hash_t`, `epoch_permutation`, `data_step_t`, `to_string`
#include "uform/loaders/audio_loader.cuh"   // `decode_audios`
#include "uform/loaders/dataset_shards.hpp" // `column_view_t`, `row_group_table_t`
#include "uform/loaders/direct_storage.hpp" // `gpu_direct_storage_session_t`
#include "uform/loaders/image_loader.cuh"   // `nvjpeg_session_t`, `decode_images`
#include "uform/loaders/paired_loader.cuh"  // `paired_loader_parquet_t`
#include "uform/loaders/tokens_loader.cuh"  // `tokens_loader_parquet_t`, `drawn_shards`
#include "uform/loaders/video_loader.cuh"   // `nvdec_session_t`, `decode_videos`
#include "uform/media/planning.hpp"         // `image_patch_grid`, `video_tube_grid`
#include "uform/train/contrastive_relations.cuh" // `relate_identities`
#include "uform/train/datasets.hpp"         // `mixture_sampler_t`, `mixture_entry_t`

#include "harness.hpp" // `run_test_case`, `expect_true`, `scratch_directory_t`

namespace ue = unum::uform::encoder;
using ue::audio_batch_shape_t;
using ue::image_batch_shape_t;
using ue::modality_t;
using ue::multimodal_batch_on_gpu_t;
using ue::multimodal_batch_shape_t;
using ue::video_batch_shape_t;
using namespace unum::uform::utilities;
using namespace unum::uform::loaders;
using namespace unum::uform::test;
namespace um = unum::uform::media;
namespace ut = unum::uform::train;

/*  The loaders' keyed-draw salts, frozen like Tier A's finalize golden: a changed salt reshuffles
 *  every draw, so it fails this build instead of silently diverging the host oracles. */
static_assert(file_draw_salt_k == 0x9E3779B97F4A7C15ull && row_draw_salt_k == 0xD1B54A32D192ED03ull,
              "a loader draw salt changed, which reshuffles every seeded draw");

using i16r2_tensor_pinned_t = nk::tensor<i16_t, cuda_pinned_allocator<i16_t>, 2>;
using u16r2_tensor_pinned_t = nk::tensor<u16_t, cuda_pinned_allocator<u16_t>, 2>;
using f32r2_tensor_pinned_t = nk::tensor<f32_t, cuda_pinned_allocator<f32_t>, 2>;
using modr1_tensor_pinned_t = nk::tensor<modality_t, cuda_pinned_allocator<modality_t>, 1>;
using pixelr2_tensor_pinned_t = nk::tensor<pixel_t, cuda_pinned_allocator<pixel_t>, 2>;
using pixelr1_tensor_pinned_t = nk::tensor<pixel_t, cuda_pinned_allocator<pixel_t>, 1>;

// Fixtures: a fabricated device tape and the environment-variable media reader.

/**
 *  @brief An owning fabricated device tape: the concatenated blob bytes staged onto the device
 *      arena plus the host offsets, in the Apache Arrow packed layout @ref column_view_t reads.
 *
 *  Each blob is followed by one @c 0x00 guard byte held @b inside its packed-view element (the
 *  packed view excludes no terminator), a trailing null the media decoders ignore and a cheap
 *  margin for a bytestream parser that reads one past the end. Move-only; the arena reclaims the
 *  device bytes with its lifetime.
 */
struct fabricated_tape_t {

    /** The concatenated blob bytes on the device arena — every blob followed by its guard byte. */
    b8r1_tensor_arena_t device_bytes {};

    /** @b [blobs+1] byte offsets on the host — the Arrow offsets @ref view hands to
     *  @ref column_view_t . */
    st::basic_vector<u64_t> offsets {};

    /** The Arrow packed view a loader decodes: the device buffer with 64-bit host offsets, so
     *  @c tape[row] is a device slice computed on the host. */
    [[nodiscard]] column_view_t view() const noexcept {
        return column_view_t {device_bytes.view(), std::span<u64_t const> {offsets}};
    }

    /**
     *  @brief Pack @p blobs into a fresh device tape on @p arena , staging the host accumulator
     *      through @ref copy_host_to_device and synchronizing so the pageable accumulator is
     *      safe to drop.
     *  @param[in,out] arena The device arena the concatenated bytes are allocated from.
     *  @param[in,out] stream The stream the staging copy enqueues on;
     *      synchronized before returning.
     *  @param[in] blobs The blobs to pack back to back, one Arrow element each.
     */
    [[nodiscard]] static expected<fabricated_tape_t> make(cuda_arena_t& arena, executor_stream_t& stream,
                                                          std::span<bytes_view_t const> blobs) noexcept {
        using result_t = expected<fabricated_tape_t>;
        fabricated_tape_t tape;
        if (st::failed(tape.offsets.push_back(0)))
            return result_t::fail(status_code_t::out_of_memory_k, "tape offsets seed failed");
        st::basic_vector<b8_t> host;
        for (bytes_view_t const blob : blobs) {
            for (b8_t const byte : blob)
                if (st::failed(host.push_back(b8_t {byte})))
                    return result_t::fail(status_code_t::out_of_memory_k, "tape byte accumulate failed");
            // One guard byte per blob.
            if (st::failed(host.push_back(b8_t {0})))
                return result_t::fail(status_code_t::out_of_memory_k, "tape guard append failed");
            if (st::failed(tape.offsets.push_back(static_cast<u64_t>(host.size()))))
                return result_t::fail(status_code_t::out_of_memory_k, "tape offset append failed");
        }
        std::size_t const total = fu::max_of<std::size_t>(host.size(), 1u);
        // Device memory: `uninitialized` + explicit memset — `zeros` writes through
        // the host pointer.
        tape.device_bytes = make_uninitialized<b8r1_tensor_arena_t>({total}, cuda_arena_allocator<b8_t> {arena});
        if (!tape.device_bytes)
            return result_t::fail(status_code_t::out_of_memory_k, "tape device buffer alloc failed");
        if (CUresult reset = cuMemsetD8Async(device_address(tape.device_bytes.data()), 0, total, native_stream(stream));
            reset != CUDA_SUCCESS)
            return cuda_failure<fabricated_tape_t>(reset, "tape device buffer reset failed");
        if (expected_t staged = copy_host_to_device(bytes_view_t {host}, tape.device_bytes.span(), stream); !staged)
            return result_t::fail(std::move(staged));
        if (CUresult synced = cuStreamSynchronize(native_stream(stream)); synced != CUDA_SUCCESS)
            return cuda_failure<fabricated_tape_t>(synced, "tape staging sync failed");
        return result_t {std::move(tape)};
    }
};

/** Five white 160×160 HEVC frames as raw Annex-B, which leave an engine holding an HEVC decoder. */
static constexpr u8_t white_clip_k[] = {
    0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00,
    0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1E, 0xBA, 0x02, 0x40, 0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x01,
    0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1E, 0xA0, 0x14, 0x20, 0x28,
    0x59, 0x6E, 0x92, 0x93, 0x0B, 0xC0, 0x5A, 0x02, 0x00, 0x00, 0x03, 0x00, 0x02, 0x00, 0x00, 0x03, 0x00, 0x10,
    0x10, 0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xC0, 0x73, 0xC1, 0x89, 0x00, 0x00, 0x01, 0x28, 0x01, 0xAC, 0xD2,
    0x92, 0x10, 0xCE, 0x04, 0x57, 0x7D, 0xE9, 0xC9, 0x7B, 0xA4, 0xF5, 0x40, 0x0D, 0x33, 0x91, 0xE5, 0x40, 0x0E,
    0xB8, 0x38, 0x6A, 0x12, 0x24, 0x72, 0x10, 0x15, 0x7E, 0x34, 0xE0, 0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0xD0,
    0x09, 0x78, 0x86, 0x95, 0x2A, 0xC0, 0x9D, 0xF2, 0x0F, 0xF0, 0x12, 0xF0, 0x17, 0xF0, 0x1D, 0x90, 0x00, 0x00,
    0x00, 0x01, 0x02, 0x01, 0xD0, 0x11, 0xFE, 0x21, 0x85, 0x4A, 0xB0, 0x9D, 0xF2, 0x0F, 0xF0, 0x12, 0xF0, 0x17,
    0xF0, 0x1D, 0x90, 0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0xD0, 0x19, 0xFE, 0x21, 0x85, 0x4A, 0xB0, 0x9D, 0xF2,
    0x0F, 0xF0, 0x12, 0xF0, 0x17, 0xF0, 0x1D, 0x90, 0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0xD0, 0x21, 0xFE, 0x21,
    0xA5, 0x4A, 0xB0, 0x9D, 0xF2, 0x0F, 0xF0, 0x12, 0xF0, 0x17, 0xF0, 0x1D, 0x90};

/** Two white 160×160 Main 10 HEVC frames as raw Annex-B: they demux, and the 8-bit decode refuses
 *  them. */
static constexpr u8_t ten_bit_clip_k[] = {
    0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x02, 0x20, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00,
    0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1E, 0xBA, 0x02, 0x40, 0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x02,
    0x20, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1E, 0xA0, 0x14, 0x20, 0x28,
    0x4D, 0x96, 0xE9, 0x29, 0x30, 0xBC, 0x05, 0xA0, 0x20, 0x00, 0x00, 0x03, 0x00, 0x20, 0x00, 0x00, 0x03, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xC0, 0x73, 0xC1, 0x89, 0x00, 0x00, 0x01, 0x28, 0x01, 0xAC, 0xD2,
    0x92, 0x10, 0xCE, 0x04, 0x57, 0x7D, 0xE9, 0xC9, 0x7B, 0xA4, 0xF5, 0x40, 0x0D, 0x33, 0x91, 0xE5, 0x40, 0x0E,
    0xB8, 0x38, 0x6A, 0x12, 0x24, 0x72, 0x10, 0x15, 0x7E, 0x34, 0xE0, 0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0xD0,
    0x09, 0x78, 0x86, 0x95, 0x2A, 0xC0, 0x9D, 0xF2, 0x0F, 0xF0, 0x12, 0xF0, 0x17, 0xF0, 0x1D, 0x90};

/** A 64×64 PNG cut after its header: it probes, and its pixels do not decode. */
static constexpr u8_t corrupt_png_k[] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00,
                                         0x0D, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00,
                                         0x00, 0x40, 0x08, 0x06, 0x00, 0x00, 0x00, 0xAA, 0x69, 0x71, 0xDE};

/**
 *  @brief Read a file's bytes into an @c st::basic_vector , or an empty one if @p path is empty or
 *      unreadable. Takes a @c sz::string_view_t subspan and null-terminates it, as an
 *      @c sz::string_t , only at the C @c fopen boundary.
 *  @param[in] path The filesystem path to read.
 */
[[nodiscard]] static st::basic_vector<b8_t> read_fixture(sz::string_view_t path) noexcept {
    st::basic_vector<b8_t> bytes;
    if (path.empty()) return bytes;
    sz::string_t owned;
    if (sz::failed(owned.assign(path))) return bytes;
    std::FILE* file = std::fopen(owned.c_str(), "rb");
    if (file == nullptr) return bytes;
    std::fseek(file, 0, SEEK_END);
    long const size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    if (size > 0) {
        if (st::failed(bytes.resize(static_cast<std::size_t>(size)))) {
            std::fclose(file);
            return bytes;
        }
        std::size_t const read = std::fread(bytes.data(), 1u, bytes.size(), file);
        [[maybe_unused]] st::status_t const shrunk = bytes.resize(read);
    }
    std::fclose(file);
    return bytes;
}

/**
 *  @brief Hand each comma-separated path in environment variable @p name to @p on_path — CI points a modality
 *      at several real files so one green run proves the loader handles every input shape. Splits with
 *      StringZilla ( @c sz::string_view_t::split on the @c ',' delimiter ), no per-path allocation for the parse.
 *  @param[in] name The environment variable holding the comma-separated path list.
 *  @param[in] on_path The callback handed each non-empty path subspan.
 */
template <typename path_fn_>
static void for_each_env_input(char const* name, path_fn_&& on_path) noexcept {
    char const* value = std::getenv(name);
    if (value == nullptr) return;
    for (sz::string_view_t path : sz::split(sz::string_view_t {value}, ","))
        if (!path.empty()) on_path(path);
}

/**
 *  @brief The bytes of the first comma-separated path in environment variable @p name — empty when
 *      the variable is unset — for the cases that need a single fixture rather than a fan-out.
 *  @param[in] name The environment variable holding the comma-separated path list.
 */
[[nodiscard]] static st::basic_vector<b8_t> first_env_fixture(char const* name) noexcept {
    char const* value = std::getenv(name);
    if (value == nullptr) return {};
    for (sz::string_view_t path : sz::split(sz::string_view_t {value}, ","))
        if (!path.empty()) return read_fixture(path);
    return {};
}

// Tier A — host-only primitives.

/** The keyed draw is stable (a splitmix64 golden fold) and a genuine permutation that
 *  reshuffles by rank. */
static void test_draw_primitives_are_stable() {
    constexpr splitmix64_hash_t hash {};
    u64_t const seed = 0xC0FFEEull;

    auto finalize = [](u64_t word) {
        word = (word ^ (word >> 30)) * 0xBF58476D1CE4E5B9ull;
        word = (word ^ (word >> 27)) * 0x94D049BB133111EBull;
        return word ^ (word >> 31);
    };
    u64_t const folded = hash(seed, file_draw_salt_k);
    expect_true(folded == finalize(seed + 0x9E3779B97F4A7C15ull + file_draw_salt_k),
                "two-arg hash must be the splitmix64 golden-ratio fold (got {})", folded);
    expect_true(hash(seed, 3u, 5u, 7u) == 0x7F419E9D2C9534A1ull, "four-arg hash must fold from left to right");

    std::size_t const draw_count = 100;
    st::basic_vector<u8_t> seen;
    if (!expect_true(!st::failed(seen.resize(draw_count)), "seen scratch alloc failed")) return;
    bool bijection = true;
    for (std::size_t index = 0; index != draw_count; ++index) {
        std::size_t const row = epoch_permutation(hash(seed, 3u, row_draw_salt_k), data_step_t {7u}, index, draw_count);
        bijection = bijection && row < draw_count && seen[row] == 0;
        if (row < draw_count) seen[row] = 1;
    }
    expect_true(bijection, "row draw must be a bijection over [0,{})", draw_count);

    bool differs = false;
    for (std::size_t index = 0; index != draw_count; ++index)
        differs = differs ||
                  epoch_permutation(hash(seed, 3u, row_draw_salt_k), data_step_t {7u}, index, draw_count) !=
                      epoch_permutation(hash(seed, 4u, row_draw_salt_k), data_step_t {7u}, index, draw_count);
    expect_true(differs, "a different rank must reshuffle the draw");
}

/** A JPEG whose APP1 metadata pushes its start-of-frame past a 4 KiB window probes to a zero extent
 *  and the next marker's offset, the window there resumes the walk to the frame, and the whole blob
 *  probes in one window. */
static void test_jpeg_probe_resumes_past_metadata() {
    constexpr std::size_t app1_length_k = 6000, frame_offset_k = 4 + app1_length_k, window_k = 4096;
    st::basic_vector<b8_t> blob;
    if (!expect_true(!st::failed(blob.resize(frame_offset_k + 19)), "blob alloc failed")) return;
    u8_t const head[6] = {0xFF, 0xD8, 0xFF, 0xE1, app1_length_k >> 8, app1_length_k & 0xFF};
    u8_t const frame[9] = {0xFF, 0xC0, 0x00, 0x11, 8, 480 >> 8, 480 & 0xFF, 640 >> 8, 640 & 0xFF};
    for (std::size_t index = 0; index != 6; ++index) blob[index] = b8_t {head[index]};
    for (std::size_t index = 0; index != 9; ++index) blob[frame_offset_k + index] = b8_t {frame[index]};

    bytes_view_t const bytes = blob;
    auto [prefix, probe_prefix_status] = um::probe_image(bytes.first(window_k));
    expect_true(probe_prefix_status && prefix.extent.width == 0 && prefix.resume_offset == frame_offset_k,
                "a prefix short of the frame resumes at offset {} (got {})", frame_offset_k,
                probe_prefix_status ? prefix.resume_offset : 0);
    auto [resumption, probe_resumption_status] = um::probe_image(bytes.subspan(frame_offset_k), frame_offset_k);
    expect_true(probe_resumption_status && resumption.extent.width == 640 && resumption.extent.height == 480,
                "the resumed window finds the 640x480 frame");
    auto [whole, probe_whole_status] = um::probe_image(bytes);
    expect_true(probe_whole_status && whole.extent.width == 640, "the whole blob probes in one window");
}

/** One element of a Parquet schema in preorder: a group with children, or a leaf of a physical
 *  type and, for fixed-size binary, its bytes. */
struct parquet_element_t {
    char const* name;
    int children = 0, type = 0, type_length = 0;
};

/** Write a Parquet shard of @p elements and no rows at @p path : its magic, a footer in Thrift's
 *  compact protocol, the footer's length and the magic again. */
[[nodiscard]] static bool write_parquet_schema(std::string const& path,
                                               std::initializer_list<parquet_element_t> elements) {
    // A field opens with its step from the last ID and its type: 5 an i32, 6 an i64, 8 a string,
    // 9 a list. Every number here is under 64, so its zigzag takes one byte.
    std::string footer {0x15, 2, 0x19, static_cast<char>(elements.size() << 4 | 12)};
    for (parquet_element_t const& element : elements) {
        if (element.children == 0)
            footer += {0x15, static_cast<char>(2 * element.type), 0x15, static_cast<char>(2 * element.type_length)};
        footer += {element.children == 0 ? '\x15' : '\x35', 2, 0x18, static_cast<char>(std::strlen(element.name))};
        footer += element.name;
        if (element.children != 0) footer += {0x15, static_cast<char>(2 * element.children)};
        footer += '\0';
    }
    footer += {0x16, 0, 0x19, 12, 0};
    u32_t const length = static_cast<u32_t>(footer.size());
    footer.insert(0, "PAR1").append(reinterpret_cast<char const*>(&length), sizeof(length)).append("PAR1");
    std::FILE* const file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) return false;
    bool const written = std::fwrite(footer.data(), 1, footer.size(), file) == footer.size();
    return std::fclose(file) == 0 && written;
}

/** A shard's footer says whether UUID columns name its rows. A list's element called @c item is
 *  none of them, and a text column under either name or one column without the other is refused. */
static void test_uuid_columns_are_typed() {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    constexpr int bytes_k = 6, fixed_bytes_k = 7;
    std::string const typed = scratch.path / "typed.parquet", bare = scratch.path / "bare.parquet",
                      text = scratch.path / "text.parquet", half = scratch.path / "half.parquet";
    bool const written =
        write_parquet_schema(typed, {{"schema", 3},
                                     {"caption", 0, bytes_k},
                                     {"item", 0, fixed_bytes_k, 16},
                                     {"source", 0, fixed_bytes_k, 16}}) &&
        write_parquet_schema(
            bare, {{"schema", 2}, {"captions", 1}, {"list", 1}, {"item", 0, bytes_k}, {"image", 0, bytes_k}}) &&
        write_parquet_schema(
            text, {{"schema", 3}, {"caption", 0, bytes_k}, {"item", 0, fixed_bytes_k, 16}, {"source", 0, bytes_k}}) &&
        write_parquet_schema(half, {{"schema", 2}, {"caption", 0, bytes_k}, {"item", 0, fixed_bytes_k, 16}});
    if (!expect_true(written, "the shards should write")) return;

    gpu_direct_storage_session_t const session;
    sz::string_view_t const names[2] = {"item", "source"};
    auto const footer_of = [&](std::string const& path) {
        return parquet_file_t::read_footer(session, path.c_str(), std::span<sz::string_view_t const> {}, 0, 0,
                                           std::span<sz::string_view_t const> {names});
    };
    auto const both = footer_of(typed), none = footer_of(bare), refused = footer_of(text), lone = footer_of(half);
    expect_true(both && both->row_naming == row_naming_t::by_columns_k, "both columns name the rows: {}",
                both.description_);
    expect_true(none && none->row_naming == row_naming_t::by_place_k, "a list's element is no column of its own: {}",
                none.description_);
    expect_true(refused.status_ == status_code_t::invalid_argument_k &&
                    sz::contains(refused.description_.view(), "the source column"),
                "a text source is refused by name: {}", refused.description_);
    expect_true(lone.status_ == status_code_t::invalid_argument_k &&
                    sz::contains(lone.description_.view(), "the column item without source"),
                "an item without a source is refused: {}", lone.description_);
}

/** `**` spans zero and two directory levels, a symlinked directory under `*` matches, and a
 *  trailing `**` is refused. */
static void test_glob_spans_depths_and_symlinks() {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    char const* const root = scratch.path.c_str();
    auto const path = [&](char const* suffix) {
        sz::string_t joined;
        if (sz::failed(joined.assign(sz::string_view_t {root})) ||
            sz::failed(joined.append(sz::string_view_t {suffix})))
            joined.clear();
        return joined;
    };
    bool const made = ::mkdir(path("/a").c_str(), 0700) == 0 && ::mkdir(path("/a/b").c_str(), 0700) == 0 &&
                      ::mkdir(path("/real").c_str(), 0700) == 0 &&
                      ::symlink(path("/real").c_str(), path("/link").c_str()) == 0;
    for (char const* file : {"/top.parquet", "/a/b/deep.parquet", "/real/shard.parquet"})
        if (std::FILE* handle = std::fopen(path(file).c_str(), "w")) std::fclose(handle);
    if (!expect_true(made, "glob fixture creation failed")) return;

    auto [recursive_matches, expand_recursive_matches_status] = expand_glob(path("/**/*.parquet").view());
    std::size_t const recursive_count = expand_recursive_matches_status ? recursive_matches.size() : 0;
    expect_true(recursive_count == 3, "** matches the top, the two-level and the real directory's shards (got {})",
                recursive_count);
    auto [symlink_matches, expand_symlink_matches_status] = expand_glob(path("/l*/shard.parquet").view());
    expect_true(expand_symlink_matches_status && symlink_matches.size() == 1, "a symlinked directory under * matches");
    expect_true(!expand_glob(path("/**").view()), "a trailing ** is refused");
}

/** Append a shard of @p groups row groups of @p rows complete rows each to @p table . */
[[nodiscard]] static expected_t append_shard_of(row_group_table_t& table, sz::string_view_t path, std::size_t groups,
                                                std::size_t rows) {
    shard_footer_t footer;
    footer.rows = groups * rows;
    if (st::failed(footer.row_groups.resize(groups, {rows, rows, 0})))
        return expected_t::fail(status_code_t::out_of_memory_k, "footer scratch alloc failed");
    return table.append_shard(path, footer);
}

/** Whether every step below 16 finds two GPUs of a fill of @p steps batches at the batch, and the
 *  fill, that a run from step 0 reaches there. */
[[nodiscard]] static consteval bool fill_period_follows_a_run(u32_t steps) {
    ut::fill_period_t const period {.steps = steps, .domain_gpus = 2};
    for (u32_t gpu = 0; gpu != 2; ++gpu) {
        u32_t batch = gpu * steps / 2, drawn_at = 0;
        for (u32_t step = 0; step != 16; ++step, ++batch) {
            if (batch == steps) batch = 0, drawn_at = step;
            if (period.batch(gpu, {step}) != batch || period.drawn_at(gpu, {step}).ordinal != drawn_at) return false;
        }
    }
    return true;
}
static_assert(fill_period_follows_a_run(1) && fill_period_follows_a_run(4) && fill_period_follows_a_run(5),
              "A run resumed at any step trains on the batches the uninterrupted run holds there");

/** An entry named @p name , or none on a failed allocation. */
[[nodiscard]] static ut::mixture_entry_t entry_of(char const* name, f64_t weight, f64_t epochs, modality_t modality) {
    ut::mixture_entry_t entry;
    [[maybe_unused]] sz::status_t const named = entry.name.assign(sz::string_view_t {name});
    entry.weight = weight;
    entry.epochs = epochs;
    entry.modality = modality;
    return entry;
}

/** A set with too few rows for its weight draws at its cap from the first step to the last planned
 *  one, what it leaves goes to its modality's other set, and the draws follow the rates. */
static void test_plan_spreads_a_cap_over_the_steps() {
    ut::mixture_entry_t const entries[3] = {entry_of("rare", 1.0, 1.5, modality_t::image_k),
                                            entry_of("text", 2.0, 0.0, modality_t::text_k),
                                            entry_of("image", 1.0, 0.0, modality_t::image_k)};
    row_group_table_t rare, wide;
    if (!expect_true(append_shard_of(rare, "rare.parquet", 1, 4000) && append_shard_of(wide, "wide.parquet", 100, 4000),
                     "the shards should append"))
        return;
    // Both GPUs draw a batch a step; a draw of the rare set lays half of its row's captions.
    constexpr u32_t gpus = 2, steps = 6000;
    ut::entry_rows_t const rows[3] = {{&rare, 10, 0.5}, {&wide, 20}, {&wide, 5}};
    auto [sampler, status] = ut::mixture_sampler_t::make(entries, rows, {.steps = 1, .domain_gpus = gpus});
    if (!expect_true(status, "the sampler should make: {}", status.description_)) return;
    ut::draw_plan_t draws;
    if (!expect_true(sampler.plan(draws, 0, steps, 1, 100.0), "the draws should plan")) return;
    // In the order of names: image, rare, text.
    f64_t const pairs[3] = {draws.subsets[1].rate / 0.5, draws.subsets[2].rate, draws.subsets[0].rate};
    expect_true(std::abs(draws.subsets[1].rate * steps - 1.5 * 4000) < 1e-6,
                "the rare set shows its rows 1.5 times: {}", draws.subsets[1].rate * steps / 4000);
    expect_true(std::abs(pairs[0] + pairs[2] - pairs[1]) < 1e-6 * pairs[1],
                "the images keep their half of the pairs: {} and {} beside {}", pairs[0], pairs[2], pairs[1]);
    expect_true(std::abs(pairs[0] / 10 + pairs[1] / 20 + pairs[2] / 5 - gpus) < 1e-6, "a step fills {} batches", gpus);

    std::size_t batches[3] = {};
    for (u32_t step = 0; step != steps; ++step)
        for (u32_t gpu = 0; gpu != gpus; ++gpu) ++batches[sampler.draw(0xE90C5ull, {step}, gpu, 0)];
    for (std::size_t entry = 0; entry != 3; ++entry) {
        f64_t const planned = pairs[entry] * steps / static_cast<f64_t>(rows[entry].batch_pairs);
        expect_true(std::abs(static_cast<f64_t>(batches[entry]) - planned) < 4 * std::sqrt(planned),
                    "{} batches of {}, {} planned", batches[entry], entries[entry].name.view(), planned);
    }
}

/** A run resumed from its checkpoint draws on as it was, a set that joins then has shown nothing,
 *  and one that leaves keeps its showings. */
static void test_plan_resumes_from_a_checkpoint() {
    ut::mixture_entry_t const entries[3] = {entry_of("rare", 1.0, 1.5, modality_t::image_k),
                                            entry_of("image", 1.0, 0.0, modality_t::image_k),
                                            entry_of("joining", 1.0, 1.0, modality_t::image_k)};
    row_group_table_t rare, wide;
    scratch_directory_t const scratch;
    if (!expect_true(append_shard_of(rare, "rare.parquet", 1, 4000) &&
                         append_shard_of(wide, "wide.parquet", 100, 4000) && !scratch.path.empty(),
                     "the shards should append"))
        return;
    std::string const path = scratch.path / "step.safetensors";
    ut::entry_rows_t const rows[3] = {{&rare, 10, 0.5}, {&wide, 20}, {&rare, 5}};
    std::span const all_entries {entries};
    std::span const all_rows {rows};
    constexpr u32_t resumed_at = 1001, steps = 6000;
    auto [whole, status] = ut::mixture_sampler_t::make(all_entries.first(2), all_rows.first(2), {});
    auto [resumed, resumed_status] = ut::mixture_sampler_t::make(all_entries.first(2), all_rows.first(2), {});
    auto [changed, changed_status] = ut::mixture_sampler_t::make(all_entries.subspan(1), all_rows.subspan(1), {});
    if (!expect_true(status && resumed_status && changed_status, "the samplers should make")) return;
    ut::draw_plan_t draws;
    checkpoint_to_save_t checkpoint;
    f32_t const tensor[1] = {};
    if (!expect_true(checkpoint.insert("tensor", {tensor, 1, 1}), "a checkpoint holds a tensor")) return;
    if (!expect_true(
            whole.plan(draws, 0, steps, 1, 3.0) && draws.save(checkpoint, resumed_at) && checkpoint.save(path.c_str()),
            "the showings should save"))
        return;
    auto [loaded, load_status] = checkpoint_to_load_t::make(path.c_str());
    if (!expect_true(load_status, "the checkpoint should load: {}", load_status.description_)) return;
    auto [again, again_status] = ut::draw_plan_t::load(loaded);
    auto [other, other_status] = ut::draw_plan_t::load(loaded);
    if (!expect_true(again_status && other_status && again.subsets.size() == 2, "the showings should load: {}",
                     again_status.description_))
        return;

    if (!expect_true(resumed.plan(again, resumed_at, steps, 1, 3.0), "the draws should plan again")) return;
    bool agrees = true;
    for (u32_t step = resumed_at; step != steps; ++step)
        agrees &= whole.draw(0xE90C5ull, {step}, 0, 0) == resumed.draw(0xE90C5ull, {step}, 0, 0);
    expect_true(agrees, "a resumed run draws as the uninterrupted one");

    if (!expect_true(changed.plan(other, resumed_at, steps, 1, 3.0) && other.subsets.size() == 3,
                     "the draws should plan over other sets"))
        return;
    // By name the image set and the joining one, then the set that left.
    expect_true(other.subsets[1].shown == 0.0 && std::abs(other.subsets[1].rate * (steps - resumed_at) - 4000) < 1e-6,
                "the joining set shows its rows once in the steps left: {}", other.subsets[1].rate);
    expect_true(
        other.subsets[2].rate == 0.0 && std::abs(other.subsets[2].shown - 1.5 * 4000 * resumed_at / steps) < 1e-6,
        "the set that left keeps {} showings", other.subsets[2].shown);

    checkpoint_to_save_t early;
    if (!expect_true(
            early.insert("tensor", {tensor, 1, 1}) && other.save(early, resumed_at - 1) && early.save(path.c_str()),
            "the showings should save before the plan's first step"))
        return;
    auto [reloaded, reload_status] = checkpoint_to_load_t::make(path.c_str());
    if (!expect_true(reload_status, "the checkpoint should load: {}", to_string(reload_status))) return;
    auto [kept, kept_status] = ut::draw_plan_t::load(reloaded);
    expect_true(kept_status && kept.subsets.size() == 3 && kept.subsets[1].shown == 0.0,
                "a plan that has drawn nothing adds no showings");

    ut::mixture_entry_t const tabbed[1] = {entry_of("ra\tre", 1.0, 1.5, modality_t::image_k)};
    auto [unnameable, unnameable_status] = ut::mixture_sampler_t::make(tabbed, all_rows.first(1), {});
    ut::draw_plan_t unplanned;
    expect_true(unnameable_status && !unnameable.plan(unplanned, 0, steps, 1, 3.0),
                "a name that a checkpoint cannot read back is refused");
}

/** Sets whose caps hold fewer batches than the steps draw end the run early, all at their caps. */
static void test_plan_ends_with_the_data() {
    ut::mixture_entry_t const entries[2] = {entry_of("text", 1.0, 1.0, modality_t::text_k),
                                            entry_of("image", 1.0, 0.5, modality_t::image_k)};
    row_group_table_t text, image;
    if (!expect_true(append_shard_of(text, "text.parquet", 1, 1001) && append_shard_of(image, "image.parquet", 1, 200),
                     "the shards should append"))
        return;
    ut::entry_rows_t const rows[2] = {{&text, 10}, {&image, 10}};
    auto [sampler, status] = ut::mixture_sampler_t::make(entries, rows, {});
    if (!expect_true(status, "the sampler should make: {}", status.description_)) return;
    ut::draw_plan_t draws;
    if (!expect_true(sampler.plan(draws, 0, 1000, 1, 3.0), "the draws should plan")) return;
    expect_true(draws.last_step == 110, "110 batches end the run at step {}", draws.last_step);
    expect_true(
        std::abs(draws.subsets[1].rate * 110 - 1000) < 1e-6 && std::abs(draws.subsets[0].rate * 110 - 100) < 1e-6,
        "whole steps show {} and {} rows", draws.subsets[1].rate * 110, draws.subsets[0].rate * 110);
    draws.subsets[1].shown = draws.subsets[0].shown = 1001;
    expect_true(!sampler.plan(draws, 110, 1000, 1, 3.0), "a run with every set at its cap has nothing to plan");
}

/** A balanced draw takes a language of a hundred times the rows ten times as often, however many
 *  shards hold it. */
static void test_balanced_draw_weighs_square_roots() {
    row_group_table_t table;
    row_group_pick_t pick;
    if (!expect_true(append_shard_of(table, "train/lao-00000.parquet", 1, 100) &&
                         append_shard_of(table, "train/tha-00000.parquet", 50, 100) &&
                         append_shard_of(table, "train/tha-00001.parquet", 50, 100) && table.reserve(pick),
                     "the shards should append"))
        return;
    auto [weights, status] = subset_weights_t::make(table, subset_draw_t::by_square_root_k);
    if (!expect_true(status, "the subsets should make: {}", status.description_)) return;
    std::size_t lao = 0, thai = 0;
    for (u32_t step = 0; step != 8000; ++step) {
        if (!expect_true(table.pick({.seed = 0x515Eull, .step = {step}}, 1u, 1u, weights, pick),
                         "a draw should succeed"))
            return;
        ++(pick.shards[0] == 0 ? lao : thai);
    }
    expect_true(thai > lao * 8 && thai < lao * 12, "10 draws of Thai per one of Lao, got {} to {}", thai, lao);

    // A text entry balances its languages too: Lao's share of the roots passes its 100 rows.
    ut::mixture_entry_t text = entry_of("fineweb-2", 1.0, 1.0, modality_t::text_k);
    text.subset_draw = subset_draw_t::by_square_root_k;
    ut::entry_rows_t const rows[1] = {{&table, 10}};
    auto [sampler, sampler_status] = ut::mixture_sampler_t::make({&text, 1}, rows, {});
    ut::draw_plan_t draws;
    if (!expect_true(sampler_status && sampler.plan(draws, 0, 500, 1, 3.0) && draws.subsets.size() == 2,
                     "a balanced text entry should plan a subset per language"))
        return;
    expect_true(
        std::abs(draws.subsets[0].rate * 500 - 100) < 1e-6 && std::abs(draws.subsets[1].rate * 500 - 4900) < 1e-6,
        "Lao shows its rows once and Thai takes the rest: {} and {}", draws.subsets[0].rate * 500,
        draws.subsets[1].rate * 500);

    // The parser takes the key on a text entry and refuses it on a choices one.
    scratch_directory_t const scratch;
    std::string const path = scratch.path / "balanced.json";
    auto const read_entry = [&](char const* entry) {
        std::FILE* const file = std::fopen(path.c_str(), "w");
        if (file) {
            std::fputs(R"({"mixture": "m", "datasets": [{"name": "s", "weight": 1, "glob": "s/*.parquet", )", file);
            std::fputs(R"("balance": "square_root", )", file);
            std::fputs(entry, file);
            std::fputs("}]}", file);
            std::fclose(file);
        }
        return ut::mixture_t::read(path);
    };
    auto [mixture, read_status] = read_entry(R"("text": "text")");
    expect_true(read_status && mixture.datasets[0].subset_draw == subset_draw_t::by_square_root_k,
                "a text entry should read its balance: {}", read_status.description_);
    expect_true(!read_entry(R"("choices": {"state": "s", "choices": "c", "targets": "t"})"),
                "a choices entry should refuse a balance");
}

/** Languages take the pairs planned for them, whatever the length of their row groups and even from
 *  a single one, and one planned none is never read. */
static void test_subsets_split_pairs_not_groups() {
    constexpr std::size_t languages_k = 4, rows = 1000;
    constexpr std::size_t group_rows[languages_k] = {1000, 1500, 4000, 4000};
    constexpr f64_t planned[languages_k] = {0.01, 0.19, 0.8, 0.0};
    row_group_table_t table;
    row_group_pick_t pick;
    char const* const paths[languages_k] = {"lao-0.parquet", "tha-0.parquet", "vie-0.parquet", "zho-0.parquet"};
    bool appended = true;
    for (std::size_t language = 0; language != languages_k; ++language)
        appended = appended && append_shard_of(table, paths[language], 1, group_rows[language]);
    if (!expect_true(appended && table.reserve(pick), "the shards should append")) return;
    auto [weights, status] = subset_weights_t::make(table, subset_draw_t::by_square_root_k);
    if (!expect_true(status && weights.size() == languages_k && weights.name(table, 1) == "tha",
                     "the subsets should make"))
        return;
    weights.weigh(planned);
    f64_t taken[languages_k] = {};
    constexpr u32_t fills = 20000;
    for (u32_t step = 0; step != fills; ++step) {
        if (!expect_true(table.pick({.seed = 0x515Eull, .step = {step}}, rows, 2, weights, pick),
                         "a draw should succeed"))
            return;
        std::size_t pooled = 0;
        for (drawn_group_t const& drawn : pick.drawn) {
            taken[drawn.group] += drawn.rows;
            pooled += drawn.rows;
        }
        if (!expect_true(pooled == rows, "a fill of {} rows draws from {}", rows, pooled)) return;
    }
    for (std::size_t language = 0; language != languages_k; ++language) {
        f64_t const share = taken[language] / (static_cast<f64_t>(fills) * rows), plan = planned[language];
        expect_true(std::abs(share - plan) <= 4 * std::sqrt(plan * (1 - plan) / (2 * fills)),
                    "{} takes {} of the pairs, {} planned", paths[language], share, plan);
    }
}

/** The row-group draw is row-proportional, distinct, floored at two shards, and reads only the
 *  groups it drew, in the ascending order cuDF reads them. */
static void test_file_pick_is_weighted_and_distinct() {
    u64_t const seed = 0x515Eull;
    constexpr std::size_t groups_per_shard = 4;
    stack_array<std::size_t, 5> rows; // shard 2 owns ~85% of the rows
    for (std::size_t count :
         {std::size_t {10}, std::size_t {5}, std::size_t {200}, std::size_t {20}, std::size_t {5}}) {
        [[maybe_unused]] status_t const pushed = rows.push_back(count);
    }
    sz::string_view_t const names[5] = {"a", "b", "c", "d", "e"};
    row_group_table_t table;
    row_group_pick_t drawn;
    for (std::size_t shard = 0; shard != rows.size(); ++shard) {
        shard_footer_t footer;
        footer.rows = rows[shard] * groups_per_shard;
        if (!expect_true(!st::failed(footer.row_groups.resize(
                             groups_per_shard, row_group_footer_t {.rows = rows[shard], .complete_rows = rows[shard]})),
                         "footer scratch alloc failed"))
            return;
        if (expected_t appended = table.append_shard(names[shard], footer);
            !expect_true(appended, "a shard should append: {}", appended.description_))
            return;
    }
    shard_footer_t tar_footer;
    tar_footer.media_place = media_place_t::tar_k;
    if (!expect_true(!st::failed(tar_footer.row_groups.resize(1, row_group_footer_t {.rows = 1, .complete_rows = 1})),
                     "footer scratch failed"))
        return;
    expect_true(table.append_shard("f", tar_footer).status_ == status_code_t::invalid_argument_k,
                "a shard with its media in a tar should not join shards with a media column");
    if (expected_t reserved = table.reserve(drawn);
        !expect_true(reserved, "the pick storage should reserve: {}", reserved.description_))
        return;

    st::basic_vector<std::size_t> hits;
    if (!expect_true(!st::failed(hits.resize(rows.size())), "hits scratch alloc failed")) return;
    std::size_t const steps = 4000;
    bool floored = true, ordered = true, partial = true;
    for (u32_t step = 0; step != steps; ++step) {
        if (expected_t picked = table.pick({.seed = seed, .step = {step}}, 1u, 2u, {}, drawn);
            !expect_true(picked, "a draw should succeed: {}", picked.description_))
            return;
        sz::strings_view_t const paths = std::span<sz::string_view_t const> {drawn.paths};
        tape_view<u32_t const> const groups = drawn.shard_groups();
        floored = floored && paths.size() >= 2 && groups.size() == paths.size();
        partial = partial && groups.elements.size() < groups_per_shard * paths.size();
        for (std::size_t pick = 0; pick != paths.size(); ++pick) {
            ordered = ordered && (pick == 0 || paths[pick - 1] < paths[pick]);
            std::span<u32_t const> const local = groups[pick];
            for (std::size_t index = 1; index < local.size(); ++index)
                ordered = ordered && local[index - 1] < local[index];
            ++hits[static_cast<std::size_t>(paths[pick].front() - 'a')];
        }
    }
    expect_true(floored, "every draw must pick at least two shards");
    expect_true(ordered, "the picked shards and each shard's groups must be distinct and ascending");
    expect_true(partial, "a draw must read only the groups it drew, not whole shards");
    expect_true(hits[2] > hits[1] * 5, "the draw must be weighted by row count (shard2={} shard1={})", hits[2],
                hits[1]);
}

// Tier B — the multi-segment-per-row packing cursor, host oracle of the token loader's scan: each
// `[offset,offset+len)` stays in one row, pre-jump gaps appear, PAD repeats the cursor. Media never
// share a row.

/** The packing cursor keeps every segment in one row, packs several per row, jumps before a
 *  crossing, and repeats the cursor with zero length on PAD — the host oracle the token
 *  loader's scan mirrors. */
static void test_segment_geometry_packs_multiple_per_row() {
    u32_t const columns = 8u, rows = 3u, capacity = rows * columns, total_segments = 8u;
    stack_array<u64_t, 5> item_bytes; // truncated to the row width, packed back to back
    for (u64_t count : {u64_t {3}, u64_t {4}, u64_t {2}, u64_t {5}, u64_t {6}}) {
        [[maybe_unused]] status_t const pushed = item_bytes.push_back(count);
    }
    u32_t const live_segments = static_cast<u32_t>(item_bytes.size());

    st::basic_vector<u32_t> offsets, lengths;
    if (!expect_true(!st::failed(offsets.resize(total_segments + 1u)) && !st::failed(lengths.resize(total_segments)),
                     "segment scratch alloc failed"))
        return;
    u32_t cursor = 0, jumps = 0;
    for (std::size_t index = 0; index != total_segments; ++index) {
        u32_t columns_here = 0;
        if (index < live_segments) columns_here = static_cast<u32_t>(fu::min_of<u64_t>(item_bytes[index], columns));
        u32_t const room_in_row = columns - cursor % columns; // a segment never crosses its row
        if (columns_here > room_in_row) {
            cursor += room_in_row;
            ++jumps;
        }
        if (cursor + columns_here > capacity) columns_here = 0; // overflow-drop (unreached here)
        offsets[index] = cursor;
        lengths[index] = columns_here;
        cursor += columns_here;
    }
    offsets[total_segments] = cursor;

    bool row_safe = true, pad_ok = true;
    u32_t shared_rows = 0;
    for (std::size_t index = 0; index != total_segments; ++index) {
        if (lengths[index] != 0u) {
            u32_t const first = offsets[index] / columns, last = (offsets[index] + lengths[index] - 1u) / columns;
            row_safe = row_safe && first == last;
            if (index > 0 && lengths[index - 1] != 0u && offsets[index] / columns == offsets[index - 1] / columns)
                ++shared_rows;
        }
        else pad_ok = pad_ok && offsets[index] == cursor;
    }
    expect_true(row_safe, "every live segment's [offset,offset+len) must stay within one row of {} columns", columns);
    expect_true(shared_rows >= 1u, "several items must pack back to back into one row (shared adjacencies={})",
                shared_rows);
    expect_true(jumps >= 1u, "an item that would cross a row must jump the cursor first (jumps={})", jumps);
    expect_true(offsets[total_segments] <= capacity, "the pack cursor must never exceed the {}-cell grid", capacity);
    expect_true(pad_ok, "PAD segments must repeat the live cursor with zero length");
    expect_true(offsets[total_segments] == cursor, "the terminal offset must close the last live segment");
}

/** Every image fills half a span, every clip a whole one, whatever their resolution: a 224² photo
 *  upscales to the near-square half-row grid, a 4:3 one keeps its aspect, a short low-resolution
 *  clip grows its frame, and one of a set frame count scales only its picture. A measured item is
 *  given the cells of its own grid, which it then fills without growing: a 224² photo 14×14, a
 *  clip its own tubes, and either shrinks only past a row. */
static void test_media_fill_their_rows() {
    u32_t const columns = 1024u, half_row = media_cells(modality_t::image_k, columns);
    expect_true(half_row == 512u && media_cells(modality_t::audio_k, columns) == 512u &&
                    media_cells(modality_t::video_k, columns) == columns &&
                    media_cells(modality_t::text_k, columns) == 0u,
                "images and audio take half a row, video a whole one, text packs freely");
    for (modality_t const modality : {modality_t::image_k, modality_t::audio_k})
        expect_true(media_cells(modality, 4096u) == half_row, "a wider row holds more stills, not larger ones");
    expect_true(media_cells(modality_t::video_k, 8192u) == 8192u, "a clip takes the whole of a wider row");
    um::patch_grid_t const square = um::image_patch_grid(half_row, um::image_extent_t {224u, 224u});
    expect_true(square.rows == 22u && square.columns == 23u, "a 224² image fills a 22×23 grid, got {}×{}", square.rows,
                square.columns);
    um::patch_grid_t const landscape = um::image_patch_grid(half_row, um::image_extent_t {640u, 480u});
    u32_t const landscape_cells = u32_t {landscape.rows} * landscape.columns;
    expect_true(
        landscape.columns > landscape.rows && landscape_cells <= half_row && landscape_cells * 50u >= half_row * 47u,
        "a 4:3 image keeps its aspect and fills ≥94% of its half row, got {}×{}", landscape.rows, landscape.columns);
    video_batch_shape_t video_shape {};
    video_shape.patch_side = 16u, video_shape.tube_frames = 2u, video_shape.frame_stride = 1u;
    um::video_grid_t const clip = um::video_tube_grid(32u, um::image_extent_t {128u, 128u}, video_shape, columns);
    u32_t const clip_cells = u32_t {clip.temporal_groups} * clip.patch_rows * clip.patch_columns;
    expect_true(clip.temporal_groups == 16u && clip_cells <= columns && clip_cells * 50u >= columns * 45u,
                "a 32-frame 128² clip keeps its 16 tubes and fills ≥90% of the row, got {}×{}×{}", clip.temporal_groups,
                clip.patch_rows, clip.patch_columns);
    u32_t const wide_row = media_cells(modality_t::video_k, 4096u);
    um::video_grid_t const wide = um::video_tube_grid(32u, um::image_extent_t {128u, 128u}, video_shape, wide_row);
    u32_t const wide_cells = u32_t {wide.temporal_groups} * wide.patch_rows * wide.patch_columns;
    expect_true(wide.temporal_groups == 16u && wide_cells <= wide_row && wide_cells * 50u >= wide_row * 45u,
                "the same clip keeps its tubes and fills ≥90% of {} cells, got {}×{}×{}", wide_row,
                wide.temporal_groups, wide.patch_rows, wide.patch_columns);
    um::patch_grid_t const native = um::image_native_grid(um::image_extent_t {224u, 224u}, 16u, 4096u);
    um::patch_grid_t const refilled = um::image_patch_grid(196u, um::image_extent_t {224u, 224u});
    um::patch_grid_t const shrunk = um::image_native_grid(um::image_extent_t {1632u, 1224u}, 16u, 4096u);
    um::patch_grid_t const banner = um::image_native_grid(um::image_extent_t {17600u, 64u}, 16u, 4096u);
    expect_true(
        native.rows == 14u && native.columns == 14u && refilled.rows == 14u && refilled.columns == 14u &&
            shrunk.rows == 55u && shrunk.columns == 74u && banner.rows <= 4u,
        "a 224² image keeps 14×14 twice, a 1632×1224 one 55×74, a banner grows nowhere: {}×{} {}×{} {}×{} {}×{}",
        native.rows, native.columns, refilled.rows, refilled.columns, shrunk.rows, shrunk.columns, banner.rows,
        banner.columns);
    um::video_grid_t const own = um::video_native_grid(32u, um::image_extent_t {128u, 128u}, video_shape, 4096u);
    expect_true(own.temporal_groups == 16u && own.patch_rows == 8u && own.patch_columns == 8u,
                "a measured clip keeps its own 16×8×8 tubes in a wider row, got {}×{}×{}", own.temporal_groups,
                own.patch_rows, own.patch_columns);
    video_shape.frame_stride = 0u;
    struct source_t {
        u32_t frames, kept;
        um::image_extent_t native;
        um::video_grid_t grid;
        u32_t cells = 1024u;
    };
    for (source_t const& source : {source_t {300u, 0u, {640u, 360u}, {29u, 4u, 7u}},   // 10 s at 30 frames a second
                                   source_t {300u, 0u, {1280u, 720u}, {18u, 5u, 9u}},  //
                                   source_t {30u, 0u, {320u, 240u}, {9u, 9u, 12u}},    // 10 s at 3 frames a second
                                   source_t {300u, 16u, {640u, 360u}, {8u, 8u, 14u}},  //
                                   source_t {300u, 16u, {1280u, 720u}, {8u, 8u, 15u}}, //
                                   source_t {30u, 16u, {320u, 240u}, {8u, 9u, 13u}},   //
                                   source_t {300u, 8u, {640u, 360u}, {4u, 12u, 21u}},  //
                                   source_t {300u, 8u, {1280u, 720u}, {4u, 12u, 21u}}, //
                                   source_t {30u, 8u, {320u, 240u}, {4u, 13u, 18u}},   //
                                   source_t {10u, 16u, {640u, 360u}, {5u, 10u, 18u}},  // shorter than its count
                                   source_t {300u, 64u, {640u, 360u}, {32u, 6u, 10u}, 2048u},
                                   source_t {300u, 64u, {640u, 360u}, {32u, 8u, 14u}, 4096u},
                                   source_t {300u, 0u, {640u, 360u}, {46u, 7u, 12u}, 4096u}}) {
        video_shape.frames = source.kept;
        um::video_grid_t const grid = um::video_tube_grid(source.frames, source.native, video_shape, source.cells);
        expect_true(grid.temporal_groups == source.grid.temporal_groups && grid.patch_rows == source.grid.patch_rows &&
                        grid.patch_columns == source.grid.patch_columns,
                    "{} frames of {}×{} at {} kept in {} cells must tile {}×{}×{}, got {}×{}×{}", source.frames,
                    source.native.width, source.native.height, source.kept, source.cells, source.grid.temporal_groups,
                    source.grid.patch_rows, source.grid.patch_columns, grid.temporal_groups, grid.patch_rows,
                    grid.patch_columns);
        u32_t const sampled = grid.temporal_groups * video_shape.tube_frames;
        u32_t const last = um::video_sampled_frame(sampled - 1u, sampled, source.frames, 0u);
        expect_true(um::video_sampled_frame(0u, sampled, source.frames, 0u) == 0u &&
                        (last + 1u) * sampled >= source.frames * (sampled - 1u),
                    "{} frames must spread over all {}, not end at {}", sampled, source.frames, last);
    }
}

/** A media clique keeps the captions it would in a row of 1,024, except that a longer one drawn
 *  first stays whole and alone, while a text's captions may fill the row. */
static void test_captions_share_their_budget() {
    struct clique_t {
        modality_t positive;
        u32_t columns;
        std::vector<std::size_t> captions;
        std::size_t kept, cells;
    };
    for (clique_t const& clique : {clique_t {modality_t::image_k, 4096u, {400, 400, 400, 400, 400}, 2, 800},
                                   clique_t {modality_t::image_k, 1024u, {400, 400, 400, 400, 400}, 2, 800},
                                   clique_t {modality_t::image_k, 4096u, {1500, 400, 100}, 1, 1500},
                                   clique_t {modality_t::image_k, 4096u, {400, 1500, 400}, 2, 800},
                                   clique_t {modality_t::text_k, 4096u, {400, 400, 400, 400, 400}, 5, 2000}}) {
        caption_room_t room {.budget = caption_cells(clique.positive, clique.columns)};
        std::size_t kept = 0;
        for (std::size_t const cells : clique.captions) kept += room.take(cells);
        expect_true(kept == clique.kept && room.taken == clique.cells,
                    "a clique of {} captions keeps {} in {} cells, not {} in {}", clique.captions.size(), kept,
                    room.taken, clique.kept, clique.cells);
    }
}

/** A clique visits a row's texts in an order that its key alone picks, whichever columns hold them,
 *  so equal texts join as often as each other wherever they sit beside a longer one. */
static void test_visits_favour_no_position() {
    std::size_t const texts = 6, draws = 20000;
    auto const order = [](u64_t key, std::vector<elements_t> const& columns) {
        std::vector<u64_t> visited;
        visit_texts(
            0, columns.size(), key, [&](std::size_t column) noexcept { return columns[column]; },
            [](u64_t, std::size_t) noexcept { return false; },
            [&](u64_t text, std::size_t) noexcept { visited.push_back(text); });
        return visited;
    };
    std::vector<std::size_t> joined(texts);
    std::size_t moved = 0;
    for (std::size_t draw = 0; draw != draws; ++draw) {
        u64_t const key = splitmix64_hash_t {}(draw);
        std::vector<u64_t> const visited = order(key, {{0, texts}});
        moved += visited != order(key, {{0, 2}, {2, 0}, {2, 1}, {3, 3}});
        caption_room_t room {.budget = caption_cells(modality_t::image_k, 4096u)};
        for (u64_t const text : visited) joined[text] += room.take(text == 2 ? 700 : 200);
    }
    expect_true(moved == 0, "{} of {} keys order four columns unlike one", moved, draws);
    for (std::size_t text = 0; text != texts; ++text)
        expect_true(text == 2 || std::abs(f64_t(joined[text]) / joined[0] - 1.0) < 0.05,
                    "text {} joins {} cliques, and the first {}", text, joined[text], joined[0]);
}

// Tier C / D — on-device decode into a real batch. Every helper allocates the actual
// `multimodal_batch_on_gpu_t::make` batch (exercising the real allocation + zero-gating), decodes a
// blob or fabricates a segment table, and asserts the segment contract shape-agnostically, so an
// external `UFORM_TEST_*` fixture of any resolution passes.

/**
 *  @brief The batch's positional crux: fabricate a row mixing text + image + video + audio segments
 *      (with their shape descriptors), stage them onto a real batch, run @ref fill_coords , and
 *      check every cell's @c (t,h,w) against a host oracle.
 *
 *  Text / audio walk the 1-D position axis, image is 2-D spatial, video is 3-D absolute-frame.
 *  Needs no external media.
 *
 *  @param[in,out] arena The device arena the batch and coordinate scratch are allocated from.
 *  @param[in,out] stream The stream every stage enqueues on.
 */
static void test_fill_coords_routes_every_modality(cuda_arena_t& arena, executor_stream_t& stream) {
    u32_t const columns = 32u, max_segments = 8u, tube_frames = 2u;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 1u;
    shape.max_segments_per_gpu = max_segments;
    shape.max_columns_per_row = columns;
    shape.video.tube_frames = tube_frames; // image/video patch sides stay 0 — fill_coords reads only descriptors
    auto [batch, status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(status, "coords batch make: {}", to_string(status.status_))) return;

    // Four packed segments in one row: text(3), image(6 = 2×3), video(8 = tg2·pr2·pc2), audio(4).
    u32r1_tensor_pinned_t offsets = make_zeros<u32r1_tensor_pinned_t>({max_segments + 1u});
    u32r1_tensor_pinned_t lengths = make_zeros<u32r1_tensor_pinned_t>({max_segments});
    modr1_tensor_pinned_t modality = make_zeros<modr1_tensor_pinned_t>({max_segments});
    u16r2_tensor_pinned_t image_shapes = make_zeros<u16r2_tensor_pinned_t>({max_segments, 2u});
    u16r2_tensor_pinned_t video_shapes = make_zeros<u16r2_tensor_pinned_t>({max_segments, 3u});
    if (!expect_true(offsets && lengths && modality && image_shapes && video_shapes, "coords staging alloc failed"))
        return;
    u32_t const live_offsets[] = {0u, 3u, 9u, 17u, 21u, 21u, 21u, 21u, 21u};
    u32_t const live_lengths[] = {3u, 6u, 8u, 4u, 0u, 0u, 0u, 0u};
    modality_t const live_modality[] = {modality_t::text_k,  modality_t::image_k, modality_t::video_k,
                                        modality_t::audio_k, modality_t::text_k,  modality_t::text_k,
                                        modality_t::text_k,  modality_t::text_k};
    for (std::size_t s = 0; s != max_segments + 1u; ++s) offsets[s] = live_offsets[s];
    for (std::size_t s = 0; s != max_segments; ++s) {
        lengths[s] = live_lengths[s];
        modality[s] = live_modality[s];
    }
    image_shapes[1, 0] = 2; // segment 1: patch_rows=2, patch_cols=3
    image_shapes[1, 1] = 3;
    video_shapes[2, 0] = 2; // segment 2: tg=2, pr=2, pc=2
    video_shapes[2, 1] = 2;
    video_shapes[2, 2] = 2;

    if (!expect_true(
            copy_host_to_device(offsets.view(), batch.segment_offsets.span(), stream) &&
                copy_host_to_device(lengths.view(), batch.segment_lengths.span(), stream) &&
                copy_host_to_device(modality.view(), batch.segment_modality.span(), stream) &&
                copy_host_to_device(image_shapes.view().flatten<1>(), batch.image_shapes.span().flatten<1>(), stream) &&
                copy_host_to_device(video_shapes.view().flatten<1>(), batch.video_shapes.span().flatten<1>(), stream),
            "coords staging copy failed"))
        return;

    std::size_t const tokens = columns; // one row
    // Device memory: `uninitialized` + explicit memset — `zeros` writes through the host pointer.
    i16r2_tensor_arena_t coords = make_uninitialized<i16r2_tensor_arena_t>({tokens, 3u},
                                                                           cuda_arena_allocator<i16_t> {arena});
    if (!expect_true(coords, "coords scratch alloc failed")) return;
    if (!expect_true(cuMemsetD8(device_address(coords.data()), 0, tokens * 3u * sizeof(i16_t)) == CUDA_SUCCESS,
                     "coords scratch reset failed"))
        return;
    expected_t filled = fill_coords(batch.segment_offsets.span(), batch.segment_lengths.span(),
                                    batch.segment_modality.span(), batch.image_shapes.view(), batch.video_shapes.view(),
                                    tube_frames, coords.span(), stream);
    expect_true(static_cast<bool>(filled), "fill_coords should succeed: {}", to_string(filled.status_));
    if (!filled) return;

    i16r2_tensor_pinned_t host = make_zeros<i16r2_tensor_pinned_t>({tokens, 3u});
    if (!expect_true(host, "coords readback alloc failed")) return;
    if (!expect_true(copy_device_to_host(coords.view().flatten<1>(), host.span().flatten<1>(), stream),
                     "coords readback copy failed"))
        return;
    if (CUresult synced = cuStreamSynchronize(native_stream(stream));
        !expect_true(synced == CUDA_SUCCESS, "coords readback sync failed"))
        return;

    bool ok = true;
    for (std::size_t s = 0; s != max_segments; ++s)
        for (std::size_t k = 0; k != lengths[s]; ++k) {
            i16_t want_t = 0, want_h = 0, want_w = 0;
            switch (modality[s]) {
            case modality_t::text_k:
            case modality_t::audio_k: want_t = static_cast<i16_t>(k); break; // 1-D position, like a token
            case modality_t::image_k: {
                u32_t const pc = image_shapes[s, 1];
                want_h = static_cast<i16_t>(k / pc);
                want_w = static_cast<i16_t>(k % pc);
                break;
            }
            case modality_t::video_k: {
                u32_t const pc = video_shapes[s, 2], gpf = static_cast<u32_t>(video_shapes[s, 1]) * pc;
                want_t = static_cast<i16_t>((k / gpf) * tube_frames); // the tube's first sampled frame
                want_h = static_cast<i16_t>((k % gpf) / pc);
                want_w = static_cast<i16_t>((k % gpf) % pc);
                break;
            }
            }
            std::size_t const token = offsets[s] + k;
            ok = ok && host[token, 0] == want_t && host[token, 1] == want_h && host[token, 2] == want_w;
        }
    expect_true(ok, "every cell's (t,h,w) must match the per-modality coordinate oracle");
}

/** `pack_tokens` writes the prefix, then the text, and counts both in the segment's length. */
static void test_pack_tokens_starts_with_prefix(cuda_arena_t& arena, executor_stream_t& stream) {
    char const text[] = "abcde", prefix_text[] = "q:";
    u64_t const host_offsets[] = {0, 3, 5}, host_elements[] = {1, 0};
    using bytes_t = nk::tensor<b8_t, cuda_arena_allocator<b8_t>, 1>;
    using u64s_t = nk::tensor<u64_t, cuda_arena_allocator<u64_t>, 1>;
    using u32s_t = nk::tensor<u32_t, cuda_arena_allocator<u32_t>, 1>;
    using tokens_t = nk::tensor<token_id_t, cuda_arena_allocator<token_id_t>, 2>;
    using modalities_t = nk::tensor<modality_t, cuda_arena_allocator<modality_t>, 1>;
    bytes_t payload = make_uninitialized<bytes_t>({5u}, cuda_arena_allocator<b8_t> {arena});
    bytes_t prefix = make_uninitialized<bytes_t>({2u}, cuda_arena_allocator<b8_t> {arena});
    u64s_t offsets = make_uninitialized<u64s_t>({3u}, cuda_arena_allocator<u64_t> {arena});
    u64s_t elements = make_uninitialized<u64s_t>({2u}, cuda_arena_allocator<u64_t> {arena});
    tokens_t tokens = make_uninitialized<tokens_t>({1u, 16u}, cuda_arena_allocator<token_id_t> {arena});
    u32s_t segment_offsets = make_uninitialized<u32s_t>({3u}, cuda_arena_allocator<u32_t> {arena});
    u32s_t segment_lengths = make_uninitialized<u32s_t>({2u}, cuda_arena_allocator<u32_t> {arena});
    modalities_t segment_modality = make_uninitialized<modalities_t>({2u}, cuda_arena_allocator<modality_t> {arena});
    u32s_t dropped = make_uninitialized<u32s_t>({1u}, cuda_arena_allocator<u32_t> {arena});
    if (!expect_true(payload && prefix && offsets && elements && tokens && segment_offsets && segment_lengths &&
                         segment_modality && dropped,
                     "pack scratch alloc failed"))
        return;
    bool const staged = copy_host_to_device<b8_t>(std::as_bytes(std::span {text, 5}), payload.span(), stream) &&
                        copy_host_to_device<b8_t>(std::as_bytes(std::span {prefix_text, 2}), prefix.span(), stream) &&
                        copy_host_to_device<u64_t>(std::span {host_offsets}, offsets.span(), stream) &&
                        copy_host_to_device<u64_t>(std::span {host_elements}, elements.span(), stream) &&
                        zero_async(dropped.span(), stream);
    if (!expect_true(staged, "pack staging failed")) return;
    expected_t packed = pack_tokens(column_view_t {payload.view(), offsets.view()}, elements.view(), prefix.view(),
                                    tokens.span(), segment_offsets.span(), segment_lengths.span(),
                                    segment_modality.span(), dropped.span(), stream);
    if (!expect_true(packed, "pack_tokens failed: {}", packed.description_)) return;

    token_id_t host_tokens[16] = {};
    u32_t host_lengths[2] = {}, host_dropped = 1;
    bool const landed = copy_device_to_host(tokens.view().flatten<1>(), std::span {host_tokens}, stream) &&
                        copy_device_to_host(segment_lengths.view(), std::span {host_lengths}, stream) &&
                        copy_device_to_host(dropped.view(), std::span {&host_dropped, 1}, stream) &&
                        cuStreamSynchronize(native_stream(stream)) == CUDA_SUCCESS;
    if (!expect_true(landed, "pack readback failed")) return;
    char const expected[] = "q:deq:abc";
    bool matches = host_lengths[0] == 4u && host_lengths[1] == 5u && host_dropped == 0u;
    for (std::size_t index = 0; index != 9; ++index)
        matches = matches && host_tokens[index] == static_cast<token_id_t>(static_cast<u8_t>(expected[index]));
    expect_true(matches, "two segments read \"q:de\" and \"q:abc\" (lengths {} and {}, {} dropped)", host_lengths[0],
                host_lengths[1], host_dropped);
}

/**
 *  @brief Decode @p clip into a one-row audio batch and assert the raw-frame contract: one
 *      @c audio_k segment filling the row, finite samples, and a PAD @c text_k remainder.
 *  @param[in] label The case label the diagnostics print.
 *  @param[in] clip The encoded clip bytes; an empty clip skips the case.
 *  @param[in,out] arena The device arena.
 *  @param[in,out] stream The stream every stage enqueues on.
 *  @param[in,out] pool The CPU-decode worker pool.
 */
static case_result_t test_audio_decode(sz::string_view_t label, st::basic_vector<b8_t> const& clip, cuda_arena_t& arena,
                                       executor_stream_t& stream, fu::pool_t& pool) {
    if (clip.empty()) return case_result_t::skipped("needs a readable UFORM_TEST_AUDIO fixture");
    u32_t const columns = 24u, chunk = 400u, max_segments = 4u, sample_rate = 16000u;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 1u;
    shape.max_segments_per_gpu = max_segments;
    shape.max_columns_per_row = columns;
    shape.audio.chunk_samples = chunk;
    shape.audio.sample_rate = sample_rate;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "[{}] audio batch make: {}", label, to_string(make_batch_status.status_)))
        return {};

    bytes_view_t blob = clip;
    auto [tape, make_tape_status] = fabricated_tape_t::make(arena, stream, {&blob, 1});
    if (!expect_true(make_tape_status, "[{}] audio tape: {}", label, to_string(make_tape_status.status_))) return {};
    stack_array<u64_t, 1> drawn;
    [[maybe_unused]] status_t const pushed = drawn.push_back(0);
    audio_batch_shape_t const representation {chunk, sample_rate};
    std::span<audio_batch_shape_t const> const representations {&representation, 1};
    expected_t decoded = decode_audios(pool.get(), tape.view(), drawn.view(), representations,
                                       batch.audio_samples.span(), batch.segment_offsets.span(),
                                       batch.segment_lengths.span(), batch.segment_modality.span(),
                                       batch.dropped.span(), stream);
    expect_true(static_cast<bool>(decoded), "[{}] decode_audios should succeed: {}", label, to_string(decoded.status_));
    if (!decoded) return {};

    modr1_tensor_pinned_t modality = make_zeros<modr1_tensor_pinned_t>({max_segments});
    u32r1_tensor_pinned_t lengths = make_zeros<u32r1_tensor_pinned_t>({max_segments});
    u32r1_tensor_pinned_t offsets = make_zeros<u32r1_tensor_pinned_t>({max_segments + 1u});
    f32r1_tensor_pinned_t samples = make_zeros<f32r1_tensor_pinned_t>({batch.audio_samples.numel()});
    if (!expect_true(modality && lengths && offsets && samples, "[{}] audio readback alloc", label)) return {};
    if (!expect_true(copy_device_to_host(batch.segment_modality.view(), modality.span(), stream) &&
                         copy_device_to_host(batch.segment_lengths.view(), lengths.span(), stream) &&
                         copy_device_to_host(batch.segment_offsets.view(), offsets.span(), stream) &&
                         copy_device_to_host(batch.audio_samples.view().flatten<1>(), samples.span(), stream),
                     "[{}] audio readback copy failed", label))
        return {};
    if (CUresult synced = cuStreamSynchronize(native_stream(stream));
        !expect_true(synced == CUDA_SUCCESS, "[{}] audio readback sync failed", label))
        return {};

    expect_true(modality[0] == modality_t::audio_k, "[{}] first segment must be audio_k (got {})", label,
                static_cast<int>(modality[0]));
    u32_t const half_row = media_cells(modality_t::audio_k, columns);
    expect_true(lengths[0] != 0u && lengths[0] <= half_row,
                "[{}] one clip holds the frames it was heard to fill: length {} must be within {}", label, lengths[0],
                half_row);
    expect_true(offsets[0] == 0u, "[{}] first segment must start at the row origin (got {})", label, offsets[0]);
    bool finite = true;
    std::size_t const live = std::size_t {lengths[0]} * chunk;
    for (std::size_t i = 0; i != live; ++i) finite = finite && std::isfinite(samples[i]);
    expect_true(finite, "[{}] every audio sample must be finite", label);
    bool pad = true;
    for (std::size_t s = 1; s != max_segments; ++s) pad = pad && lengths[s] == 0u && modality[s] == modality_t::text_k;
    expect_true(pad, "[{}] audio PAD segments must have zero length and text_k", label);
    expect_true(offsets[max_segments] == lengths[0], "[{}] terminal offset must close the last segment", label);
    return {};
}

/**
 *  @brief A real env audio clip and an in-test garbage blob decode into one two-row batch: mark-and-continue
 *      keeps the batch coherent — the garbage row fault-isolates to silence while both segments stay @c audio_k
 *      and the decode as a whole still succeeds.
 *  @param[in,out] arena The device arena.
 *  @param[in,out] stream The stream every stage enqueues on.
 *  @param[in,out] pool The CPU-decode worker pool.
 *  @param[in] clip The real env audio clip; an empty clip skips the case.
 */
static case_result_t test_audio_fault_isolation(cuda_arena_t& arena, executor_stream_t& stream, fu::pool_t& pool,
                                                st::basic_vector<b8_t> const& clip) {
    if (clip.empty()) return case_result_t::skipped("needs a UFORM_TEST_AUDIO fixture");
    u32_t const columns = 16u, chunk = 400u, max_segments = 4u, sample_rate = 16000u;
    st::basic_vector<b8_t> garbage; // not a decodable container → padding, but not the whole batch
    if (!expect_true(!st::failed(garbage.resize(64u)), "garbage scratch alloc failed")) return {};
    for (std::size_t i = 0; i != garbage.size(); ++i) garbage[i] = b8_t {0x7F};

    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 2u;
    shape.max_segments_per_gpu = max_segments;
    shape.max_columns_per_row = columns;
    shape.audio.chunk_samples = chunk;
    shape.audio.sample_rate = sample_rate;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "isolation batch make: {}", to_string(make_batch_status.status_))) return {};

    stack_array<bytes_view_t, 2> blobs;
    [[maybe_unused]] status_t const pushed_clip = blobs.push_back(bytes_view_t {clip});
    [[maybe_unused]] status_t const pushed_garbage = blobs.push_back(bytes_view_t {garbage});
    auto [tape, make_tape_status] = fabricated_tape_t::make(arena, stream, blobs.view());
    if (!expect_true(make_tape_status, "isolation tape: {}", to_string(make_tape_status.status_))) return {};
    stack_array<u64_t, 2> drawn;
    [[maybe_unused]] status_t const pushed_first = drawn.push_back(0);
    [[maybe_unused]] status_t const pushed_second = drawn.push_back(1);
    audio_batch_shape_t const representation {chunk, sample_rate};
    std::span<audio_batch_shape_t const> const representations {&representation, 1};
    expected_t decoded = decode_audios(pool.get(), tape.view(), drawn.view(), representations,
                                       batch.audio_samples.span(), batch.segment_offsets.span(),
                                       batch.segment_lengths.span(), batch.segment_modality.span(),
                                       batch.dropped.span(), stream);
    expect_true(static_cast<bool>(decoded), "one corrupt clip among good must not fail the batch: {}",
                to_string(decoded.status_));
    if (!decoded) return {};

    modr1_tensor_pinned_t modality = make_zeros<modr1_tensor_pinned_t>({max_segments});
    u32r1_tensor_pinned_t lengths = make_zeros<u32r1_tensor_pinned_t>({max_segments});
    f32r2_tensor_pinned_t samples = make_zeros<f32r2_tensor_pinned_t>({2u, std::size_t {columns} * chunk});
    if (!expect_true(modality && lengths && samples, "isolation readback alloc failed")) return {};
    if (!expect_true(
            copy_device_to_host(batch.segment_modality.view(), modality.span(), stream) &&
                copy_device_to_host(batch.segment_lengths.view(), lengths.span(), stream) &&
                copy_device_to_host(batch.audio_samples.view().flatten<1>(), samples.span().flatten<1>(), stream),
            "isolation readback copy failed"))
        return {};
    if (CUresult synced = cuStreamSynchronize(native_stream(stream));
        !expect_true(synced == CUDA_SUCCESS, "isolation readback sync failed"))
        return {};

    expect_true(modality[0] == modality_t::audio_k && lengths[0] != 0u, "the good clip must be an audio_k segment");
    expect_true(modality[1] == modality_t::text_k && lengths[1] == 0u,
                "a corrupt clip must take no cells and read as padding, got length {}", lengths[1]);
    bool finite = true;
    for (std::size_t i = 0; i != std::size_t {lengths[0]} * chunk; ++i) finite = finite && std::isfinite(samples[0, i]);
    expect_true(finite, "the good clip's samples must be finite beside a corrupt neighbour");
    return {};
}

/**
 *  @brief Decode a corrupt PNG and then @p blob into a one-row RGBA image batch and assert: the PNG
 *      is dropped without taking cells, and @p blob is an @c image_k segment at the row origin,
 *      with an @c image_shapes entry that factors its length and a valid alpha byte.
 *  @param[in] label The case label the diagnostics print.
 *  @param[in] blob The encoded image bytes; an empty blob skips the case.
 *  @param[in,out] arena The device arena.
 *  @param[in,out] stream The stream every stage enqueues on.
 *  @param[in,out] pool The CPU-decode worker pool.
 *  @param[in,out] jpeg This GPU's nvJPEG session.
 */
static case_result_t test_image_decode(sz::string_view_t label, st::basic_vector<b8_t> const& blob, cuda_arena_t& arena,
                                       executor_stream_t& stream, fu::pool_t& pool, nvjpeg_session_t& jpeg) {
    if (blob.empty()) return case_result_t::skipped("needs a readable UFORM_TEST_IMAGE fixture");
    u32_t const columns = 64u, patch = 16u, channels = 4u, max_segments = 4u;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 1u;
    shape.max_segments_per_gpu = max_segments;
    shape.max_columns_per_row = columns;
    shape.image.patch_side = patch;
    shape.image.channels = channels;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "[{}] image batch make: {}", label, to_string(make_batch_status.status_)))
        return {};

    bytes_view_t const blobs[] = {std::as_bytes(std::span {corrupt_png_k}), blob};
    auto [tape, make_tape_status] = fabricated_tape_t::make(arena, stream, blobs);
    if (!expect_true(make_tape_status, "[{}] image tape: {}", label, to_string(make_tape_status.status_))) return {};
    u64_t const drawn[] = {0, 1};
    image_batch_shape_t const representation {patch, channels};
    std::span<image_batch_shape_t const> const representations {&representation, 1};
    expected_t decoded = decode_images(jpeg, pool.get(), tape.view(), std::span {drawn}, representations,
                                       batch.images.span(), batch.image_shapes.span(), batch.segment_offsets.span(),
                                       batch.segment_lengths.span(), batch.segment_modality.span(),
                                       batch.dropped.span(), stream);
    expect_true(static_cast<bool>(decoded), "[{}] decode_images should succeed: {}", label, decoded.description_);
    if (!decoded) return {};

    modr1_tensor_pinned_t modality = make_zeros<modr1_tensor_pinned_t>({max_segments});
    u32r1_tensor_pinned_t lengths = make_zeros<u32r1_tensor_pinned_t>({max_segments});
    u32r1_tensor_pinned_t offsets = make_zeros<u32r1_tensor_pinned_t>({max_segments + 1u});
    u16r2_tensor_pinned_t shapes = make_zeros<u16r2_tensor_pinned_t>({max_segments, 2u});
    pixelr2_tensor_pinned_t pixels = make_zeros<pixelr2_tensor_pinned_t>(
        {batch.images.numel() / channels, std::size_t {channels}});
    if (!expect_true(modality && lengths && offsets && shapes && pixels, "[{}] image readback alloc", label)) return {};
    if (!expect_true(
            copy_device_to_host(batch.segment_modality.view(), modality.span(), stream) &&
                copy_device_to_host(batch.segment_lengths.view(), lengths.span(), stream) &&
                copy_device_to_host(batch.segment_offsets.view(), offsets.span(), stream) &&
                copy_device_to_host(batch.image_shapes.view().flatten<1>(), shapes.span().flatten<1>(), stream) &&
                copy_device_to_host(batch.images.view().flatten<1>(), pixels.span().flatten<1>(), stream),
            "[{}] image readback copy failed", label))
        return {};
    if (CUresult synced = cuStreamSynchronize(native_stream(stream));
        !expect_true(synced == CUDA_SUCCESS, "[{}] image readback sync failed", label))
        return {};

    expect_true(modality[0] == modality_t::text_k && lengths[0] == 0u,
                "[{}] a corrupt PNG must drop, not fail the batch (length {})", label, lengths[0]);
    u32_t const patch_rows = shapes[1, 0], patch_cols = shapes[1, 1];
    expect_true(modality[1] == modality_t::image_k, "[{}] the image's segment must be image_k (got {})", label,
                static_cast<int>(modality[1]));
    expect_true(lengths[1] > 0u && lengths[1] <= columns, "[{}] one image is a sub-row segment (length {} of {})",
                label, lengths[1], columns);
    expect_true(patch_rows * patch_cols == lengths[1],
                "[{}] image_shapes (rows,cols)=({},{}) must multiply to the segment length {}", label, patch_rows,
                patch_cols, lengths[1]);
    expect_true(offsets[1] == 0u, "[{}] the image must start at the row origin (got {})", label, offsets[1]);
    u32_t max_alpha = 0u;
    std::size_t const live_pixels = std::size_t {lengths[1]} * patch * patch; // cells × pixels-per-patch
    for (std::size_t p = 0; p != live_pixels; ++p) max_alpha = fu::max_of<u32_t>(max_alpha, pixels[p, 3]); // alpha lane
    expect_true(max_alpha <= 255u, "[{}] alpha channel must be a valid byte", label); // shape-agnostic

    // Placed on the cells of its own grid, after a gap, the image keeps that grid and that place.
    auto [probe, probe_status] = um::probe_image(blob);
    if (!expect_true(probe_status, "[{}] the image should probe", label)) return {};
    shape.max_columns_per_row = 4096u;
    auto [wide, make_wide_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_wide_status, "[{}] wide batch make: {}", label, to_string(make_wide_status.status_)))
        return {};
    um::patch_grid_t const own = um::image_native_grid(probe.extent, patch, shape.max_columns_per_row);
    u32_t const own_cells = u32_t {own.rows} * own.columns;
    u32_t const placed_offsets[] = {0u, shape.max_columns_per_row - own_cells}, placed_cells[] = {1u, own_cells};
    decoded = decode_images(jpeg, pool.get(), tape.view(), std::span {drawn}, representations, wide.images.span(),
                            wide.image_shapes.span(), wide.segment_offsets.span(), wide.segment_lengths.span(),
                            wide.segment_modality.span(), wide.dropped.span(), stream,
                            u32r1_view_t {placed_offsets, 2u}, u32r1_view_t {placed_cells, 2u});
    if (!expect_true(static_cast<bool>(decoded), "[{}] a placed decode should succeed: {}", label,
                     decoded.description_))
        return {};
    if (!expect_true(
            copy_device_to_host(wide.segment_offsets.view(), offsets.span(), stream) &&
                copy_device_to_host(wide.image_shapes.view().flatten<1>(), shapes.span().flatten<1>(), stream) &&
                cuStreamSynchronize(native_stream(stream)) == CUDA_SUCCESS,
            "[{}] placed readback failed", label))
        return {};
    expect_true(shapes[1, 0] == own.rows && shapes[1, 1] == own.columns && offsets[1] == placed_offsets[1],
                "[{}] a placed image keeps its own {}×{} grid at {}, got {}×{} at {}", label, own.rows, own.columns,
                placed_offsets[1], shapes[1, 0], shapes[1, 1], offsets[1]);
    return {};
}

/** Decode every @p blobs image in one batch, then each alone with the same shape, and require each
 *  image's patches to match bit for bit, so no image's decode writes into another's region. */
static case_result_t test_image_batch_matches_single(std::span<st::basic_vector<b8_t> const> blobs, cuda_arena_t& arena,
                                                     executor_stream_t& stream, fu::pool_t& pool,
                                                     nvjpeg_session_t& jpeg) {
    if (blobs.size() < 2) return case_result_t::skipped("needs at least two UFORM_TEST_IMAGE fixtures");
    u32_t const columns = 256u, patch = 16u, channels = 4u, images = static_cast<u32_t>(blobs.size());
    std::size_t const cell_pixels = std::size_t {patch} * patch * channels;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = images;
    shape.max_segments_per_gpu = images;
    shape.max_columns_per_row = columns;
    shape.image.patch_side = patch;
    shape.image.channels = channels;
    st::basic_vector<bytes_view_t> views;
    for (st::basic_vector<b8_t> const& blob : blobs)
        if (!expect_true(!st::failed(views.push_back(bytes_view_t {blob})), "blob view append")) return {};
    auto [tape, make_tape_status] = fabricated_tape_t::make(arena, stream, views);
    if (!expect_true(make_tape_status, "image tape: {}", to_string(make_tape_status.status_))) return {};
    image_batch_shape_t const representation {patch, channels};

    // One decode of `drawn` into a fresh batch, landing its offsets, lengths and cell pixels.
    struct landed_t {
        u32r1_tensor_pinned_t offsets, lengths;
        pixelr1_tensor_pinned_t pixels;
    };
    auto decode = [&](std::span<u64_t const> drawn, landed_t& landed) -> bool {
        auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
        if (!make_batch_status) return false;
        if (!decode_images(jpeg, pool.get(), tape.view(), drawn, {&representation, 1}, batch.images.span(),
                           batch.image_shapes.span(), batch.segment_offsets.span(), batch.segment_lengths.span(),
                           batch.segment_modality.span(), batch.dropped.span(), stream))
            return false;
        landed.offsets = make_zeros<u32r1_tensor_pinned_t>({images + 1u});
        landed.lengths = make_zeros<u32r1_tensor_pinned_t>({images});
        landed.pixels = make_zeros<pixelr1_tensor_pinned_t>({batch.images.numel()});
        return landed.offsets && landed.lengths && landed.pixels &&
               copy_device_to_host(batch.segment_offsets.view(), landed.offsets.span(), stream) &&
               copy_device_to_host(batch.segment_lengths.view(), landed.lengths.span(), stream) &&
               copy_device_to_host(batch.images.view().flatten<1>(), landed.pixels.span(), stream) &&
               cuStreamSynchronize(native_stream(stream)) == CUDA_SUCCESS;
    };
    st::basic_vector<u64_t> drawn;
    for (std::size_t row = 0; row != images; ++row)
        if (!expect_true(!st::failed(drawn.push_back(u64_t {row})), "drawn row append")) return {};
    landed_t together;
    if (!expect_true(decode(drawn, together), "the batched decode should succeed")) return {};
    st::basic_vector<landed_t> singles;
    for (std::size_t image = 0; image != images; ++image) {
        landed_t alone;
        if (!expect_true(decode(std::span<u64_t const> {drawn}.subspan(image, 1), alone) &&
                             !st::failed(singles.push_back(std::move(alone))),
                         "image {} decoded alone should succeed", image))
            return {};
    }
    // The mean absolute pixel difference between batched `image` and single decode `single`.
    auto distance = [&](std::size_t image, std::size_t single) noexcept -> double {
        landed_t const& alone = singles[single];
        std::size_t const values = std::size_t {fu::min_of(together.lengths[image], alone.lengths[0])} * cell_pixels;
        double total = 0;
        for (std::size_t value = 0; value != values; ++value)
            total += std::abs(double(together.pixels[std::size_t {together.offsets[image]} * cell_pixels + value]) -
                              double(alone.pixels[std::size_t {alone.offsets[0]} * cell_pixels + value]));
        return values ? total / double(values) : 0.0;
    };
    for (std::size_t image = 0; image != images; ++image) {
        double const own = distance(image, image);
        std::size_t nearest = image;
        for (std::size_t single = 0; single != images; ++single)
            if (distance(image, single) < distance(image, nearest)) nearest = single;
        expect_true(own == 0.0 && together.lengths[image] == singles[image].lengths[0],
                    "image {} of {} must decode the same in a batch as alone: mean |diff| {:.3f}, " //
                    "nearest single {} at {:.3f}, cells {} vs {}",
                    image, images, own, nearest, distance(image, nearest), together.lengths[image],
                    singles[image].lengths[0]);
    }
    return {};
}

/**
 *  @brief Decode a white clip, a 10-bit one, an unreadable one and @p clip in turn, one
 *      representation per entry of @p frame_strides , and assert the middle two hold no cells.
 *
 *  The others must emit @c video_k segments without a black frame, whose @c video_shapes entry is
 *  self-consistent and fits the grid. A batch of only unreadable clips must fail.
 *
 *  Distinct strides yield distinct temporal factorizations. The footprint is derived from the
 *  fixture's native resolution and clamped to a row, so a fixture of any size downscales to fit.
 *
 *  @param[in] label The case label the diagnostics print.
 *  @param[in] clip The encoded clip bytes; an empty clip skips the case.
 *  @param[in] frame_strides One temporal stride per representation.
 *  @param[in,out] arena The device arena.
 *  @param[in,out] stream The stream every stage enqueues on.
 *  @param[in,out] pool The CPU demux pool.
 *  @param[in,out] nvdec A one-engine NVDEC session, so every clip meets its predecessor's decoder.
 */
static case_result_t test_video_decode(sz::string_view_t label, st::basic_vector<b8_t> const& clip,
                                       std::span<u32_t const> frame_strides, cuda_arena_t& arena,
                                       executor_stream_t& stream, fu::pool_t& pool, nvdec_session_t& nvdec) {
    u32_t const columns = 4096u, patch = 32u, channels = 3u, tube_frames = 2u, max_segments = 8u;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = max_segments;
    shape.max_segments_per_gpu = max_segments;
    shape.max_columns_per_row = columns;
    shape.video.patch_side = patch;
    shape.video.channels = channels;
    shape.video.tube_frames = tube_frames;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "[{}] video batch make: {}", label, to_string(make_batch_status.status_)))
        return {};

    stack_array<video_batch_shape_t, 4> representations; // one flat shape per stride, sharing the grid's patch geometry
    for (u32_t stride : frame_strides) {
        [[maybe_unused]] status_t const pushed = representations.push_back(
            video_batch_shape_t {patch, channels, tube_frames, stride});
    }

    char const unreadable[] = "no video container";
    bytes_view_t const clips[] = {std::as_bytes(std::span {white_clip_k}), std::as_bytes(std::span {ten_bit_clip_k}),
                                  std::as_bytes(std::span {unreadable}), clip};
    auto [tape, make_tape_status] = fabricated_tape_t::make(arena, stream, clips);
    if (!expect_true(make_tape_status, "[{}] video tape: {}", label, to_string(make_tape_status.status_))) return {};
    auto decode = [&](u64r1_view_t drawn) noexcept {
        return decode_videos(nvdec, pool.get(), tape.view(), drawn, representations.view(), batch.videos.span(),
                             batch.video_shapes.span(), batch.segment_offsets.span(), batch.segment_lengths.span(),
                             batch.segment_modality.span(), stream);
    };
    u64_t const drawn[] = {0, 1, 2, 3};
    expect_true(!decode(std::span {drawn}.subspan(2, 1)), "[{}] a batch of unreadable clips must fail", label);
    if (clip.empty()) return case_result_t::skipped("needs a readable UFORM_TEST_VIDEO fixture");
    expected_t decoded = decode(std::span {drawn});
    expect_true(static_cast<bool>(decoded), "[{}] decode_videos should succeed: {}", label, to_string(decoded.status_));
    if (!decoded) return {};

    modr1_tensor_pinned_t modality = make_zeros<modr1_tensor_pinned_t>({max_segments});
    u32r1_tensor_pinned_t lengths = make_zeros<u32r1_tensor_pinned_t>({max_segments});
    u32r1_tensor_pinned_t offsets = make_zeros<u32r1_tensor_pinned_t>({max_segments + 1u});
    u16r2_tensor_pinned_t shapes = make_zeros<u16r2_tensor_pinned_t>({max_segments, 3u});
    pixelr1_tensor_pinned_t pixels = make_zeros<pixelr1_tensor_pinned_t>({batch.videos.numel()});
    if (!expect_true(modality && lengths && offsets && shapes && pixels, "[{}] video readback alloc", label)) return {};
    if (!expect_true(
            copy_device_to_host(batch.segment_modality.view(), modality.span(), stream) &&
                copy_device_to_host(batch.segment_lengths.view(), lengths.span(), stream) &&
                copy_device_to_host(batch.segment_offsets.view(), offsets.span(), stream) &&
                copy_device_to_host(batch.videos.view().flatten<1>(), pixels.span(), stream) &&
                copy_device_to_host(batch.video_shapes.view().flatten<1>(), shapes.span().flatten<1>(), stream),
            "[{}] video readback copy failed", label))
        return {};
    if (CUresult synced = cuStreamSynchronize(native_stream(stream));
        !expect_true(synced == CUDA_SUCCESS, "[{}] video readback sync failed", label))
        return {};

    std::size_t const views = representations.size(), first = 3 * views; // the segments of `clip`
    std::size_t const frame_pixels = std::size_t {patch} * patch * channels, cell_pixels = tube_frames * frame_pixels;
    bool dropped = true, all_video = true, all_consistent = true, all_live = true, all_lit = true;
    for (std::size_t v = views; v != first; ++v) dropped = dropped && lengths[v] == 0u;
    for (std::size_t v = 0; v != first + views; ++v) {
        if (v >= views && v < first) continue;
        all_video = all_video && modality[v] == modality_t::video_k;
        all_live = all_live && lengths[v] != 0u && lengths[v] <= columns;
        all_consistent = all_consistent && static_cast<u32_t>(shapes[v, 0]) * shapes[v, 1] * shapes[v, 2] == lengths[v];
        std::size_t const cells = std::size_t {shapes[v, 1]} * shapes[v, 2]; // one frame's share of a tube group
        // An odd count of sampled frames pads the last tube, so its last frame goes unchecked.
        for (std::size_t frame = 0; frame + 1 != std::size_t {shapes[v, 0]} * tube_frames; ++frame) {
            u32_t brightest = 0;
            for (std::size_t cell = frame / tube_frames * cells; cell != (frame / tube_frames + 1) * cells; ++cell)
                for (std::size_t p = 0; p != frame_pixels; ++p)
                    brightest = fu::max_of<u32_t>(
                        brightest, pixels[(offsets[v] + cell) * cell_pixels + frame % tube_frames * frame_pixels + p]);
            all_lit = all_lit && brightest > 64u;
        }
    }
    expect_true(dropped, "[{}] the 10-bit and the unreadable clip must hold no cells, got {} and {}", label,
                lengths[views], lengths[2 * views]);
    expect_true(all_video, "[{}] every representation must emit a video_k segment", label);
    expect_true(all_live, "[{}] each representation must fill cells of one row ({} columns)", label, columns);
    expect_true(all_consistent, "[{}] each segment's (tg,pr,pc) must multiply to its length", label);
    expect_true(all_lit, "[{}] no frame before the padding may be black", label);
    if (views == 2)
        expect_true(shapes[first, 0] != shapes[first + 1, 0] || shapes[first, 1] != shapes[first + 1, 1] ||
                        shapes[first, 2] != shapes[first + 1, 2],
                    "[{}] distinct frame strides must yield distinct factorizations", label);
    return {};
}

/**
 *  @brief A real multimodal packet: decode a real audio clip and image, then pack both real
 *      segments — their true decoded lengths and the image's real @c (patch_rows,patch_cols) — into
 *      one mixed row and check @ref fill_coords routes each modality's coordinates.
 *
 *  A single loader owns the whole segment table at fill, so a mixed row is assembled here the way
 *  the cross-rank mixer produces it, over genuinely decoded geometry.
 *
 *  @param[in,out] arena The device arena.
 *  @param[in,out] stream The stream every stage enqueues on.
 *  @param[in,out] pool The CPU-decode worker pool.
 *  @param[in,out] jpeg This GPU's nvJPEG session.
 *  @param[in] audio_clip The real env audio clip; empty skips the case.
 *  @param[in] image_blob The real env image blob; empty skips the case.
 */
static case_result_t test_multimodal_packet_routes(cuda_arena_t& arena, executor_stream_t& stream, fu::pool_t& pool,
                                                   nvjpeg_session_t& jpeg, st::basic_vector<b8_t> const& audio_clip,
                                                   st::basic_vector<b8_t> const& image_blob) {
    if (audio_clip.empty() || image_blob.empty())
        return case_result_t::skipped("needs both UFORM_TEST_AUDIO and UFORM_TEST_IMAGE fixtures");

    // Decode the clip into an audio-only batch → its real segment length.
    u32_t const chunk = 400u, audio_columns = 12u;
    multimodal_batch_shape_t audio_shape {};
    audio_shape.max_rows_per_gpu = 1u;
    audio_shape.max_segments_per_gpu = 2u;
    audio_shape.max_columns_per_row = audio_columns;
    audio_shape.audio.chunk_samples = chunk;
    audio_shape.audio.sample_rate = 16000u;
    auto [audio_batch, make_audio_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena},
                                                                                  audio_shape);
    if (!expect_true(make_audio_batch_status, "multimodal: audio batch make: {}",
                     to_string(make_audio_batch_status.status_)))
        return {};
    bytes_view_t audio_one = audio_clip;
    auto [audio_tape, make_audio_tape_status] = fabricated_tape_t::make(arena, stream, {&audio_one, 1});
    if (!expect_true(make_audio_tape_status, "multimodal: audio tape: {}", to_string(make_audio_tape_status.status_)))
        return {};
    stack_array<u64_t, 1> audio_drawn;
    [[maybe_unused]] status_t const pushed_audio = audio_drawn.push_back(0);
    audio_batch_shape_t const audio_representation {chunk, 16000u};
    std::span<audio_batch_shape_t const> const audio_reps {&audio_representation, 1};
    if (!expect_true(decode_audios(pool.get(), audio_tape.view(), audio_drawn.view(), audio_reps,
                                   audio_batch.audio_samples.span(), audio_batch.segment_offsets.span(),
                                   audio_batch.segment_lengths.span(), audio_batch.segment_modality.span(),
                                   audio_batch.dropped.span(), stream),
                     "multimodal: audio decode failed"))
        return {};

    // Decode the blob into an image-only batch → its real segment
    // length and (patch_rows,patch_cols).
    u32_t const image_columns = 32u, patch = 16u;
    multimodal_batch_shape_t image_shape {};
    image_shape.max_rows_per_gpu = 1u;
    image_shape.max_segments_per_gpu = 2u;
    image_shape.max_columns_per_row = image_columns;
    image_shape.image.patch_side = patch;
    image_shape.image.channels = 4u;
    auto [image_batch, make_image_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena},
                                                                                  image_shape);
    if (!expect_true(make_image_batch_status, "multimodal: image batch make: {}",
                     to_string(make_image_batch_status.status_)))
        return {};
    bytes_view_t image_one = image_blob;
    auto [image_tape, make_image_tape_status] = fabricated_tape_t::make(arena, stream, {&image_one, 1});
    if (!expect_true(make_image_tape_status, "multimodal: image tape: {}", to_string(make_image_tape_status.status_)))
        return {};
    stack_array<u64_t, 1> image_drawn;
    [[maybe_unused]] status_t const pushed_image = image_drawn.push_back(0);
    image_batch_shape_t const image_representation {patch, 4u};
    std::span<image_batch_shape_t const> const image_reps {&image_representation, 1};
    if (!expect_true(decode_images(jpeg, pool.get(), image_tape.view(), image_drawn.view(), image_reps,
                                   image_batch.images.span(), image_batch.image_shapes.span(),
                                   image_batch.segment_offsets.span(), image_batch.segment_lengths.span(),
                                   image_batch.segment_modality.span(), image_batch.dropped.span(), stream),
                     "multimodal: image decode failed"))
        return {};

    // Read both decodes' real geometry back before assembling the mixed row.
    u32r1_tensor_pinned_t audio_len = make_zeros<u32r1_tensor_pinned_t>({2u});
    u32r1_tensor_pinned_t image_len = make_zeros<u32r1_tensor_pinned_t>({2u});
    u16r2_tensor_pinned_t image_grid = make_zeros<u16r2_tensor_pinned_t>({2u, 2u});
    if (!expect_true(audio_len && image_len && image_grid, "multimodal: geometry readback alloc")) return {};
    if (!expect_true(copy_device_to_host(audio_batch.segment_lengths.view(), audio_len.span(), stream) &&
                         copy_device_to_host(image_batch.segment_lengths.view(), image_len.span(), stream) &&
                         copy_device_to_host(image_batch.image_shapes.view().flatten<1>(),
                                             image_grid.span().flatten<1>(), stream),
                     "multimodal: geometry readback copy failed"))
        return {};
    if (CUresult synced = cuStreamSynchronize(native_stream(stream));
        !expect_true(synced == CUDA_SUCCESS, "multimodal: geometry readback sync failed"))
        return {};
    u32_t const audio_length = audio_len[0], image_length = image_len[0];
    u16_t const grid_rows = image_grid[0, 0], grid_cols = image_grid[0, 1];

    // Pack both real segments into one mixed row and route their coordinates.
    u32_t const columns = 64u, max_segments = 4u, tube_frames = 2u;
    if (!expect_true(audio_length + image_length <= columns,
                     "multimodal: the two real segments must fit one row ({}+{} <= {})", audio_length, image_length,
                     columns))
        return {};
    multimodal_batch_shape_t mixed_shape {};
    mixed_shape.max_rows_per_gpu = 1u;
    mixed_shape.max_segments_per_gpu = max_segments;
    mixed_shape.max_columns_per_row = columns;
    mixed_shape.video.tube_frames = tube_frames; // present so image/video shape descriptors exist
    auto [mixed_batch, make_mixed_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena},
                                                                                  mixed_shape);
    if (!expect_true(make_mixed_batch_status, "multimodal: mixed batch make: {}",
                     to_string(make_mixed_batch_status.status_)))
        return {};

    u32r1_tensor_pinned_t offsets = make_zeros<u32r1_tensor_pinned_t>({max_segments + 1u});
    u32r1_tensor_pinned_t lengths = make_zeros<u32r1_tensor_pinned_t>({max_segments});
    modr1_tensor_pinned_t modality = make_zeros<modr1_tensor_pinned_t>({max_segments});
    u16r2_tensor_pinned_t shapes = make_zeros<u16r2_tensor_pinned_t>({max_segments, 2u});
    u16r2_tensor_pinned_t video_shapes = make_zeros<u16r2_tensor_pinned_t>({max_segments, 3u});
    if (!expect_true(offsets && lengths && modality && shapes && video_shapes,
                     "multimodal: mixed staging alloc failed"))
        return {};
    for (std::size_t s = 0; s != max_segments + 1u; ++s) offsets[s] = audio_length + image_length;
    offsets[0] = 0u;
    offsets[1] = audio_length;
    lengths[0] = audio_length;
    lengths[1] = image_length;
    modality[0] = modality_t::audio_k;
    modality[1] = modality_t::image_k;
    shapes[1, 0] = grid_rows;
    shapes[1, 1] = grid_cols;
    if (!expect_true(
            copy_host_to_device(offsets.view(), mixed_batch.segment_offsets.span(), stream) &&
                copy_host_to_device(lengths.view(), mixed_batch.segment_lengths.span(), stream) &&
                copy_host_to_device(modality.view(), mixed_batch.segment_modality.span(), stream) &&
                copy_host_to_device(shapes.view().flatten<1>(), mixed_batch.image_shapes.span().flatten<1>(), stream) &&
                copy_host_to_device(video_shapes.view().flatten<1>(), mixed_batch.video_shapes.span().flatten<1>(),
                                    stream),
            "multimodal: mixed staging copy failed"))
        return {};

    std::size_t const tokens = columns;
    // Device memory: `uninitialized` + explicit memset — `zeros` writes through the host pointer.
    i16r2_tensor_arena_t coords = make_uninitialized<i16r2_tensor_arena_t>({tokens, 3u},
                                                                           cuda_arena_allocator<i16_t> {arena});
    if (!expect_true(coords, "multimodal: coords alloc failed")) return {};
    if (!expect_true(cuMemsetD8(device_address(coords.data()), 0, tokens * 3u * sizeof(i16_t)) == CUDA_SUCCESS,
                     "multimodal: coords reset failed"))
        return {};
    expected_t filled = fill_coords(mixed_batch.segment_offsets.span(), mixed_batch.segment_lengths.span(),
                                    mixed_batch.segment_modality.span(), mixed_batch.image_shapes.view(),
                                    mixed_batch.video_shapes.view(), tube_frames, coords.span(), stream);
    expect_true(static_cast<bool>(filled), "multimodal: fill_coords over the mixed packet: {}",
                to_string(filled.status_));
    if (!filled) return {};

    i16r2_tensor_pinned_t host = make_zeros<i16r2_tensor_pinned_t>({tokens, 3u});
    if (!expect_true(host, "multimodal: coords readback alloc failed")) return {};
    if (!expect_true(copy_device_to_host(coords.view().flatten<1>(), host.span().flatten<1>(), stream),
                     "multimodal: coords readback copy failed"))
        return {};
    if (CUresult synced = cuStreamSynchronize(native_stream(stream));
        !expect_true(synced == CUDA_SUCCESS, "multimodal: coords readback sync failed"))
        return {};

    bool audio_ok = true, image_ok = true;
    for (std::size_t k = 0; k != audio_length; ++k) { // audio walks the 1-D position axis
        std::size_t const token = k;
        audio_ok = audio_ok && host[token, 0] == static_cast<i16_t>(k) && host[token, 1] == 0 && host[token, 2] == 0;
    }
    u32_t const pc = grid_cols;
    for (std::size_t k = 0; k != image_length; ++k) { // image is 2-D spatial over its real grid
        std::size_t const token = std::size_t {audio_length} + k;
        image_ok = image_ok && host[token, 0] == 0 && host[token, 1] == static_cast<i16_t>(k / pc) &&
                   host[token, 2] == static_cast<i16_t>(k % pc);
    }
    expect_true(audio_ok, "multimodal: the packed audio segment's real cells must route to (k,0,0)");
    expect_true(image_ok, "multimodal: the packed image segment's real cells must route to (0,row,col)");
    return {};
}

/** Fill two steps back to back on one stream with no drain between, then replay the first step
 *  and require it bitwise equal: a fill frees its reservoir stream-ordered, so the next fill's
 *  read must not land in memory the first fill's queued decode still reads. */
static void test_paired_fill_replays_after_back_to_back_fills(ut::mixture_entry_t const& entry, cuda_arena_t& arena,
                                                              executor_stream_t& stream, fu::pool_t& pool,
                                                              nvjpeg_session_t& jpeg) {
    sz::string_view_t const name = entry.name.view();
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    u32_t const columns = 256u, patch = 16u, channels = 4u, rows = 8u, segments = 16u;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = rows;
    shape.max_segments_per_gpu = segments;
    shape.max_cliques_per_gpu = segments / 2u;
    shape.max_columns_per_row = columns;
    shape.image.patch_side = patch;
    shape.image.channels = channels;
    paired_loader_parquet_config_t config;
    ut::paired_columns_t const& columns_of_pair = std::get<ut::paired_columns_t>(entry.columns);
    config.positive_anchor = columns_of_pair.positive_anchor,
    config.positive_target = columns_of_pair.positive_target.view();
    auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, entry.glob.view(), 42u, pool.get(),
                                                                      config, modality_t::image_k, shape, stream);
    if (!expect_true(make_loader_status, "[{}] the paired loader should make: {}", name,
                     make_loader_status.description_))
        return;

    st::basic_vector<multimodal_batch_on_gpu_t> first, second;
    for (std::size_t batch = 0; batch != 2; ++batch) {
        auto [first_batch, make_first_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena},
                                                                                      shape);
        auto [second_batch, make_second_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena},
                                                                                        shape);
        if (!expect_true(make_first_batch_status && make_second_batch_status &&
                             !st::failed(first.push_back(std::move(first_batch))) &&
                             !st::failed(second.push_back(std::move(second_batch))),
                         "[{}] the batches should make", name))
            return;
    }
    using tokensr1_tensor_pinned_t = nk::tensor<token_id_t, cuda_pinned_allocator<token_id_t>, 1>;
    std::size_t const pixels = first[0].images.numel(), tokens = first[0].tokens.numel();
    pixelr1_tensor_pinned_t filled_pixels = make_zeros<pixelr1_tensor_pinned_t>({2 * pixels});
    pixelr1_tensor_pinned_t replayed_pixels = make_zeros<pixelr1_tensor_pinned_t>({2 * pixels});
    tokensr1_tensor_pinned_t filled_tokens = make_zeros<tokensr1_tensor_pinned_t>({2 * tokens});
    tokensr1_tensor_pinned_t replayed_tokens = make_zeros<tokensr1_tensor_pinned_t>({2 * tokens});
    if (!expect_true(filled_pixels && replayed_pixels && filled_tokens && replayed_tokens,
                     "[{}] the readback buffers should allocate", name))
        return;
    auto const read_back = [&](pixelr1_tensor_pinned_t& into_pixels, tokensr1_tensor_pinned_t& into_tokens) noexcept {
        for (std::size_t batch = 0; batch != first.size(); ++batch)
            if (!copy_device_to_host(first[batch].images.view().flatten<1>(),
                                     nk::tensor_span<pixel_t, 1> {into_pixels.data() + batch * pixels, pixels},
                                     stream) ||
                !copy_device_to_host(first[batch].tokens.view().flatten<1>(),
                                     nk::tensor_span<token_id_t, 1> {into_tokens.data() + batch * tokens, tokens},
                                     stream))
                return false;
        return cuStreamSynchronize(native_stream(stream)) == CUDA_SUCCESS;
    };

    expected_t filled = loader.fill(stream, jpeg, {.seed = 42u}, {}, first);
    if (filled) filled = loader.fill(stream, jpeg, {.seed = 42u, .step = {1}}, {}, second);
    if (!expect_true(filled, "[{}] the back-to-back fills should succeed: {}", name, filled.description_)) return;
    if (!expect_true(read_back(filled_pixels, filled_tokens), "[{}] the first readback", name)) return;
    if (expected_t replayed = loader.fill(stream, jpeg, {.seed = 42u}, {}, first);
        !expect_true(replayed, "[{}] the replay should succeed: {}", name, replayed.description_))
        return;
    if (!expect_true(read_back(replayed_pixels, replayed_tokens), "[{}] the replay readback", name)) return;
    expect_true(std::memcmp(filled_pixels.data(), replayed_pixels.data(), 2 * pixels * sizeof(pixel_t)) == 0,
                "[{}] the first fill's pixels should match its replay", name);
    expect_true(std::memcmp(filled_tokens.data(), replayed_tokens.data(), 2 * tokens * sizeof(token_id_t)) == 0,
                "[{}] the first fill's tokens should match its replay", name);
}

/** Write the JSON lines @p rows as the Parquet shard @p path , or return false when cuDF raises. */
bool write_parquet_fixture(char const* path, std::string_view rows) noexcept;

/** The paired fill's batch on the host. */
struct landed_pairs_t {
    u32r1_tensor_pinned_t offsets {}, lengths {}, cliques {};
    nk::tensor<segment_identity_t, cuda_pinned_allocator<segment_identity_t>, 1> identities {};
    nk::tensor<segment_role_t, cuda_pinned_allocator<segment_role_t>, 1> roles {};
    nk::tensor<token_id_t, cuda_pinned_allocator<token_id_t>, 1> tokens {};

    /** Land @p batch and wait for it, false when a copy or an allocation fails. */
    [[nodiscard]] bool land(multimodal_batch_on_gpu_t const& batch, executor_stream_t& stream) noexcept {
        std::size_t const segments = batch.segment_lengths.extent(0);
        offsets = make_zeros<u32r1_tensor_pinned_t>({segments + 1});
        lengths = make_zeros<u32r1_tensor_pinned_t>({segments});
        cliques = make_zeros<u32r1_tensor_pinned_t>({segments});
        identities = make_zeros<decltype(identities)>({segments});
        roles = make_zeros<decltype(roles)>({segments});
        tokens = make_zeros<decltype(tokens)>({batch.tokens.numel()});
        return offsets && lengths && cliques && identities && roles && tokens &&
               copy_device_to_host(batch.segment_offsets.view(), offsets.span(), stream) &&
               copy_device_to_host(batch.segment_lengths.view(), lengths.span(), stream) &&
               copy_device_to_host(batch.segment_clique.view(), cliques.span(), stream) &&
               copy_device_to_host(batch.segment_identity.view(), identities.span(), stream) &&
               copy_device_to_host(batch.segment_role.view(), roles.span(), stream) &&
               copy_device_to_host(batch.tokens.view().flatten<1>(), tokens.span(), stream) &&
               cuStreamSynchronize(native_stream(stream)) == CUDA_SUCCESS;
    }
};

/** Several caption columns lay one clique per row, its positive, then its true captions, its wrong
 *  ones and its negatives, each named by its own text, whichever columns the row or its shard
 *  lacks. Every positive has a length of its own, which names the row it came from. */
static void test_paired_fill_lays_caption_columns(cuda_arena_t& arena, executor_stream_t& stream, fu::pool_t& pool) {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const directory = scratch.path.string(), glob = directory + "/*.parquet";
    std::size_t const shortest_positive = 40;
    auto const positive = [&](std::size_t row) { return std::string(shortest_positive + row, 'p'); };
    std::string const negatives = R"(,"negative":["no","never","none"])", long_text(200, 'x');
    // A null column, a wrong caption repeating a true one, and in the second shard an absent
    // column, two captions too long for one batch row, the first of which is also a wrong one, a
    // label that a wrong caption repeats and an empty list of negatives.
    std::string const first_shard =
        R"({"anchor":["a cat","a pet"],"other":["ein Tier"],"wrong":["dog","a dog"],"positive":")" + positive(0) +
        "\"" + negatives + "}\n" + R"({"anchor":["a car","a van"],"other":null,"wrong":["bus","a bus"],"positive":")" +
        positive(1) + "\"" + negatives + "}\n" +
        R"({"anchor":["a map","a plan"],"other":["Karte"],"wrong":["globe","a map"],"positive":")" + positive(2) +
        "\"" + negatives + "}\n";
    std::string const second_shard =
        R"({"anchor":["a hat","a cap"],"label":null,"wrong":["shoe","a shoe"],"wrong_label":null,"positive":")" +
        positive(3) + "\"" + negatives + "}\n" + R"({"anchor":["1)" + long_text + R"(","2)" + long_text +
        R"("],"label":null,"wrong":["tree","1)" + long_text + R"("],"wrong_label":null,"positive":")" + positive(4) +
        "\"" + negatives + "}\n" +
        R"({"anchor":null,"label":["sweeping"],"wrong":["rest","sweeping"],"wrong_label":["cooking"],"positive":")" +
        positive(5) + "\"" + negatives + "}\n" +
        R"({"anchor":["a bed","a cot"],"label":null,"wrong":["sofa","a sofa"],"wrong_label":null,"positive":")" +
        positive(6) + "\",\"negative\":[]}\n";
    if (!expect_true(write_parquet_fixture((directory + "/first.parquet").c_str(), first_shard) &&
                         write_parquet_fixture((directory + "/second.parquet").c_str(), second_shard),
                     "the shards should write"))
        return;
    std::size_t const rows = 7;
    u32_t const expected[rows][3] = {{3, 1, 3}, {2, 1, 3}, {3, 0, 3}, {2, 1, 3}, {1, 0, 3}, {1, 1, 3}, {2, 1, 0}};

    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    u32_t const columns = 256u, segments = 64u;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 16u;
    shape.max_segments_per_gpu = segments;
    shape.max_cliques_per_gpu = segments / 2u;
    shape.max_columns_per_row = columns;
    sz::string_t anchor[3], negative_anchor[2], shared[2];
    if (!expect_true(!sz::failed(anchor[0].assign("anchor")) && !sz::failed(anchor[1].assign("other")) &&
                         !sz::failed(anchor[2].assign("label")) && !sz::failed(negative_anchor[0].assign("wrong[1]")) &&
                         !sz::failed(negative_anchor[1].assign("wrong_label")) &&
                         !sz::failed(shared[0].assign("label")) && !sz::failed(shared[1].assign("wrong_label")),
                     "the column names should allocate"))
        return;
    paired_loader_parquet_config_t config;
    config.positive_anchor = anchor, config.negative_anchor = negative_anchor, config.shared = shared;
    config.positive_target = sz::string_view_t {"positive"}, config.negative_target = sz::string_view_t {"negative"};
    auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, glob.c_str(), 42u, pool.get(), config,
                                                                      modality_t::text_k, shape, stream);
    if (!expect_true(make_loader_status, "the paired loader should make: {}", make_loader_status.description_)) return;
    // The footers count the row without an anchor out, as they cannot tell that it holds a label.
    expect_true(loader.rows() == rows - 1, "the footers count {} rows", loader.rows());
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "the batch should make: {}", make_batch_status.description_)) return;

    std::size_t laid[rows] = {};
    for (u32_t step = 0; step != 4u; ++step) {
        expected_t const filled = loader.fill(stream, {.seed = 42u, .step = {step}}, {}, {&batch, 1});
        landed_pairs_t landed;
        if (!expect_true(filled, "the fill should succeed: {}", filled.description_) ||
            !expect_true(landed.land(batch, stream), "the batch should land"))
            return;
        // Every text took the first row with room, in segment order.
        u32_t room[segments] = {}, opened = 0;
        for (std::size_t segment = 0; segment != segments && landed.lengths[segment] != 0u; ++segment) {
            u32_t const row = first_row_with_room(room, opened, landed.lengths[segment]);
            if (row == opened) room[opened++] = columns;
            expect_true(landed.offsets[segment] == (row + 1u) * columns - room[row], "segment {} starts at {}, not {}",
                        segment, landed.offsets[segment], (row + 1u) * columns - room[row]);
            room[row] -= landed.lengths[segment];
        }
        std::size_t end = 0;
        for (std::size_t first = 0; first != segments && landed.lengths[first] != 0u; first = end) {
            std::size_t const row = landed.lengths[first] - shortest_positive;
            if (!expect_true(row < rows, "segment {} is no positive", first)) return;
            segment_role_t const order[4] = {segment_role_t::positive_target_k, segment_role_t::positive_anchor_k,
                                             segment_role_t::negative_anchor_k, segment_role_t::negative_target_k};
            u32_t counts[4] = {};
            for (std::size_t part = 0; part != 4; ++part)
                for (; end != segments && landed.lengths[end] != 0u && landed.cliques[end] == landed.cliques[first] &&
                       landed.roles[end] == order[part];
                     ++end, ++counts[part]) {
                    std::string text;
                    for (std::size_t cell = 0; cell != landed.lengths[end]; ++cell)
                        text += static_cast<char>(landed.tokens[landed.offsets[end] + cell]);
                    // The shards have no item, so a row's own place names both. A positive holds
                    // its first true caption's content, but never a label's, which names no entry.
                    segment_identity_t const& named = landed.identities[end];
                    uuid128_t const entry = landed.identities[first].item, none {};
                    bool const label = row == 5 && (part == 1 || part == 2);
                    u64_t const content = part == 3   ? 0u
                                          : part != 0 ? sz::hash(sz::string_view_t {text.c_str()})
                                          : row == 5  ? 0u
                                                      : landed.identities[first + 1].content;
                    expect_true(!entry.is_nil() && named.item == (part < 2 && !label ? entry : none) &&
                                    named.source == (label ? none : entry) && named.content == content,
                                "segment {}, part {} of row {}, holds another identity", end, part, row);
                    expect_true(landed.offsets[end] % columns + landed.lengths[end] <= columns,
                                "segment {} crosses its row", end);
                }
            expect_true(counts[0] == 1 && counts[1] == expected[row][0] && counts[2] == expected[row][1] &&
                            counts[3] == expected[row][2],
                        "row {} laid {} true captions, {} wrong ones and {} negatives", row, counts[1], counts[2],
                        counts[3]);
            if (!expect_true(end != first, "segment {} opens no clique", first)) return;
            ++laid[row];
        }
    }
    for (std::size_t row = 0; row != rows; ++row) expect_true(laid[row] != 0, "row {} was never laid", row);
}

/** A caption column no fill could read is refused up front: one without a name, and a flat one that
 *  a shard lacks. */
static void test_paired_loader_refuses_unreadable_captions(executor_stream_t& stream, fu::pool_t& pool) {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const directory = scratch.path.string(), glob = directory + "/*.parquet";
    if (!expect_true(write_parquet_fixture((directory + "/first.parquet").c_str(),
                                           "{\"anchor\":[\"a cat\"],\"flat\":\"cat\",\"positive\":\"meow\"}\n") &&
                         write_parquet_fixture((directory + "/second.parquet").c_str(),
                                               "{\"anchor\":[\"a dog\"],\"positive\":\"woof\"}\n"),
                     "the shards should write"))
        return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 4u, shape.max_segments_per_gpu = 16u, shape.max_cliques_per_gpu = 8u;
    shape.max_columns_per_row = 256u;
    for (char const* const refused : {"flat", "", "[0]"}) {
        sz::string_t anchor[2];
        if (!expect_true(!sz::failed(anchor[0].assign("anchor")) && !sz::failed(anchor[1].assign(refused)),
                         "the column names should allocate"))
            return;
        paired_loader_parquet_config_t config;
        config.positive_anchor = anchor, config.positive_target = sz::string_view_t {"positive"};
        auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, glob.c_str(), 42u, pool.get(),
                                                                          config, modality_t::text_k, shape, stream);
        expect_true(make_loader_status.status_ == status_code_t::invalid_argument_k,
                    "caption column \"{}\" should be refused", refused);
    }
}

/** The reservoir's bound covers every read a fill draws from shards of uneven row groups, and at
 *  one row it stays below the shards' own bytes. */
static void test_reservoir_bound_covers_draws() {
    constexpr splitmix64_hash_t hash {};
    row_group_table_t table;
    row_group_pick_t drawn;
    reservoir_bound_t bound;
    std::vector<shard_footer_t> footers(6);
    std::size_t total_rows = 0, total_bytes = 0;
    for (std::size_t shard = 0; shard != footers.size(); ++shard) {
        for (std::size_t group = 0; group != 5 + shard; ++group) {
            std::size_t const rows = 1 + hash(shard, group) % 90, complete_rows = rows - rows / 3 * (group % 2);
            std::size_t const bytes = rows * (1 + hash(group, shard) % 1000);
            if (!expect_true(!st::failed(footers[shard].row_groups.push_back({rows, complete_rows, bytes})),
                             "the footer should append"))
                return;
            total_rows += complete_rows, total_bytes += bytes;
        }
        std::string const path = std::to_string(shard);
        expected_t charged = table.append_shard(path.c_str(), footers[shard]);
        if (charged) charged = bound.charge(footers[shard]);
        if (!expect_true(charged, "shard {} should charge: {}", shard, charged.description_)) return;
    }
    expected_t const reserved = table.reserve(drawn);
    if (!expect_true(reserved, "the draws should reserve: {}", reserved.description_)) return;
    for (std::size_t rows = 1; rows < total_rows; rows += 1 + rows / 4)
        for (u32_t step = 0; step != 200; ++step) {
            expected_t const picked_groups = table.pick({.seed = 42u, .step = {step}}, rows, 2, {}, drawn);
            if (!expect_true(picked_groups, "the draw should succeed: {}", picked_groups.description_)) return;
            std::size_t bytes = 0;
            tape_view<u32_t const> const picked = drawn.shard_groups();
            for (std::size_t pick = 0; pick != picked.size(); ++pick)
                for (u32_t const group : picked[pick]) bytes += footers[drawn.shards[pick]].row_groups[group].bytes;
            expect_true(bytes * reservoir_bound_t::copies_k <= bound.bytes(rows), "{} rows read {} bytes past {}", rows,
                        bytes, bound.bytes(rows));
        }
    expect_true(bound.bytes(1) < total_bytes, "one row reserves {} of {} bytes", bound.bytes(1), total_bytes);
}

/** A clique weighs the rows it takes: a caption that repeats in every row counts whole, though
 *  a dictionary stores it once, a positive is cut at a row, half-empty rows count for the
 *  cliques that leave them so, and a wrong caption that repeats a true one takes nothing, as no
 *  clique holds it. */
static void test_paired_loader_measures_cliques(executor_stream_t& stream, fu::pool_t& pool) {
    struct fixture_t {
        std::size_t rows, caption, even_positive, odd_positive;
        f64_t clique_cells;
    };
    u32_t const columns = 256u;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 4u, shape.max_segments_per_gpu = 16u, shape.max_cliques_per_gpu = 8u;
    shape.max_columns_per_row = columns;
    sz::string_t anchor[1], negative_anchor[1];
    if (!expect_true(!sz::failed(anchor[0].assign("caption")) && !sz::failed(negative_anchor[0].assign("wrong")),
                     "the column names should allocate"))
        return;
    paired_loader_parquet_config_t config;
    config.positive_anchor = anchor, config.negative_anchor = negative_anchor,
    config.positive_target = sz::string_view_t {"positive"};
    for (fixture_t const& fixture :
         {fixture_t {64, 64, 64, 600, 224.0}, fixture_t {64, 8, 150, 150, 256.0}, fixture_t {1, 8, 150, 150, 256.0}}) {
        scratch_directory_t const scratch;
        if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
        std::string const path = scratch.path.string() + "/shard.parquet", caption(fixture.caption, 'c');
        std::string rows;
        for (std::size_t row = 0; row != fixture.rows; ++row)
            rows += R"({"caption":[")" + caption + R"("],"wrong":[")" + caption + R"("],"positive":")" +
                    std::string(row % 2 ? fixture.odd_positive : fixture.even_positive, 'p') + "\"}\n";
        if (!expect_true(write_parquet_fixture(path.c_str(), rows), "the shard should write")) return;
        auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, path.c_str(), 42u, pool.get(),
                                                                          config, modality_t::text_k, shape, stream);
        if (!expect_true(make_loader_status, "the paired loader should make: {}", make_loader_status.description_))
            return;
        f64_t const measured = columns / loader.pairs_per_row(columns);
        expect_true(std::abs(measured / fixture.clique_cells - 1.0) < 0.05, "a clique measures {} cells, not {}",
                    measured, fixture.clique_cells);
    }
}

/** A shard that does not open fails a fill as storage does, so the same fill may be asked again,
 *  and a footer that cannot be read is no answer to whether a column is there. */
static void test_failed_reads_are_told_apart(cuda_arena_t& arena, executor_stream_t& stream, fu::pool_t& pool) {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path.string() + "/shard.parquet", moved = path + ".moved";
    if (!expect_true(write_parquet_fixture(path.c_str(), "{\"anchor\":[\"a cat\"],\"positive\":\"meow\"}\n"),
                     "the shard should write"))
        return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 4u, shape.max_segments_per_gpu = 16u, shape.max_cliques_per_gpu = 8u;
    shape.max_columns_per_row = 256u;
    sz::string_t anchor[1];
    if (!expect_true(!sz::failed(anchor[0].assign("anchor")), "the column name should allocate")) return;
    paired_loader_parquet_config_t config;
    config.positive_anchor = anchor, config.positive_target = sz::string_view_t {"positive"};
    auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, path.c_str(), 42u, pool.get(), config,
                                                                      modality_t::text_k, shape, stream);
    if (!expect_true(make_loader_status, "the paired loader should make: {}", make_loader_status.description_)) return;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "the batch should make: {}", make_batch_status.description_)) return;

    std::filesystem::rename(path, moved);
    expected_t const refused = loader.fill(stream, {.seed = 42u}, {}, {&batch, 1});
    expect_true(refused.status_ == status_code_t::invalid_argument_k, "an absent shard should not be asked again: {}",
                refused.description_);
    std::filesystem::rename(moved, path);
    expected_t const filled = loader.fill(stream, {.seed = 42u}, {}, {&batch, 1});
    expect_true(filled, "the same fill should succeed once the shard is back: {}", filled.description_);

    auto const present = parquet_file_t::holds_column(session, path.c_str(), "positive");
    auto const absent = parquet_file_t::holds_column(session, path.c_str(), "negative");
    expect_true(present && *present && absent && !*absent, "the shard holds a positive and no negative");
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 4);
    expect_true(!parquet_file_t::holds_column(session, path.c_str(), "positive"),
                "a truncated shard should not answer which columns it holds");
}

/** Ranges read ahead leave the file's pages in the page cache, a missing file is passed over, and
 *  a finished reader begins the next ranges. */
static void test_reads_ahead_fill_the_page_cache() {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path / "shard.bin";
    constexpr std::size_t bytes_k = 4u << 20;
    int const file = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    std::string const content(bytes_k, 'x');
    if (!expect_true(file >= 0 && ::write(file, content.data(), bytes_k) == static_cast<ssize_t>(bytes_k) &&
                         ::fsync(file) == 0 && ::posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED) == 0,
                     "the file should write and leave the cache"))
        return;
    void* const mapped = ::mmap(nullptr, bytes_k, PROT_READ, MAP_SHARED, file, 0);
    ::close(file);
    if (!expect_true(mapped != MAP_FAILED, "the file should map")) return;

    fu::topology_t topology;
    if (!expect_true(!fu::failed(topology.harvest()), "topology discovery failed")) return;
    auto [pool, spawn_status] = spawn_pool<fu::pool_t>(topology, 2, fu::caller_exclusive_k);
    if (!expect_true(spawn_status, "the reader pool should spawn: {}", spawn_status.description_)) return;
    auto [reader, make_reader_status] = file_reader_ahead_t::make(pool.get());
    if (!expect_true(make_reader_status, "the reader should make: {}", make_reader_status.description_)) return;
    auto const range_of = [](std::string const& at, std::size_t begin, std::size_t end) {
        st::basic_vector<file_range_t> ranges;
        file_range_t range {.range = {begin, end}};
        expect_true(!sz::failed(range.path.assign(sz::string_view_t {at.c_str()})) &&
                        !st::failed(ranges.push_back(std::move(range))),
                    "the range should allocate");
        return ranges;
    };
    auto const read = [&](std::string const& at, std::size_t begin, std::size_t end) {
        expected_t const begun = reader.read(range_of(at, begin, end));
        expect_true(begun, "the range should begin: {}", begun.description_);
        while (!reader.finished()) ::sched_yield();
    };
    read(path + ".missing", 0, bytes_k);
    read(path, 0, bytes_k / 2);
    read(path, bytes_k / 2, bytes_k);

    std::vector<unsigned char> resident(bytes_k / static_cast<std::size_t>(::sysconf(_SC_PAGESIZE)));
    bool const counted = ::mincore(mapped, bytes_k, resident.data()) == 0;
    std::size_t const cached = static_cast<std::size_t>(
        std::count_if(resident.begin(), resident.end(), [](unsigned char page) { return (page & 1u) != 0; }));
    expect_true(counted && cached == resident.size(), "{} of {} pages are cached", cached, resident.size());
    ::munmap(mapped, bytes_k);
}

/** The 16-byte identities of a shard read beside its texts when its writer indexed the pages. */
static void test_page_index_leaves_identities_readable(executor_stream_t& stream) {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path.string() + "/shard.parquet";
    if (!expect_true(write_parquet_fixture(
                         path.c_str(), "{\"caption\":\"a cat\",\"item\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}\n"),
                     "the shard should write"))
        return;
    sz::string_view_t const columns[] = {"caption", "item"};
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    auto const read = parquet_file_t::make(session, path.c_str(), std::span<sz::string_view_t const> {columns}, stream);
    if (!expect_true(read, "the shard should read: {}", read.description_)) return;
    expect_true(read->column(1).payload.size() == 16, "the identity takes {} bytes", read->column(1).payload.size());
}

/** A footer places the named columns of a row group in the shard and its members in the tar, the
 *  bytes read ahead of a fill. */
static void test_footer_places_a_row_group() {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path.string() + "/shard.parquet";
    if (!expect_true(write_parquet_fixture(path.c_str(), "{\"anchor\":[\"a cat\"],\"positive\":\"meow\"," //
                                                         "\"tar_byte_offset\":512,\"tar_byte_length\":4}\n"),
                     "the shard should write"))
        return;
    std::FILE* const tar = std::fopen((scratch.path / "shard.tar").c_str(), "wb");
    if (!expect_true(tar != nullptr && std::fclose(tar) == 0, "the tar should open")) return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    auto const size_of = [&](std::span<sz::string_view_t const> columns) {
        auto const footer = parquet_file_t::read_footer(session, path.c_str(), columns);
        if (!expect_true(footer && footer->row_groups.size() == 1, "the footer should read")) return std::size_t {0};
        row_group_footer_t const& group = footer->row_groups[0];
        expect_true(group.members.begin == 512 && group.members.end == 516, "the member spans {} to {}, not 512 to 516",
                    group.members.begin, group.members.end);
        expect_true(group.columns.begin >= 4 && group.columns.end < std::filesystem::file_size(path),
                    "the columns span {} to {}", group.columns.begin, group.columns.end);
        return group.columns.end - group.columns.begin;
    };
    sz::string_view_t const columns[] = {"positive", "anchor"};
    std::size_t const one = size_of(std::span {columns}.first(1)), both = size_of(columns);
    expect_true(one != 0 && one < both, "one column takes {} bytes and two take {}", one, both);
}

/** A row null in every required column counts once, so a group of two complete rows in three keeps
 *  both. */
static void test_footer_counts_a_null_row_once() {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path.string() + "/shard.parquet";
    if (!expect_true(write_parquet_fixture(path.c_str(), "{\"state\":\"q\",\"choices\":\"AB\",\"targets\":\"t\"}\n" //
                                                         "{\"state\":null,\"choices\":null,\"targets\":null}\n"     //
                                                         "{\"state\":\"r\",\"choices\":\"AB\",\"targets\":\"u\"}\n"),
                     "the shard should write"))
        return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    sz::string_view_t const columns[3] = {"state", "choices", "targets"};
    auto const footer = parquet_file_t::read_footer(session, path.c_str(),
                                                    std::span<sz::string_view_t const> {columns});
    expect_true(footer && footer->row_groups.size() == 1 && footer->row_groups[0].complete_rows == 2,
                "two of three rows are complete: {}", footer.description_);
}

/** A text pair reads its own column, even over a set whose media lie in tars beside its shards. */
static void test_text_pairs_pass_over_a_tar_index(cuda_arena_t& arena, executor_stream_t& stream, fu::pool_t& pool) {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path.string() + "/shard.parquet";
    // No fill should read the tar, so its bytes are no member of any kind.
    std::FILE* const tar = std::fopen((scratch.path / "shard.tar").c_str(), "wb");
    if (!expect_true(tar != nullptr, "the tar should open")) return;
    bool const written = std::fputs(std::string(1024, 't').c_str(), tar) >= 0;
    if (!expect_true(std::fclose(tar) == 0 && written, "the tar should write")) return;
    if (!expect_true(write_parquet_fixture(path.c_str(), "{\"anchor\":[\"a cat\"],\"positive\":\"meow\"," //
                                                         "\"tar_byte_offset\":512,\"tar_byte_length\":4}\n"),
                     "the shard should write"))
        return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 4u, shape.max_segments_per_gpu = 16u, shape.max_cliques_per_gpu = 8u;
    shape.max_columns_per_row = 256u;
    sz::string_t anchor[1];
    if (!expect_true(!sz::failed(anchor[0].assign("anchor")), "the column name should allocate")) return;
    paired_loader_parquet_config_t config;
    config.positive_anchor = anchor, config.positive_target = sz::string_view_t {"positive"};
    auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, path.c_str(), 42u, pool.get(), config,
                                                                      modality_t::text_k, shape, stream);
    if (!expect_true(make_loader_status, "the paired loader should make: {}", make_loader_status.description_)) return;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "the batch should make: {}", make_batch_status.description_)) return;
    expected_t const filled = loader.fill(stream, {.seed = 42u}, {}, {&batch, 1});
    landed_pairs_t landed;
    if (!expect_true(filled, "the fill should succeed: {}", filled.description_) ||
        !expect_true(landed.land(batch, stream), "the batch should land"))
        return;
    std::string text;
    for (std::size_t cell = 0; cell != landed.lengths[0]; ++cell)
        text += static_cast<char>(landed.tokens[landed.offsets[0] + cell]);
    expect_true(text == "meow", "the positive should read \"meow\", not \"{}\"", text);
}

/** Two GPUs that split a pool of rows by stride share none, and together lay the rows that one GPU
 *  drawing twice as many does. */
static void test_paired_stripes_split_one_pool(cuda_arena_t& arena, executor_stream_t& stream, fu::pool_t& pool) {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path.string() + "/shard.parquet";
    std::string rows;
    for (std::size_t row = 0; row != 64; ++row) // a positive's length names its row
        rows += R"({"anchor":["a cat"],"positive":")" + std::string(40 + row, 'p') + "\"}\n";
    if (!expect_true(write_parquet_fixture(path.c_str(), rows), "the shard should write")) return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 16u, shape.max_segments_per_gpu = 16u, shape.max_cliques_per_gpu = 8u;
    shape.max_columns_per_row = 256u;
    sz::string_t anchor[1];
    if (!expect_true(!sz::failed(anchor[0].assign("anchor")), "the column name should allocate")) return;
    paired_loader_parquet_config_t config;
    config.positive_anchor = anchor, config.positive_target = sz::string_view_t {"positive"};
    auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, path.c_str(), 42u, pool.get(), config,
                                                                      modality_t::text_k, shape, stream);
    if (!expect_true(make_loader_status, "the paired loader should make: {}", make_loader_status.description_)) return;
    st::basic_vector<multimodal_batch_on_gpu_t> batches;
    for (std::size_t batch = 0; batch != 2; ++batch) {
        auto [made, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
        if (!expect_true(make_batch_status && !st::failed(batches.push_back(std::move(made))),
                         "the batch should make: {}", make_batch_status.description_))
            return;
    }
    auto const land_positives = [&](std::multiset<u32_t>& lengths) {
        for (multimodal_batch_on_gpu_t const& batch : batches) {
            landed_pairs_t landed;
            if (!expect_true(landed.land(batch, stream), "the batch should land")) return;
            for (std::size_t segment = 0; segment != shape.max_segments_per_gpu; ++segment)
                if (landed.lengths[segment] != 0u && landed.roles[segment] == segment_role_t::positive_target_k)
                    lengths.insert(landed.lengths[segment]);
        }
    };
    std::multiset<u32_t> striped, pooled;
    expected_t filled;
    for (u32_t stripe = 0; stripe != 2u && filled; ++stripe)
        filled = loader.fill(stream, {.seed = 42u, .stripe = stripe, .stripes = 2u}, {}, {&batches[stripe], 1});
    if (!expect_true(filled, "the stripes should fill: {}", filled.description_)) return;
    land_positives(striped);
    filled = loader.fill(stream, {.seed = 42u}, {}, batches);
    if (!expect_true(filled, "the pool should fill: {}", filled.description_)) return;
    land_positives(pooled);
    expect_true(std::set<u32_t>(striped.begin(), striped.end()).size() == striped.size() && striped.size() == 16,
                "two stripes should lay 16 rows, none twice, not {}", striped.size());
    expect_true(striped == pooled, "two stripes should lay the rows of one pool twice as large");
}

/** A corrupt positive leaves its clique empty, captions and all, and a row without one
 *  is no pair. */
static void test_paired_fill_drops_cliques_without_positives(cuda_arena_t& arena, executor_stream_t& stream,
                                                             fu::pool_t& pool, nvjpeg_session_t& jpeg) {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path.string() + "/shard.parquet";
    if (!expect_true(write_parquet_fixture(path.c_str(), R"({"caption":["corrupt"],"jpg":"not an image"}
{"caption":["missing"],"jpg":""}
)"),
                     "the shard should write"))
        return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    u32_t const segments = 8u;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 4u;
    shape.max_segments_per_gpu = segments;
    shape.max_cliques_per_gpu = segments / 2u;
    shape.max_columns_per_row = 256u;
    shape.image.patch_side = 16u;
    shape.image.channels = 4u;
    sz::string_t caption[1];
    if (!expect_true(!sz::failed(caption[0].assign("caption")), "the column name should allocate")) return;
    paired_loader_parquet_config_t config;
    config.positive_anchor = caption, config.positive_target = sz::string_view_t {"jpg"};
    auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, path.c_str(), 42u, pool.get(), config,
                                                                      modality_t::image_k, shape, stream);
    if (!expect_true(make_loader_status, "the paired loader should make: {}", make_loader_status.description_)) return;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "the batch should make: {}", make_batch_status.description_)) return;
    expected_t const filled = loader.fill(stream, jpeg, {.seed = 42u}, {}, {&batch, 1});
    landed_pairs_t landed;
    if (!expect_true(filled, "the fill should succeed: {}", filled.description_) ||
        !expect_true(landed.land(batch, stream), "the batch should land"))
        return;
    u64_t const missing = sz::hash(sz::string_view_t {"missing"});
    bool drawn = false;
    for (std::size_t segment = 0; segment != segments; ++segment) {
        u64_t const content = landed.identities[segment].content;
        expect_true(landed.lengths[segment] == 0u, "segment {} outlives its positive", segment);
        expect_true(content != missing, "segment {} captions a missing positive", segment);
        drawn |= content != 0u;
    }
    expect_true(drawn, "the corrupt row should still be drawn");
}

/** A dataset whose every shard stores its pictures' sizes is read with them, a null among them
 *  included, and one where only some shards do is refused by the column they lack. Two small
 *  pictures and one of no stored size take fewer cells than pictures of half a row each, so the
 *  loader with sizes expects more pairs a row. */
static void test_paired_loader_reads_stored_sizes(cuda_arena_t& arena, executor_stream_t& stream, fu::pool_t& pool,
                                                  nvjpeg_session_t& jpeg) {
    scratch_directory_t const scratch, mixed;
    if (!expect_true(!scratch.path.empty() && !mixed.path.empty(), "temporary directory creation failed")) return;
    char const sized[] = R"({"caption":["small"],"jpg":"not an image","stored_width":64,"stored_height":64}
{"caption":["wide"],"jpg":"nor is this","stored_width":64,"stored_height":32}
{"caption":["unmeasured"],"jpg":"nor this","stored_width":null,"stored_height":null}
)";
    if (!expect_true(write_parquet_fixture((scratch.path.string() + "/first.parquet").c_str(), sized) &&
                         write_parquet_fixture((mixed.path.string() + "/first.parquet").c_str(), sized) &&
                         write_parquet_fixture((mixed.path.string() + "/second.parquet").c_str(),
                                               "{\"caption\":[\"bare\"],\"jpg\":\"not an image\"}\n"),
                     "the shards should write"))
        return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 8u;
    shape.max_segments_per_gpu = 8u;
    shape.max_cliques_per_gpu = 4u;
    shape.max_columns_per_row = 256u;
    shape.image.patch_side = 16u;
    shape.image.channels = 4u;
    sz::string_t caption[1];
    if (!expect_true(!sz::failed(caption[0].assign("caption")), "the column name should allocate")) return;
    paired_loader_parquet_config_t config;
    config.positive_anchor = caption, config.positive_target = sz::string_view_t {"jpg"};
    auto [mixed_loader, refuse_status] = paired_loader_parquet_t::make(
        session, (mixed.path.string() + "/*.parquet").c_str(), 42u, pool.get(), config, modality_t::image_k, shape,
        stream);
    expect_true(
        !refuse_status && std::string_view {refuse_status.description_}.find("stored_width") != std::string_view::npos,
        "shards that only partly store sizes must be refused by the column, got: {}", refuse_status.description_);
    auto [loader, make_loader_status] = paired_loader_parquet_t::make(
        session, (scratch.path.string() + "/first.parquet").c_str(), 42u, pool.get(), config, modality_t::image_k,
        shape, stream);
    if (!expect_true(make_loader_status, "the paired loader should make: {}", make_loader_status.description_)) return;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "the batch should make: {}", make_batch_status.description_)) return;
    expected_t const filled = loader.fill(stream, jpeg, {.seed = 42u}, {}, {&batch, 1});
    expect_true(filled, "a fill by stored sizes should succeed: {}", filled.description_);
    auto [bare, make_bare_status] = paired_loader_parquet_t::make(
        session, (mixed.path.string() + "/second.parquet").c_str(), 42u, pool.get(), config, modality_t::image_k, shape,
        stream);
    if (!expect_true(make_bare_status, "the loader without sizes should make: {}", make_bare_status.description_))
        return;
    expect_true(loader.pairs_per_row(256u) > bare.pairs_per_row(256u),
                "stored sizes must reach the estimate: {} pairs a row with them against {} without",
                loader.pairs_per_row(256u), bare.pairs_per_row(256u));
}

/** A picture listed as another row's negative is named as the row whose positive it is, so that
 *  row's captions attract it wherever they meet. */
static void test_paired_fill_names_media_negatives(cuda_arena_t& arena, executor_stream_t& stream, fu::pool_t& pool,
                                                   nvjpeg_session_t& jpeg) {
    scratch_directory_t const scratch;
    if (!expect_true(!scratch.path.empty(), "temporary directory creation failed")) return;
    std::string const path = scratch.path.string() + "/shard.parquet";
    // Neither picture decodes, and the segment table names them all the same.
    if (!expect_true(write_parquet_fixture(path.c_str(),
                                           R"({"caption":["left"],"jpg":"not an image","partner_rows":[1]}
{"caption":["right"],"jpg":"nor is this","partner_rows":[0]}
)"),
                     "the shard should write"))
        return;
    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the storage session should make: {}", make_session_status.description_))
        return;
    u32_t const segments = 12u;
    multimodal_batch_shape_t shape {};
    shape.max_rows_per_gpu = 16u;
    shape.max_segments_per_gpu = segments;
    shape.max_cliques_per_gpu = segments / 2u;
    shape.max_columns_per_row = 256u;
    shape.image.patch_side = 16u;
    shape.image.channels = 4u;
    sz::string_t caption[1];
    if (!expect_true(!sz::failed(caption[0].assign("caption")), "the column name should allocate")) return;
    paired_loader_parquet_config_t config;
    config.positive_anchor = caption, config.positive_target = sz::string_view_t {"jpg"};
    config.negative_target = sz::string_view_t {"partner_rows"};
    auto [loader, make_loader_status] = paired_loader_parquet_t::make(session, path.c_str(), 42u, pool.get(), config,
                                                                      modality_t::image_k, shape, stream);
    if (!expect_true(make_loader_status, "the paired loader should make: {}", make_loader_status.description_)) return;
    auto [batch, make_batch_status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
    if (!expect_true(make_batch_status, "the batch should make: {}", make_batch_status.description_)) return;
    expected_t const filled = loader.fill(stream, jpeg, {.seed = 42u}, {}, {&batch, 1});
    landed_pairs_t landed;
    if (!expect_true(filled, "the fill should succeed: {}", filled.description_) ||
        !expect_true(landed.land(batch, stream), "the batch should land"))
        return;
    std::size_t attracted = 0, repelled = 0;
    for (std::size_t segment = 0; segment != segments; ++segment) {
        if (landed.roles[segment] != segment_role_t::negative_target_k) continue;
        for (std::size_t other = 0; other != segments; ++other) {
            if (landed.roles[other] != segment_role_t::positive_anchor_k || !landed.identities[other].names_an_entry())
                continue;
            ut::segment_relation_t const relation = ut::relate_identities(landed.identities[segment],
                                                                          landed.identities[other]);
            attracted += relation == ut::segment_relation_t::attract_k;
            repelled += relation == ut::segment_relation_t::unrelated_k;
            expect_true(
                landed.cliques[segment] != landed.cliques[other] || relation == ut::segment_relation_t::unrelated_k,
                "negative {} is named as its own clique", segment);
        }
    }
    expect_true(attracted != 0 && repelled != 0, "the listed pictures attract {} captions and repel {}", attracted,
                repelled);
}

/**
 *  @brief The distributed sampling tier: every rank bootstraps the mesh, draws its shard set from a
 *      shared dataset (the keyed weighted pick), publishes it to the rendezvous, and asserts its
 *      set differs from every peer's.
 *
 *  This is the cross-node "different nodes sample different files" contract the single-process
 *  oracle can only assert as arithmetic. Gated on @c UFORM_HOST_DOMAIN_INDEX ; a no-op without a
 *  @c UFORM_TEST_DATASET glob, so a laptop run skips it and a 4-8-16 launch exercises it (see
 *  @c loaders-4-8-16.sbatch ).
 */
static case_result_t test_cross_rank_sampling() {
    char const* const dataset = std::getenv("UFORM_TEST_DATASET");
    if (dataset == nullptr) return case_result_t::skipped("needs a shared UFORM_TEST_DATASET");

    u32_t const index = host_domain_index_from_environment();
    u32_t count = 0;
    for (char const* const variable : {"UFORM_HOST_DOMAIN_COUNT", "SLURM_NTASKS"})
        if (char const* const value = std::getenv(variable)) {
            count = static_cast<u32_t>(std::atoi(value));
            break;
        }
    if (!expect_true(count != 0, "world size should be set ($UFORM_HOST_DOMAIN_COUNT / $SLURM_NTASKS)")) return {};

    auto [topology, bootstrap_status] = mesh_topology_t::bootstrap(index, count, &pause_between_polls);
    if (!expect_true(bootstrap_status, "the cluster should bootstrap: {}", bootstrap_status.description_)) return {};

    auto [session, make_session_status] = gpu_direct_storage_session_t::make(1);
    if (!expect_true(make_session_status, "the GDS session should make: {}", make_session_status.description_))
        return {};

    auto [loader, make_loader_status] = tokens_loader_parquet_t::make(session, sz::string_view_t {dataset},
                                                                      0xC0FFEEull);
    if (!expect_true(make_loader_status, "the tokens loader should make: {}", make_loader_status.description_))
        return {};

    // This rank's shard set for step 0 — 64 segments is a generous pool target that
    // draws several shards.
    auto const shards = loader.drawn_shards(index, 0u, 64u, {});
    if (!expect_true(static_cast<bool>(shards), "drawn_shards should succeed: {}", shards.description_)) return {};
    sz::string_t mine;
    for (sz::string_view_t shard : *shards)
        if (!expect_true(format_into(mine, "{}\n", shard), "the shard list should format")) return {};

    if (expected_t published = topology.publish_text("shards", mine.view());
        !expect_true(published, "publishing the shard set should succeed: {}", published.description_))
        return {};

    bool distinct = true;
    for (std::size_t peer = 0; peer != count; ++peer) {
        if (peer == index) continue;
        sz::string_t other;
        if (expected_t awaited = topology.await_text(static_cast<u32_t>(peer), "shards", other, wait_limit_k.count());
            !awaited)
            distinct = false;
        else if (other.view() == mine.view()) distinct = false; // a peer drew the byte-identical shard set
    }
    expect_true(distinct, "rank {} must draw a shard set distinct from every peer", index);
    expect_true(static_cast<bool>(topology.barrier("done", wait_limit_k.count())),
                "the closing barrier should complete");
    return {};
}

int main(int argc, char** argv) {
    start_test_run(argc, argv);

    run_test_case("test_draw_primitives_are_stable", test_draw_primitives_are_stable);
    run_test_case("test_jpeg_probe_resumes_past_metadata", test_jpeg_probe_resumes_past_metadata);
    run_test_case("test_glob_spans_depths_and_symlinks", test_glob_spans_depths_and_symlinks);
    run_test_case("test_plan_spreads_a_cap_over_the_steps", test_plan_spreads_a_cap_over_the_steps);
    run_test_case("test_plan_resumes_from_a_checkpoint", test_plan_resumes_from_a_checkpoint);
    run_test_case("test_plan_ends_with_the_data", test_plan_ends_with_the_data);
    run_test_case("test_balanced_draw_weighs_square_roots", test_balanced_draw_weighs_square_roots);
    run_test_case("test_subsets_split_pairs_not_groups", test_subsets_split_pairs_not_groups);
    run_test_case("test_file_pick_is_weighted_and_distinct", test_file_pick_is_weighted_and_distinct);
    run_test_case("test_segment_geometry_packs_multiple_per_row", test_segment_geometry_packs_multiple_per_row);
    run_test_case("test_media_fill_their_rows", test_media_fill_their_rows);
    run_test_case("test_captions_share_their_budget", test_captions_share_their_budget);
    run_test_case("test_visits_favour_no_position", test_visits_favour_no_position);
    run_test_case("test_reads_ahead_fill_the_page_cache", test_reads_ahead_fill_the_page_cache);

    int device_count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count == 0) {
        for (char const* label :
             {"test_fill_coords_routes_every_modality", "test_pack_tokens_starts_with_prefix",
              "test_multimodal_packet_routes", "test_audio_fault_isolation", "test_uuid_columns_are_typed"})
            run_test_case(label, [] { return case_result_t::skipped(no_gpu_device_k); });
        return finish_test_run();
    }

    if (std::getenv("UFORM_HOST_DOMAIN_INDEX") != nullptr) { // the distributed sampling tier owns the process
        run_test_case("test_cross_rank_sampling", test_cross_rank_sampling);
        return finish_test_run();
    }

    if (expected_t installed = install_device_pools();
        !expect_true(installed, "the device pools should install: {}", installed.description_))
        return finish_test_run();
    int const stream_devices[] = {static_cast<int>(0)};
    auto [stream_executor, make_stream_status] = spawn_test_executor(stream_devices);
    if (!expect_true(make_stream_status, "stream make: {}", make_stream_status.description_)) return finish_test_run();
    auto& stream = stream_executor.stream(0);
    // Every decode tier below allocates pinned staging, and `cuMemAllocHost` needs a
    // current context — the executor binds a device only while it spawns, so the suite
    // holds the scope itself.
    [[maybe_unused]] status_t const gpu_scope = (stream).bind();
    if (!expect_true(gpu_scope.succeeded(), "context entry should succeed")) return finish_test_run();
    auto [arena, make_arena_status] = cuda_arena_t::make(0, 2ull << 30);
    if (!expect_true(make_arena_status, "gpu arena make: {}", to_string(make_arena_status.status_)))
        return finish_test_run();
    fu::topology_t topology;
    if (!expect_true(!fu::failed(topology.harvest()), "topology discovery failed")) return finish_test_run();
    auto [pool, pool_status] = spawn_pool<fu::pool_t>(topology, 4, fu::caller_inclusive_k);
    if (!expect_true(pool_status, "the CPU decode pool should spawn")) return finish_test_run();

    // Tier C — the coordinate oracle, no external media.
    run_test_case("test_fill_coords_routes_every_modality", test_fill_coords_routes_every_modality, arena, stream);
    run_test_case("test_pack_tokens_starts_with_prefix", test_pack_tokens_starts_with_prefix, arena, stream);
    run_test_case("test_paired_fill_lays_caption_columns", test_paired_fill_lays_caption_columns, arena, stream, pool);
    run_test_case("test_reservoir_bound_covers_draws", test_reservoir_bound_covers_draws);
    run_test_case("test_paired_loader_measures_cliques", test_paired_loader_measures_cliques, stream, pool);
    run_test_case("test_paired_loader_refuses_unreadable_captions", test_paired_loader_refuses_unreadable_captions,
                  stream, pool);
    run_test_case("test_failed_reads_are_told_apart", test_failed_reads_are_told_apart, arena, stream, pool);
    run_test_case("test_page_index_leaves_identities_readable", test_page_index_leaves_identities_readable, stream);
    run_test_case("test_text_pairs_pass_over_a_tar_index", test_text_pairs_pass_over_a_tar_index, arena, stream, pool);
    run_test_case("test_paired_stripes_split_one_pool", test_paired_stripes_split_one_pool, arena, stream, pool);

    // cuDF opens a shard only where a card is visible, though its footer stays on the host.
    run_test_case("test_uuid_columns_are_typed", test_uuid_columns_are_typed);
    run_test_case("test_footer_places_a_row_group", test_footer_places_a_row_group);
    run_test_case("test_footer_counts_a_null_row_once", test_footer_counts_a_null_row_once);

    // Tier D — every UFORM_TEST_AUDIO clip through the audio decode contract.
    for_each_env_input("UFORM_TEST_AUDIO", [&](sz::string_view_t path) {
        run_test_case("test_audio_decode", test_audio_decode, "env-audio", read_fixture(path), arena, stream, pool);
    });

    // Image — every UFORM_TEST_IMAGE blob, plus the real audio+image mixed packet.
    auto [jpeg, make_jpeg_status] = nvjpeg_session_t::make();
    if (expect_true(make_jpeg_status, "nvjpeg_session_t::make should succeed: {}",
                    to_string(make_jpeg_status.status_))) {
        st::basic_vector<st::basic_vector<b8_t>> image_blobs;
        for_each_env_input("UFORM_TEST_IMAGE", [&](sz::string_view_t path) {
            run_test_case("test_image_decode", test_image_decode, "env-image", read_fixture(path), arena, stream, pool,
                          jpeg);
            expect_true(st::succeeded(image_blobs.push_back(read_fixture(path))), "the image fixture should append");
        });
        run_test_case("test_image_batch_matches_single", test_image_batch_matches_single, image_blobs, arena, stream,
                      pool, jpeg);
        run_test_case("test_multimodal_packet_routes", test_multimodal_packet_routes, arena, stream, pool, jpeg,
                      first_env_fixture("UFORM_TEST_AUDIO"), first_env_fixture("UFORM_TEST_IMAGE"));
        run_test_case("test_paired_fill_names_media_negatives", test_paired_fill_names_media_negatives, arena, stream,
                      pool, jpeg);
        run_test_case("test_paired_loader_reads_stored_sizes", test_paired_loader_reads_stored_sizes, arena, stream,
                      pool, jpeg);
        run_test_case("test_paired_fill_drops_cliques_without_positives",
                      test_paired_fill_drops_cliques_without_positives, arena, stream, pool, jpeg);
        for_each_env_input("UFORM_TEST_MIXTURE", [&](sz::string_view_t path) {
            auto [mixture, read_status] = ut::mixture_t::read(path);
            if (!expect_true(read_status, "{} should read: {}", path, read_status.description_)) return;
            for (ut::mixture_entry_t const& entry : mixture.datasets)
                if (entry.modality == modality_t::image_k)
                    run_test_case("test_paired_fill_replays_after_back_to_back_fills",
                                  test_paired_fill_replays_after_back_to_back_fills, entry, arena, stream, pool, jpeg);
        });
    }

    // Video — external only (a codec-bearing clip can't be embedded cheaply); each file at
    // one representation, then two representations at distinct frame strides (a dense and a
    // sparse temporal sampling).
    for_each_env_input("UFORM_TEST_VIDEO", [&](sz::string_view_t path) {
        auto [nvdec, make_nvdec_status] = nvdec_session_t::make();
        if (!expect_true(make_nvdec_status, "nvdec_session_t::make should succeed: {}", make_nvdec_status.description_))
            return;
        st::basic_vector<b8_t> const clip = read_fixture(path);
        stack_array<u32_t, 1> one_stride;
        [[maybe_unused]] status_t const pushed = one_stride.push_back(1u);
        run_test_case(R"(test_video_decode("video-1view"))", test_video_decode, "video-1view", clip, one_stride.view(),
                      arena, stream, pool, nvdec);
        stack_array<u32_t, 2> two_strides;
        [[maybe_unused]] status_t const pushed_unit = two_strides.push_back(1u);
        [[maybe_unused]] status_t const pushed_strided = two_strides.push_back(4u);
        run_test_case(R"(test_video_decode("video-2view"))", test_video_decode, "video-2view", clip, two_strides.view(),
                      arena, stream, pool, nvdec);
    });

    // Decode fault-isolation over the first real audio fixture.
    run_test_case("test_audio_fault_isolation", test_audio_fault_isolation, arena, stream, pool,
                  first_env_fixture("UFORM_TEST_AUDIO"));

    return finish_test_run();
}
