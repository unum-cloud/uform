/**
 *  @file src/loaders/tokens_loader.cu
 *  @author Ash Vardanian
 *  @date July 4, 2026
 *  @brief The Parquet tokens loader's bodies and kernels — see the header for the contract.
 *
 *  The pack pair mirrors the mixer's ( @c multimodal_batch.cu ): a serial geometry walk writing
 *  offsets + lengths under the segments-never-cross-rows rule, then a CTA-per-segment gather. The
 *  row draw is a third kernel — a keyed permutation of the pooled files' rows, without replacement.
 */
#include <algorithm> // `std::upper_bound` (weighted file pick), `std::find` (dedup)

#include "uform/loaders/tokens_loader.cuh"

using namespace unum::uform::encoder;
using namespace unum::uform::utilities;
using namespace unum::uform::loaders;
namespace ul = unum::uform::loaders;

/**
 *  @brief Draw the whole fill's document rows: a keyed permutation of the rows the pick drew into
 *      @p record_indices , without replacement (a Feistel bijection, so distinct draw positions map
 *      to distinct rows), each landing among its read group's rows of the reservoir.
 *
 *  @p bases holds @b [2,reads+1] the drawn rows and the reservoir rows before each read group. A
 *  group that gives all its rows maps a draw to itself, so a draw by rows stays one permutation of
 *  the pool, a scatter of rows across the picked files.
 *
 *  __grid_size__ grid-stride over @c record_indices ; no dynamic shared memory.
 */
static __global__ void sample_rows_kernel_(u64r1_span_t record_indices, u64_t seed, data_step_t data_step,
                                           u64r2_view_t bases) {
    constexpr splitmix64_hash_t hash {};
    std::size_t const total = record_indices.extent(0), reads = bases.extent(1) - 1;
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t draw = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; draw < total;
         draw += stride) {
        u64_t const drawn = epoch_permutation(seed, data_step, draw, bases[0, reads]);
        std::size_t const read = upper_bound_prefix(bases[0, nk::slice], drawn) - 1;
        u64_t const offset = drawn - bases[0, read], held = bases[1, read + 1] - bases[1, read];
        // A group that gives a part of its rows gives any of them.
        record_indices[draw] = bases[1, read] + (bases[0, read + 1] - bases[0, read] == held
                                                     ? offset
                                                     : epoch_permutation(hash(seed, read), data_step, offset, held));
    }
}

/**
 *  @brief Write one batch's geometry: thread 0 walks the destination segments serially — the repack
 *      cursor is a strict scan.
 *
 *  It reads each drawn document's byte count through its reservoir row index, truncates to the row
 *  width, and jumps the cursor past any row boundary the segment would cross. A segment that would
 *  overflow the rectangle is dropped (zero length) and counted into @p dropped . Segments past the
 *  drawn documents PAD: zero length, repeated offset.
 *
 *  __grid_size__ @c [1,1,1] , one thread live; no dynamic shared memory.
 */
static __global__ void tokens_geometry_kernel_(u64r1_view_t reservoir_offsets, u64r1_view_t record_indices,
                                               std::size_t prefix_bytes, u32r1_span_t segment_offsets,
                                               u32r1_span_t segment_lengths, modality_span_t segment_modality,
                                               u32r1_span_t dropped, tokens_matrix_span_t tokens) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    u32_t const columns_per_row = static_cast<u32_t>(tokens.extent(1));
    u32_t const capacity = static_cast<u32_t>(tokens.extent(0) * tokens.extent(1));
    u32_t const live_segments = static_cast<u32_t>(record_indices.extent(0));
    u32_t const total_segments = static_cast<u32_t>(segment_lengths.extent(0));
    u32_t cursor = 0, overflowed = 0;
    for (u32_t segment_index = 0; segment_index != total_segments; ++segment_index) {
        u32_t columns = 0;
        if (segment_index < live_segments) {
            u64_t const source = record_indices[segment_index];
            u64_t const bytes = prefix_bytes + reservoir_offsets[source + 1] - reservoir_offsets[source];
            columns = static_cast<u32_t>(fu::min_of<u64_t>(bytes, columns_per_row));
        }
        // A segment never crosses its row: jump the cursor to the next row when it would.
        u32_t const room_in_row = columns_per_row - cursor % columns_per_row;
        if (columns > room_in_row) cursor += room_in_row;
        if (cursor + columns > capacity) ++overflowed, columns = 0;
        segment_offsets[segment_index] = cursor;
        segment_lengths[segment_index] = columns;
        // Every fill owns the whole segment table — a reused batch may hold another modality's
        // tags, and a stale tag routes token bytes into a media head downstream (text_k doubles as
        // PAD at length 0).
        segment_modality[segment_index] = modality_t::text_k;
        cursor += columns;
    }
    segment_offsets[total_segments] = cursor;
    dropped[0] += overflowed;
}

/**
 *  @brief The gather-pack: each CTA copies its document's bytes as token ids — a byte @b is a token
 *      in the 256-entry vocabulary — from the reservoir column into the batch's token rectangle at
 *      the geometry's placement, threads striding the columns.
 *
 *  __grid_size__ @c [documents,1,1] ; a PAD segment (zero length) exits immediately.
 */
static __global__ void tokens_gather_kernel_(b8r1_view_t reservoir_payload, u64r1_view_t reservoir_offsets,
                                             u64r1_view_t record_indices, b8r1_view_t prefix,
                                             u32r1_view_t segment_offsets, u32r1_view_t segment_lengths,
                                             tokens_matrix_span_t tokens) {
    u32_t const columns_per_row = static_cast<u32_t>(tokens.extent(1));
    u32_t const segment_index = blockIdx.x;
    u32_t const columns = segment_lengths[segment_index];
    if (columns == 0u) return;
    u64_t const source_begin = reservoir_offsets[record_indices[segment_index]];
    u32_t const destination = segment_offsets[segment_index];
    u32_t const row = destination / columns_per_row;
    u32_t const column_begin = destination % columns_per_row;
    std::size_t const prefix_bytes = prefix.extent(0);
    for (u32_t column = threadIdx.x; column < columns; column += blockDim.x) {
        b8_t const byte = column < prefix_bytes ? prefix[column]
                                                : reservoir_payload[source_begin + column - prefix_bytes];
        tokens[row, column_begin + column] = static_cast<token_id_t>(static_cast<u8_t>(byte));
    }
}

expected_t ul::gather_tokens(column_view_t texts, u64r1_view_t elements, b8r1_view_t prefix,
                             u32r1_view_t segment_offsets, u32r1_view_t segment_lengths, tokens_matrix_span_t tokens,
                             executor_stream_t& gpu_stream) noexcept {
    if (elements.extent(0) > segment_lengths.extent(0) || elements.extent(0) > segment_offsets.extent(0))
        return expected_t::fail(status_code_t::unsupported_k, "{} texts exceed {} offsets and {} lengths",
                                elements.extent(0), segment_offsets.extent(0), segment_lengths.extent(0));
    if (elements.empty()) return {};
    [[maybe_unused]] status_t const gpu_scope = (gpu_stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "Context entry failed for the loader stream");
    return launch_kernel(&tokens_gather_kernel_, dim3 {static_cast<u32_t>(elements.extent(0)), 1u, 1u},
                         dim3 {kernel_block_size_default_k, 1u, 1u}, gpu_stream, texts.payload, texts.offsets, elements,
                         prefix, segment_offsets, segment_lengths, tokens);
}

expected_t ul::pack_tokens(column_view_t texts, u64r1_view_t elements, b8r1_view_t prefix, tokens_matrix_span_t tokens,
                           u32r1_span_t segment_offsets, u32r1_span_t segment_lengths, modality_span_t segment_modality,
                           u32r1_span_t dropped, executor_stream_t& gpu_stream) noexcept {
    if (elements.extent(0) > segment_lengths.extent(0) || segment_offsets.extent(0) != segment_lengths.extent(0) + 1u ||
        segment_modality.extent(0) != segment_lengths.extent(0))
        return expected_t::fail(status_code_t::unsupported_k, "{} documents exceed a table of {} segments",
                                elements.extent(0), segment_lengths.extent(0));
    if (elements.empty()) return {};
    [[maybe_unused]] status_t const gpu_scope = (gpu_stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "Context entry failed for the loader stream");
    dim3 const one_block {1u, 1u, 1u};
    expected_t packed = launch_kernel(&tokens_geometry_kernel_, one_block, one_block, gpu_stream, texts.offsets,
                                      elements, prefix.extent(0), segment_offsets, segment_lengths, segment_modality,
                                      dropped, tokens);
    if (packed) packed = gather_tokens(texts, elements, prefix, segment_offsets, segment_lengths, tokens, gpu_stream);
    return packed;
}

/** The format-agnostic pack: draw the whole fill's rows over @p reservoir_column on the GPU (a
 *  keyed permutation of the rows @p bases lists, as @c sample_rows_kernel_ reads them, without
 *  replacement) and pack @b every batch from it. Both the Parquet and JSONL loaders share this once
 *  they hold a decoded reservoir — only how the reservoir is obtained differs (a footer-known
 *  Parquet read vs a JSONL decode + concat). A pure enqueue on @p gpu_stream . */
[[nodiscard]] static expected_t pack_reservoir_(column_view_t reservoir_column, u64r2_view_t bases, u64_t row_key,
                                                data_step_t data_step, std::span<multimodal_batch_on_gpu_t> batches,
                                                executor_stream_t& gpu_stream) noexcept {
    std::size_t const unroll = batches.size();
    std::size_t const documents = batches[0].segment_lengths.extent(0);
    std::size_t const total_segments = unroll * documents;
    u64r1_view_t const host_bases = bases.flatten<1>();

    // Per-fill device index buffer, drawn on the GPU by the keyed permutation of the pool, with the
    // bases landed past the draws.
    st::basic_vector<u64_t, cuda_device_allocator<u64_t>> record_indices {
        cuda_device_allocator<u64_t> {&gpu_stream.handle}};
    if (st::failed(record_indices.resize(st::assume_uninitialized, total_segments + host_bases.extent(0))))
        return expected_t::fail(status_code_t::out_of_memory_k, "row index allocation failed ({} draws)",
                                total_segments);

    [[maybe_unused]] status_t const gpu_scope = (gpu_stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "Context entry failed for the loader stream");
    u64r1_span_t const landed_bases {record_indices.data() + total_segments, host_bases.extent(0)};
    if (expected_t copied = copy_host_to_device<u64_t>(host_bases, landed_bases, gpu_stream); !copied) return copied;
    nk::tensor_span<u64_t, 2> const batch_records {record_indices.data(), unroll, documents};
    if (expected_t drawn = launch_kernel(&sample_rows_kernel_, dim3 {grid_size_for(total_segments), 1u, 1u},
                                         dim3 {kernel_block_size_default_k, 1u, 1u}, gpu_stream,
                                         batch_records.flatten<1>(), row_key, data_step,
                                         u64r2_view_t {landed_bases.data(), bases.extent(0), bases.extent(1)});
        !drawn)
        return drawn;

    // Each batch packs its own row of the permutation; the rectangle holds its shape.
    for (std::size_t batch = 0; batch != unroll; ++batch) {
        multimodal_batch_on_gpu_t& loaded = batches[batch];
        if (expected_t packed = pack_tokens(reservoir_column, batch_records[batch, nk::slice], {}, loaded.tokens.span(),
                                            loaded.segment_offsets.span(), loaded.segment_lengths.span(),
                                            loaded.segment_modality.span(), loaded.dropped.span(), gpu_stream);
            !packed)
            return packed;
    }
    return {};
}

expected<tokens_loader_parquet_t> tokens_loader_parquet_t::make(gpu_direct_storage_session_t& session,
                                                                sz::string_view_t path_or_glob, u64_t seed) noexcept {
    using result_t = expected<tokens_loader_parquet_t>;

    // Expand the glob (or a plain path) into the dataset's sorted absolute shard paths
    // — POSIX glob(3).
    auto [paths, status] = expand_glob(path_or_glob);
    if (!status) return result_t::fail(std::move(status));

    tokens_loader_parquet_t loader;
    loader.storage_ = &session;
    loader.seed_ = seed;

    // Footer only — host-side, no GPU, column-agnostic: the column is chosen per fill, so a footer
    // naming no column counts every row of a group complete.
    for (sz::string_t const& path : paths) {
        auto [footer, read_status] = parquet_file_t::read_footer(session, path);
        if (!read_status) return result_t::fail(std::move(read_status));
        if (footer.rows == 0) return result_t::fail(status_code_t::invalid_argument_k, "shard {} is empty", path);
        if (expected_t appended = loader.table_.append_shard(path, footer); !appended)
            return result_t::fail(std::move(appended));
        if (expected_t charged = loader.reservoir_.charge(footer); !charged) return result_t::fail(std::move(charged));
    }
    if (expected_t reserved = loader.table_.reserve(loader.pick_); !reserved)
        return result_t::fail(std::move(reserved));
    if (st::failed(loader.bases_.reserve(2 * (loader.table_.groups() + 1))))
        return result_t::fail(status_code_t::out_of_memory_k, "base table allocation failed ({} groups)",
                              loader.table_.groups());
    return result_t {std::move(loader)};
}

expected_t tokens_loader_parquet_t::fill(executor_stream_t& gpu_stream, tokens_base_loader_parquet_config_t config,
                                         u32_t gpu_rank, u32_t training_step, subset_weights_t const& weights,
                                         std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (batches.empty()) return {};
    std::size_t const unroll = batches.size();
    std::size_t const documents = batches[0].segment_lengths.extent(0);
    if (documents == 0u) return expected_t::fail(status_code_t::unsupported_k, "The batch has no segment capacity");
    std::size_t const total_segments = unroll * documents;

    // Draw row groups by the keyed weighted pick shared with `drawn_shards`, then decode only them
    // into one device reservoir; the true pool size is the decoded row count.
    if (expected_t picked = table_.pick({.seed = seed_, .step = {training_step}, .pool = gpu_rank}, total_segments,
                                        floor_shards_k, weights, pick_);
        !picked)
        return picked;
    constexpr splitmix64_hash_t hash {};

    // The reservoir holds the read groups in the order the pick lists them.
    std::size_t const reads = pick_.drawn.size();
    if (st::failed(bases_.resize(st::assume_uninitialized, 2 * (reads + 1))))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for {} read groups", reads);
    u64r2_span_t const bases {bases_.data(), 2, reads + 1};
    bases[0, 0] = bases[1, 0] = 0;
    for (std::size_t read = 0; read != reads; ++read) {
        bases[0, read + 1] = bases[0, read] + pick_.drawn[read].rows;
        bases[1, read + 1] = bases[1, read] + table_.group_rows(pick_.drawn[read].group);
    }

    auto [reservoir, status] = parquet_file_t::make(*storage_, std::span<sz::string_view_t const> {pick_.paths},
                                                    std::span<sz::string_view_t const> {&config.column, 1},
                                                    pick_.shard_groups(), gpu_stream);
    if (!status) return expected_t::fail(std::move(status));
    if (reservoir.rows() != bases[1, reads])
        return expected_t::fail(status_code_t::invalid_argument_k, "the read decoded {} rows of {} footer rows",
                                reservoir.rows(), bases[1, reads]);
    std::size_t const drawn_rows = bases[0, reads];
    if (drawn_rows < total_segments)
        return expected_t::fail(status_code_t::unsupported_k,
                                "{} drawn rows across {} files cover fewer than the {} segments this fill needs",
                                drawn_rows, pick_.paths.size(), total_segments);

    // Draw the pool's rows and pack every batch — shared with the JSONL loader.
    return pack_reservoir_(reservoir.column(0), bases, hash(seed_, gpu_rank, row_draw_salt_k),
                           data_step_t {training_step}, batches, gpu_stream);
}

expected<sz::strings_view_t> tokens_loader_parquet_t::drawn_shards(u32_t gpu_rank, u32_t training_step,
                                                                   std::size_t target_segments,
                                                                   subset_weights_t const& weights) noexcept {
    using result_t = expected<sz::strings_view_t>;
    if (expected_t picked = table_.pick({.seed = seed_, .step = {training_step}, .pool = gpu_rank}, target_segments,
                                        floor_shards_k, weights, pick_);
        !picked)
        return result_t::fail(std::move(picked));
    return result_t {std::span<sz::string_view_t const> {pick_.paths}};
}

/** Weigh footerless @p paths by byte size, POSIX @c stat , into @p byte_prefix , the weighted file
 *  draw's running prefix, and charge each file's bytes to @p reservoir . */
[[nodiscard]] static expected_t weigh_by_bytes_(std::span<sz::string_t const> paths,
                                                st::basic_vector<std::size_t>& byte_prefix,
                                                reservoir_bound_t& reservoir) noexcept {
    if (st::failed(byte_prefix.resize(paths.size() + 1)))
        return expected_t::fail(status_code_t::out_of_memory_k, "shard prefix allocation failed ({} shards)",
                                paths.size());
    byte_prefix[0] = 0;
    for (std::size_t index = 0; index != paths.size(); ++index) {
        auto [bytes, status] = file_size_bytes(paths[index]);
        if (!status) return expected_t::fail(std::move(status));
        if (bytes == 0) return expected_t::fail(status_code_t::invalid_argument_k, "shard {} is empty", paths[index]);
        byte_prefix[index + 1] = byte_prefix[index] + bytes;
        reservoir.charge_read(bytes);
    }
    return {};
}

expected<tokens_loader_jsonl_t> tokens_loader_jsonl_t::make(gpu_direct_storage_session_t& session,
                                                            sz::string_view_t path_or_glob, u64_t seed) noexcept {
    using result_t = expected<tokens_loader_jsonl_t>;

    // Expand the glob (or a plain path) into the dataset's sorted absolute shard paths
    // — POSIX readdir.
    auto [paths, status] = expand_glob(path_or_glob);
    if (!status) return result_t::fail(std::move(status));

    tokens_loader_jsonl_t loader;
    loader.storage_ = &session;
    loader.absolute_paths_ = std::move(paths);
    loader.seed_ = seed;

    // No footer — weigh files by byte size (POSIX stat), a running prefix for the
    // weighted file draw.
    if (expected_t weighed = weigh_by_bytes_(loader.absolute_paths_, loader.byte_prefix_, loader.reservoir_); !weighed)
        return result_t::fail(std::move(weighed));
    return result_t {std::move(loader)};
}

expected_t tokens_loader_jsonl_t::fill(executor_stream_t& gpu_stream, tokens_base_loader_jsonl_config_t config,
                                       u32_t gpu_rank, u32_t training_step,
                                       std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (batches.empty()) return {};
    std::size_t const unroll = batches.size();
    std::size_t const documents = batches[0].segment_lengths.extent(0);
    if (documents == 0u) return expected_t::fail(status_code_t::unsupported_k, "The batch has no segment capacity");
    std::size_t const total_segments = unroll * documents;

    std::size_t const shard_count = absolute_paths_.size();
    std::size_t const floor_files = fu::min_of<std::size_t>(2, shard_count);
    std::size_t const total_bytes = byte_prefix_[shard_count];
    constexpr splitmix64_hash_t hash {};

    // Pick distinct files weighted by BYTE size (JSONL has no footer), decoding each until the
    // pooled rows cover the fill — never fewer than two, unless the whole dataset is one file.
    st::basic_vector<jsonl_file_t> parts;
    st::basic_vector<std::size_t> picked_shards;
    std::size_t pooled_rows = 0;
    std::size_t attempt = 0;
    while ((pooled_rows < total_segments || parts.size() < floor_files) && parts.size() < shard_count) {
        std::size_t const position = hash(seed_, training_step, gpu_rank, file_draw_salt_k, attempt) % total_bytes;
        ++attempt;
        std::size_t const file = static_cast<std::size_t>(
            std::upper_bound(byte_prefix_.begin(), byte_prefix_.end(), position) - byte_prefix_.begin() - 1);
        if (std::find(picked_shards.begin(), picked_shards.end(), file) != picked_shards.end()) continue;
        // Decode this file to learn its rows (no footer), and keep it alive for the concat.
        auto [shard, status] = jsonl_file_t::make(*storage_, absolute_paths_[file], config.field, gpu_stream);
        if (!status) return expected_t::fail(std::move(status));
        pooled_rows += shard.rows();
        if (st::failed(picked_shards.push_back(std::size_t {file})) || st::failed(parts.push_back(std::move(shard))))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the reservoir parts");
    }
    if (pooled_rows < total_segments)
        return expected_t::fail(status_code_t::unsupported_k,
                                "{} pooled rows across {} JSONL files cover fewer than the {} segments this fill needs",
                                pooled_rows, parts.size(), total_segments);

    // Merge the decoded shards into one reservoir field, then the shared pack.
    auto [reservoir, status] = jsonl_file_t::concat(parts, gpu_stream);
    if (!status) return expected_t::fail(std::move(status));
    u64_t const whole[4] = {0, reservoir.rows(), 0, reservoir.rows()};
    return pack_reservoir_(reservoir.column(), u64r2_view_t {whole, 2, 2}, hash(seed_, gpu_rank, row_draw_salt_k),
                           data_step_t {training_step}, batches, gpu_stream);
}

expected<tokens_loader_csv_t> tokens_loader_csv_t::make(gpu_direct_storage_session_t& session,
                                                        sz::string_view_t path_or_glob, u64_t seed) noexcept {
    using result_t = expected<tokens_loader_csv_t>;

    // Expand the glob (or a plain path) into the dataset's sorted absolute shard paths
    // — POSIX readdir.
    auto [paths, status] = expand_glob(path_or_glob);
    if (!status) return result_t::fail(std::move(status));

    tokens_loader_csv_t loader;
    loader.storage_ = &session;
    loader.absolute_paths_ = std::move(paths);
    loader.seed_ = seed;

    // No footer — weigh files by byte size (POSIX stat), a running prefix for the
    // weighted file draw.
    if (expected_t weighed = weigh_by_bytes_(loader.absolute_paths_, loader.byte_prefix_, loader.reservoir_); !weighed)
        return result_t::fail(std::move(weighed));
    return result_t {std::move(loader)};
}

expected_t tokens_loader_csv_t::fill(executor_stream_t& gpu_stream, tokens_base_loader_csv_config_t config,
                                     u32_t gpu_rank, u32_t training_step,
                                     std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (batches.empty()) return {};
    std::size_t const unroll = batches.size();
    std::size_t const documents = batches[0].segment_lengths.extent(0);
    if (documents == 0u) return expected_t::fail(status_code_t::unsupported_k, "The batch has no segment capacity");
    std::size_t const total_segments = unroll * documents;

    std::size_t const shard_count = absolute_paths_.size();
    std::size_t const floor_files = fu::min_of<std::size_t>(2, shard_count);
    std::size_t const total_bytes = byte_prefix_[shard_count];
    constexpr splitmix64_hash_t hash {};

    // Pick distinct files weighted by BYTE size (CSV has no footer), decoding each until the pooled
    // rows cover the fill — never fewer than two, unless the whole dataset is one file.
    st::basic_vector<csv_file_t> parts;
    st::basic_vector<std::size_t> picked_shards;
    std::size_t pooled_rows = 0;
    std::size_t attempt = 0;
    while ((pooled_rows < total_segments || parts.size() < floor_files) && parts.size() < shard_count) {
        std::size_t const position = hash(seed_, training_step, gpu_rank, file_draw_salt_k, attempt) % total_bytes;
        ++attempt;
        std::size_t const file = static_cast<std::size_t>(
            std::upper_bound(byte_prefix_.begin(), byte_prefix_.end(), position) - byte_prefix_.begin() - 1);
        if (std::find(picked_shards.begin(), picked_shards.end(), file) != picked_shards.end()) continue;
        // Decode this file to learn its rows (no footer), and keep it alive for the concat.
        auto [shard, status] = csv_file_t::make(*storage_, absolute_paths_[file], config.column, config.delimiter,
                                                config.header, gpu_stream);
        if (!status) return expected_t::fail(std::move(status));
        pooled_rows += shard.rows();
        if (st::failed(picked_shards.push_back(std::size_t {file})) || st::failed(parts.push_back(std::move(shard))))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the reservoir parts");
    }
    if (pooled_rows < total_segments)
        return expected_t::fail(status_code_t::unsupported_k,
                                "{} pooled rows across {} CSV files cover fewer than the {} segments this fill needs",
                                pooled_rows, parts.size(), total_segments);

    // Merge the decoded shards into one reservoir column, then the shared pack.
    auto [reservoir, status] = csv_file_t::concat(parts, gpu_stream);
    if (!status) return expected_t::fail(std::move(status));
    u64_t const whole[4] = {0, reservoir.rows(), 0, reservoir.rows()};
    return pack_reservoir_(reservoir.column(), u64r2_view_t {whole, 2, 2}, hash(seed_, gpu_rank, row_draw_salt_k),
                           data_step_t {training_step}, batches, gpu_stream);
}
