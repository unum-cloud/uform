/**
 *  @file src/loaders/audio_loader.cu
 *  @author Ash Vardanian
 *  @date July 5, 2026
 *  @brief The audio loader's bodies: the libav + ForkUnion decoder session and the draw → stage →
 *      decode → chunk batch path — see the header for the contract.
 *
 *  Host decode is @ref unum::uform::media::decode_audio , one mono Float32 clip per job across the
 *  pool; the GPU then chunks it into frames of @c chunk_samples raw samples and scatters each clip
 *  into the batch's @c audio_samples as one sub-row segment. No cuFFT, no mel — the spectral
 *  frontend is a learnable layer of the encoder.
 */
#include <utility> // `std::move` — expected-channel propagation

#include "uform/loaders/audio_loader.cuh"
#include "uform/media/audio.hpp"    // `decode_audio` — the libav decode and resample to mono
#include "uform/media/planning.hpp" // `audio_heard_cells`

namespace ue = unum::uform::encoder;
namespace ul = unum::uform::loaders;
namespace um = unum::uform::media;
using namespace ue;
using namespace unum::uform::utilities;
using namespace ul;

/**
 *  @brief Write one batch's audio-segment geometry from where the host laid each clip.
 *
 *  Thread 0 records the @p live_clips clips' @p offsets and @p lengths as @c segment_offsets /
 *  @c segment_lengths and tags each that holds frames @c audio_k in @p segment_modality . Audio is
 *  1-D, so there is no shape descriptor. A clip without frames, dropped or undecodable, and every
 *  PAD segment hold zero length, the cursor they were met at, and @c text_k ; the host's count of
 *  clips that overflowed the rectangle, @p overflowed , adds onto @p dropped .
 *
 *  __grid_size__ @c [1,1,1] , one thread live; no dynamic shared memory.
 */
static __global__ void audio_segments_kernel_(u32r1_span_t segment_offsets, u32r1_span_t segment_lengths,
                                              modality_span_t segment_modality, u32r1_span_t dropped,
                                              u32_t const* offsets, u32_t const* lengths, u32_t live_clips,
                                              u32_t overflowed) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    u32_t const total_segments = static_cast<u32_t>(segment_lengths.extent(0));
    u32_t const live = live_clips < total_segments ? live_clips : total_segments;
    u32_t cursor = 0;
    for (u32_t segment = 0; segment != total_segments; ++segment) {
        u32_t const cells = segment < live ? lengths[segment] : 0u;
        segment_offsets[segment] = cells != 0u ? offsets[segment] : cursor;
        segment_lengths[segment] = cells;
        segment_modality[segment] = cells != 0u ? modality_t::audio_k : modality_t::text_k;
        if (cells != 0u && offsets[segment] + cells > cursor) cursor = offsets[segment] + cells;
    }
    segment_offsets[total_segments] = cursor;
    dropped[0] += overflowed;
}

expected_t ul::decode_audios(fu_pool_t pool, column_view_t tape, u64r1_view_t drawn_rows,
                             std::span<audio_batch_shape_t const> representations, audio_samples_span_t audio_samples,
                             u32r1_span_t segment_offsets, u32r1_span_t segment_lengths,
                             modality_span_t segment_modality, u32r1_span_t dropped, executor_stream_t& stream,
                             u32r1_view_t placed_offsets, u32r1_view_t placed_cells) noexcept {
    std::size_t const clips = drawn_rows.size();
    if (clips == 0) return {};
    if (representations.empty())
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "decode_audios requires a non-empty representations span");
    u32_t const rows = static_cast<u32_t>(audio_samples.extent(0));
    u32_t const columns = static_cast<u32_t>(audio_samples.extent(1));
    u32_t const chunk_samples = static_cast<u32_t>(audio_samples.extent(2));
    if (columns == 0 || chunk_samples == 0)
        return expected_t::fail(status_code_t::unsupported_k, "the audio grid is empty (columns={} chunk={})", columns,
                                chunk_samples);
    // The shape is the single source of geometry; each representation must match the
    // grid's chunk width.
    for (audio_batch_shape_t const& representation : representations)
        if (representation.chunk_samples != chunk_samples)
            return expected_t::fail(status_code_t::unsupported_k,
                                    "representation chunk_samples {} must match the audio grid's {}",
                                    representation.chunk_samples, chunk_samples);
    std::size_t const reps_count = representations.size();
    std::size_t const job_count = clips * reps_count; // one segment per (clip, representation)
    if (segment_lengths.extent(0) < job_count)
        return expected_t::fail(status_code_t::unsupported_k, "audio geometry cannot hold {} segments", job_count);
    if (placed_offsets.extent(0) != placed_cells.extent(0) ||
        (!placed_cells.empty() &&
         (placed_cells.extent(0) != job_count || !placed_in_rows(placed_offsets, placed_cells, rows, columns))))
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "the {} offsets and {} cells placed for {} segments leave their rows",
                                placed_offsets.extent(0), placed_cells.extent(0), job_count);

    // Hop each drawn clip's encoded bytes device → pinned back to back — the decoder's host-side
    // source. A pinned `column_view_t` (packed `encoded` buffer + `[clips+1]` offsets) tapes them,
    // so a per-clip byte range is one indexed `staged_tape[clip]` read whose length is the
    // adjacent-offset difference — no side table to disagree.
    st::basic_vector<b8_t, cuda_pinned_allocator<b8_t>> encoded;
    st::basic_vector<u64_t> encoded_offsets;
    if (st::failed(encoded_offsets.resize(st::assume_uninitialized, clips + 1)))
        return expected_t::fail(status_code_t::out_of_memory_k, "clip offset staging allocation failed ({} clips)",
                                clips);
    std::size_t total_bytes = 0;
    for (std::size_t index = 0; index != clips; ++index) total_bytes += tape[drawn_rows[index]].size();
    if (st::failed(encoded.resize(st::assume_uninitialized, total_bytes)))
        return expected_t::fail(status_code_t::out_of_memory_k, "clip staging allocation failed ({} bytes)",
                                total_bytes);
    std::size_t cursor = 0;
    expected_t hopped;
    for (std::size_t index = 0; hopped && index != clips; ++index) {
        auto const blob = tape[drawn_rows[index]];
        encoded_offsets[index] = cursor;
        hopped = copy_device_to_host(b8r1_view_t {blob}, bytes_span_t {encoded}.subspan(cursor, blob.size()), stream);
        cursor += blob.size();
    }
    encoded_offsets[clips] = cursor;
    // The queued copies write into `encoded`, so a failed one waits for the rest too.
    if (CUresult drained = cuStreamSynchronize(native_stream(stream)); hopped && drained != CUDA_SUCCESS)
        hopped = cuda_failure(drained, "Clip byte staging synchronization failed");
    if (!hopped) return hopped;
    column_view_t const staged_tape {bytes_view_t {encoded}, std::span<u64_t const> {encoded_offsets}};

    // Every job's first sample in the pinned waveform landing, then their count: a job holds its
    // budget of frames, and a clip whose length its shard does not store the cells of its modality.
    st::basic_vector<std::size_t> waveform_offsets;
    if (st::failed(waveform_offsets.resize(st::assume_uninitialized, job_count + 1)))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for {} waveform offsets", job_count);
    std::size_t waveform_samples = 0;
    for (std::size_t job = 0; job != job_count; ++job) {
        u32_t const job_cells = placed_cells.empty() ? media_cells(modality_t::audio_k, columns) : placed_cells[job];
        waveform_offsets[job] = waveform_samples;
        waveform_samples += std::size_t {job_cells} * chunk_samples;
    }
    waveform_offsets[job_count] = waveform_samples;
    // Decode + resample to mono Float32 across the run's pool, each job into its own samples.
    st::basic_vector<f32_t, cuda_pinned_allocator<f32_t>> waveforms;
    st::basic_vector<i32_t> statuses;
    st::basic_vector<u32_t> sample_rates; // each representation's resample rate, captured for the pool workers
    if (st::failed(waveforms.resize(st::assume_uninitialized, waveform_samples)) ||
        st::failed(statuses.resize(st::assume_uninitialized, job_count)) || st::failed(sample_rates.resize(reps_count)))
        return expected_t::fail(status_code_t::out_of_memory_k, "waveform staging allocation failed ({} samples)",
                                waveform_samples);
    for (std::size_t rep = 0; rep != reps_count; ++rep) sample_rates[rep] = representations[rep].sample_rate;
    tape_view<f32_t> const waveform_tape {std::span<f32_t> {waveforms},
                                          std::span<std::size_t const> {waveform_offsets}};
    // A job is (clip, representation): job j = (clip j/reps, rep j%reps), resampled to that
    // representation's rate and chunked into row j. A clip is decoded once per representation (one
    // decode for the single-representation case).
    fu::status_t const dispatched = for_n(pool, job_count, [&](std::size_t job, std::size_t) noexcept {
        bytes_view_t const bytes = staged_tape[job / reps_count];
        statuses[job] = static_cast<i32_t>(
            um::decode_audio(bytes, sample_rates[job % reps_count], f32r1_span_t {waveform_tape[job]}).status_.code);
    });
    if (fu::failed(dispatched))
        return expected_t::fail(status_from_(dispatched), "the decode pool refused {} audio jobs", job_count);
    // Mark-and-continue: a clip that fails to decode takes no cells and reads as padding,
    // matching the batch's "existence is read from the data" contract and the video loader's
    // per-clip fault isolation. Only a wholly failed batch is a systematic error (a bad codec /
    // driver), so fail loud only then.
    std::size_t failures = 0;
    for (std::size_t job = 0; job != job_count; ++job)
        if (statuses[job] != static_cast<i32_t>(status_code_t::success_k)) {
            ++failures;
            print_diagnostic("uform: audio segment {} dropped at decode\n", job);
        }
    if (failures == job_count)
        return expected_t::fail(static_cast<status_code_t>(statuses[0]), "every one of {} segments failed to decode",
                                job_count);

    // Lay the jobs on the grid, each where it was placed and holding the frames it was heard to
    // fill, and climb each onto the GPU where it lies; then the geometry kernel writes the segment
    // table from the same offsets. All retire at the closing synchronize.
    st::basic_vector<u32_t, cuda_pinned_allocator<u32_t>> host_offsets, host_lengths;
    st::basic_vector<u32_t, cuda_device_allocator<u32_t>> device_offsets {
        cuda_device_allocator<u32_t> {&stream.handle}},
        device_lengths {cuda_device_allocator<u32_t> {&stream.handle}};
    if (st::failed(host_offsets.resize(job_count)) || st::failed(host_lengths.resize(job_count)) ||
        st::failed(device_offsets.resize(st::assume_uninitialized, job_count)) ||
        st::failed(device_lengths.resize(st::assume_uninitialized, job_count)))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room to lay {} audio segments", job_count);
    u32_t const capacity = rows * columns;
    u32_t cell_cursor = 0, overflowed = 0;
    expected_t staged;
    for (std::size_t job = 0; staged && job != job_count; ++job) {
        f32r1_view_t const heard {waveform_tape[job]};
        u32_t const job_cells = static_cast<u32_t>(heard.extent(0) / chunk_samples);
        bool const decoded = statuses[job] == static_cast<i32_t>(status_code_t::success_k);
        // A recording that decodes to silence still holds a frame, as an item of the C interface.
        u32_t frames = decoded ? fu::min_of(fu::max_of(um::audio_heard_cells(heard, chunk_samples), 1u), job_cells)
                               : 0u;
        // A clip past the grid is dropped where the cursor stood, so a shorter one may still fit.
        u32_t const placed = placed_offsets.empty() ? round_up_to_multiple(cell_cursor, job_cells)
                                                    : placed_offsets[job];
        if (frames != 0u && placed + frames > capacity) ++overflowed, frames = 0u;
        host_offsets[job] = placed, host_lengths[job] = frames;
        std::size_t const landed_samples = std::size_t {frames} * chunk_samples;
        f32r1_span_t const landing {audio_samples.data() + std::size_t {placed} * chunk_samples, landed_samples};
        if (frames == 0u) continue;
        staged = copy_host_to_device(std::span<f32_t const> {waveform_tape[job].first(landed_samples)}, landing,
                                     stream);
        cell_cursor = placed + frames;
    }
    if (staged)
        staged = copy_host_to_device<u32_t>(std::span<u32_t const> {host_offsets}, std::span<u32_t> {device_offsets},
                                            stream);
    if (staged)
        staged = copy_host_to_device<u32_t>(std::span<u32_t const> {host_lengths}, std::span<u32_t> {device_lengths},
                                            stream);
    if (staged)
        staged = launch_kernel(&audio_segments_kernel_, dim3 {1u, 1u, 1u}, dim3 {1u, 1u, 1u}, stream, segment_offsets,
                               segment_lengths, segment_modality, dropped, device_offsets.data(), device_lengths.data(),
                               static_cast<u32_t>(job_count), overflowed);
    // Retire the whole stream-ordered chain before the pinned decode landing falls out of scope.
    if (CUresult drained = cuStreamSynchronize(native_stream(stream)); staged && drained != CUDA_SUCCESS)
        staged = cuda_failure(drained, "Audio staging synchronization failed");
    return staged;
}

expected<audio_loader_parquet_t> audio_loader_parquet_t::make(gpu_direct_storage_session_t& session,
                                                              sz::string_view_t path_or_glob, u64_t seed,
                                                              fu_pool_t pool, audio_batch_shape_t audio) noexcept {
    using result_t = expected<audio_loader_parquet_t>;

    if (audio.chunk_samples == 0 || audio.sample_rate == 0)
        return result_t::fail(status_code_t::invalid_argument_k,
                              "audio geometry is empty (chunk_samples={} sample_rate={})", audio.chunk_samples,
                              audio.sample_rate);

    // Expand the glob (or a plain path) into the dataset's sorted absolute shard paths
    // — POSIX glob(3).
    auto [paths, status] = expand_glob(path_or_glob);
    if (!status) return result_t::fail(std::move(status));

    audio_loader_parquet_t loader;
    loader.storage_ = &session;
    loader.pool_ = pool;
    loader.seed_ = seed;
    loader.audio_ = audio;

    // Footer only, host-side: every shard's row groups, the weighted draw's table.
    for (sz::string_t const& path : paths) {
        auto [footer, read_status] = parquet_file_t::read_footer(session, path);
        if (!read_status) return result_t::fail(std::move(read_status));
        if (footer.rows == 0) return result_t::fail(status_code_t::invalid_argument_k, "shard {} is empty", path);
        if (expected_t appended = loader.table_.append_shard(path, footer); !appended)
            return result_t::fail(std::move(appended));
    }
    if (expected_t reserved = loader.table_.reserve(loader.pick_); !reserved)
        return result_t::fail(std::move(reserved));
    return result_t {std::move(loader)};
}

expected_t audio_loader_parquet_t::fill(executor_stream_t& gpu_stream, audio_loader_parquet_config_t config,
                                        u32_t gpu_rank, u32_t training_step,
                                        std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (batches.empty()) return {};
    std::size_t const unroll = batches.size();
    audio_samples_view_t const first_grid = batches[0].audio_samples.view();
    std::size_t const rows = first_grid.extent(0);
    std::size_t const columns = first_grid.extent(1);
    if (rows == 0 || columns == 0) return expected_t::fail(status_code_t::unsupported_k, "The batch has no audio");

    // The loader's single flat `audio_batch_shape_t` is the one representation (the shape is the
    // single source of geometry) — a size-1 span today, cross-product-ready for a future multi-rate
    // config. Each clip emits one segment per representation, and the clip count is what the rows
    // and the segment capacity hold, so the serial cursor packs without overflowing.
    std::span<audio_batch_shape_t const> const representations {&audio_, 1};
    std::size_t const max_segments = batches[0].segment_lengths.extent(0);
    std::size_t const per_row = columns / media_cells(modality_t::audio_k, static_cast<u32_t>(columns));
    std::size_t const clips_per_batch = fu::min_of<std::size_t>(max_segments, rows * per_row) / representations.size();
    if (clips_per_batch == 0) return expected_t::fail(status_code_t::unsupported_k, "The batch holds no audio clips");
    std::size_t const total_clips = unroll * clips_per_batch;

    // Row groups, drawn by their rows and keyed by (seed,step,rank), until they cover the fill;
    // from at least two shards unless the dataset is one.
    if (expected_t picked = table_.pick({.seed = seed_, .step = {training_step}, .pool = gpu_rank}, total_clips,
                                        floor_shards_k, {}, pick_);
        !picked)
        return picked;
    constexpr splitmix64_hash_t hash {};
    auto [reservoir, status] = parquet_file_t::make(*storage_, std::span<sz::string_view_t const> {pick_.paths},
                                                    std::span<sz::string_view_t const> {&config.column, 1},
                                                    pick_.shard_groups(), gpu_stream, every_column_k,
                                                    table_.media_place());
    if (!status) return expected_t::fail(std::move(status));
    std::size_t const pooled_rows = reservoir.rows();
    if (pooled_rows < total_clips)
        return expected_t::fail(status_code_t::unsupported_k,
                                "{} pooled rows across {} files cover fewer than the {} clips this fill needs",
                                pooled_rows, pick_.paths.size(), total_clips);

    [[maybe_unused]] status_t const gpu_scope = (gpu_stream).bind();
    if (gpu_scope.failed())
        return expected_t::fail(status_code_t::device_k, "Context entry failed for the loader stream");

    // The reservoir's clip offsets to the host once — every per-row byte bound is
    // then host arithmetic.
    column_view_t const column = reservoir.column(0);
    std::size_t const offsets_count = column.size() + 1u;
    st::basic_vector<u64_t> reservoir_offsets;
    if (st::failed(reservoir_offsets.resize(st::assume_uninitialized, offsets_count)))
        return expected_t::fail(status_code_t::out_of_memory_k, "reservoir offsets landing failed ({} rows)",
                                pooled_rows);
    if (expected_t landed = copy_device_to_host(column.offsets, std::span<u64_t> {reservoir_offsets}, gpu_stream);
        !landed)
        return landed;
    if (cuStreamSynchronize(native_stream(gpu_stream)) != CUDA_SUCCESS)
        return expected_t::fail(status_code_t::device_k, "Reservoir offsets readback failed");

    // Draw the whole fill's rows on the host — a keyed bijection over the pool.
    u64_t const row_key = hash(seed_, gpu_rank, row_draw_salt_k);
    st::basic_vector<u64_t> record_indices;
    if (st::failed(record_indices.resize(st::assume_uninitialized, total_clips)))
        return expected_t::fail(status_code_t::out_of_memory_k, "row index allocation failed ({} draws)", total_clips);
    for (std::size_t segment = 0; segment != total_clips; ++segment)
        record_indices[segment] = epoch_permutation(row_key, data_step_t {training_step}, segment, pooled_rows);

    column_view_t const tape {column.payload, std::span<u64_t const> {reservoir_offsets}};
    u64r2_view_t const batch_records {record_indices.data(), unroll, clips_per_batch};
    for (std::size_t batch = 0; batch != unroll; ++batch) {
        multimodal_batch_on_gpu_t& loaded = batches[batch];
        audio_samples_view_t const grid_view = loaded.audio_samples.view();
        if (grid_view.extent(0) != rows || grid_view.extent(1) != columns ||
            clips_per_batch > loaded.segment_lengths.extent(0))
            return expected_t::fail(status_code_t::unsupported_k, "batch {} cannot hold {} clips", batch,
                                    clips_per_batch);
        if (expected_t decoded = decode_audios(pool_, tape, batch_records[batch, nk::slice], representations,
                                               loaded.audio_samples.span(), loaded.segment_offsets.span(),
                                               loaded.segment_lengths.span(), loaded.segment_modality.span(),
                                               loaded.dropped.span(), gpu_stream);
            !decoded)
            return decoded;
    }
    return {};
}
