/**
 *  @file src/train/datasets.cu
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The mixture reader and the dataset source declared in @c uform/train/datasets.hpp .
 */
#include <ctime> // `nanosleep` — the wait before a failed read is asked again

#include <algorithm> // `std::upper_bound`, `std::any_of`, `std::sort`, `std::fill_n`
#include <utility>   // `std::swap` — a step's batches into the mixer's table and back, `std::exchange`

#include <cuda.h> // `cuStreamSynchronize`

#include <yyjson.h> // the mixture JSON — exceptions-free C

#include <stringzilla/compare.hpp> // `sz::ends_with`
#include <stringzilla/find.hpp>    // `sz::contains`
#include <stringzilla/hash.hpp>    // `sz::hash`, an entry name folded into its seed

#include "uform/train/datasets.hpp"

namespace ue = unum::uform::encoder;
using ue::audio_batch_shape_t;
using ue::byte_pad_k;
using ue::clear_optional_columns;
using ue::image_batch_shape_t;
using ue::late_interaction_side_t;
using ue::modality_t;
using ue::multimodal_batch_mixer_t;
using ue::multimodal_batch_on_gpu_t;
using ue::multimodal_batch_shape_t;
using ue::segment_role_t;
using ue::video_batch_shape_t;
using namespace unum::uform::utilities;
using namespace unum::uform::loaders;
using namespace unum::uform::train;

/** The media column names each modality goes by: the Hugging Face feature names and the WebDataset
 *  extensions. */
[[nodiscard]] static modality_t modality_of_(sz::string_view_t column) noexcept {
    for (char const* name : {"image", "jpg", "jpeg", "png", "webp"})
        if (column == name) return modality_t::image_k;
    for (char const* name : {"video", "mp4", "webm"})
        if (column == name) return modality_t::video_k;
    for (char const* name : {"audio", "wav", "flac", "mp3"})
        if (column == name) return modality_t::audio_k;
    return modality_t::text_k;
}

/** Copy the string @p value into @p into , or fail naming @p key . */
[[nodiscard]] static expected_t read_string_(yyjson_val* value, char const* key, sz::string_t& into) noexcept {
    if (!yyjson_is_str(value))
        return expected_t::fail(status_code_t::invalid_argument_k, "\"{}\" is not a string", key);
    if (sz::failed(into.assign(sz::string_view_t {yyjson_get_str(value), yyjson_get_len(value)})))
        return expected_t::fail(status_code_t::out_of_memory_k, "\"{}\" staging failed", key);
    return {};
}

/** Copy the string or the array of strings @p value into @p into , or fail naming @p key . */
[[nodiscard]] static expected_t read_strings_(yyjson_val* value, char const* key,
                                              st::basic_vector<sz::string_t>& into) noexcept {
    std::size_t const count = yyjson_is_arr(value) ? yyjson_arr_size(value) : 1u;
    for (std::size_t index = 0; index != count; ++index) {
        sz::string_t column;
        yyjson_val* const named = yyjson_is_arr(value) ? yyjson_arr_get(value, index) : value;
        if (expected_t read = read_string_(named, key, column); !read) return read;
        if (st::failed(into.push_back(std::move(column))))
            return expected_t::fail(status_code_t::out_of_memory_k, "\"{}\" staging failed", key);
    }
    return {};
}

/** Read a @c query key into @p sides : the named role queries; the clique's
 *  others are documents. */
[[nodiscard]] static expected_t read_query_sides_(yyjson_val* value, role_sides_t& sides) noexcept {
    if (!yyjson_is_str(value)) return expected_t::fail(status_code_t::invalid_argument_k, "\"query\" is not a string");
    sz::string_view_t const query {yyjson_get_str(value), yyjson_get_len(value)};
    using side_t = late_interaction_side_t;
    if (query == "anchor") sides = {side_t::query_k, side_t::document_k, side_t::document_k};
    else if (query == "positive_target") sides = {side_t::document_k, side_t::query_k, side_t::document_k};
    else if (query == "both") sides = {side_t::query_and_document_k, side_t::query_and_document_k, side_t::document_k};
    else
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "\"query\" is {}, not anchor, positive_target or both", query);
    return {};
}

/** Read a @c choices object into @p columns . */
[[nodiscard]] static expected_t read_choices_(yyjson_val* object, choices_columns_t& columns) noexcept {
    if (!yyjson_is_obj(object))
        return expected_t::fail(status_code_t::invalid_argument_k, "\"choices\" is not an object");
    std::size_t index = 0, count = 0;
    yyjson_val *key = nullptr, *value = nullptr;
    yyjson_obj_foreach(object, index, count, key, value) {
        sz::string_view_t const name {yyjson_get_str(key), yyjson_get_len(key)};
        expected_t read;
        if (name == "state") read = read_string_(value, "state", columns.state);
        else if (name == "choices") read = read_string_(value, "choices", columns.choices);
        else if (name == "targets") read = read_string_(value, "targets", columns.targets);
        else if (name == "group") read = read_string_(value, "group", columns.group);
        else return expected_t::fail(status_code_t::invalid_argument_k, "unknown choices key \"{}\"", name);
        if (!read) return read;
    }
    if (columns.state.empty() || columns.choices.empty() || columns.targets.empty())
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "\"choices\" needs \"state\", \"choices\" and \"targets\"");
    return {};
}

/** Parse one entry of the @c datasets array into @p entry . */
[[nodiscard]] static expected_t read_entry_(yyjson_val* object, mixture_entry_t& entry) noexcept {
    if (!yyjson_is_obj(object))
        return expected_t::fail(status_code_t::invalid_argument_k, "A dataset is not an object");
    // The keys tell the kind together, so the entry takes its columns once all are read.
    text_columns_t document;
    choices_columns_t choices;
    paired_columns_t paired;
    sz::string_t media;
    std::size_t index = 0, count = 0;
    yyjson_val *key = nullptr, *value = nullptr;
    yyjson_obj_foreach(object, index, count, key, value) {
        sz::string_view_t const name {yyjson_get_str(key), yyjson_get_len(key)};
        expected_t read;
        if (name == "name") read = read_string_(value, "name", entry.name);
        else if (name == "glob") read = read_string_(value, "glob", entry.glob);
        else if (name == "text") read = read_string_(value, "text", document.text);
        else if (name == "positive_anchor") read = read_strings_(value, "positive_anchor", paired.positive_anchor);
        else if (name == "negative_anchor") read = read_strings_(value, "negative_anchor", paired.negative_anchor);
        else if (name == "shared") read = read_strings_(value, "shared", paired.shared);
        else if (name == "positive_target") read = read_string_(value, "positive_target", paired.positive_target);
        else if (name == "media") read = read_string_(value, "media", media);
        else if (name == "negative_target") read = read_string_(value, "negative_target", paired.negative_target);
        else if (name == "anchor_prefix") read = read_string_(value, "anchor_prefix", paired.anchor_prefix);
        else if (name == "target_prefix") read = read_string_(value, "target_prefix", paired.target_prefix);
        else if (name == "query") read = read_query_sides_(value, paired.sides);
        else if (name == "choices") read = read_choices_(value, choices);
        else if (name == "weight") {
            if (!yyjson_is_num(value))
                return expected_t::fail(status_code_t::invalid_argument_k, "\"weight\" is not a number");
            entry.weight = yyjson_get_num(value);
        }
        else if (name == "epochs") {
            if (!yyjson_is_uint(value) || yyjson_get_uint(value) == 0)
                return expected_t::fail(status_code_t::invalid_argument_k, "\"epochs\" is not a positive integer");
            entry.epochs = static_cast<std::size_t>(yyjson_get_uint(value));
        }
        else if (name == "balance") {
            if (!yyjson_equals_str(value, "square_root"))
                return expected_t::fail(status_code_t::invalid_argument_k, "\"balance\" is not \"square_root\"");
            paired.subset_draw = subset_draw_t::by_square_root_k;
        }
        // Read by the acquisition and mining scripts, not by the loaders.
        else if (name != "positives_per_caption" && name != "min_epochs")
            return expected_t::fail(status_code_t::invalid_argument_k, "unknown key \"{}\"", name);
        if (!read) return read;
    }
    if (entry.name.empty() || entry.glob.empty() || !(entry.weight > 0.0))
        return expected_t::fail(status_code_t::invalid_argument_k, "A dataset needs name, glob, positive weight");
    if (!document.text.empty() + !paired.positive_anchor.empty() + !choices.state.empty() != 1)
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "{} needs one of \"text\", \"positive_anchor\" or \"choices\"", entry.name.view());
    if (!paired.positive_anchor.empty() && paired.positive_target.empty())
        return expected_t::fail(status_code_t::invalid_argument_k, "{} pairs its anchor with no \"positive_target\"",
                                entry.name.view());
    if (paired.positive_anchor.empty() &&
        (!paired.negative_anchor.empty() || !paired.shared.empty() || paired.subset_draw != subset_draw_t::by_rows_k))
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "{} names \"negative_anchor\", \"shared\" or \"balance\" without a \"positive_anchor\"",
                                entry.name.view());
    if (!media.empty()) {
        if (media != paired.positive_target)
            return expected_t::fail(status_code_t::invalid_argument_k, "{} names media {} other than its positive {}",
                                    entry.name.view(), media.view(), paired.positive_target.view());
        entry.modality = modality_of_(media.view());
        if (entry.modality == modality_t::text_k)
            return expected_t::fail(status_code_t::invalid_argument_k, "{} names media {}, which tells no modality",
                                    entry.name.view(), media.view());
    }
    if (!paired.positive_anchor.empty()) entry.columns = std::move(paired);
    else if (!choices.state.empty()) entry.columns = std::move(choices);
    else {
        document.format = shard_format_of(entry.glob.view());
        entry.columns = std::move(document);
    }
    return {};
}

expected<mixture_t> mixture_t::read(sz::string_view_t path) noexcept {
    using result_t = expected<mixture_t>;
    if (sz::contains(path, '\0'))
        return result_t::fail(status_code_t::invalid_argument_k, "The mixture path holds a NUL byte");
    sz::string_t terminated;
    if (sz::failed(terminated.assign(path)))
        return result_t::fail(status_code_t::out_of_memory_k, "Path staging failed");
    yyjson_read_err error {};
    yyjson_doc* const document = yyjson_read_file(terminated.c_str(), 0, nullptr, &error);
    if (document == nullptr)
        return result_t::fail(
            error.code == YYJSON_READ_ERROR_FILE_OPEN ? status_code_t::io_k : status_code_t::invalid_argument_k,
            "{}: {} at byte {}", path, error.msg, error.pos);
    mixture_t mixture;
    expected_t parsed = [&]() noexcept -> expected_t {
        yyjson_val* const root = yyjson_doc_get_root(document);
        yyjson_val* const name = yyjson_obj_get(root, "mixture");
        yyjson_val* const datasets = yyjson_obj_get(root, "datasets");
        if (!yyjson_is_arr(datasets) || yyjson_arr_size(datasets) == 0)
            return expected_t::fail(status_code_t::invalid_argument_k, "No \"datasets\" array");
        if (expected_t read = read_string_(name, "mixture", mixture.name); !read) return read;
        if (yyjson_obj_size(root) != 2)
            return expected_t::fail(status_code_t::invalid_argument_k, "Keys beside \"mixture\" and \"datasets\"");
        std::size_t index = 0, count = 0;
        yyjson_val* object = nullptr;
        yyjson_arr_foreach(datasets, index, count, object) {
            mixture_entry_t entry;
            if (expected_t read = read_entry_(object, entry); !read) return read;
            if (st::failed(mixture.datasets.push_back(std::move(entry))))
                return expected_t::fail(status_code_t::out_of_memory_k, "No room for the dataset table");
        }
        u32_t pairs = 0;
        for (mixture_entry_t const& entry : mixture.datasets)
            pairs += std::holds_alternative<paired_columns_t>(entry.columns);
        if (pairs != 0 && pairs != mixture.datasets.size())
            return expected_t::fail(status_code_t::invalid_argument_k, "Paired and unpaired datasets cannot mix");
        return {};
    }();
    yyjson_doc_free(document);
    if (!parsed)
        return result_t::fail(
            status_code_t::invalid_argument_k, "{}: {}", path,
            (parsed.description_.empty() ? sz::string_view_t {to_string(parsed.status_)} : parsed.description_.view()));
    return result_t {std::move(mixture)};
}

bool mixture_t::names(modality_t modality) const noexcept {
    for (mixture_entry_t const& entry : datasets)
        if (modality != modality_t::text_k && entry.modality == modality) return true;
    return false;
}

bool mixture_t::chooses() const noexcept {
    for (mixture_entry_t const& entry : datasets)
        if (std::holds_alternative<choices_columns_t>(entry.columns)) return true;
    return false;
}

bool mixture_t::pairs() const noexcept {
    return !datasets.empty() && std::holds_alternative<paired_columns_t>(datasets[0].columns);
}

multimodal_batch_shape_t mixture_t::shape(multimodal_batch_shape_t shape) const noexcept {
    // The paired loader's clique holds an anchor, a positive, and a negative when the
    // entry names one.
    std::span<mixture_entry_t const> const entries = datasets;
    if (pairs())
        shape.max_clique_segments = std::any_of(
                                        entries.begin(), entries.end(),
                                        [](mixture_entry_t const& entry) {
                                            return !std::get<paired_columns_t>(entry.columns).negative_target.empty();
                                        })
                                        ? 3u
                                        : 2u;
    if (names(modality_t::image_k)) shape.image = image_batch_shape_t {16u};
    if (names(modality_t::video_k)) shape.video = video_batch_shape_t {16u, 3u, 2u, 0u, shape.video.frames};
    if (names(modality_t::audio_k)) shape.audio = audio_batch_shape_t {320u, 16000u};
    // A choice offers distinct bytes, so a segment holds at most every byte value once.
    if (chooses()) shape.max_choices_per_segment = byte_pad_k;
    return shape;
}

/** The seed of @p entry 's loader: entries over the same shards, such as a caption column each,
 *  draw different rows. */
[[nodiscard]] static u64_t loader_seed_(u64_t seed, mixture_entry_t const& entry) noexcept {
    return splitmix64_hash_t {}(seed, sz::hash(entry.name.view()));
}

expected<mixture_sampler_t> mixture_sampler_t::make(std::span<mixture_entry_t const> entries,
                                                    std::span<entry_rows_t const> rows, fill_period_t period) noexcept {
    using result_t = expected<mixture_sampler_t>;
    mixture_sampler_t sampler;
    sampler.entries_ = entries, sampler.period_ = period;
    if (st::failed(sampler.weight_prefix_.push_back(0.0)))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the weight table");
    for (std::size_t entry = 0; entry != entries.size(); ++entry) {
        mixture_entry_t const& dataset = entries[entry];
        row_group_table_t const* table = rows[entry].table;
        if (dataset.epochs != 0 && (table == nullptr || table->rows() == 0))
            return result_t::fail(status_code_t::invalid_argument_k,
                                  "{} caps its epochs, but only Parquet footers count rows", dataset.name.view());
        subset_epochs_t epochs;
        if (table) {
            auto const* const paired = std::get_if<paired_columns_t>(&dataset.columns);
            subset_draw_t const draw = paired ? paired->subset_draw : subset_draw_t::by_rows_k;
            auto [counted, status] = subset_epochs_t::make(*table, draw, dataset.epochs);
            if (!status) return result_t::fail(std::move(status));
            epochs = std::move(counted);
            if (expected_t reserved = table->reserve(sampler.pick_); !reserved)
                return result_t::fail(std::move(reserved));
        }
        if (st::failed(sampler.tables_.push_back(std::move(table))) ||
            st::failed(sampler.subset_epochs_.push_back(std::move(epochs))) ||
            st::failed(sampler.batch_pairs_.push_back(fu::max_of<std::size_t>(rows[entry].batch_pairs, 1u))) ||
            st::failed(sampler.drawn_pairs_.push_back(std::size_t {0})) ||
            st::failed(sampler.fill_batches_.push_back(std::size_t {0})) ||
            st::failed(sampler.weight_prefix_.push_back(0.0)))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the sampler table");
    }
    sampler.reweigh_({0u}, nullptr);
    return result_t {std::move(sampler)};
}

expected<std::size_t> mixture_sampler_t::draw(u64_t seed, data_step_t step, u32_t gpu_index, u32_t batch,
                                              void (*report)(sz::string_view_t) noexcept) noexcept {
    using result_t = expected<std::size_t>;
    auto const capped_live = [&]() noexcept {
        for (std::size_t entry = 0; entry != entries_.size(); ++entry)
            if (entries_[entry].epochs != 0 && subset_epochs_[entry].live()) return true;
        return false;
    };
    // A retirement changes every later draw, so the replay walks the steps in order, and stops
    // once no capped entry is left to retire.
    for (; replayed_steps_ < step.ordinal && capped_live(); ++replayed_steps_) {
        data_step_t const replayed {replayed_steps_};
        bool retired = false;
        for (u32_t gpu = 0; gpu != period_.domain_gpus; ++gpu) {
            if (period_.drawn_at(gpu, replayed).ordinal != replayed_steps_) continue;
            for (u32_t filled = 0; filled != period_.steps; ++filled)
                ++fill_batches_[search_(seed, replayed, gpu, filled)];
            for (std::size_t entry = 0; entry != entries_.size(); ++entry) {
                if (fill_batches_[entry] == 0) continue;
                std::size_t const pairs = std::exchange(fill_batches_[entry], 0) * batch_pairs_[entry];
                auto [ended, status] = charge_(seed, gpu, entry, pairs, report);
                if (!status) return result_t::fail(std::move(status));
                retired |= ended;
            }
        }
        if (!retired) continue;
        // Every GPU's fill of one step draws from the same subsets, so they retire after the step.
        for (std::size_t entry = 0; entry != entries_.size(); ++entry)
            if (tables_[entry]) subset_epochs_[entry].retire(*tables_[entry]);
        reweigh_(replayed, report);
    }
    return result_t {search_(seed, step, gpu_index, batch)};
}

expected<bool> mixture_sampler_t::charge_(u64_t seed, u32_t gpu_index, std::size_t entry, std::size_t pairs,
                                          void (*report)(sz::string_view_t) noexcept) noexcept {
    using result_t = expected<bool>;
    std::size_t const epochs = entries_[entry].epochs;
    if (epochs == 0) return result_t {false};
    row_group_table_t const& table = *tables_[entry];
    subset_epochs_t& subsets = subset_epochs_[entry];
    bool const was_live = subsets.live();
    // Only a balanced entry's subsets need the groups that the fill drew.
    if (subsets.draw() == subset_draw_t::by_square_root_k)
        if (expected_t picked = table.pick(
                {.seed = loader_seed_(seed, entries_[entry]), .step = {replayed_steps_}, .pool = gpu_index}, pairs,
                floor_shards_k, subsets, pick_);
            !picked)
            return result_t::fail(std::move(picked));
    bool ended = false;
    sz::string_t line;
    subsets.charge(table, pick_, pairs, [&](sz::string_view_t shard) noexcept {
        ended = true;
        if (report && format_into(line, "uform: {} retired the subset of {} at step {} after {} passes",
                                  entries_[entry].name.view(), shard, replayed_steps_, epochs))
            report(line.view());
    });
    drawn_pairs_[entry] += pairs;
    if (!was_live || subsets.live()) return result_t {bool {ended}};
    if (report && format_into(line, "uform: {} retired at step {} after {} pairs ({} passes over {} rows)",
                              entries_[entry].name.view(), replayed_steps_, drawn_pairs_[entry], epochs, table.rows()))
        report(line.view());
    return result_t {true};
}

std::size_t mixture_sampler_t::search_(u64_t seed, data_step_t step, u32_t gpu_index, u32_t batch) const noexcept {
    constexpr splitmix64_hash_t hash {};
    f64_t const draw = static_cast<f64_t>(hash(seed, step.ordinal, gpu_index, batch) >> 11) * 0x1.0p-53 *
                       weight_prefix_[weight_prefix_.size() - 1];
    return fu::min_of<std::size_t>(
        std::upper_bound(weight_prefix_.begin(), weight_prefix_.end(), draw) - weight_prefix_.begin() - 1,
        entries_.size() - 1);
}

void mixture_sampler_t::reweigh_(data_step_t step, void (*report)(sz::string_view_t) noexcept) noexcept {
    std::size_t const entries = entries_.size();
    // A weight is a share of pairs, and a batch packs an entry's own count of them, so the draw
    // weighs every batch by its weight per pair. A modality with no live entry adds nothing; the
    // draw's scale spreads its share over the rest.
    for (std::size_t entry = 0; entry != entries; ++entry) {
        f64_t modality_weight = 0.0, live_weight = 0.0;
        for (std::size_t peer = 0; peer != entries; ++peer)
            if (entries_[peer].modality == entries_[entry].modality)
                modality_weight += entries_[peer].weight,
                    live_weight += subset_epochs_[peer].live() ? entries_[peer].weight : 0.0;
        f64_t const weight = subset_epochs_[entry].live() ? entries_[entry].weight * modality_weight / live_weight
                                                          : 0.0;
        weight_prefix_[entry + 1] = weight_prefix_[entry] + weight / static_cast<f64_t>(batch_pairs_[entry]);
    }
    if (weight_prefix_[entries] > 0.0) return;
    for (std::size_t entry = 0; entry != entries; ++entry)
        weight_prefix_[entry + 1] = weight_prefix_[entry] +
                                    entries_[entry].weight / static_cast<f64_t>(batch_pairs_[entry]);
    sz::string_t line;
    if (report &&
        format_into(line, "uform: every entry retired at step {}, drawing by the mixture's weights", step.ordinal))
        report(line.view());
}

/** A loader that a mixture's source holds. */
template <typename loader_type_>
concept a_mixture_loader = std::constructible_from<mixture_loaders_t::loader_t, loader_type_&&>;

/** @p made as any entry's loader. */
template <a_mixture_loader loader_type_>
[[nodiscard]] static expected<mixture_loaders_t::loader_t> adopt_(expected<loader_type_> made) noexcept {
    using result_t = expected<mixture_loaders_t::loader_t>;
    if (!made) return result_t::fail(std::move(made));
    return result_t {mixture_loaders_t::loader_t {std::move(*made)}};
}

/** What opening any entry needs of the run. */
struct open_resources_t_ {
    gpu_direct_storage_session_t& session;
    trainer_config_t const& config;
    fu_pool_t pool;
    executor_stream_t& stream;
};

/** Open the loader of a text entry, by the format of its shards. */
[[nodiscard]] static expected<mixture_loaders_t::loader_t> open_(text_columns_t const& columns,
                                                                 mixture_entry_t const& entry,
                                                                 open_resources_t_ const& with) noexcept {
    sz::string_view_t const glob = entry.glob.view();
    u64_t const seed = loader_seed_(with.config.seed, entry);
    switch (columns.format) {
    case shard_format_t::parquet_k: return adopt_(tokens_loader_parquet_t::make(with.session, glob, seed));
    case shard_format_t::jsonl_k: return adopt_(tokens_loader_jsonl_t::make(with.session, glob, seed));
    case shard_format_t::csv_k:
    case shard_format_t::lines_k: return adopt_(tokens_loader_csv_t::make(with.session, glob, seed));
    case shard_format_t::unknown_k: break;
    }
    return expected<mixture_loaders_t::loader_t>::fail(status_code_t::invalid_argument_k,
                                                       "{} holds no Parquet, JSONL, CSV or text shards", glob);
}

/** Open the loader of a choices entry. */
[[nodiscard]] static expected<mixture_loaders_t::loader_t> open_(choices_columns_t const& columns,
                                                                 mixture_entry_t const& entry,
                                                                 open_resources_t_ const& with) noexcept {
    sz::string_view_t const glob = entry.glob.view();
    if (shard_format_of(glob) != shard_format_t::parquet_k)
        return expected<mixture_loaders_t::loader_t>::fail(status_code_t::invalid_argument_k,
                                                           "{} holds no Parquet shards of choices", glob);
    return adopt_(
        choices_loader_parquet_t::make(with.session, glob, loader_seed_(with.config.seed, entry),
                                       {columns.state.view(), columns.choices.view(), columns.targets.view()}));
}

/** Open the loader of a paired entry. */
[[nodiscard]] static expected<mixture_loaders_t::loader_t> open_(paired_columns_t const& columns,
                                                                 mixture_entry_t const& entry,
                                                                 open_resources_t_ const& with) noexcept {
    if (entry.modality == modality_t::video_k && with.config.nvdec_engines == 0)
        return expected<mixture_loaders_t::loader_t>::fail(
            status_code_t::invalid_argument_k, "{} holds video: --nvdec-engines names the GPU's NVDEC engine count",
            entry.name.view());
    return adopt_(paired_loader_parquet_t::make(
        with.session, entry.glob.view(), loader_seed_(with.config.seed, entry), with.pool,
        {columns.positive_anchor, columns.negative_anchor, columns.shared, columns.positive_target.view(),
         columns.negative_target.view(), columns.anchor_prefix.view(), columns.target_prefix.view(), columns.sides},
        entry.modality, with.config.batch, with.stream));
}

expected<mixture_loaders_t> mixture_loaders_t::make(gpu_direct_storage_session_t& storage, mixture_t mixture,
                                                    trainer_config_t const& config, fu_pool_t pool,
                                                    fill_period_t period, entry_draw_t entry_draw,
                                                    executor_stream_t& stream) noexcept {
    using result_t = expected<mixture_loaders_t>;
    mixture_loaders_t opened;
    opened.mixture = std::move(mixture);
    opened.period = period, opened.entry_draw = entry_draw;
    opened.pool = pool;

    open_resources_t_ const with {storage, config, pool, stream};
    for (mixture_entry_t const& entry : opened.mixture.datasets) {
        auto [loader, status] = std::visit([&](auto const& columns) noexcept { return open_(columns, entry, with); },
                                           entry.columns);
        if (!status)
            return result_t::fail(status.status_, "{}: {}", entry.name.view(),
                                  (status.description_.empty() ? sz::string_view_t {to_string(status.status_)}
                                                               : status.description_.view()));
        if (st::failed(opened.loaders.push_back(std::move(loader))))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the loader table");
    }
    return result_t {std::move(opened)};
}

std::size_t mixture_loaders_t::clique_segments() const noexcept {
    std::size_t most = 0;
    for (loader_t const& loader : loaders)
        if (auto const* paired = std::get_if<paired_loader_parquet_t>(&loader))
            most = fu::max_of<std::size_t>(most, paired->clique_segments());
    return most;
}

f64_t mixture_loaders_t::segments_per_row(u32_t columns) const noexcept {
    // An entry's widest row group bounds its items' bytes, a byte of text is a cell, and the
    // densest entry sizes the segment budget: a text entry packs a row with documents, a text
    // pair with its roles' texts, and a media pair as many to a row as `media_cells` places.
    f64_t densest = 1.0;
    for (loader_t const& loader : loaders) {
        std::size_t const item_cells = std::visit(
            [](auto const& typed) noexcept { return typed.reservoir().row_bytes(); }, loader);
        if (auto const* paired = std::get_if<paired_loader_parquet_t>(&loader))
            densest = fu::max_of(densest,
                                 static_cast<f64_t>(paired->clique_segments()) * paired->pairs_per_row(columns));
        else if ((std::holds_alternative<tokens_loader_parquet_t>(loader) ||
                  std::holds_alternative<choices_loader_parquet_t>(loader)) &&
                 item_cells != 0)
            densest = fu::max_of(densest, static_cast<f64_t>(columns) / static_cast<f64_t>(item_cells));
    }
    return densest;
}

std::size_t mixture_loaders_t::reservoir_bytes(multimodal_batch_shape_t const& shape) const noexcept {
    std::size_t const segments = shape.max_segments_per_gpu;
    std::size_t largest = 0, batches = period.steps;
    switch (entry_draw) {
    case entry_draw_t::by_weight_k: break;
    case entry_draw_t::by_gpu_k: batches *= period.domain_gpus; break; // one read holds every GPU's stripe
    }
    for (loader_t const& loader : loaders) {
        auto const* paired = std::get_if<paired_loader_parquet_t>(&loader);
        std::size_t const items = paired
                                      ? paired->batch_pairs(shape.max_rows_per_gpu, segments, shape.max_columns_per_row)
                                      : segments;
        largest = fu::max_of(
            largest,
            std::visit([&](auto const& typed) noexcept { return typed.reservoir().bytes(batches * items); }, loader));
    }
    return largest;
}

/** Room on one GPU for a fill of @p steps batches of @p shape and the scratch that mixes them into
 *  steps, or none for one batch, which lands in the step's own. */
[[nodiscard]] static expected<gpu_fill_t> make_fill_(gpu_arena_t& arena, multimodal_batch_shape_t const& shape,
                                                     std::size_t steps) noexcept {
    using result_t = expected<gpu_fill_t>;
    gpu_fill_t fill;
    if (steps == 1) return result_t {std::move(fill)};
    for (std::size_t made = 0; made != steps; ++made) {
        auto [batch, status] = multimodal_batch_on_gpu_t::make(gpu_arena_alloc_t {arena}, shape);
        if (!status) return result_t::fail(std::move(status));
        if (st::failed(fill.batches.push_back(std::move(batch))))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the batch table");
    }
    gpu_arena_alloc<u32_t> const alloc {arena};
    std::size_t const cliques = shape.max_cliques_per_gpu != 0u ? shape.max_cliques_per_gpu : 1u;
    std::size_t const segments = shape.max_segments_per_gpu, rows = shape.max_rows_per_gpu;
    if (!allocate_uninitialized(fill.routes, {segments}, alloc) ||
        !allocate_uninitialized(fill.clique_cells, {steps, cliques}, alloc) ||
        !allocate_uninitialized(fill.clique_first, {steps, cliques}, alloc) ||
        !allocate_uninitialized(fill.text_rows, {std::size_t {3}, rows + 1u}, alloc))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the mix routes");
    return result_t {std::move(fill)};
}

/** The row groups @p loader draws, null where its files count no rows. */
[[nodiscard]] static row_group_table_t const* table_of_(mixture_loaders_t::loader_t const& loader) noexcept {
    if (auto const* paired = std::get_if<paired_loader_parquet_t>(&loader)) return &paired->table();
    if (auto const* tokens = std::get_if<tokens_loader_parquet_t>(&loader)) return &tokens->table();
    if (auto const* choices = std::get_if<choices_loader_parquet_t>(&loader)) return &choices->table();
    return nullptr;
}

expected_t dataset_source_t::attach(trainer_t& trainer) noexcept {
    trainer_config_t const& config = trainer.config;
    multimodal_batch_shape_t shape = config.batch;
    std::size_t const gpus = trainer.replicas.size(), segments = shape.max_segments_per_gpu;
    // A pair spends two segments and a triplet three, each in one clique, so pairs
    // bound the cliques.
    if (opened_.mixture.pairs()) shape.max_cliques_per_gpu = static_cast<u32_t>(shape.max_segments_per_gpu / 2u);

    for (std::size_t member = 0; member != gpus; ++member) {
        [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(member)).bind();
        if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "Context entry failed");
        auto [fill, make_fill_status] = make_fill_(trainer.arenas[member], shape, opened_.period.steps);
        if (!make_fill_status) return expected_t::fail(std::move(make_fill_status));
        auto [step_batch, make_batch_status] = multimodal_batch_on_gpu_t::make(
            gpu_arena_alloc_t {trainer.arenas[member]}, shape);
        if (!make_batch_status) return expected_t::fail(std::move(make_batch_status));
        if (fills_.push_back(std::move(fill)) != status_code_t::success_k ||
            step_batches_.push_back(std::move(step_batch)) != status_code_t::success_k)
            return expected_t::fail(status_code_t::out_of_memory_k, "Batch table full");
        if (opened_.mixture.names(modality_t::image_k)) {
            auto [jpeg, status] = nvjpeg_session_t::make();
            if (!status) return expected_t::fail(std::move(status));
            if (jpeg_.push_back(std::move(jpeg)) != status_code_t::success_k)
                return expected_t::fail(status_code_t::out_of_memory_k, "nvJPEG session table full");
        }
        if (opened_.mixture.names(modality_t::video_k)) {
            auto [nvdec, status] = nvdec_session_t::make(nvdec_config_t {config.nvdec_engines});
            if (!status) return expected_t::fail(std::move(status));
            if (nvdec_.push_back(std::move(nvdec)) != status_code_t::success_k)
                return expected_t::fail(status_code_t::out_of_memory_k, "NVDEC session table full");
        }
    }
    auto [mixer, make_mixer_status] = multimodal_batch_mixer_t::make(trainer.domain, trainer.mesh->colocated,
                                                                     trainer.arenas, shape, config.seed,
                                                                     *trainer.streams, trainer.mesh->timeout_seconds);
    if (!make_mixer_status) return expected_t::fail(std::move(make_mixer_status));
    mixer_ = std::move(mixer);
    shape_ = shape;
    st::basic_vector<entry_rows_t> rows;
    for (loader_t const& loader : opened_.loaders) {
        // Fills count the pairs or documents a batch's segments and rows hold, admitted or not.
        entry_rows_t counted {table_of_(loader), segments};
        if (auto const* paired = std::get_if<paired_loader_parquet_t>(&loader))
            counted.batch_pairs = paired->batch_pairs(shape.max_rows_per_gpu, segments, shape.max_columns_per_row);
        if (st::failed(rows.push_back(std::move(counted))))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the row count table");
    }
    auto [sampler, make_sampler_status] = mixture_sampler_t::make(opened_.mixture.datasets, rows, opened_.period);
    if (!make_sampler_status) return expected_t::fail(std::move(make_sampler_status));
    sampler_ = std::move(sampler);
    auto [ahead_sampler, make_ahead_status] = mixture_sampler_t::make(opened_.mixture.datasets, rows, opened_.period);
    if (!make_ahead_status) return expected_t::fail(std::move(make_ahead_status));
    ahead_sampler_ = std::move(ahead_sampler);
    auto [ahead_reader, make_reader_status] = file_reader_ahead_t::make(opened_.readers);
    if (!make_reader_status) return expected_t::fail(std::move(make_reader_status));
    ahead_reader_ = std::move(ahead_reader);
    for (entry_rows_t const& entry : rows)
        if (entry.table)
            if (expected_t reserved = entry.table->reserve(ahead_pick_); !reserved) return reserved;

    if (!config.contrasts()) return {};
    u32_t const edges = config.contrastive.max_edges_per_gpu
                            ? config.contrastive.max_edges_per_gpu
                            : relation_edges_capacity(static_cast<u32_t>(segments), shape.max_clique_segments);
    bool const allocated = allocate_uninitialized(cliques_, {gpus, segments}, pinned_alloc<u32_t> {}) &&
                           allocate_uninitialized(lengths_, {gpus, segments}, pinned_alloc<u32_t> {}) &&
                           allocate_uninitialized(roles_, {gpus, segments}, pinned_alloc<segment_role_t> {}) &&
                           allocate_uninitialized(modalities_, {gpus, segments}, pinned_alloc<modality_t> {}) &&
                           allocate_uninitialized(groups_, {gpus, segments}, pinned_alloc<temperature_group_t> {}) &&
                           !st::failed(clique_groups_.resize(segments));
    if (!allocated) return expected_t::fail(status_code_t::out_of_memory_k, "No room for the relation scratch");
    auto [edge_sets, make_edge_sets_status] = contrastive_edges_pinned_t::make(static_cast<u32_t>(segments), edges);
    if (!make_edge_sets_status) return expected_t::fail(std::move(make_edge_sets_status));
    edges_ = std::move(edge_sets);
    return {};
}

/** The seconds a fill waits before it asks again for rows the storage failed to read; a failure
 *  past the last wait ends the run. */
static constexpr std::time_t read_waits_k[] = {10, 20};

/** Whether @p filled stopped at a read or an open that the storage failed, and at no bug. */
[[nodiscard]] static bool failed_to_read_(expected_t const& filled) noexcept {
    return filled.status_ == status_code_t::io_k;
}

/** Report the read that @p failed and sleep @p seconds before it is asked again. */
static void wait_to_read_again_(expected_t const& failed, std::time_t seconds) noexcept {
    sz::string_t line;
    if (format_into(line, "uform: {}, asked again in {} s", failed.description_.view(), seconds))
        report_line(line.view());
    timespec const wait {.tv_sec = seconds, .tv_nsec = 0};
    nanosleep(&wait, nullptr);
}

/** Report that @p failed stopped the reads ahead of @p step . */
static void report_read_ahead_(expected_t const& failed, data_step_t step) noexcept {
    sz::string_t line;
    if (format_into(line, "uform: nothing read ahead at step {}: {}", step.ordinal, failed.description_.view()))
        report_line(line.view());
}

expected_t dataset_source_t::fill(trainer_t& trainer, data_step_t step, step_report_t&) noexcept {
    std::size_t const gpus = trainer.replicas.size();
    u32_t const first_gpu = trainer.mesh->topology.first_gpu_index();
    // The sampler replays forward only, so a resumed run redraws its oldest fill first.
    for (u32_t batch = opened_.period.steps; batch-- != 0u;)
        for (std::size_t member = 0; member != gpus; ++member) {
            u32_t const gpu_index = first_gpu + static_cast<u32_t>(member);
            data_step_t const drawn_at = opened_.period.drawn_at(gpu_index, step);
            if (opened_.period.batch(gpu_index, step) != batch || fills_[member].holds(drawn_at)) continue;
            expected_t filled = fill_member_(trainer, member, drawn_at);
            // The same key draws the same rows, so a read the storage refused is asked again.
            for (std::time_t const seconds : read_waits_k) {
                if (!failed_to_read_(filled)) break;
                wait_to_read_again_(filled, seconds);
                filled = fill_member_(trainer, member, drawn_at);
            }
            if (!filled) {
                fills_[member].entries.clear(); // some of its batches may be overwritten
                return filled;
            }
            if (trainer.streams->stream(member).follow(load_streams_->stream(member)).failed())
                return expected_t::fail(status_code_t::device_k, "The step cannot follow its fill");
        }
    // A fill reads for itself what was not read ahead of it.
    if (opened_.readers)
        if (expected_t ahead = read_ahead_(trainer, step); !ahead) report_read_ahead_(ahead, step);
    if (opened_.pool) fu_pool_sleep(opened_.pool, 0); // idle until the next refill, whose first dispatch wakes it
    // The report waits for a fill to land, so every GPU's is queued first.
    bool const reports = trainer.config.contrasts() && trainer.mesh->topology.is_lead();
    for (std::size_t member = 0; member != gpus; ++member)
        if (reports && fills_[member].holds(step))
            if (expected_t reported = report_cliques_(trainer, member); !reported) return reported;
    // Every step takes a share of each batch its fill packed; a fill of one batch lands in place.
    expected_t mixed;
    for (std::size_t member = 0; member != gpus && mixed && opened_.period.steps != 1u; ++member) {
        gpu_fill_t& fill = fills_[member];
        u32_t const batch = opened_.period.batch(first_gpu + static_cast<u32_t>(member), step);
        mixed = mix_batches(fill.batches, batch, shape_, fill.drawn_at, trainer.config.seed, fill.routes.span(),
                            fill.clique_cells.span(), fill.clique_first.span(), fill.text_rows.span(),
                            step_batches_[member], trainer.streams->stream(member));
    }
    for (std::size_t member = 0; member != gpus && mixed; ++member)
        mixed = mixer_(member, step, step_batches_.view(), trainer.replicas[member].batch,
                       trainer.streams->stream(member));
    if (!mixed) return mixed;
    // Peers read a GPU's batches in place, so its next refill follows every GPU's mix.
    for (std::size_t member = 0; member != gpus; ++member)
        for (std::size_t peer = 0; peer != gpus; ++peer)
            if (load_streams_->stream(member).follow(trainer.streams->stream(peer)).failed())
                return expected_t::fail(status_code_t::device_k, "The refill cannot follow the mix");
    if (!trainer.config.contrasts()) return {};
    return relate_(trainer);
}

expected_t dataset_source_t::read_ahead_(trainer_t& trainer, data_step_t step) noexcept {
    if (!ahead_reader_.finished()) return {};
    u32_t const first_gpu = trainer.mesh->topology.first_gpu_index();
    st::basic_vector<file_range_t> ranges;
    ahead_step_ = fu::max_of(ahead_step_, step.ordinal + 1u);
    while (ahead_step_ <= step.ordinal + opened_.period.steps) {
        data_step_t const drawn_at {ahead_step_++};
        for (std::size_t member = 0; member != trainer.replicas.size(); ++member) {
            u32_t const gpu_index = first_gpu + static_cast<u32_t>(member);
            if (opened_.period.batch(gpu_index, drawn_at) != 0u) continue;
            if (expected_t appended = append_fill_(trainer.config.seed, drawn_at, gpu_index, ranges); !appended)
                return appended;
        }
    }
    return ahead_reader_.read(std::move(ranges));
}

expected_t dataset_source_t::append_fill_(u64_t seed, data_step_t drawn_at, u32_t gpu_index,
                                          st::basic_vector<file_range_t>& ranges) noexcept {
    st::basic_vector<std::size_t> entries;
    for (u32_t batch = 0; batch != opened_.period.steps; ++batch) {
        auto [entry, status] = ahead_sampler_.draw(seed, drawn_at, gpu_index, batch, nullptr);
        if (!status) return expected_t::fail(std::move(status));
        if (st::failed(entries.push_back(std::move(entry))))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the batch entries");
    }
    std::sort(entries.begin(), entries.end());
    subset_epochs_t const uncapped; // what texts and choices draw under
    for (std::size_t begin = 0, end = 0; begin != entries.size(); begin = end) {
        while (end != entries.size() && entries[end] == entries[begin]) ++end;
        std::size_t const entry = entries[begin];
        row_group_table_t const* const table = table_of_(opened_.loaders[entry]);
        if (!table) continue;
        auto const* const paired = std::get_if<paired_loader_parquet_t>(&opened_.loaders[entry]);
        fill_key_t const key {.seed = loader_seed_(seed, opened_.mixture.datasets[entry]),
                              .step = drawn_at,
                              .pool = gpu_index};
        if (expected_t picked = table->pick(key, (end - begin) * ahead_sampler_.batch_pairs(entry), floor_shards_k,
                                            paired ? ahead_sampler_.subset_epochs(entry) : uncapped, ahead_pick_);
            !picked)
            return picked;
        // Text pairs over a set of tars never open one.
        bool const media = paired && paired->modality() != modality_t::text_k;
        media_place_t const media_place = media ? table->media_place() : media_place_t::column_k;
        if (table->append_ranges(ahead_pick_, media_place, ranges) != status_code_t::success_k)
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the reads ahead");
    }
    return {};
}

expected_t dataset_source_t::fill_member_(trainer_t& trainer, std::size_t member, data_step_t drawn_at) noexcept {
    u32_t const gpu_index = trainer.mesh->topology.first_gpu_index() + static_cast<u32_t>(member);
    gpu_fill_t& fill = fills_[member];
    std::span<multimodal_batch_on_gpu_t> const batches = packed_(member);
    executor_stream_t& stream = load_streams_->stream(member);
    // The zero fills below queue on the member's stream, so its device is current first
    if (status_t const bound = stream.bind(); bound.failed())
        return expected_t::fail(status_code_t::device_k, "Context entry failed");
    expected_t filled;
    for (multimodal_batch_on_gpu_t& batch : batches)
        if (filled) filled = clear_optional_columns(batch, stream);
    if (!filled) return filled;
    // Each batch draws its own entry; batches drawing one entry pack side by side from one read.
    if (st::failed(fill.entries.resize(st::assume_uninitialized, batches.size())))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for the batch entries");
    for (std::size_t batch = 0; batch != batches.size(); ++batch) {
        switch (opened_.entry_draw) {
        case entry_draw_t::by_weight_k: {
            auto [entry, status] = sampler_.draw(trainer.config.seed, drawn_at, gpu_index, static_cast<u32_t>(batch),
                                                 trainer.mesh->topology.is_lead() ? &report_line : nullptr);
            if (!status) return expected_t::fail(std::move(status));
            fill.entries[batch] = entry;
            break;
        }
        case entry_draw_t::by_gpu_k: fill.entries[batch] = gpu_index % opened_.mixture.datasets.size(); break;
        }
    }
    std::sort(fill.entries.begin(), fill.entries.end());
    fill.drawn_at = drawn_at;
    for (std::size_t begin = 0, end = 0; begin != batches.size(); begin = end) {
        while (end != batches.size() && fill.entries[end] == fill.entries[begin]) ++end;
        if (expected_t packed = fill_entry_(trainer, member, fill.entries[begin], drawn_at,
                                            batches.subspan(begin, end - begin));
            !packed)
            return packed;
    }
    return {};
}

expected_t dataset_source_t::fill_entry_(trainer_t& trainer, std::size_t member, std::size_t entry,
                                         data_step_t drawn_at, std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    mixture_entry_t const& dataset = opened_.mixture.datasets[entry];
    expected_t filled = std::visit(
        [&](auto const& columns) noexcept { return fill_columns_(columns, trainer, member, entry, drawn_at, batches); },
        dataset.columns);
    if (!filled)
        return expected_t::fail(
            filled.status_, "{} on GPU {}: {}", dataset.name.view(), trainer.mesh->topology.first_gpu_index() + member,
            (filled.description_.empty() ? sz::string_view_t {to_string(filled.status_)} : filled.description_.view()));
    return {};
}

expected_t dataset_source_t::fill_columns_(text_columns_t const& columns, trainer_t& trainer, std::size_t member,
                                           std::size_t entry, data_step_t drawn_at,
                                           std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    u32_t const gpu_index = trainer.mesh->topology.first_gpu_index() + static_cast<u32_t>(member);
    executor_stream_t& stream = load_streams_->stream(member);
    sz::string_view_t const text = columns.text.view();
    loader_t& loader = opened_.loaders[entry];
    switch (columns.format) {
    case shard_format_t::parquet_k:
        return std::get<tokens_loader_parquet_t>(loader).fill(stream, {text}, gpu_index, drawn_at.ordinal, batches);
    case shard_format_t::jsonl_k:
        return std::get<tokens_loader_jsonl_t>(loader).fill(stream, {text}, gpu_index, drawn_at.ordinal, batches);
    case shard_format_t::csv_k:
        return std::get<tokens_loader_csv_t>(loader).fill(stream, {text}, gpu_index, drawn_at.ordinal, batches);
    case shard_format_t::lines_k: // a headerless one-column table of one document per line, with no tabs
        return std::get<tokens_loader_csv_t>(loader).fill(
            stream, {.column = text, .delimiter = '\t', .header = csv_header_t::positional_k}, gpu_index,
            drawn_at.ordinal, batches);
    case shard_format_t::unknown_k: break;
    }
    return expected_t::fail(status_code_t::invalid_argument_k, "An entry names no known shard format");
}

expected_t dataset_source_t::fill_columns_(choices_columns_t const&, trainer_t& trainer, std::size_t member,
                                           std::size_t entry, data_step_t drawn_at,
                                           std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    u32_t const gpu_index = trainer.mesh->topology.first_gpu_index() + static_cast<u32_t>(member);
    return std::get<choices_loader_parquet_t>(opened_.loaders[entry])
        .fill(load_streams_->stream(member), gpu_index, drawn_at.ordinal, batches);
}

expected_t dataset_source_t::fill_columns_(paired_columns_t const&, trainer_t& trainer, std::size_t member,
                                           std::size_t entry, data_step_t drawn_at,
                                           std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    u32_t const gpu_index = trainer.mesh->topology.first_gpu_index() + static_cast<u32_t>(member);
    fill_key_t key {.seed = loader_seed_(trainer.config.seed, opened_.mixture.datasets[entry]), .step = drawn_at};
    switch (opened_.entry_draw) {
    case entry_draw_t::by_weight_k: key.pool = gpu_index; break;
    case entry_draw_t::by_gpu_k: key.stripe = gpu_index, key.stripes = opened_.period.domain_gpus; break;
    }
    executor_stream_t& stream = load_streams_->stream(member);
    paired_loader_parquet_t& paired = std::get<paired_loader_parquet_t>(opened_.loaders[entry]);
    subset_epochs_t const& epochs = sampler_.subset_epochs(entry);
    switch (paired.modality()) {
    case modality_t::text_k:
    case modality_t::audio_k: return paired.fill(stream, key, epochs, batches);
    case modality_t::image_k: return paired.fill(stream, jpeg_[member], key, epochs, batches);
    case modality_t::video_k: return paired.fill(stream, nvdec_[member], key, epochs, batches);
    }
    return expected_t::fail(status_code_t::invalid_argument_k, "An entry names no known modality");
}

expected_t dataset_source_t::report_cliques_(trainer_t& trainer, std::size_t member) noexcept {
    std::span<multimodal_batch_on_gpu_t const> const batches = packed_(member);
    std::span<std::size_t const> const entries = fills_[member].entries;
    executor_stream_t& stream = load_streams_->stream(member);
    if (status_t const bound = stream.bind(); bound.failed())
        return expected_t::fail(status_code_t::device_k, "Context entry failed");
    std::size_t const segments = batches[0].segment_lengths.extent(0);
    st::basic_vector<u32_t> lengths;
    st::basic_vector<segment_role_t> roles;
    if (st::failed(lengths.resize(st::assume_uninitialized, batches.size() * segments)) ||
        st::failed(roles.resize(st::assume_uninitialized, batches.size() * segments)))
        return expected_t::fail(status_code_t::out_of_memory_k, "No room for the clique counts");
    expected_t copied;
    for (std::size_t batch = 0; batch != batches.size() && copied; ++batch) {
        copied = copy_device_to_host(batches[batch].segment_lengths.view(),
                                     u32r1_span_t {lengths.data() + batch * segments, segments}, stream);
        if (copied)
            copied = copy_device_to_host(batches[batch].segment_role.view(),
                                         nk::tensor_span<segment_role_t, 1> {roles.data() + batch * segments, segments},
                                         stream);
    }
    if (!copied) return copied;
    if (CUresult result = cuStreamSynchronize(native_stream(stream)); result != CUDA_SUCCESS)
        return cuda_failure(result, "clique count readback failed");
    for (std::size_t begin = 0, end = 0; begin != batches.size(); begin = end) {
        std::size_t const entry = entries[begin];
        while (end != batches.size() && entries[end] == entry) ++end;
        if (!std::holds_alternative<paired_columns_t>(opened_.mixture.datasets[entry].columns)) continue;
        std::size_t landed[std::size_t(segment_role_t::negative_target_k) + 1] = {}, cells = 0;
        for (std::size_t segment = begin * segments; segment != end * segments; ++segment) {
            if (lengths[segment] == 0u) continue;
            ++landed[std::size_t(roles[segment])], cells += lengths[segment];
        }
        auto const count = [&](segment_role_t role) noexcept { return landed[std::size_t(role)]; };
        std::size_t const cliques = count(segment_role_t::positive_target_k);
        sz::string_t line;
        if (format_into(line,
                        "uform: {} filled {} batches of GPU {} at step {} with {} cliques: {} positive " //
                        "and {} negative anchors, {} negative targets, {} of {} cells, {} cliques left out",
                        opened_.mixture.datasets[entry].name.view(), end - begin,
                        trainer.mesh->topology.first_gpu_index() + member, fills_[member].drawn_at.ordinal, cliques,
                        count(segment_role_t::positive_anchor_k), count(segment_role_t::negative_anchor_k),
                        count(segment_role_t::negative_target_k), cells, (end - begin) * batches[0].tokens.size(),
                        (end - begin) * sampler_.batch_pairs(entry) - cliques))
            report_line(line.view());
    }
    return {};
}

expected_t dataset_source_t::relate_(trainer_t& trainer) noexcept {
    trainer_config_t const& config = trainer.config;
    std::size_t const gpus = trainer.replicas.size();
    u32_t const segments = config.batch.max_segments_per_gpu;
    std::size_t const world_segments = std::size_t {segments} * trainer.mesh->topology.shape.gpus_per_colocated_domain;
    u32_t const first = trainer.mesh->topology.first_gpu_index();
    if (!opened_.mixture.pairs()) {
        for (std::size_t member = 0; member != gpus; ++member) {
            [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(member)).bind();
            if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "Context entry failed");
            base_replica_t& replica = trainer.replicas[member];
            if (expected_t related = replica.relations.upload_self_edges(
                    segments, replica.batch.segment_lengths.view(), mixer_.world_lengths(member).flatten<1>(),
                    std::size_t {first + member} * segments, config.contrastive.ambient_repulsion_weight,
                    trainer.streams->stream(member));
                !related)
                return related;
        }
        return {};
    }

    for (std::size_t member = 0; member != gpus; ++member) {
        [[maybe_unused]] status_t const gpu_scope = (trainer.streams->stream(member)).bind();
        if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "Context entry failed");
        multimodal_batch_on_gpu_t const& mixed = trainer.replicas[member].batch;
        expected_t copied = copy_device_to_host(mixed.segment_clique.view(), cliques_[member, nk::slice],
                                                trainer.streams->stream(member));
        if (copied)
            copied = copy_device_to_host(mixed.segment_lengths.view(), lengths_[member, nk::slice],
                                         trainer.streams->stream(member));
        if (copied)
            copied = copy_device_to_host(mixed.segment_role.view(), roles_[member, nk::slice],
                                         trainer.streams->stream(member));
        if (copied)
            copied = copy_device_to_host(mixed.segment_modality.view(), modalities_[member, nk::slice],
                                         trainer.streams->stream(member));
        if (!copied) return copied;
    }
    if (expected_t drained = trainer.synchronize(); !drained) return drained;

    for (std::size_t member = 0; member != gpus; ++member) {
        u32_t const vertex_base = (first + static_cast<u32_t>(member)) * segments;
        if (expected_t related = relate_roles(cliques_[member, nk::slice], roles_[member, nk::slice],
                                              lengths_[member, nk::slice], f32r1_view_t {}, vertex_base, edges_);
            !related)
            return related;

        base_replica_t& replica = trainer.replicas[member];
        executor_stream_t& stream = trainer.streams->stream(member);
        [[maybe_unused]] status_t const gpu_scope = (stream).bind();
        if (gpu_scope.failed()) return expected_t::fail(status_code_t::device_k, "Context entry failed");
        expected_t staged = replica.relations.upload(
            edges_.attract(), edges_.repel(), edges_.ignore(),
            {replica.batch.segment_lengths.view(), replica.batch.segment_identity.view(),
             replica.batch.segment_modality.view(), live_end_of(lengths_[member, nk::slice])},
            {mixer_.world_lengths(member).flatten<1>(), mixer_.world_identities(member).flatten<1>(),
             mixer_.world_modalities(member).flatten<1>()},
            world_segments, vertex_base, config.contrastive.ambient_repulsion_weight, stream);
        // Every row takes its clique's positive target's group, so a caption shares its image's.
        std::fill_n(clique_groups_.data(), segments, temperature_group_t {0});
        for (u32_t segment = 0; segment != segments; ++segment)
            if (lengths_[member, segment] != 0u && roles_[member, segment] == segment_role_t::positive_target_k &&
                cliques_[member, segment] < segments)
                clique_groups_[cliques_[member, segment]] = temperature_group_t {
                    config.contrastive.temperature_group_of_modality[std::size_t(modalities_[member, segment])]};
        for (u32_t segment = 0; segment != segments; ++segment)
            groups_[member, segment] = lengths_[member, segment] != 0u && cliques_[member, segment] < segments
                                           ? clique_groups_[cliques_[member, segment]]
                                           : temperature_group_t {0};
        if (staged) staged = copy_host_to_device(groups_[member, nk::slice], replica.temperature_groups.span(), stream);
        if (staged) // the host columns are reused for the next GPU, so their copies land first
            if (CUresult result = cuStreamSynchronize(native_stream(stream)); result != CUDA_SUCCESS)
                staged = cuda_failure(result, "relation staging drain failed (member={})", member);
        if (!staged) return staged;
    }
    return {};
}
