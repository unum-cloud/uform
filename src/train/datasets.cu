/**
 *  @file src/train/datasets.cu
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The mixture reader and the dataset source declared in @c uform/train/datasets.hpp .
 */
#include <cmath> // `std::isfinite`, `std::sqrt` — the caps and the balanced shares
#include <ctime> // `nanosleep` — the wait before a failed read is asked again

#include <algorithm> // `std::upper_bound`, `std::lower_bound`, `std::sort`, `std::fill_n`
#include <limits>    // `std::numeric_limits` — the cap of rows that no footer counts
#include <numeric>   // `std::accumulate`, `std::iota`, `std::partial_sum`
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

/** Read the positive number @p value into @p epochs . */
[[nodiscard]] static expected_t read_epochs_(yyjson_val* value, f64_t& epochs) noexcept {
    if (!yyjson_is_num(value) || !(yyjson_get_num(value) > 0.0))
        return expected_t::fail(status_code_t::invalid_argument_k, "\"epochs\" is not a positive number");
    epochs = yyjson_get_num(value);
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
        else if (name == "epochs") { read = read_epochs_(value, entry.epochs); }
        else if (name == "balance") {
            if (!yyjson_equals_str(value, "square_root"))
                return expected_t::fail(status_code_t::invalid_argument_k, "\"balance\" is not \"square_root\"");
            entry.subset_draw = subset_draw_t::by_square_root_k;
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
    if (paired.positive_anchor.empty() && (!paired.negative_anchor.empty() || !paired.shared.empty()))
        return expected_t::fail(status_code_t::invalid_argument_k,
                                "{} names \"negative_anchor\" or \"shared\" without a \"positive_anchor\"",
                                entry.name.view());
    if (!choices.state.empty() && entry.subset_draw != subset_draw_t::by_rows_k)
        return expected_t::fail(status_code_t::invalid_argument_k, "{} names \"balance\" beside \"choices\"",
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
        yyjson_val* const epochs = yyjson_obj_get(root, "epochs");
        if (epochs)
            if (expected_t read = read_epochs_(epochs, mixture.epochs); !read) return read;
        if (yyjson_obj_size(root) != (epochs ? 3u : 2u))
            return expected_t::fail(status_code_t::invalid_argument_k,
                                    "Keys beside \"mixture\", \"epochs\" and \"datasets\"");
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
    if (!parsed) return result_t::fail(status_code_t::invalid_argument_k, "{}: {}", path, to_string(parsed));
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

/**
 *  @brief Split @p total by @p weights , no share past its cap; what one cannot take goes to the
 *      others by their weights, and a total past all the caps fills them.
 *
 *  Shares reach their caps in the order of cap over weight, so one pass in that order settles each:
 *  behind the last capped one, the total left over the weight left stays the same.
 */
[[nodiscard]] static status_code_t split_by_weight_under_caps(f64_t total, std::span<f64_t const> weights,
                                                              std::span<f64_t const> caps,
                                                              std::span<f64_t> shares) noexcept {
    st::basic_vector<std::size_t> order;
    if (st::failed(order.resize(weights.size()))) return status_code_t::out_of_memory_k;
    std::iota(order.begin(), order.end(), std::size_t {0});
    std::sort(order.begin(), order.end(), [&](std::size_t first, std::size_t second) noexcept {
        return caps[first] / weights[first] < caps[second] / weights[second];
    });
    // The weight left at each entry adds up from the last, as taking a large one away from the sum
    // would lose the small ones after it.
    f64_t left = 0.0;
    for (std::size_t position = order.size(); position-- != 0;) {
        left += weights[order[position]];
        shares[order[position]] = left;
    }
    for (std::size_t const index : order) {
        shares[index] = fu::min_of(caps[index], total * (weights[index] / shares[index]));
        total -= shares[index];
    }
    return status_code_t::success_k;
}

expected<mixture_sampler_t> mixture_sampler_t::make(std::span<mixture_entry_t const> entries,
                                                    std::span<entry_rows_t const> rows, fill_period_t period) noexcept {
    using result_t = expected<mixture_sampler_t>;
    mixture_sampler_t sampler;
    sampler.entries_ = entries;
    sampler.period_ = period;
    std::size_t const count = entries.size();
    if (st::failed(sampler.by_modality_.resize(count)) || st::failed(sampler.weights_.resize(count)) ||
        st::failed(sampler.caps_.resize(count)) || st::failed(sampler.pairs_.resize(count)) ||
        st::failed(sampler.batch_prefix_.resize(count + 1)))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the sampler table");
    for (std::size_t entry = 0; entry != count; ++entry) {
        mixture_entry_t const& dataset = entries[entry];
        entry_rows_t counted = rows[entry];
        counted.batch_pairs = fu::max_of<std::size_t>(counted.batch_pairs, 1u);
        if (counted.table && counted.table->rows() == 0) counted.table = nullptr;
        if ((dataset.epochs != 0.0 || dataset.subset_draw != subset_draw_t::by_rows_k) && !counted.table)
            return result_t::fail(status_code_t::invalid_argument_k,
                                  "{} caps its epochs or balances its subsets, but only Parquet footers count rows",
                                  dataset.name.view());
        subset_weights_t weights;
        if (counted.table) {
            auto [made, status] = subset_weights_t::make(*counted.table, dataset.subset_draw);
            if (!status) return result_t::fail(std::move(status));
            weights = std::move(made);
        }
        if (st::failed(sampler.rows_.push_back(std::move(counted))) ||
            st::failed(sampler.subset_weights_.push_back(std::move(weights))))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the sampler table");
    }
    std::iota(sampler.by_modality_.begin(), sampler.by_modality_.end(), std::size_t {0});
    std::stable_sort(sampler.by_modality_.begin(), sampler.by_modality_.end(),
                     [&](std::size_t first, std::size_t second) noexcept {
                         return entries[first].modality < entries[second].modality;
                     });
    for (std::size_t position = 0; position != count; ++position) {
        mixture_entry_t const& dataset = entries[sampler.by_modality_[position]];
        sampler.weights_[position] = dataset.weight;
        if (position != 0 && dataset.modality == entries[sampler.by_modality_[position - 1]].modality) continue;
        if (st::failed(sampler.modality_starts_.push_back(std::size_t {position})))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the sampler table");
    }
    if (st::failed(sampler.modality_starts_.push_back(std::size_t {count})))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the sampler table");
    return result_t {std::move(sampler)};
}

/** A level of the pairs, and by how much the batches they fill grow faster from there on. */
struct rate_change_t_ {
    f64_t level = 0.0;
    f64_t rate = 0.0;
};

/** An entry's pairs per unit of weight at its cap, and its weight in pairs and in batches. */
struct capped_entry_t_ {
    f64_t level = 0.0;
    f64_t weight = 0.0;
    f64_t batches = 0.0;
};

expected_t mixture_sampler_t::fill_batches_(f64_t batches) noexcept {
    // Every modality takes its weight times one level, up to its cap. The batches grow with the
    // level at a rate that changes only where an entry reaches its cap, so one walk over the
    // changes finds the level that fills them.
    auto const no_room = [] { return expected_t::fail(status_code_t::out_of_memory_k, "No room for the caps"); };
    st::basic_vector<rate_change_t_> changes;
    st::basic_vector<capped_entry_t_> capped;
    for (std::size_t modality = 0; modality + 1 != modality_starts_.size(); ++modality) {
        capped.clear();
        for (std::size_t position = modality_starts_[modality]; position != modality_starts_[modality + 1]; ++position)
            if (st::failed(capped.push_back(capped_entry_t_ {
                    .level = caps_[position] / weights_[position],
                    .weight = weights_[position],
                    .batches = weights_[position] / static_cast<f64_t>(batch_pairs(by_modality_[position]))})))
                return no_room();
        std::sort(capped.begin(), capped.end(),
                  [](capped_entry_t_ const& first, capped_entry_t_ const& second) noexcept {
                      return first.level < second.level;
                  });
        for (std::size_t entry = capped.size() - 1; entry-- != 0;) {
            capped[entry].weight += capped[entry + 1].weight;
            capped[entry].batches += capped[entry + 1].batches;
        }
        f64_t level = 0.0, rate = 0.0, reached = 0.0;
        for (capped_entry_t_ const& entry : capped) {
            f64_t const next = capped.front().weight * entry.batches / entry.weight;
            if (st::failed(changes.push_back(rate_change_t_ {level, next - rate}))) return no_room();
            level += (entry.level - reached) * entry.weight / capped.front().weight;
            rate = next;
            reached = entry.level;
            if (!std::isfinite(level)) break;
        }
        if (std::isfinite(level) && st::failed(changes.push_back(rate_change_t_ {level, -rate}))) return no_room();
    }
    std::sort(changes.begin(), changes.end(), [](rate_change_t_ const& first, rate_change_t_ const& second) noexcept {
        return first.level < second.level;
    });
    f64_t level = 0.0, rate = 0.0, filled = 0.0;
    for (rate_change_t_ const& change : changes) {
        f64_t const grown = filled + (change.level - level) * rate;
        if (grown >= batches) break;
        filled = grown;
        level = change.level;
        rate += change.rate;
    }
    if (rate > 0.0) level += (batches - filled) / rate;
    for (std::size_t modality = 0; modality + 1 != modality_starts_.size(); ++modality) {
        std::size_t const first = modality_starts_[modality], count = modality_starts_[modality + 1] - first;
        std::span<f64_t const> const weights = std::span {weights_}.subspan(first, count);
        if (split_by_weight_under_caps(level * std::accumulate(weights.begin(), weights.end(), 0.0), weights,
                                       std::span {caps_}.subspan(first, count),
                                       std::span {pairs_}.subspan(first, count)) != status_code_t::success_k)
            return no_room();
    }
    return {};
}

/** Whether @p first comes before @p second by dataset and then by subset. */
[[nodiscard]] static bool precedes_(subset_draws_t const& first, subset_draws_t const& second) noexcept {
    int const datasets = std::string_view {first.dataset.view()}.compare(std::string_view {second.dataset.view()});
    if (datasets != 0) return datasets < 0;
    return std::string_view {first.subset.view()} < std::string_view {second.subset.view()};
}

expected_t mixture_sampler_t::plan(draw_plan_t& draws, u32_t first_step, u32_t planned_steps, u32_t batches_per_step,
                                   f64_t epochs) noexcept {
    if (planned_steps <= first_step)
        return expected_t::fail(status_code_t::invalid_argument_k, "No step to plan from {} up to {}", first_step,
                                planned_steps);
    auto const no_room = [] { return expected_t::fail(status_code_t::out_of_memory_k, "No room for the plan"); };
    std::size_t const count = entries_.size();
    draw_plan_t planned;
    planned.first_step = first_step;
    std::sort(draws.subsets.begin(), draws.subsets.end(), precedes_);

    // Every subset's room under its cap, in pairs.
    st::basic_vector<f64_t> subset_caps, subset_pairs, subset_roots;
    for (std::size_t position = 0; position != count; ++position) {
        std::size_t const entry = by_modality_[position];
        entry_rows_t const& rows = rows_[entry];
        caps_[position] = rows.table ? 0.0 : std::numeric_limits<f64_t>::infinity();
        if (!rows.table) continue;
        f64_t const cap = entries_[entry].epochs != 0.0 ? entries_[entry].epochs : epochs;
        subset_weights_t const& subsets = subset_weights_[entry];
        for (std::size_t subset = 0; subset != subsets.size(); ++subset) {
            subset_draws_t drawn;
            if (sz::failed(drawn.dataset.assign(entries_[entry].name.view())) ||
                sz::failed(drawn.subset.assign(subsets.name(*rows.table, subset))))
                return no_room();
            // A checkpoint writes the showings in lines whose fields tabs keep apart.
            if (std::string_view {drawn.dataset.view()}.find_first_of("\t\n") != std::string_view::npos ||
                std::string_view {drawn.subset.view()}.find_first_of("\t\n") != std::string_view::npos)
                return expected_t::fail(status_code_t::invalid_argument_k,
                                        "A tab or a newline is in the name of dataset \"{}\" or its subset \"{}\"",
                                        drawn.dataset.view(), drawn.subset.view());
            auto const saved = std::lower_bound(draws.subsets.begin(), draws.subsets.end(), drawn, precedes_);
            if (saved != draws.subsets.end() && !precedes_(drawn, *saved)) drawn.shown = saved->shown;
            f64_t const subset_rows = static_cast<f64_t>(subsets.rows(subset));
            f64_t const room = fu::max_of(cap * subset_rows - drawn.shown, 0.0) / rows.shown_share;
            caps_[position] += room;
            if (st::failed(subset_caps.push_back(f64_t {room})) || st::failed(subset_pairs.push_back(0.0)) ||
                st::failed(subset_roots.push_back(std::sqrt(subset_rows))) ||
                st::failed(planned.subsets.push_back(std::move(drawn))))
                return no_room();
        }
    }

    // Every GPU draws its batches at every step, so data for fewer end the run before its time.
    f64_t const batches = static_cast<f64_t>(period_.domain_gpus) * batches_per_step;
    f64_t supplied = 0.0;
    for (std::size_t position = 0; position != count; ++position)
        supplied += caps_[position] / static_cast<f64_t>(batch_pairs(by_modality_[position]));
    u32_t steps = planned_steps - first_step;
    if (supplied < batches * steps) {
        steps = static_cast<u32_t>(supplied / batches);
        planned.last_step = first_step + steps;
    }
    if (planned.last_step == first_step)
        return expected_t::fail(status_code_t::invalid_argument_k, "Every dataset is at its cap by step {}",
                                first_step);
    for (f64_t& cap : caps_) cap /= steps;
    for (f64_t& cap : subset_caps) cap /= steps;
    if (expected_t filled = fill_batches_(batches); !filled) return filled;

    for (std::size_t position = 0, first = 0; position != count; ++position) {
        std::size_t const entry = by_modality_[position];
        entry_rows_t const& rows = rows_[entry];
        if (!rows.table) continue;
        std::size_t const subsets = subset_weights_[entry].size();
        std::span<f64_t> const pairs = std::span {subset_pairs}.subspan(first, subsets);
        if (split_by_weight_under_caps(pairs_[position], std::span {subset_roots}.subspan(first, subsets),
                                       std::span {subset_caps}.subspan(first, subsets),
                                       pairs) != status_code_t::success_k)
            return no_room();
        subset_weights_[entry].weigh(pairs);
        for (std::size_t subset = 0; subset != subsets; ++subset)
            planned.subsets[first + subset].rate = pairs[subset] * rows.shown_share;
        first += subsets;
    }
    // A search needs the entries in the mixture's order.
    for (std::size_t position = 0; position != count; ++position)
        batch_prefix_[by_modality_[position] + 1] = pairs_[position] /
                                                    static_cast<f64_t>(batch_pairs(by_modality_[position]));
    std::partial_sum(batch_prefix_.begin(), batch_prefix_.end(), batch_prefix_.begin());

    // A dataset may leave the mixture and come back, so its showings stay.
    std::size_t const read = planned.subsets.size();
    std::sort(planned.subsets.begin(), planned.subsets.end(), precedes_);
    for (subset_draws_t& saved : draws.subsets) {
        std::span<subset_draws_t const> const now = std::span {planned.subsets}.first(read);
        if (std::binary_search(now.begin(), now.end(), saved, precedes_)) continue;
        saved.rate = 0.0;
        if (st::failed(planned.subsets.push_back(std::move(saved)))) return no_room();
    }
    draws = std::move(planned);
    return {};
}

std::size_t mixture_sampler_t::draw(u64_t seed, data_step_t step, u32_t gpu_index, u32_t batch) const noexcept {
    constexpr splitmix64_hash_t hash {};
    f64_t const point = static_cast<f64_t>(hash(seed, step.ordinal, gpu_index, batch) >> 11) * 0x1.0p-53 *
                        batch_prefix_.back();
    return fu::min_of<std::size_t>(
        std::upper_bound(batch_prefix_.begin(), batch_prefix_.end(), point) - batch_prefix_.begin() - 1,
        entries_.size() - 1);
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
        if (!status) return result_t::fail(status.status_, "{}: {}", entry.name.view(), to_string(status));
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
    // pair with its roles' texts, and a media pair as many to a row as their own sizes allow.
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
[[nodiscard]] static expected<gpu_fill_t> make_fill_(cuda_arena_t& arena, multimodal_batch_shape_t const& shape,
                                                     std::size_t steps) noexcept {
    using result_t = expected<gpu_fill_t>;
    gpu_fill_t fill;
    if (steps == 1) return result_t {std::move(fill)};
    for (std::size_t made = 0; made != steps; ++made) {
        auto [batch, status] = multimodal_batch_on_gpu_t::make(cuda_arena_allocator_t {arena}, shape);
        if (!status) return result_t::fail(std::move(status));
        if (st::failed(fill.batches.push_back(std::move(batch))))
            return result_t::fail(status_code_t::out_of_memory_k, "No room for the batch table");
    }
    cuda_arena_allocator<u32_t> const allocator {arena};
    std::size_t const cliques = shape.max_cliques_per_gpu != 0u ? shape.max_cliques_per_gpu : 1u;
    std::size_t const segments = shape.max_segments_per_gpu, rows = shape.max_rows_per_gpu;
    if (!allocate_uninitialized(fill.routes, {segments}, allocator) ||
        !allocate_uninitialized(fill.clique_cells, {steps, cliques}, allocator) ||
        !allocate_uninitialized(fill.clique_first, {steps, cliques}, allocator) ||
        !allocate_uninitialized(fill.row_scratch, {std::size_t {3}, rows + 1u}, allocator))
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
            cuda_arena_allocator_t {trainer.arenas[member]}, shape);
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
            auto [nvdec, status] = nvdec_session_t::make();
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
        if (auto const* paired = std::get_if<paired_loader_parquet_t>(&loader)) {
            counted.batch_pairs = paired->batch_pairs(shape.max_rows_per_gpu, segments, shape.max_columns_per_row);
            counted.shown_share = paired->shown_share();
        }
        if (st::failed(rows.push_back(std::move(counted))))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the row count table");
    }
    auto [sampler, make_sampler_status] = mixture_sampler_t::make(opened_.mixture.datasets, rows, opened_.period);
    if (!make_sampler_status) return expected_t::fail(std::move(make_sampler_status));
    sampler_ = std::move(sampler);
    auto [ahead_reader, make_reader_status] = file_reader_ahead_t::make(opened_.readers);
    if (!make_reader_status) return expected_t::fail(std::move(make_reader_status));
    ahead_reader_ = std::move(ahead_reader);
    for (entry_rows_t const& entry : rows)
        if (entry.table)
            if (expected_t reserved = entry.table->reserve(ahead_pick_); !reserved) return reserved;

    if (!config.contrasts()) return {};
    std::size_t const world_gpus = trainer.mesh->topology.shape.gpus_per_colocated_domain;
    u32_t const capacity = config.max_step_segments_per_gpu();
    for (std::size_t member = 0; member != gpus && opened_.mixture.pairs(); ++member) {
        cuda_arena_t& arena = trainer.arenas[member];
        nk::tensor<segment_identity_t, cuda_arena_allocator<segment_identity_t>, 2> identities;
        nk::tensor<modality_t, cuda_arena_allocator<modality_t>, 2> modalities;
        if (!allocate_uninitialized(identities, {world_gpus, capacity},
                                    cuda_arena_allocator<segment_identity_t> {arena}) ||
            !allocate_uninitialized(modalities, {world_gpus, capacity}, cuda_arena_allocator<modality_t> {arena}) ||
            world_identities_.push_back(std::move(identities)) != status_code_t::success_k ||
            world_modalities_.push_back(std::move(modalities)) != status_code_t::success_k)
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the segments of the world");
    }
    u32_t const edges = config.contrastive.max_edges_per_gpu
                            ? config.contrastive.max_edges_per_gpu
                            : relation_edges_capacity(capacity, shape.max_clique_segments);
    bool const allocated =
        allocate_uninitialized(cliques_, {gpus, capacity}, cuda_pinned_allocator<u32_t> {}) &&
        allocate_uninitialized(lengths_, {world_gpus, capacity}, cuda_pinned_allocator<u32_t> {}) &&
        allocate_uninitialized(roles_, {gpus, capacity}, cuda_pinned_allocator<segment_role_t> {}) &&
        allocate_uninitialized(modalities_, {gpus, capacity}, cuda_pinned_allocator<modality_t> {}) &&
        allocate_uninitialized(groups_, {gpus, capacity}, cuda_pinned_allocator<temperature_group_t> {}) &&
        !st::failed(clique_groups_.resize(capacity));
    if (!allocated) return expected_t::fail(status_code_t::out_of_memory_k, "No room for the relation scratch");
    auto [edge_sets, make_edge_sets_status] = contrastive_edges_pinned_t::make(capacity, edges);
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
    if (format_into(line, "uform: {}, asked again in {} s", to_string(failed), seconds)) report_line(line.view());
    timespec const wait {.tv_sec = seconds, .tv_nsec = 0};
    nanosleep(&wait, nullptr);
}

/** Report that @p failed stopped the reads ahead of @p step . */
static void report_read_ahead_(expected_t const& failed, data_step_t step) noexcept {
    sz::string_t line;
    if (format_into(line, "uform: nothing read ahead at step {}: {}", step.ordinal, to_string(failed)))
        report_line(line.view());
}

expected<u32_t> dataset_source_t::fill(trainer_t& trainer, data_step_t step, u32_t first_segment,
                                       step_report_t&) noexcept {
    using result_t = expected<u32_t>;
    std::size_t const gpus = trainer.replicas.size();
    u32_t const first_gpu = trainer.mesh->topology.first_gpu_index();
    // Readers that are done sleep now, or they would spin beside the decode threads.
    [[maybe_unused]] bool const idle = ahead_reader_.finished();
    for (std::size_t member = 0; member != gpus; ++member) {
        u32_t const gpu_index = first_gpu + static_cast<u32_t>(member);
        data_step_t const drawn_at = opened_.period.drawn_at(gpu_index, step);
        if (fills_[member].holds(drawn_at)) continue;
        expected_t filled = fill_member_(trainer, member, drawn_at);
        // The same key draws the same rows, so a read the storage refused is asked again.
        for (std::time_t const seconds : read_waits_k) {
            if (!failed_to_read_(filled)) break;
            wait_to_read_again_(filled, seconds);
            filled = fill_member_(trainer, member, drawn_at);
        }
        if (!filled) {
            fills_[member].entries.clear(); // some of its batches may be overwritten
            return result_t::fail(std::move(filled));
        }
        if (trainer.streams->stream(member).follow(load_streams_->stream(member)).failed())
            return result_t::fail(status_code_t::device_k, "The step cannot follow its fill");
    }
    // A fill reads for itself what was not read ahead of it.
    if (opened_.readers)
        if (expected_t ahead = read_ahead_(trainer, step); !ahead) report_read_ahead_(ahead, step);
    if (opened_.pool) fu_pool_sleep(opened_.pool, 0); // idle until the next refill, whose first dispatch wakes it
    // The report waits for a fill to land, so every GPU's is queued first.
    bool const reports = trainer.config.contrasts() && trainer.mesh->topology.is_lead();
    for (std::size_t member = 0; member != gpus; ++member)
        if (reports && fills_[member].holds(step))
            if (expected_t reported = report_cliques_(trainer, member); !reported)
                return result_t::fail(std::move(reported));
    // Every step takes a share of each batch its fill packed; a fill of one batch lands in place.
    expected_t mixed;
    for (std::size_t member = 0; member != gpus && mixed && opened_.period.steps != 1u; ++member) {
        gpu_fill_t& fill = fills_[member];
        u32_t const batch = opened_.period.batch(first_gpu + static_cast<u32_t>(member), step);
        mixed = mix_batches(fill.batches, batch, shape_, fill.drawn_at, trainer.config.seed, fill.routes.span(),
                            fill.clique_cells.span(), fill.clique_first.span(), fill.row_scratch.span(),
                            step_batches_[member], trainer.streams->stream(member));
    }
    for (std::size_t member = 0; member != gpus && mixed; ++member)
        mixed = mixer_(member, step, step_batches_.view(), trainer.replicas[member].batch,
                       trainer.streams->stream(member));
    if (!mixed) return result_t::fail(std::move(mixed));
    // Peers read a GPU's batches in place, so its next refill follows every GPU's mix.
    for (std::size_t member = 0; member != gpus; ++member)
        for (std::size_t peer = 0; peer != gpus; ++peer)
            if (load_streams_->stream(member).follow(trainer.streams->stream(peer)).failed())
                return result_t::fail(status_code_t::device_k, "The refill cannot follow the mix");
    return trainer.config.contrasts() ? land_segments_(trainer, first_segment) : result_t {first_segment};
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
        if (st::failed(entries.push_back(sampler_.draw(seed, drawn_at, gpu_index, batch))))
            return expected_t::fail(status_code_t::out_of_memory_k, "No room for the batch entries");
    }
    std::sort(entries.begin(), entries.end());
    for (std::size_t begin = 0, end = 0; begin != entries.size(); begin = end) {
        while (end != entries.size() && entries[end] == entries[begin]) ++end;
        std::size_t const entry = entries[begin];
        row_group_table_t const* const table = table_of_(opened_.loaders[entry]);
        if (!table) continue;
        auto const* const paired = std::get_if<paired_loader_parquet_t>(&opened_.loaders[entry]);
        fill_key_t const key {.seed = loader_seed_(seed, opened_.mixture.datasets[entry]),
                              .step = drawn_at,
                              .pool = gpu_index};
        if (expected_t picked = table->pick(key, (end - begin) * sampler_.batch_pairs(entry), floor_shards_k,
                                            sampler_.subset_weights(entry), ahead_pick_);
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
        case entry_draw_t::by_weight_k:
            fill.entries[batch] = sampler_.draw(trainer.config.seed, drawn_at, gpu_index, static_cast<u32_t>(batch));
            break;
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
        return expected_t::fail(filled.status_, "{} on GPU {}: {}", dataset.name.view(),
                                trainer.mesh->topology.first_gpu_index() + member, to_string(filled));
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
        return std::get<tokens_loader_parquet_t>(loader).fill(stream, {text}, gpu_index, drawn_at.ordinal,
                                                              sampler_.subset_weights(entry), batches);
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
    subset_weights_t const& weights = sampler_.subset_weights(entry);
    switch (paired.modality()) {
    case modality_t::text_k:
    case modality_t::audio_k: return paired.fill(stream, key, weights, batches);
    case modality_t::image_k: return paired.fill(stream, jpeg_[member], key, weights, batches);
    case modality_t::video_k: return paired.fill(stream, nvdec_[member], key, weights, batches);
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

expected<u32_t> dataset_source_t::land_segments_(trainer_t& trainer, u32_t first_segment) noexcept {
    using result_t = expected<u32_t>;
    std::size_t const world_gpus = lengths_.extent(0), capacity = lengths_.extent(1);
    u32_t const segments = trainer.config.batch.max_segments_per_gpu;
    auto const landed = nk::range(first_segment, first_segment + segments);
    bool const pairs = opened_.mixture.pairs();
    // The rest of the axis stays PAD until a later batch lands there.
    if (first_segment == 0u) std::fill_n(lengths_.data(), lengths_.numel(), 0u);
    for (std::size_t member = 0; member != trainer.replicas.size(); ++member) {
        base_replica_t& replica = trainer.replicas[member];
        executor_stream_t& stream = trainer.streams->stream(member);
        if (stream.bind().failed()) return result_t::fail(status_code_t::device_k, "Context entry failed");
        u32r2_view_t const mixed_lengths = mixer_.world_lengths(member);
        nk::tensor_view<segment_identity_t, 2> const mixed_identities = mixer_.world_identities(member);
        nk::tensor_view<modality_t, 2> const mixed_modalities = mixer_.world_modalities(member);
        u32r2_span_t const world_lengths {replica.to_vertex_lengths.data(), world_gpus, capacity};
        expected_t copied;
        if (first_segment == 0u) copied = zero_async(replica.to_vertex_lengths.span(), stream);
        for (std::size_t gpu = 0; copied && gpu != world_gpus; ++gpu) {
            copied = copy_device_to_device(mixed_lengths[gpu, nk::slice], world_lengths[gpu, landed, nk::slice],
                                           stream);
            if (copied && member == 0) // every GPU derives the same world
                copied = copy_device_to_host(mixed_lengths[gpu, nk::slice], lengths_[gpu, landed, nk::slice], stream);
            if (copied && pairs)
                copied = copy_device_to_device(mixed_identities[gpu, nk::slice],
                                               world_identities_[member][gpu, landed, nk::slice], stream);
            if (copied && pairs)
                copied = copy_device_to_device(mixed_modalities[gpu, nk::slice],
                                               world_modalities_[member][gpu, landed, nk::slice], stream);
        }
        multimodal_batch_on_gpu_t const& mixed = replica.batch;
        if (copied && pairs)
            copied = copy_device_to_host(mixed.segment_clique.view(), cliques_[member, landed, nk::slice], stream);
        if (copied && pairs)
            copied = copy_device_to_host(mixed.segment_role.view(), roles_[member, landed, nk::slice], stream);
        if (copied && pairs)
            copied = copy_device_to_host(mixed.segment_modality.view(), modalities_[member, landed, nk::slice], stream);
        if (!copied) return result_t::fail(std::move(copied));
    }
    if (expected_t drained = trainer.synchronize(); !drained) return result_t::fail(std::move(drained));
    // A batch numbers its cliques from zero, below its segments, so they move past earlier ones.
    for (std::size_t member = 0; member != trainer.replicas.size() && pairs; ++member)
        for (std::size_t segment = first_segment; segment != first_segment + segments; ++segment)
            if (cliques_[member, segment] < segments) cliques_[member, segment] += first_segment;
    u32_t filled = 0;
    for (std::size_t gpu = 0; gpu != world_gpus; ++gpu)
        filled = fu::max_of(filled, live_end_of(lengths_[gpu, landed, nk::slice]));
    return result_t {first_segment + filled};
}

expected_t dataset_source_t::relate(trainer_t& trainer, u32_t segments) noexcept {
    trainer_config_t const& config = trainer.config;
    std::size_t const world_gpus = lengths_.extent(0);
    u32_t const capacity = config.max_step_segments_per_gpu(), first = trainer.mesh->topology.first_gpu_index();
    for (std::size_t member = 0; member != trainer.replicas.size(); ++member) {
        base_replica_t& replica = trainer.replicas[member];
        executor_stream_t& stream = trainer.streams->stream(member);
        if (stream.bind().failed()) return expected_t::fail(status_code_t::device_k, "Context entry failed");
        std::size_t const gpu = first + member;
        u32_t const vertex_base = static_cast<u32_t>(gpu) * capacity;
        u32r1_view_t const lengths = lengths_[gpu, nk::slice];
        u32r2_view_t const world_lengths {replica.to_vertex_lengths.data(), world_gpus, capacity};
        contrastive_vertices_view_t from_vertices {.effective_length = world_lengths[gpu, nk::slice],
                                                   .live_end = live_end_of(lengths)};
        contrastive_vertices_view_t to_vertices {.effective_length = world_lengths.flatten<1>(), .live_end = segments};
        if (!opened_.mixture.pairs()) {
            if (expected_t related = replica.relations.upload_self_edges(
                    capacity, from_vertices, to_vertices, vertex_base, config.contrastive.ambient_repulsion_weight,
                    stream);
                !related)
                return related;
            continue;
        }
        from_vertices.identity = world_identities_[member][gpu, nk::slice];
        from_vertices.modality = world_modalities_[member][gpu, nk::slice];
        to_vertices.identity = world_identities_[member].view().flatten<1>();
        to_vertices.modality = world_modalities_[member].view().flatten<1>();
        expected_t staged = relate_roles(cliques_[member, nk::slice], roles_[member, nk::slice], lengths,
                                         f32r1_view_t {}, vertex_base, edges_);
        if (staged)
            staged = replica.relations.upload(edges_.attract(), edges_.repel(), edges_.ignore(), from_vertices,
                                              to_vertices, world_gpus * capacity, vertex_base,
                                              config.contrastive.ambient_repulsion_weight, stream);
        // Every row takes its clique's positive target's group, so a caption shares its image's.
        std::fill_n(clique_groups_.data(), capacity, temperature_group_t {0});
        for (u32_t segment = 0; segment != segments; ++segment)
            if (lengths[segment] != 0u && roles_[member, segment] == segment_role_t::positive_target_k &&
                cliques_[member, segment] < capacity)
                clique_groups_[cliques_[member, segment]] = temperature_group_t {
                    config.contrastive.temperature_group_of_modality[std::size_t(modalities_[member, segment])]};
        for (u32_t segment = 0; segment != capacity; ++segment)
            groups_[member, segment] = lengths[segment] != 0u && cliques_[member, segment] < capacity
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
