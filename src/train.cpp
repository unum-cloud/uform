/**
 *  @file src/train.cpp
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The verbs of @c train.h over @c train::mesh_t and @c train::trainer_t : the mesh
 *      bootstrap, a trainer's construction from the C structs, its steps over caller items,
 *      and its checkpoints.
 *
 *  A mesh is made once per process over a VRAM executor, whose devices are its members, and
 *  used by every trainer made over the same executor; a trainer without one makes a one-process
 *  mesh of its own. Every option is explicit: the library never reads the environment.
 */

#include <cuda.h>      // `CUDA_SUCCESS`
#include <cuda_fp16.h> // `__float2half` - embeddings landing as Float16

#include <stringzilla/find.hpp> // `sz::contains`

#include "uform/train/trainer.hpp"

#include "lib.hpp"
#include "train/numerics.hpp" // `gpu_numerics_of`
#include "train_defaults.hpp" // `uform_masking_defaults` & kin

using namespace unum::uform::utilities;

using namespace unum::uform;
namespace ut = unum::uform::train;

using encoder::modality_t;

/** What @c uform_mesh_t owns: the bootstrapped mesh over its executor's devices. */
struct uform_mesh_handle_t {
    uform_executor_t executor = nullptr;

    /** Counts the calls naming the mesh, which its close and free wait out; closed by
     *  @c uform_mesh_close , after which they refuse. */
    fu::lifetime_t lifetime;

    /** Placed with the handle and never moved, as the trainers over it address it. */
    ut::mesh_t engine;
};

/** What an open trainer holds, released at once by its close: the items source, the run it feeds,
 *  and the host columns a step converts into; it runs over a mesh, the caller's or a one-process
 *  mesh of its own, whose executor the trainer runs on. */
struct trainer_contents_t {

    /** A one-process mesh of the trainer's own when the caller named none, declared first so it
     *  dies after the run and the items over it. */
    allocated_pointer<uform_mesh_handle_t, st::default_allocator_t> owned_mesh;

    uform_mesh_t mesh = nullptr;

    /** Declared before the run, which detaches it as it goes. */
    ut::items_source_t items;
    ut::trainer_t run;

    /** One step's modalities and sides in the engine's spelling, and its embeddings before they
     *  land in the arena. */
    st::basic_vector<modality_t> modalities;
    st::basic_vector<encoder::late_interaction_side_t> sides;
    st::basic_vector<b8_t> embeddings;
};

/** The C status a training failure crosses into: an objective or a modality the run left
 *  out is unsupported. */
[[nodiscard]] static uform_status_t train_status_of(expected_t const& failure) noexcept {
    return status_of(failure.status_);
}

/** Whether @p executor drives NVIDIA GPUs, the only residency training runs on. */
[[nodiscard]] static bool drives_vram(uform_executor_t executor) noexcept {
    return executor && std::holds_alternative<cuda_executor_t>(executor->device);
}

/** The CUDA ordinals of a VRAM @p executor 's devices, the members of its mesh. */
[[nodiscard]] static bool devices_of(uform_executor_t executor, st::basic_vector<i32_t>& devices) noexcept {
    cuda_executor_t const& gpus = std::get<cuda_executor_t>(executor->device);
    for (std::size_t index = 0; index != gpus.size(); ++index)
        if (st::failed(devices.push_back(static_cast<i32_t>(gpus.stream(index).ordinal)))) return false;
    return true;
}

/** The NumKong capabilities every GPU of a VRAM @p executor dispatches with, after its pin. */
[[nodiscard]] static nk_capability_t capabilities_of(uform_executor_t executor) noexcept {
    return numkong_capabilities_of(executor->gpu_class);
}

/** The static messages one verb's engine failures hold, one per engine status, since the engine's
 *  own formatted description cannot outlive the call. */
struct failure_messages_t {
    char const* other;
    char const* out_of_memory;
    char const* invalid;
    char const* unsupported;
    char const* device;
    char const* io;
};

static constexpr failure_messages_t bootstrap_failures_k {
    "The mesh bootstrap failed",
    "Host memory ran out during the mesh bootstrap",
    "The mesh options are invalid: an index past the count, or peers without a directory and a job",
    "The processes disagree on the mesh's shape or GPU class",
    "A GPU of the mesh could not be probed or pinned",
    "The exchange directory could not be written, or a peer never arrived",
};

/** The engine's note on @p failure , else the message of @p messages naming its status. */
[[nodiscard]] static char const* message_of(expected_t const& failure, failure_messages_t const& messages) noexcept {
    if (failure.status_.note) return failure.status_.note;
    switch (failure.status_.code) {
    case status_code_t::out_of_memory_k: return messages.out_of_memory;
    case status_code_t::invalid_argument_k: return messages.invalid;
    case status_code_t::unsupported_k: return messages.unsupported;
    case status_code_t::device_k: return messages.device;
    case status_code_t::io_k: return messages.io;
    default: return messages.other;
    }
}

/** Whether @p path holds a NUL byte, which no path can and a C string would cut it short at. */
[[nodiscard]] static bool holds_nul(uform_bytes_view_t path) noexcept { return sz::contains(text_of(path), '\0'); }

/** Bootstrap a mesh over @p executor 's devices from @p options into @p handle . */
[[nodiscard]] static failure_t bootstrap(uform_mesh_handle_t& handle, uform_executor_t executor,
                                         uform_mesh_options_t const& options) noexcept {
    if (holds_nul(options.directory) || holds_nul(options.job))
        return {uform_status_invalid_argument_k, "The directory and the job hold no NUL byte"};
    st::basic_vector<i32_t> devices;
    if (!devices_of(executor, devices)) return {uform_status_out_of_memory_k, "Failed to list the devices"};
    ut::mesh_options_t engine;
    engine.host_domain_index = static_cast<u32_t>(options.host_domain_index);
    engine.host_domain_count = options.host_domain_count ? static_cast<u32_t>(options.host_domain_count) : 1u;
    engine.gpus_per_multimem_domain = static_cast<u32_t>(options.gpus_per_multimem_domain);
    engine.directory = text_of(options.directory);
    engine.job = text_of(options.job);
    if (options.timeout_seconds > 0.0) engine.timeout_seconds = options.timeout_seconds;
    engine.capabilities = capabilities_of(executor);
    if (expected_t const joined = ut::mesh_t::make(handle.engine, engine, devices); !joined) {
        // The engine refuses a world its processes disagree on, as unsupported.
        uform_status_t const status = joined.status_ == status_code_t::unsupported_k ? uform_status_config_mismatch_k
                                                                                     : train_status_of(joined);
        return {status, message_of(joined, bootstrap_failures_k)};
    }
    handle.executor = executor;
    return {};
}

/** The body of @c uform_mesh_bootstrap , which its entry runs inside the caller's context. */
static prepared_call_t mesh_bootstrap_(uform_mesh_bootstrap_t* arguments) noexcept {
    if (!arguments->mesh) return {{uform_status_invalid_argument_k, "The mesh output must not be null"}};
    if (!drives_vram(arguments->executor)) return {{uform_status_device_k, "The verb needs a VRAM executor"}};
    allocated_pointer<uform_mesh_handle_t, st::default_allocator_t> mesh = allocate_unique<uform_mesh_handle_t>(
        st::default_allocator_t {});
    if (!mesh) return {{uform_status_out_of_memory_k, "Failed to allocate the mesh"}};
    if (failure_t const failed = bootstrap(*mesh, arguments->executor, arguments->options); failed.message)
        return {failed};
    *arguments->mesh = mesh.release();
    return {{uform_status_success_k, nullptr}};
}

/** Serves @p arguments through @p body_ , bringing the caller's context back before the call
 *  finishes, whichever device the body selected. */
template <auto body_, a_routed_call arguments_type_>
static prepared_call_t serve_in_callers_context(arguments_type_& arguments) noexcept {
    cuda_caller_context_t const caller {gpu_drivers().cuda};
    return body_(&arguments);
}

/** Closes @p mesh , which holds nothing to release, or waits for the close that came first. */
static void close_mesh(uform_mesh_handle_t& mesh) noexcept {
    if (mesh.lifetime.close<floor_waiter_t, floor_atomic_ref>())
        mesh.lifetime.settle<floor_waiter_t, floor_atomic_ref>();
}

/** What @c uform_trainer_t owns: its contents until it is closed, then the shell that refuses every
 *  later call. */
struct uform_trainer_handle_t {
    allocated_pointer<trainer_contents_t, st::default_allocator_t> contents;

    /** Counts the executor calls naming the trainer, which its close and free wait out; closed by
     *  @c uform_trainer_close , after which they refuse. */
    fu::lifetime_t lifetime;
};

/** The static message an outcome holds for a fault a GPU recorded before it trapped. */
[[nodiscard]] static char const* fault_message(gpu_fault_code_t code) noexcept {
    switch (code) {
    case gpu_fault_code_t::none_k: return nullptr;
    case gpu_fault_code_t::barrier_deadline_k: return "A GPU waited past its deadline at a multimem barrier";
    case gpu_fault_code_t::flag_deadline_k: return "A GPU waited past its deadline for an InfiniBand round";
    case gpu_fault_code_t::completion_deadline_k: return "A GPU waited past its deadline for an InfiniBand completion";
    case gpu_fault_code_t::completion_error_k: return "An InfiniBand send completed with an error";
    case gpu_fault_code_t::nonfinite_signal_k: return "A telemetry probe sampled a non-finite value";
    }
    return nullptr;
}

static constexpr failure_messages_t build_failures_k {
    "The trainer could not be built",
    "Device memory ran out building the trainer",
    "The trainer's geometry does not fit its devices",
    "The trainer's geometry is unsupported on these devices",
    "A device failed while building the trainer",
    "A peer never arrived to wire the trainer's collectives",
};

static constexpr failure_messages_t resume_failures_k {
    "The checkpoint could not be resumed",
    "Memory ran out placing the checkpoint",
    "The checkpoint is malformed or holds another geometry",
    "The checkpoint holds tensors of another geometry",
    "A device failed placing the checkpoint",
    "The checkpoint could not be read",
};

/** What a training @p failure answers, with the message of @p messages naming its status, or, when
 *  the device failed, with the first fault a GPU of @p mesh recorded before it trapped; a null
 *  @p mesh , one that dies with the call, has none. */
static failure_t train_failure(expected_t const& failure, uform_mesh_handle_t* mesh,
                               failure_messages_t const& messages) noexcept {
    char const* message = message_of(failure, messages);
    if (failure.status_ == status_code_t::device_k && mesh)
        for (gpu_fault_t const& fault : mesh->engine.topology.faults())
            if (char const* const recorded = fault_message(fault.code)) {
                message = recorded;
                break;
            }
    return {train_status_of(failure), message};
}

/** The engine's pair-loss form @p form names, or @p derived for its zero. */
[[nodiscard]] static ut::contrastive_pair_loss_form_t pair_loss_of(uform_pair_loss_form_t form,
                                                                   ut::contrastive_pair_loss_form_t derived) noexcept {
    switch (form) {
    case uform_pair_loss_form_derived_k: return derived;
    case uform_pair_loss_form_balanced_k: return ut::contrastive_pair_loss_form_t::balanced_k;
    case uform_pair_loss_form_ranked_k: return ut::contrastive_pair_loss_form_t::ranked_k;
    case uform_pair_loss_form_sigmoid_k: return ut::contrastive_pair_loss_form_t::sigmoid_k;
    }
    return derived;
}

/** The engine's objective @p objective names. */
[[nodiscard]] static ut::objective_t objective_of(uform_objective_t objective) noexcept {
    switch (objective) {
    case uform_objective_masked_k: return ut::objective_t::masked_k;
    case uform_objective_contrastive_k: return ut::objective_t::contrastive_k;
    case uform_objective_joint_k: return ut::objective_t::joint_k;
    }
    return ut::objective_t::masked_k;
}

/** Names the rate, span, ratio or temperature the run reads that is not positive, or null. */
[[nodiscard]] static char const* refusal_of_zeros(uform_trainer_init_vram_t const& arguments) noexcept {
    // Negated, so NaN is refused too
    if (!(arguments.schedule.learning_rate > 0.0f)) return "The learning rate must be positive";
    if (arguments.objective != uform_objective_contrastive_k) {
        uform_masking_t const& masking = arguments.masking;
        if (!(masking.token_mean_span > 0.0f)) return "The mean span of masked text must be positive";
        if ((masking.text_weight != 0.0f && !(masking.token_mask_probability > 0.0f)) ||
            (masking.image_weight != 0.0f && !(masking.image_mask_ratio > 0.0f)) ||
            (masking.video_weight != 0.0f && !(masking.video_mask_ratio > 0.0f)) ||
            (masking.audio_weight != 0.0f && !(masking.audio_mask_ratio > 0.0f)))
            return "A head with a weight must mask some of its inputs";
    }
    if (arguments.objective != uform_objective_masked_k) {
        uform_contrastive_t const& contrastive = arguments.contrastive;
        if (!(contrastive.inverse_temperature > 0.0f)) return "The contrastive inverse temperature must be positive";
        if (contrastive.negatives == uform_negatives_ambient_k && !(contrastive.ambient_repulsion_weight > 0.0f))
            return "Ambient negatives need a positive weight, and named ones repel no unnamed pair";
    }
    if (arguments.late_interaction.weight > 0.0f && !(arguments.late_interaction.inverse_temperature > 0.0f))
        return "The late-interaction inverse temperature must be positive";
    return nullptr;
}

/** Fold every field of @p arguments into the engine's run description, or answer
 *  the refusal's message. */
[[nodiscard]] static char const* configure(uform_trainer_init_vram_t const& arguments,
                                           ut::trainer_config_t& config) noexcept {
    uform_batch_shape_t const& batch = arguments.batch;
    if (!arguments.depth || !arguments.hidden || arguments.hidden % 128)
        return "The depth must be positive and the width a positive multiple of 128";
    if (!batch.max_rows_per_device || !batch.max_segments_per_device || !batch.max_columns_per_row)
        return "The batch needs rows, segments and columns";
    if (!arguments.schedule.steps) return "The schedule needs steps";
    if (past_last_enumerator(arguments.objective, uform_objective_joint_k))
        return "The objective is not one the engine trains";
    if (arguments.contrastive.matryoshka_dimensions_count > ut::max_matryoshka_prefixes_k ||
        (arguments.contrastive.matryoshka_dimensions_count && !arguments.contrastive.matryoshka_dimensions))
        return "The Matryoshka widths are at most eight, and present when counted";
    if (past_last_enumerator(arguments.contrastive.pair_loss, uform_pair_loss_form_sigmoid_k) ||
        past_last_enumerator(arguments.late_interaction.pair_loss, uform_pair_loss_form_sigmoid_k))
        return "The pair loss is not one the engine trains";
    // The engine reads any negatives but the named ones as ambient
    if (past_last_enumerator(arguments.contrastive.negatives, uform_negatives_named_k))
        return "The negatives are not ones the engine draws";
    if (arguments.choices.weight > 0.0f && !batch.max_choices_per_item)
        return "Choices need the batch's max_choices_per_item";
    if (char const* refused = refusal_of_zeros(arguments)) return refused;

    config.depth = static_cast<u32_t>(arguments.depth);
    config.hidden = static_cast<u32_t>(arguments.hidden);
    config.batch = encoder::multimodal_batch_shape_t {static_cast<u32_t>(batch.max_rows_per_device),
                                                      static_cast<u32_t>(batch.max_segments_per_device),
                                                      static_cast<u32_t>(batch.max_columns_per_row)};
    config.batch.max_cliques_per_gpu = static_cast<u32_t>(batch.max_cliques_per_device);
    config.batch.max_choices_per_segment = static_cast<u32_t>(batch.max_choices_per_item);
    if (batch.image.patch_side)
        config.batch.image = {static_cast<u32_t>(batch.image.patch_side),
                              batch.image.channels ? static_cast<u32_t>(batch.image.channels) : 4u};
    if (batch.video.patch_side)
        config.batch.video = {static_cast<u32_t>(batch.video.patch_side),
                              batch.video.channels ? static_cast<u32_t>(batch.video.channels) : 3u,
                              batch.video.tube_frames ? static_cast<u32_t>(batch.video.tube_frames) : 2u,
                              static_cast<u32_t>(batch.video.frame_stride)};
    if (batch.audio.chunk_samples)
        config.batch.audio = {static_cast<u32_t>(batch.audio.chunk_samples),
                              batch.audio.sample_rate ? static_cast<u32_t>(batch.audio.sample_rate) : 16000u};
    config.objective = objective_of(arguments.objective);

    uform_masking_t const& masking = arguments.masking;
    config.masking.token_mask_probability = masking.token_mask_probability;
    config.masking.token_mean_span = masking.token_mean_span;
    config.masking.replace_fraction = masking.replace_fraction;
    config.masking.random_fraction = masking.random_fraction;
    config.image_mask_ratio = masking.image_mask_ratio;
    config.video_mask_ratio = masking.video_mask_ratio;
    config.audio_mask_ratio = masking.audio_mask_ratio;
    config.text_weight = masking.text_weight;
    config.image_weight = masking.image_weight;
    config.video_weight = masking.video_weight;
    config.audio_weight = masking.audio_weight;

    uform_contrastive_t const& contrastive = arguments.contrastive;
    config.contrastive.matryoshka_count = static_cast<u32_t>(contrastive.matryoshka_dimensions_count);
    for (std::size_t index = 0; index != contrastive.matryoshka_dimensions_count; ++index)
        config.contrastive.matryoshka_dimensions[index] = static_cast<u32_t>(contrastive.matryoshka_dimensions[index]);
    config.contrastive.temperature_groups = contrastive.temperature_groups
                                                ? static_cast<u32_t>(contrastive.temperature_groups)
                                                : 1u;
    config.contrastive.pair_loss = pair_loss_of(contrastive.pair_loss, ut::contrastive_pair_loss_form_t::sigmoid_k);
    config.contrastive.inverse_temperature = contrastive.inverse_temperature;
    config.contrastive.bias = contrastive.bias;
    config.contrastive.ambient_repulsion_weight = contrastive.negatives == uform_negatives_named_k
                                                      ? 0.0f
                                                      : contrastive.ambient_repulsion_weight;
    config.contrastive.max_edges_per_gpu = static_cast<u32_t>(contrastive.max_edges_per_device);

    uform_late_interaction_t const& late_interaction = arguments.late_interaction;
    config.late_interaction.weight = late_interaction.weight;
    config.late_interaction.width = late_interaction.width ? static_cast<u32_t>(late_interaction.width) : 128u;
    config.late_interaction.inverse_temperature = late_interaction.inverse_temperature;
    config.late_interaction.bias = late_interaction.bias;
    if (late_interaction.max_query_span)
        config.late_interaction.max_query_span = static_cast<u32_t>(late_interaction.max_query_span);
    config.late_interaction.max_query_tokens_per_gpu = static_cast<u32_t>(late_interaction.max_query_tokens_per_device);
    config.late_interaction.max_documents_per_gpu = static_cast<u32_t>(late_interaction.max_documents_per_device);
    config.late_interaction.max_document_tokens_per_gpu = static_cast<u32_t>(
        late_interaction.max_document_tokens_per_device);
    config.late_interaction.pair_loss = pair_loss_of(late_interaction.pair_loss,
                                                     ut::contrastive_pair_loss_form_t::ranked_k);
    config.choices.weight = arguments.choices.weight;
    config.choices.brier_weight = arguments.choices.brier_weight;

    config.learning_rate = arguments.schedule.learning_rate;
    config.min_learning_rate = arguments.schedule.min_learning_rate;
    config.warmup_steps = static_cast<u32_t>(arguments.schedule.warmup_steps);
    config.steps = static_cast<u32_t>(arguments.schedule.steps);
    config.seed = arguments.seed;
    return nullptr;
}

/** The C status a resume failure crosses into: a checkpoint of another geometry is a mismatch. */
[[nodiscard]] static uform_status_t resume_status_of(expected_t const& failure) noexcept {
    switch (failure.status_.code) {
    case status_code_t::invalid_argument_k:
    case status_code_t::unsupported_k: return uform_status_config_mismatch_k;
    default: return status_of(failure.status_);
    }
}

/** The body of @c uform_trainer_init_vram , which its entry runs inside the caller's context. */
static prepared_call_t trainer_init_vram_(uform_trainer_init_vram_t* arguments) noexcept {
    if (!arguments->trainer) return {{uform_status_invalid_argument_k, "The trainer output must not be null"}};
    uform_executor_t const executor = arguments->executor;
    if (!drives_vram(executor)) return {{uform_status_device_k, "The verb needs a VRAM executor"}};
    ut::trainer_config_t config;
    if (char const* refused = configure(*arguments, config)) return {{uform_status_invalid_argument_k, refused}};
    if (holds_nul(arguments->resume)) return {{uform_status_invalid_argument_k, "The resume path holds a NUL byte"}};

    allocated_pointer<trainer_contents_t, st::default_allocator_t> held = allocate_unique<trainer_contents_t>(
        st::default_allocator_t {});
    if (!held) return {{uform_status_out_of_memory_k, "Failed to allocate the trainer"}};
    if (!arguments->mesh) {
        held->owned_mesh = allocate_unique<uform_mesh_handle_t>(st::default_allocator_t {});
        if (!held->owned_mesh) return {{uform_status_out_of_memory_k, "Failed to allocate the mesh"}};
        if (failure_t const failed = bootstrap(*held->owned_mesh, executor, uform_mesh_options_t {}); failed.message)
            return {failed};
    }
    held->mesh = arguments->mesh ? arguments->mesh : held->owned_mesh.get();
    st::basic_vector<i32_t> devices;
    if (!devices_of(executor, devices)) return {{uform_status_out_of_memory_k, "Failed to allocate the trainer"}};
    if (expected_t const built = ut::trainer_t::make(
            held->run, held->mesh->engine, std::get<cuda_executor_t>(executor->device), config, devices,
            ut::gpu_numerics_of(capabilities_of(executor)), ut::batch_source_of(held->items));
        !built)
        return {train_failure(built, arguments->mesh, build_failures_k)};
    if (arguments->resume.length) {
        if (expected_t const resumed = held->run.resume(text_of(arguments->resume)); !resumed)
            return {{resume_status_of(resumed), message_of(resumed, resume_failures_k)}};
        std::size_t const tensors = held->run.replicas[0].weights.size();
        progress_ticks_t ticks(arguments->progress, tensors);
        if (ticks(tensors) == continuation_t::cancel_k)
            return {{uform_status_cancelled_k, "The handler cancelled the resume"}};
    }
    std::size_t const segments = devices.size() * config.batch.max_segments_per_gpu;
    if (st::failed(held->modalities.resize(segments)) || st::failed(held->sides.resize(segments)) ||
        st::failed(held->embeddings.resize(segments * config.hidden * sizeof(f32_t))))
        return {{uform_status_out_of_memory_k, "Failed to allocate the step columns"}};
    allocated_pointer<uform_trainer_handle_t, st::default_allocator_t> trainer =
        allocate_unique<uform_trainer_handle_t>(st::default_allocator_t {});
    if (!trainer) return {{uform_status_out_of_memory_k, "Failed to allocate the trainer"}};
    trainer->contents = std::move(held);
    *arguments->trainer = trainer.release();
    return {{uform_status_success_k, nullptr}};
}

static constexpr failure_messages_t step_failures_k {
    "The step failed",
    "Memory ran out during the step",
    "The step's items, choices or relations are invalid",
    "The step's items do not fit the run's envelope or modalities",
    "A device failed during the step",
    "A peer missed the step's exchange",
};

/** The edge set @p view over @p count items as the engine reads it. */
[[nodiscard]] static ut::item_edges_t edges_of(uform_edges_view_t const& view, std::size_t count) noexcept {
    if (!view.offsets) return {};
    std::size_t const edges = view.offsets[count];
    return {{{view.ids, edges}, {view.offsets, count + 1}}, {view.weights, view.weights ? edges : 0}};
}

/** Land the pooled vertex of every item of the last step in @p arena as rows of a @p dtype that
 *  @ref output_bytes sizes, zero for items without tokens. */
[[nodiscard]] static failure_t land_embeddings(trainer_contents_t& held, std::size_t count, uform_dtype_t dtype,
                                               uform_arena_handle_t& arena, uform_rows_view_t& rows) noexcept {
    std::size_t const bytes_per_value = output_bytes(dtype);
    auto [vertices, status] = held.items.pooled(held.run);
    if (!status) return failure_of(status.status_, "The pooled vertices could not be read");
    std::size_t const hidden = vertices.extent(1), bytes = count * hidden * bytes_per_value;
    b8_t* const staging = held.embeddings.data();
    bytes_span_t const landing {staging, bytes};
    nk::tensor_span<f32_t, 2> const floats = nk::as_writable_values<f32_t>(landing).reshape<2>({count, hidden});
    nk::tensor_span<__half, 2> const halves = nk::as_writable_values<__half>(landing).reshape<2>({count, hidden});
    nk::tensor_span<bf16_t, 2> const bfloats = nk::as_writable_values<bf16_t>(landing).reshape<2>({count, hidden});
    for (std::size_t item = 0; item != count; ++item) {
        u32_t const vertex = held.items.destination(item);
        for (std::size_t column = 0; column != hidden; ++column) {
            f32_t const value = vertex != ~u32_t {0} ? __bfloat162float(vertices[vertex, column]) : 0.0f;
            if (dtype == uform_dtype_f32_k) floats[item, column] = value;
            else if (dtype == uform_dtype_f16_k) halves[item, column] = __float2half(value);
            else bfloats[item, column] = __float2bfloat16(value);
        }
    }
    std::size_t const wanted = bytes ? bytes : 1;
    if (status_t const reserved = reserve_arena(arena, arena_footprint(wanted)); reserved.failed())
        return failure_of(reserved, "Failed to allocate the embeddings");
    void* const landed = allocate_values<b8_t>(arena.memory, wanted);
    if (!landed) return {uform_status_out_of_memory_k, "Failed to allocate the embeddings"};
    executor_stream_t& stream = held.run.streams->stream(0);
    failure_t const refused {uform_status_device_k, "The embeddings could not land in the arena"};
    if (stream.bind().failed() ||
        cuMemcpyAsync(device_address(landed), device_address(staging), bytes, native_stream(stream)) != CUDA_SUCCESS)
        return refused;
    // The caller reads the rows as soon as this returns, so the copy must land first.
    if (cuStreamSynchronize(native_stream(stream)) != CUDA_SUCCESS) return abandon_arena(arena), refused;
    rows = {landed, hidden * bytes_per_value, hidden, dtype};
    return {};
}

/** The body of @c uform_trainer_step , which its entry runs inside the caller's context. */
static prepared_call_t trainer_step_(uform_trainer_step_t* arguments) noexcept {
    if (!arguments->trainer) return {{uform_status_uninitialized_k, "The trainer is null or closed"}};
    if (!drives_vram(arguments->executor)) return {{uform_status_device_k, "The verb needs a VRAM executor"}};
    trainer_contents_t* const held = arguments->trainer->contents.get();
    ut::trainer_t& trainer = held->run;
    ut::trainer_config_t const& config = trainer.config;
    std::size_t const count = arguments->count;
    uform_tape_view_t const& contents = arguments->contents;
    if (count > held->modalities.size())
        return {{uform_status_shape_mismatch_k, "More items than the devices' envelopes hold"}};
    if (count && (!arguments->modalities || !contents.data || !contents.offsets))
        return {{uform_status_invalid_argument_k, "The items need modalities and contents"}};
    if (!offsets_ascend(contents, count) || !offsets_ascend(arguments->choices, count) ||
        !offsets_ascend(arguments->choice_targets, count) || !offsets_ascend(arguments->relations.attract, count) ||
        !offsets_ascend(arguments->relations.repel, count) || !offsets_ascend(arguments->relations.ignore, count))
        return {{uform_status_invalid_argument_k, "A tape's offsets descend"}};
    if (count && stored_enum_value(contents.dtype) != uform_dtype_u8_k)
        return {{uform_status_unsupported_layout_k, "Training items are bytes"}};
    for (std::size_t item = 0; item != count; ++item) {
        if (past_last_enumerator(arguments->modalities[item], uform_modality_audio_k))
            return {{uform_status_invalid_argument_k, "An item's modality is unrecognized"}};
        held->modalities[item] = static_cast<modality_t>(arguments->modalities[item]);
    }
    if (arguments->cliques && !config.batch.max_cliques_per_gpu)
        return {{uform_status_invalid_argument_k, "Cliques need the batch's clique budget"}};
    for (std::size_t item = 0; arguments->sides && item != count; ++item) {
        if (past_last_enumerator(arguments->sides[item], uform_late_interaction_side_query_and_document_k))
            return {{uform_status_invalid_argument_k, "An item's side is unrecognized"}};
        held->sides[item] = static_cast<encoder::late_interaction_side_t>(arguments->sides[item]);
    }
    uform_tape_view_t const &choices = arguments->choices, &targets = arguments->choice_targets;
    if (choices.offsets && !config.chooses()) return {{uform_status_unsupported_k, "The run trains no choices"}};
    if (choices.offsets && count && (!choices.data || !targets.data || !targets.offsets))
        return {{uform_status_invalid_argument_k, "Choices need bytes and targets"}};
    if (choices.offsets && count &&
        (stored_enum_value(choices.dtype) != uform_dtype_u8_k || stored_enum_value(targets.dtype) != uform_dtype_f32_k))
        return {{uform_status_unsupported_layout_k, "Choices are bytes, their targets f32"}};
    for (std::size_t item = 0; choices.offsets && item != count; ++item) {
        std::size_t const offered = choices.offsets[item + 1] - choices.offsets[item];
        if (targets.offsets[item + 1] - targets.offsets[item] != offered)
            return {{uform_status_shape_mismatch_k, "Every choice needs one target"}};
    }
    uform_edges_view_t const& attract = arguments->relations.attract;
    if (config.contrasts() && (!attract.offsets || attract.offsets[count] == attract.offsets[0]))
        return {{uform_status_invalid_argument_k, "A contrastive step names attract edges"}};
    if (arguments->embeddings && !config.contrasts())
        return {{uform_status_unsupported_k, "Only a contrastive objective pools items"}};
    if (arguments->embeddings && !listed_in(dtypes_k, arguments->outputs_dtype))
        return {{uform_status_invalid_argument_k, "The outputs dtype names no value"}};
    if (arguments->embeddings && !output_bytes(arguments->outputs_dtype))
        return {{uform_status_unsupported_k, "Outputs land as f32, f16 or bf16 only"}};
    if (arguments->embeddings && !arguments->arena)
        return {{uform_status_uninitialized_k, "The arena must not be null"}};
    uform_relations_view_t const& relations = arguments->relations;
    if (arguments->embeddings && !written_by<cuda_executor_t>(arguments->arena->memory))
        return {{uform_status_device_k, "The GPU cannot write the arena's memory"}};
    if (arguments->embeddings)
        if (failure_t const refused = rewind_arena(
                *arguments->arena,
                {contents.data, contents.offsets, arguments->modalities, arguments->cliques,
                 arguments->temperature_groups, choices.data, choices.offsets, targets.data, targets.offsets,
                 relations.attract.offsets, relations.attract.ids, relations.attract.weights, relations.repel.offsets,
                 relations.repel.ids, relations.repel.weights, relations.ignore.offsets, relations.ignore.ids,
                 relations.ignore.weights});
            refused.message)
            return {refused};

    ut::items_source_t& source = held->items;
    source.items = {{held->modalities.data(), count},
                    tape_of<b8_t const>(contents, count),
                    {arguments->cliques, arguments->cliques ? count : 0},
                    {arguments->temperature_groups, arguments->temperature_groups ? count : 0},
                    edges_of(attract, count),
                    edges_of(arguments->relations.repel, count),
                    edges_of(arguments->relations.ignore, count),
                    {held->sides.data(), arguments->sides ? count : 0},
                    {tape_of<u8_t const>(choices, count), tape_of<f32_t const>(targets, count)}};
    optimizer_step_t const optimizer_step {trainer.completed_steps};
    ut::step_report_t report;
    if (expected_t const stepped = trainer.step(ut::batch_source_of(source), optimizer_step, report); !stepped) {
        // Recorded before the drain, in which a GPU waiting for the failed one may trap
        failure_t const failed = train_failure(stepped, held->mesh, step_failures_k);
        // Copies queued before the failure still read the pinned batch, which the next step and the
        // close each wait for again before they reuse or free it
        [[maybe_unused]] expected_t const drained = trainer.synchronize();
        return {failed};
    }
    // A lone GPU's stream finishes a deferred step, but outputs and a mesh's faults need the host
    if (arguments->completion == uform_completion_deferred_k &&
        held->mesh->engine.topology.shape.gpus_per_colocated_domain == 1 && !arguments->stats && !arguments->embeddings)
        return {{uform_status_success_k, nullptr}, &trainer.streams->stream(0)};
    if (expected_t const drained = trainer.synchronize(); !drained)
        return {train_failure(drained, held->mesh, step_failures_k)};
    if (arguments->stats) {
        auto [telemetry, read_status] = trainer.telemetry(optimizer_step);
        if (!read_status) return {train_failure(read_status, held->mesh, step_failures_k)};
        auto const unweighted = [](f32_t loss, f32_t weight) noexcept { return weight != 0.0f ? loss / weight : 0.0f; };
        *arguments->stats = {optimizer_step.ordinal + 1u,
                             report.learning_rate,
                             telemetry.composite(),
                             telemetry.contrastive,
                             unweighted(telemetry.token_ce, config.text_weight),
                             unweighted(telemetry.image_mse, config.image_weight),
                             unweighted(telemetry.video_mse, config.video_weight),
                             unweighted(telemetry.audio_mse, config.audio_weight),
                             telemetry.late_interaction,
                             unweighted(telemetry.choices, config.choices.weight),
                             report.truncated,
                             telemetry.dropped};
    }
    if (arguments->embeddings)
        return {land_embeddings(*held, count, arguments->outputs_dtype, *arguments->arena, *arguments->embeddings)};
    return {{uform_status_success_k, nullptr}};
}

static constexpr failure_messages_t save_failures_k {
    "The checkpoint could not be written",
    "Memory ran out staging the checkpoint",
    "The checkpoint path or its tensors are invalid",
    "The checkpoint holds tensors the format cannot store",
    "The weights could not be read back from the devices",
    "The checkpoint file could not be written or renamed into place",
};

/** The body of @c uform_trainer_save , which its entry runs inside the caller's context. */
static prepared_call_t trainer_save_(uform_trainer_save_t* arguments) noexcept {
    if (!arguments->trainer) return {{uform_status_uninitialized_k, "The trainer is null or closed"}};
    trainer_contents_t* const held = arguments->trainer->contents.get();
    if (!arguments->path.length) return {{uform_status_invalid_argument_k, "The trainer saves to a path"}};
    if (holds_nul(arguments->path)) return {{uform_status_invalid_argument_k, "The path holds a NUL byte"}};
    if (!drives_vram(arguments->executor)) return {{uform_status_device_k, "The verb needs a VRAM executor"}};
    if (expected_t const saved = held->run.save(text_of(arguments->path)); !saved)
        return {train_failure(saved, held->mesh, save_failures_k)};
    std::size_t const tensors = held->run.replicas[0].weights.size();
    progress_ticks_t ticks(arguments->progress, tensors);
    [[maybe_unused]] continuation_t const reported = ticks(tensors);
    return {{uform_status_success_k, nullptr}};
}

/** Releases what @p trainer holds, the run before a mesh of its own, once every GPU finished with
 *  it; where one cannot be drained, answers so, and its contents stay allocated for good. */
static status_t release_contents(uform_trainer_handle_t& trainer) noexcept {
    if (!trainer.contents) return {};
    uform_executor_handle_t& executor = *trainer.contents->mesh->executor;
    lifetime_call_t const call {executor.lifetime};
    if (!(call.entered() ? bool(trainer.contents->run.synchronize()) : finished(executor))) {
        [[maybe_unused]] trainer_contents_t* const abandoned = trainer.contents.release();
        return {status_code_t::device_k, "A device failed the work queued on it"};
    }
    trainer.contents.reset();
    return {};
}

/** Closes @p trainer , or returns once the close that came first is done, answering whether every
 *  GPU finished with what it held, or success where another close released it. */
static status_t close_trainer(uform_trainer_handle_t& trainer) noexcept {
    if (!trainer.lifetime.close<floor_waiter_t, floor_atomic_ref>()) return {};
    cuda_caller_context_t const caller {gpu_drivers().cuda};
    status_t const released = release_contents(trainer);
    trainer.lifetime.settle<floor_waiter_t, floor_atomic_ref>();
    return released;
}

extern "C" {

UFORM_EXPORT int uform_training_compiled(void) { return 1; }

UFORM_EXPORT void uform_mesh_bootstrap(uform_mesh_bootstrap_t* arguments) {
    route<&serve_in_callers_context<&mesh_bootstrap_, uform_mesh_bootstrap_t>>(arguments);
}

UFORM_EXPORT void uform_mesh_describe(uform_mesh_describe_t* arguments) {
    clear_outputs(*arguments);
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->mesh)
        return propagate_error(uform_status_uninitialized_k, outcome, "The mesh must not be null"), void();
    if (!arguments->description)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The description must not be null"), void();
    lifetime_call_t const named {arguments->mesh->lifetime};
    if (!named.entered()) return propagate_error(uform_status_uninitialized_k, outcome, "The mesh was closed"), void();
    uform_executor_t const executor = arguments->mesh->executor;
    lifetime_call_t const call {executor->lifetime};
    if (!call.entered())
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor was closed"), void();
    mesh_topology_t const& topology = arguments->mesh->engine.topology;
    mesh_shape_t const& shape = topology.shape;
    st::basic_vector<i32_t> devices;
    if (!devices_of(executor, devices))
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to list the devices"), void();
    auto [choice, status] = multimem_tier_choice_t::make(shape.gpus_per_multimem_domain, devices);
    if (!status) return propagate_error(status.status_, outcome, "The multimem tier could not be probed"), void();
    uform_mesh_description_t& description = *arguments->description;
    description.gpus_per_host_domain = shape.gpus_per_host_domain;
    description.gpus_per_multimem_domain = shape.gpus_per_multimem_domain;
    description.gpus_per_colocated_domain = shape.gpus_per_colocated_domain;
    description.host_domain_index = topology.host_domain_index;
    description.first_gpu_index = topology.first_gpu_index();
    description.multimem_tier = static_cast<uform_multimem_tier_t>(choice.tier);
    description.gpu_class = static_cast<uform_gpu_class_t>(executor->gpu_class);
    propagate_error(uform_status_success_k, outcome, nullptr);
}

UFORM_EXPORT void uform_mesh_close(uform_mesh_close_t* arguments) {
    if (arguments->mesh) close_mesh(*arguments->mesh);
    propagate_error(uform_status_success_k, arguments->outcome, nullptr);
}

UFORM_EXPORT void uform_mesh_free(uform_mesh_t mesh) {
    if (!mesh) return;
    close_mesh(*mesh);
    allocated_pointer<uform_mesh_handle_t, st::default_allocator_t> {mesh}.reset();
}

UFORM_EXPORT void uform_trainer_init_vram(uform_trainer_init_vram_t* arguments) {
    route<&serve_in_callers_context<&trainer_init_vram_, uform_trainer_init_vram_t>>(arguments);
}

UFORM_EXPORT void uform_trainer_step(uform_trainer_step_t* arguments) {
    route<&serve_in_callers_context<&trainer_step_, uform_trainer_step_t>>(arguments);
}

UFORM_EXPORT void uform_trainer_save(uform_trainer_save_t* arguments) {
    route<&serve_in_callers_context<&trainer_save_, uform_trainer_save_t>>(arguments);
}

UFORM_EXPORT void uform_trainer_close(uform_trainer_close_t* arguments) {
    propagate_error(arguments->trainer ? close_trainer(*arguments->trainer) : status_t {}, arguments->outcome);
}

UFORM_EXPORT void uform_trainer_free(uform_trainer_t trainer) {
    if (!trainer) return;
    [[maybe_unused]] status_t const released = close_trainer(*trainer);
    allocated_pointer<uform_trainer_handle_t, st::default_allocator_t> {trainer}.reset();
}

} // extern "C"
