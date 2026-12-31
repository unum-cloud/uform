/**
 *  @file src_stub/train.cpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief A stand-in for the @c uform_mesh_* and @c uform_trainer_* C ABI, where training needs a
 *      GPU this library never drives.
 *
 *  The verbs answer @c uform_status_unsupported_k as in an engine built without training.
 *  Calls on a null handle answer @c uform_status_uninitialized_k, and the frees stay callable.
 */
#include "lib.hpp"
#include "train_defaults.hpp" // `uform_masking_defaults` & kin, the engine's own

using namespace unum::uform;

extern "C" {

int uform_training_compiled(void) { return 0; }

char const* uform_modality_name(uform_modality_t modality) {
    switch (stored_enum_value(modality)) {
    case uform_modality_text_k: return "text";
    case uform_modality_image_k: return "image";
    case uform_modality_video_k: return "video";
    case uform_modality_audio_k: return "audio";
    }
    return "unrecognized";
}

uform_status_t uform_modality_from_name(uform_bytes_view_t name, uform_modality_t* modality) {
    return read_name<uform_modality_t>(
        name, {uform_modality_text_k, uform_modality_image_k, uform_modality_video_k, uform_modality_audio_k},
        uform_modality_name, modality);
}

char const* uform_objective_name(uform_objective_t objective) {
    switch (stored_enum_value(objective)) {
    case uform_objective_masked_k: return "masked";
    case uform_objective_contrastive_k: return "contrastive";
    case uform_objective_joint_k: return "joint";
    }
    return "unrecognized";
}

uform_status_t uform_objective_from_name(uform_bytes_view_t name, uform_objective_t* objective) {
    return read_name<uform_objective_t>(
        name, {uform_objective_masked_k, uform_objective_contrastive_k, uform_objective_joint_k}, uform_objective_name,
        objective);
}

char const* uform_negatives_name(uform_negatives_t negatives) {
    switch (stored_enum_value(negatives)) {
    case uform_negatives_ambient_k: return "ambient";
    case uform_negatives_named_k: return "named";
    }
    return "unrecognized";
}

uform_status_t uform_negatives_from_name(uform_bytes_view_t name, uform_negatives_t* negatives) {
    return read_name<uform_negatives_t>(name, {uform_negatives_ambient_k, uform_negatives_named_k},
                                        uform_negatives_name, negatives);
}

char const* uform_pair_loss_form_name(uform_pair_loss_form_t form) {
    switch (stored_enum_value(form)) {
    case uform_pair_loss_form_derived_k: return "derived";
    case uform_pair_loss_form_balanced_k: return "balanced";
    case uform_pair_loss_form_ranked_k: return "ranked";
    case uform_pair_loss_form_sigmoid_k: return "sigmoid";
    }
    return "unrecognized";
}

uform_status_t uform_pair_loss_form_from_name(uform_bytes_view_t name, uform_pair_loss_form_t* form) {
    return read_name<uform_pair_loss_form_t>(name,
                                             {uform_pair_loss_form_derived_k, uform_pair_loss_form_balanced_k,
                                              uform_pair_loss_form_ranked_k, uform_pair_loss_form_sigmoid_k},
                                             uform_pair_loss_form_name, form);
}

char const* uform_late_interaction_side_name(uform_late_interaction_side_t side) {
    switch (stored_enum_value(side)) {
    case uform_late_interaction_side_none_k: return "none";
    case uform_late_interaction_side_query_k: return "query";
    case uform_late_interaction_side_document_k: return "document";
    case uform_late_interaction_side_query_and_document_k: return "query-and-document";
    }
    return "unrecognized";
}

uform_status_t uform_late_interaction_side_from_name(uform_bytes_view_t name, uform_late_interaction_side_t* side) {
    return read_name<uform_late_interaction_side_t>(
        name,
        {uform_late_interaction_side_none_k, uform_late_interaction_side_query_k,
         uform_late_interaction_side_document_k, uform_late_interaction_side_query_and_document_k},
        uform_late_interaction_side_name, side);
}

void uform_mesh_bootstrap(uform_mesh_bootstrap_t* arguments) {
    if (through_executor<uform_mesh_bootstrap>(arguments)) return;
    deferred_outcome_t outcome(arguments->outcome);
    propagate_error(uform_status_unsupported_k, outcome, "This build trains on no GPU");
}

char const* uform_multimem_tier_name(uform_multimem_tier_t tier) {
    switch (stored_enum_value(tier)) {
    case uform_multimem_tier_switch_reduced_k: return "switch-reduced";
    case uform_multimem_tier_peer_read_k: return "peer-read";
    }
    return "unrecognized";
}

uform_status_t uform_multimem_tier_from_name(uform_bytes_view_t name, uform_multimem_tier_t* tier) {
    return read_name<uform_multimem_tier_t>(
        name, {uform_multimem_tier_switch_reduced_k, uform_multimem_tier_peer_read_k}, uform_multimem_tier_name, tier);
}

void uform_mesh_describe(uform_mesh_describe_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    clear_outputs(*arguments);
    if (reject_if(!arguments->mesh, uform_status_uninitialized_k, "The mesh must not be null", outcome)) return;
    propagate_error(uform_status_unsupported_k, outcome, "This build trains on no GPU");
}

void uform_mesh_close(uform_mesh_close_t* arguments) {
    deferred_outcome_t const outcome(arguments->outcome);
    wait_for_calls_using(arguments->mesh);
}

void uform_mesh_free(uform_mesh_t mesh) {
    wait_for_calls_using(mesh);
    delete mesh;
}

void uform_trainer_init_vram(uform_trainer_init_vram_t* arguments) {
    if (through_executor<uform_trainer_init_vram>(arguments)) return;
    deferred_outcome_t outcome(arguments->outcome);
    propagate_error(uform_status_unsupported_k, outcome, "This build trains on no GPU");
}

void uform_trainer_step(uform_trainer_step_t* arguments) {
    if (through_executor<uform_trainer_step>(arguments)) return;
    deferred_outcome_t outcome(arguments->outcome, arguments->arena);
    if (reject_if(!arguments->trainer, uform_status_uninitialized_k, "The trainer is null or closed", outcome)) return;
    propagate_error(uform_status_unsupported_k, outcome, "This build trains on no GPU");
}

void uform_trainer_save(uform_trainer_save_t* arguments) {
    if (through_executor<uform_trainer_save>(arguments)) return;
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->trainer, uform_status_uninitialized_k, "The trainer is null or closed", outcome)) return;
    propagate_error(uform_status_unsupported_k, outcome, "This build trains on no GPU");
}

/** Refuses later calls naming the trainer and waits out those running; the stand-in holds nothing
 *  more to release. */
void uform_trainer_close(uform_trainer_close_t* arguments) {
    deferred_outcome_t const outcome(arguments->outcome);
    uform_trainer_t const trainer = arguments->trainer;
    if (!trainer) return;
    if (trainer->lifetime.close<serial_waiter_t, serial_atomic_ref>())
        trainer->lifetime.settle<serial_waiter_t, serial_atomic_ref>();
    wait_for_calls_using(trainer);
}

void uform_trainer_free(uform_trainer_t trainer) {
    wait_for_calls_using(trainer);
    delete trainer;
}

} // extern "C"
