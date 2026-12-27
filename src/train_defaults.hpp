/**
 *  @file src/train_defaults.hpp
 *  @author Ash Vardanian
 *  @date December 27, 2026
 *  @brief The defaults of the training configurations, @c uform_*_defaults , in whichever library
 *      includes them: the engine with training or without it, or the stand-in.
 *
 *  Included once per library. A count or width left at zero is derived where the engine reads it,
 *  so no number is written twice.
 */
#pragma once

#include "uform/train.h"

extern "C" {

UFORM_EXPORT void uform_masking_defaults(uform_masking_t* masking) {
    *masking = {};
    masking->token_mask_probability = 0.15f;
    masking->token_mean_span = 16.0f;
    masking->replace_fraction = 0.8f;
    masking->random_fraction = 0.1f;
    masking->image_mask_ratio = masking->video_mask_ratio = masking->audio_mask_ratio = 0.75f;
    masking->text_weight = masking->image_weight = masking->video_weight = masking->audio_weight = 1.0f;
}

UFORM_EXPORT void uform_contrastive_defaults(uform_pair_loss_form_t pair_loss, uform_contrastive_t* contrastive) {
    // SigLIP's β = 10 and b = −10 suit its sum of sigmoids alone
    bool const sigmoid = pair_loss == uform_pair_loss_form_derived_k || pair_loss == uform_pair_loss_form_sigmoid_k;
    *contrastive = {};
    contrastive->inverse_temperature = sigmoid ? 10.0f : 1.0f;
    contrastive->bias = sigmoid ? -10.0f : 0.0f;
    contrastive->ambient_repulsion_weight = 1.0f;
    contrastive->pair_loss = pair_loss;
}

UFORM_EXPORT void uform_late_interaction_defaults(uform_late_interaction_t* late_interaction) {
    *late_interaction = {};
    late_interaction->inverse_temperature = 1.0f;
}

UFORM_EXPORT void uform_choices_defaults(uform_choices_t* choices) {
    *choices = {};
    choices->brier_weight = 0.5f;
}

UFORM_EXPORT void uform_schedule_defaults(uform_schedule_t* schedule) {
    *schedule = {};
    schedule->learning_rate = 5.0e-4f;
    schedule->min_learning_rate = 1.0e-5f;
}

} // extern "C"
