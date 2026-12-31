/**
 *  @file golang/shim.c
 *  @author Ash Vardanian
 *  @date November 18, 2026
 *  @brief The address of the Go-side trampoline, taken where C can take it, and a hold on an
 *      arena's outputs, whose outcome needs no pin.
 */
#include "shim.h"

uform_progress_callback_t uform_go_continues(void) { return &uformContinues; }

uform_status_t uform_go_hold_outputs(uform_arena_t arena) {
    uform_outcome_t outcome = {0};
    uform_arena_hold_outputs(&(uform_arena_hold_outputs_t) {.arena = arena, .outcome = &outcome});
    return outcome.status;
}
