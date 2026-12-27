/**
 *  @file javascript/uform.ts
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief Distributed training and inference engine for multi-modal perception, for Node.
 *
 *      The package entry point: it binds the Node addon, and re-exports one module per C
 *      header underneath, so a caller imports `@unum-cloud/uform` and nothing deeper. Browsers
 *      import `@unum-cloud/uform/wasm` instead.
 */
import { loadAddon } from "./library.js";
import { type Scalar, backend, bind, scalarCode } from "./types.js";

bind(loadAddon());

export {
  Arena,
  ArenaView,
  Deferred,
  Executor,
  LateInteractionSide,
  Library,
  Modality,
  Mood,
  Negatives,
  Objective,
  PairLossForm,
  Residency,
  Scalar,
  Status,
  deviceFromName,
} from "./types.js";
export type {
  ExecutorForRamConfig,
  ExecutorForVramConfig,
  GPUDevice,
  GPUVendor,
  MultimemTier,
  UFormError,
} from "./types.js";
export { Outputs, Rows, RowsTape, Tape } from "./encode.js";
export type { Chosen, EncodeConfig, EncodeStats, Encoded, Pixels, TapeView, TextChooseConfig } from "./encode.js";
export { Model, ModelDeferredOn, ModelOn } from "./model.js";
export type { ModelDescription, ModelLoadRamConfig, ModelLoadVramConfig } from "./model.js";
export { Mesh, Trainer, TrainerDeferredOn } from "./train.js";
export type {
  BatchShape,
  Choices,
  Contrastive,
  Edges,
  LateInteraction,
  Masking,
  MeshDescription,
  MeshOptions,
  Schedule,
  Stepped,
  TrainerBatch,
  TrainerConfig,
  TrainerStepConfig,
  TrainerStepStats,
} from "./train.js";
export type { Offsets, ProgressCallback } from "./library.js";

/** Whether this build's encoder compiles block products in `scalar`, so a
 *  model loads in it. Calls `uform_encoder_dtypes_compiled`. */
export function encoderDTypeCompiled(scalar: Scalar): boolean {
  return ((backend().encoderDTypesCompiled() >> scalarCode(scalar)) & 1) === 1;
}
