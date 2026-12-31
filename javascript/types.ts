/**
 *  @file javascript/types.ts
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The vocabulary every verb shares: closed-set names, the backend the classes run on, the
 *      executor whose threads a verb runs on, the arena every scaling output lands in, and the
 *      deferred call a deferred receiver answers.
 */
import type { Compiled, CompiledArena, CompiledDeferred, CompiledExecutor, Completion } from "./library.js";

// region: Errors

/**
 *  What went wrong, one member per `uform_status_*_k` of the C interface and spelled as its
 *  canonical name. Every error the library or this binding throws carries one as its `code`, so a
 *  caller branches on the identity of the fault rather than on which side of the boundary saw it. A
 *  {@link Deferred} also reports `Success`, and `Deferred` until its call is final.
 *  @enum {string}
 *  @readonly
 */
export enum Status {
  Success = "success",
  Deferred = "deferred",
  OutOfMemory = "out-of-memory",
  ShapeMismatch = "shape-mismatch",
  UnsupportedLayout = "unsupported-layout",
  UnknownKind = "unknown-kind",
  IO = "io",
  Device = "device",
  Malformed = "malformed",
  Internal = "internal",
  Overflow = "overflow",
  Uninitialized = "uninitialized",
  ConfigMismatch = "config-mismatch",
  Contended = "contended",
  Cancelled = "cancelled",
  Unsupported = "unsupported",
  InvalidArgument = "invalid-argument",
}

/** An error thrown by the library or this binding, its `code` naming the failure. */
export interface StatusError extends Error {
  code: Status;
}

/** Builds the error this binding throws when it refuses a call before it crosses into a backend. */
export function fail(status: Status, message: string): StatusError {
  return Object.assign(new Error(message), { code: status });
}

// endregion: Errors

// region: DTypes

/** The dtypes a model computes in and its outputs land as, numbered as USearch numbers them.
 *  @enum {string}
 *  @readonly */
export enum DType {
  F64 = "f64",
  F32 = "f32",
  BF16 = "bf16",
  F16 = "f16",
  E5M2 = "e5m2",
  E4M3 = "e4m3",
  E3M2 = "e3m2",
  E2M3 = "e2m3",
  I8 = "i8",
  I4x2 = "i4x2",
  I32 = "i32",
  U8 = "u8",
  U4x2 = "u4x2",
  U1x8 = "u1x8",
}

let bound: Compiled | undefined;

/** Installs the backend every class made from now on runs on: the Node addon, or
 *  the WebAssembly module. */
export function bind(compiled: Compiled): void {
  bound = compiled;
}

/** The backend classes are made on; refuses with {@link Status.Unsupported} before one is bound. */
export function backend(): Compiled {
  if (!bound)
    throw fail(
      Status.Unsupported,
      "No backend is bound: import '@unum-cloud/uform' under Node, or await initialize() from '@unum-cloud/uform/wasm'.",
    );
  return bound;
}

/** The code `dtype` crosses a backend as, mapped from the C name tables. */
export function dtypeCode(dtype: DType): number {
  const code = backend().dtypes[dtype];
  if (code === undefined) throw fail(Status.UnknownKind, `This build names no dtype ${dtype}.`);
  return code;
}

/**
 *  What the bytes of one training item hold.
 *  @enum {string}
 *  @readonly
 */
export enum Modality {
  Text = "text",
  Image = "image",
  Video = "video",
  Audio = "audio",
}

/** The code `modality` crosses a backend as, mapped from the C name tables. */
export function modalityCode(modality: Modality): number {
  const code = backend().modalities[modality];
  if (code === undefined) throw fail(Status.UnknownKind, `This build names no modality ${modality}.`);
  return code;
}

/**
 *  Which losses a training step relaxes.
 *  @enum {string}
 *  @readonly
 */
export enum Objective {
  /** Masked reconstruction alone. */
  Masked = "masked",
  /** The pairwise contrastive loss alone. */
  Contrastive = "contrastive",
  /** Both, joined at the final-norm states. */
  Joint = "joint",
}

/** The code `objective` crosses a backend as, mapped from the C name tables. */
export function objectiveCode(objective: Objective): number {
  const code = backend().objectives[objective];
  if (code === undefined) throw fail(Status.UnknownKind, `This build names no objective ${objective}.`);
  return code;
}

/**
 *  Which pairs the contrastive loss pushes apart.
 *  @enum {string}
 *  @readonly
 */
export enum Negatives {
  /** Repel edges, and every pair no edge names. */
  Ambient = "ambient",
  /** Repel edges alone. */
  Named = "named",
}

/** The code `negatives` crosses a backend as, mapped from the C name tables. */
export function negativesCode(negatives: Negatives): number {
  const code = backend().negatives[negatives];
  if (code === undefined) throw fail(Status.UnknownKind, `This build names no negatives policy ${negatives}.`);
  return code;
}

/** How a mesh's NVLink domains reduce, as `uform_multimem_tier_name` spells it. */
export type MultimemTier = "switch-reduced" | "peer-read";

/** How a contrastive term turns a row of scores into forces, one member per
 *  `uform_pair_loss_form_t`.
 *  @enum {string}
 *  @readonly */
export enum PairLossForm {
  /** The term's own form: sigmoid for pooled embeddings, ranked for token vectors. */
  Derived = "derived",
  /** The sigmoid cross-entropy of every cell, its attract and repel halves normalized apart. */
  Balanced = "balanced",
  /** The sigmoid cross-entropy of every positive's score over every negative's, where
   *  the bias cancels. */
  Ranked = "ranked",
  /** SigLIP's sigmoid cross-entropy of every cell, each repel weighed like an attract. */
  Sigmoid = "sigmoid",
}

/** Which side of a late-interaction score an item takes, one member per
 *  `uform_late_interaction_side_t`.
 *  @enum {string}
 *  @readonly */
export enum LateInteractionSide {
  /** The item takes no part in late interaction. */
  None = "none",
  /** The item's tokens score the documents it attracts and repels. */
  Query = "query",
  /** The item's tokens are scored by the queries naming it. */
  Document = "document",
  /** The item plays both sides. */
  QueryAndDocument = "query-and-document",
}

// endregion: DTypes

// region: Classes and Devices

/** The runtime that drives a GPU, one name per `uform_gpu_vendor_t`. */
export type GPUVendor = "unknown" | "nvidia" | "amd" | "apple";

/** One GPU this process can drive. Mirrors `uform_gpu_device_t`. */
export interface GPUDevice {
  /** The vendor whose runtime drives the device. */
  vendor: GPUVendor;
  /** The device's ordinal in its vendor's runtime, as `nvidia-smi` or `rocm-smi` lists it. */
  vendorOrdinal: number;
  /** The class whose kernels run on it, as `uform_gpu_class_name` spells
   *  it, like "nvidia-hopper". */
  gpuClass: string | null;
  /** Streaming multiprocessors or compute units. */
  computeUnits: number;
  /** Device memory in bytes. */
  memoryBytes: number;
  /** The vendor's own name for the device. */
  name: string;
}

/** The position in {@link Library.gpuDevices} of the GPU its vendor's runtime names: `cuda:N`,
 *  `rocm:N` or `metal:N`, where `N` is its ordinal there. Another spelling throws
 *  {@link Status.InvalidArgument}, and a device this process cannot drive {@link Status.Device}.
 *  Calls `uform_device_from_name`. */
export function deviceFromName(name: string): number {
  return backend().deviceFromName(name);
}

// endregion: Classes and Devices

// region: Executors

/** What an executor does with its threads or streams once it goes idle.
 *  @enum {string}
 *  @readonly */
export enum Mood {
  /** Idle threads sleep; the next call pays a wake-up. */
  Parked = "parked",
  /** Idle threads stay hot, trading power for the next call's latency. */
  Spinning = "spinning",
}

/** Where the host threads of a RAM executor are placed, how many there are, and how many deferred
 *  calls it tracks. */
export interface ExecutorForRAMConfig {
  /** NUMA node IDs the threads are spread over; absent spreads them over every node. */
  memoryDomains?: number[];
  /** The newest CPU class whose instructions the threads wait with, spelled like "intel-haswell",
   *  never a limit on a model, whose load names its own; absent sets no ceiling. */
  cpuClassCeiling?: string;
  /** Threads to spawn; absent takes 7/8 of the cores the domains span. */
  threads?: number;
  /** Ceiling on each thread's scratch bytes, past which a call fails with `Status.OutOfMemory`;
   *  absent lets scratch grow to the largest batch. */
  scratchLimit?: number;
}

/** Which devices a VRAM executor drives, and on which streams. */
export interface ExecutorForVRAMConfig {
  /** Positions in {@link Library.gpuDevices} to drive; absent takes every listed device
   *  of the first vendor with a known class. */
  devices?: number[];
  /** Limits which devices it accepts, all of which must load one class at or under it, spelled
   *  like "nvidia-hopper", and what training runs as, never a model, whose load names its own;
   *  absent sets no ceiling. */
  gpuClassCeiling?: string;
  /** Caller stream addresses, one per device in `devices` order, a CUDA or HIP stream or a Metal
   *  command queue; absent opens its own. The stream stays yours: the executor waits for it when it
   *  closes, and you destroy it after. */
  streams?: bigint[];
  /** NUMA node IDs whose cores the host decoders take; absent takes every node. */
  memoryDomains?: number[];
  /** The newest CPU class whose instructions the host decoders wait with, spelled like
   *  "intel-haswell"; absent sets no ceiling. */
  cpuClassCeiling?: string;
  /** Host decoder threads, the caller included; absent takes the default for their placement. */
  threads?: number;
  /** Ceiling on scratch bytes per device; absent lets scratch grow as batches ask. */
  scratchLimit?: number;
}

/** The token the factories hold, which is what a direct `new Executor` cannot produce. */
const executorSeal = Symbol("Executor");

/** The threads or streams a verb runs on, shared across models.
 *
 *  An executor owns the activation scratch and the host threads or device streams it opens, never
 *  the streams it is lent; a model owns weights. Keeping them apart is what lets one executor
 *  serve several models, and what makes the cost of spawning visible at the line that spawns it.
 *  The WebAssembly backend computes on the calling thread alone, so its executors only order
 *  calls. The collector frees it eventually; `free` joins the threads now. */
export class Executor implements Disposable {
  /** The backend handle every verb is handed. */
  readonly compiled: CompiledExecutor;

  /** Reached through the factories. */
  private constructor(seal: symbol, compiled: CompiledExecutor) {
    if (seal !== executorSeal)
      throw fail(Status.InvalidArgument, "An Executor is made by Executor.forRAM or Executor.forVRAM.");
    this.compiled = compiled;
  }

  /** Where the executor's calls compute: {@link Residency.VRAM} when it drives GPUs, else
   *  {@link Residency.RAM}, once closed too. Calls `uform_executor_residency`. */
  get residency(): Residency {
    return this.compiled.residency;
  }

  /** Creates an executor of host threads for RAM-resident models.
   *  Calls `uform_executor_for_ram`. */
  static forRAM(config: ExecutorForRAMConfig = {}): Executor {
    return new Executor(executorSeal, backend().Executor.forRAM(config));
  }

  /** Opens one stream per device for VRAM-resident models. Calls `uform_executor_for_vram`. */
  static forVRAM(config: ExecutorForVRAMConfig = {}): Executor {
    return new Executor(executorSeal, backend().Executor.forVRAM(config));
  }

  /**
   *  Waits until no call holds this executor, then keeps `mood` until its next
   *  call. Calls `uform_executor_drain`.
   *  @param [mood=Mood.Parked] - What the threads or streams do once they go idle.
   */
  drain(mood: Mood = Mood.Parked): void {
    this.compiled.drain(mood);
  }

  /** Waits for the call holding the executor, then releases its threads or streams at once, open
   *  arenas or not; later calls and arenas on it throw {@link Status.Uninitialized}. A second
   *  `close` does nothing. Throws {@link Status.Device}, the executor closed all the same, when a
   *  device could not finish its work, as the memory it may still write then stays allocated. Never
   *  call it from a callback of a call it holds: the thread serving that call gets
   *  {@link Status.Contended}, the executor left open, and any other waits forever.
   *  Calls `uform_executor_close`. */
  close(): void {
    this.compiled.close();
  }

  /** Closes the executor; the collector frees what is left once it and every arena, mesh and
   *  trainer made from it are gone. A second `free` does nothing. */
  free(): void {
    this.compiled.free();
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

// endregion: Executors

// region: Arenas

/** Where an arena keeps its outputs or an executor computes, each value a name of
 *  `uform_residency_t`. */
export enum Residency {
  /** Host pages, page-locked for a GPU executor. For an Apple GPU they are storage it shares with
   *  the host, with no copy. */
  RAM = "ram",
  /** One device's memory, which no host view reads, except on Apple. */
  VRAM = "vram",
}

/** Memory the library writes every output whose length scales with a call into, and reuses.
 *
 *  Every verb with such an output takes one and answers a view into it rather than a copy, so a
 *  steady loop allocates once. Each call rewinds the arena it is handed and detaches every buffer
 *  over the previous call's outputs: a view refuses its reads with {@link Status.InvalidArgument}
 *  from then on. A call refused at once leaves them readable, while a deferred one may end them
 *  as it is submitted, even if refused later. To keep one result past the next call, give that
 *  call another arena. A deferred call holds it until final: another call naming it before then
 *  finishes {@link Status.Contended} and leaves the first call's outputs alone, and `free` waits
 *  for it. */
export class Arena implements Disposable {
  /** The backend handle every verb is handed. */
  readonly compiled: CompiledArena;

  /** Makes host pages for calls on the calling thread. Calls `uform_arena_init`. */
  constructor();
  /** Makes memory for calls on `executor` in the `residency` named, or throws
   *  {@link Status.InvalidArgument} without one. {@link Residency.RAM} is host pages, page-locked
   *  for a GPU executor, whose calls copy their outputs into them, and {@link Residency.VRAM} keeps
   *  the outputs on the GPU and needs a GPU executor. It holds `executor`, which is released only
   *  after the arena, whatever order their `free` calls come in. Calls `uform_arena_init`. */
  constructor(executor: Executor, residency: Residency);
  constructor(executor?: Executor, residency?: Residency) {
    this.compiled = new (backend().Arena)(executor?.compiled, residency);
  }

  /** The residency the arena was made with. Calls `uform_arena_residency`. */
  get residency(): Residency {
    return this.compiled.residency;
  }

  /** Releases the memory once every deferred call writing it is final, detaching every view into
   *  it; later calls naming it throw {@link Status.Uninitialized}. Never call it from a callback of
   *  a call it holds. Throws {@link Status.Contended} while its outputs are held, the
   *  arena and its views left as they were, and {@link Status.Device} when the GPU's driver refused
   *  to free the memory. Calls `uform_arena_close`. */
  close(): void {
    this.compiled.close();
  }

  /** Releases the memory now, once every deferred call writing it is final, detaching every view
   *  into it; every hold on its outputs must be released first. Calls `uform_arena_free`. */
  free(): void {
    this.compiled.free();
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

/**
 *  Outputs a call wrote into an arena, readable until the arena's next call rewinds it.
 *
 *  The rewind detaches the buffer under every array, so each accessor refuses once the arena moved
 *  on, and refuses device memory with {@link Status.Device}, so a view never reads memory its call
 *  did not write.
 */
export abstract class ArenaView {
  /** Answers `view` while its buffer still holds this call's outputs in host memory,
   *  and refuses otherwise. */
  protected live<View extends ArrayBufferView>(view: View | null): View {
    if (view === null) throw fail(Status.Device, "The outputs are device memory, which no host view reads.");
    if ((view.buffer as ArrayBuffer).detached)
      throw fail(Status.InvalidArgument, "The arena was rewound or freed since this view was written.");
    return view;
  }
}

// endregion: Arenas

// region: Deferred Calls

/** Yields one turn of the event loop: `setImmediate` under Node, a zero timeout in a page. */
const yieldTurn: (next: () => void) => void = globalThis.setImmediate ?? ((next) => setTimeout(next, 0));

/** Turns a wait yields to the event loop before polling on a 1 ms timer. */
const turnsBeforeTimer = 16;

/** Resolves once `call` is final, polling its status once per turn of the event loop for
 *  {@link turnsBeforeTimer} turns, then every 1 ms. */
function polled(call: CompiledDeferred): Promise<void> {
  return new Promise((resolve) => {
    let turns = 0;
    const poll = (): void => {
      if (call.status() !== Status.Deferred) return resolve();
      if (turns++ < turnsBeforeTimer) yieldTurn(poll);
      else setTimeout(poll, 1);
    };
    poll();
  });
}

/** Deferred calls dropped before they are final, each handed back to the collector until it is, so
 *  none is freed while the library still writes into it. */
const unfinished = new FinalizationRegistry<CompiledDeferred>((call) => {
  if (call.status() === Status.Deferred) unfinished.register({}, call);
});

/**
 *  A call submitted by a deferred receiver, final once its executor finishes it.
 *
 *  It keeps everything the library reads or writes alive until then - the outcome, the inputs, the
 *  outputs and every handle it names - so none of them is collected under the call. `status` polls
 *  without blocking, `wait` blocks and answers, and `await` polls the status between turns of the
 *  event loop, never parking a thread; both answer the same cached result, or throw the same
 *  failure, however often they are asked. On the
 *  WebAssembly backend the call is final once submitted.
 *
 *  ```js
 *  const encoded = await call; // or: call.wait()
 *  ```
 */
export class Deferred<T> implements PromiseLike<T>, Disposable {
  readonly #call: CompiledDeferred;
  readonly #answer: (raw: never) => T;
  #outcome: { value: T } | { error: unknown } | undefined;
  #settling: Promise<T> | undefined;

  /** Made by a verb of a deferred receiver, never directly. */
  constructor(call: CompiledDeferred, answer: (raw: never) => T) {
    this.#call = call;
    this.#answer = answer;
    unfinished.register(this, call, this);
  }

  /** `Status.Deferred` until the call is final, then `Status.Success` or its
   *  failure. Calls `uform_outcome_status`. */
  get status(): Status {
    return this.#call.status() as Status;
  }

  #settle(): void {
    if (this.#outcome) return;
    try {
      this.#outcome = { value: this.#answer(this.#call.result() as never) };
    } catch (error) {
      this.#outcome = { error };
    }
    unfinished.unregister(this);
  }

  #unwrap(): T {
    const outcome = this.#outcome as { value: T } | { error: unknown };
    if ("error" in outcome) throw outcome.error;
    return outcome.value;
  }

  /** Blocks the calling thread until the call is final, then answers its result or throws its
   *  failure. Calls `uform_outcome_wait`. */
  wait(): T {
    if (!this.#outcome) {
      this.#call.wait();
      this.#settle();
    }
    return this.#unwrap();
  }

  /** Polls until the call is final without blocking the event loop, which is what `await` reaches
   *  for. Calls `uform_outcome_status` once per turn for 16 turns, then every 1 ms. */
  then<Fulfilled = T, Rejected = never>(
    onFulfilled?: ((value: T) => Fulfilled | PromiseLike<Fulfilled>) | null,
    onRejected?: ((reason: unknown) => Rejected | PromiseLike<Rejected>) | null,
  ): Promise<Fulfilled | Rejected> {
    this.#settling ??= this.#outcome
      ? Promise.resolve().then(() => this.#unwrap())
      : polled(this.#call).then(() => {
          this.#settle();
          return this.#unwrap();
        });
    return this.#settling.then(onFulfilled, onRejected);
  }

  /** Waits until the call is final, so `using` never leaves one running past its block. */
  [Symbol.dispose](): void {
    if (this.#outcome) return;
    this.#call.wait();
    this.#settle();
  }
}

/** One verb's native call, given the completion its receiver picks, and how its answer lifts. */
export interface Call<Answered> {
  readonly run: (completion: Completion) => unknown;
  readonly answer: (raw: never) => Answered;
}

/** Pairs a verb's native call with the lift of its answer. */
export function callOf<Raw, Answered>(
  run: (completion: Completion) => unknown,
  answer: (raw: Raw) => Answered,
): Call<Answered> {
  return { run, answer: answer as (raw: never) => Answered };
}

/** Runs a call to its end on the receiver's thread or executor, answering its lifted result. */
export function block<Answered>(call: Call<Answered>): Answered {
  return (call.answer as (raw: unknown) => Answered)(call.run(0));
}

/** Submits a call to the receiver's executor, answering the {@link Deferred} that owns it. */
export function defer<Answered>(call: Call<Answered>): Deferred<Answered> {
  return new Deferred(call.run(1) as CompiledDeferred, call.answer);
}

// endregion: Deferred Calls

// region: Introspection

/** What the bound library is, each read asking it again. */
export abstract class Library {
  /** The library's version, like `4.0.0`. Calls `uform_version_name`. */
  static get version(): string {
    return backend().version();
  }

  /** The hardware capabilities the library was compiled with, comma-separated. Calls
   *  `uform_capabilities_compiled`. */
  static get capabilitiesCompiled(): string {
    return backend().capabilitiesCompiled();
  }

  /** The hardware capabilities the current machine offers at runtime, comma-separated. Calls
   *  `uform_capabilities_available`. */
  static get capabilitiesAvailable(): string {
    return backend().capabilitiesAvailable();
  }

  /** The block-product dtypes the encoder compiles, bit `n` for the dtype the library numbers
   *  `n`; a model load in any other throws {@link Status.Unsupported}. Calls
   *  `uform_encoder_dtypes_compiled`. */
  static get encoderDTypesCompiled(): bigint {
    return backend().encoderDTypesCompiled();
  }

  /** Whether the library was built with training. Calls `uform_training_compiled`. */
  static get trainingCompiled(): boolean {
    return backend().trainingCompiled();
  }

  /** Every GPU this process can drive, NVIDIA devices first, then AMD, then Apple, so a VRAM
   *  placement names a device by its position; a machine without GPUs lists none. Each read lists
   *  them anew and opens every GPU in the listing, while naming one, such as `cuda:1`, through
   *  {@link deviceFromName} and making an executor for it opens that one alone.
   *  Calls `uform_gpu_devices`. */
  static get gpuDevices(): GPUDevice[] {
    return backend().gpuDevices() as GPUDevice[];
  }
}

// endregion: Introspection
