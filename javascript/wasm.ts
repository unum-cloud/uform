/**
 *  @file javascript/wasm.ts
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The WebAssembly backend and the browser entry point: the same API as the Node addon, over
 *      the Emscripten build of the C library that `uform.mjs` and `uform.wasm` contain.
 *
 *      Calls run blocking on the calling thread with a `NULL` executor, which is all one
 *      single-threaded module offers, so executors only order calls and a deferred receiver
 *      answers a call that is final once submitted. Argument structures are laid into the module's
 *      heap at offsets computed once from the C headers' field order, as wasm32 lays them out:
 *      pointers, `size_t` and enumerations are four bytes. Outputs are copied out of the arena
 *      before the call returns, since a later heap growth would invalidate any view into it, and
 *      the copies are detached when the arena next rewinds, as the addon's views are. Encoded
 *      media need host decoders this build does not ship, so those verbs, the VRAM residency, the
 *      mesh and the trainer report `unsupported`; decode in the page and use the pixels and
 *      samples verbs instead.
 *
 *      ```js
 *      import { initialize, Arena, Model } from "@unum-cloud/uform/wasm";
 *      await initialize();
 *      const model = Model.loadRAMBuffer(await (await fetch(url)).arrayBuffer());
 *      ```
 */
import type {
  Compiled,
  CompiledArena,
  CompiledChosen,
  CompiledDeferred,
  CompiledDescription,
  CompiledEncoded,
  CompiledExecutor,
  CompiledModel,
  CompiledRows,
  CompiledRowsTape,
  Offsets,
  ProgressCallback,
} from "./library.js";
import { Residency, Status, backend, bind, fail } from "./types.js";

/** The C scalar types a wasm32 argument structure holds, every one of them four bytes
 *  wide and aligned. */
type Primitive = "pointer" | "size" | "enum" | "u32";

/** Bytes each primitive takes on wasm32, which is also its alignment. */
const primitiveBytes: Record<Primitive, number> = { pointer: 4, size: 4, enum: 4, u32: 4 };

/** The C dtype codes the name tables are asked about, as `uform_dtype_t` numbers them. */
const dtypeCodes = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 20, 21, 22];

/** The C modality codes, as `uform_modality_t` numbers them. */
const modalityCodes = [0, 1, 2, 3];

/** The C objective codes, as `uform_objective_t` numbers them. */
const objectiveCodes = [0, 1, 2];

/** The C negatives codes, as `uform_negatives_t` numbers them. */
const negativesCodes = [0, 1];

/** The C CPU class codes past `unknown`, as `uform_cpu_class_t` numbers them. */
const cpuClassCodes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];

/** The Emscripten module surface this backend calls: the heap, the runtime helpers, and the
 *  exported C verbs. */
export interface WASMModule {
  HEAPU8: Uint8Array;
  UTF8ToString(pointer: number): string;
  addFunction(callback: (...values: number[]) => number, signature: string): number;
  removeFunction(pointer: number): void;
  _malloc(bytes: number): number;
  _free(pointer: number): void;
  _uform_arena_init(arguments_: number): void;
  _uform_arena_close(arguments_: number): void;
  _uform_arena_free(arena: number): void;
  _uform_arena_generation(arena: number): number | bigint;
  _uform_status_name(status: number): number;
  _uform_dtype_name(dtype: number): number;
  _uform_modality_name(modality: number): number;
  _uform_objective_name(objective: number): number;
  _uform_negatives_name(negatives: number): number;
  _uform_cpu_class_name(cpuClass: number): number;
  _uform_gpu_class_name(gpuClass: number): number;
  _uform_device_from_name(name: number, device: number): number;
  _uform_version_name(): number;
  _uform_capabilities_compiled(names: number, capacity: number): number;
  _uform_training_compiled(): number;
  _uform_encoder_dtypes_compiled(): number | bigint;
  _uform_capabilities_available(names: number, capacity: number): number;
  _uform_model_load_ram_buffer(arguments_: number): void;
  _uform_model_describe(arguments_: number): void;
  _uform_model_close(arguments_: number): void;
  _uform_model_free(model: number): void;
  _uform_text_encode(arguments_: number): void;
  _uform_image_encode_pixels(arguments_: number): void;
  _uform_audio_encode_samples(arguments_: number): void;
  _uform_text_choose(arguments_: number): void;
}

/** The ES module factory `uform.mjs` exports by default. */
export type WASMFactory = (options?: object) => Promise<WASMModule>;

/** A structure's size, alignment, and the offset of every field, nested
 *  ones spelled `outer.inner`. */
interface Layout {
  size: number;
  alignment: number;
  at: Record<string, number>;
}

/** Lays out the fields of a C structure in declaration order, padding each to its alignment as the
 *  C compiler does. */
function struct(fields: ReadonlyArray<readonly [string, Primitive | Layout]>): Layout {
  const at: Record<string, number> = {};
  let offset = 0;
  let alignment = 1;
  for (const [name, type] of fields) {
    const size = typeof type === "string" ? primitiveBytes[type] : type.size;
    const aligned = typeof type === "string" ? primitiveBytes[type] : type.alignment;
    offset += (aligned - (offset % aligned)) % aligned;
    at[name] = offset;
    if (typeof type !== "string") for (const [inner, place] of Object.entries(type.at)) at[`${name}.${inner}`] = offset + place;
    offset += size;
    alignment = Math.max(alignment, aligned);
  }
  return { size: offset + ((alignment - (offset % alignment)) % alignment), alignment, at };
}

const outcomeLayout = struct([["status", "enum"], ["message", "pointer"]]);
const bytesViewLayout = struct([["data", "pointer"], ["length", "size"]]);
const ramOptionsLayout = struct([["memory_domains", "pointer"], ["memory_domains_count", "size"]]);
const tapeLayout = struct([["data", "pointer"], ["offsets", "pointer"], ["dtype", "enum"]]);
const progressLayout = struct([["callback", "pointer"], ["state", "pointer"], ["steps", "size"]]);
const rowsLayout = struct([["data", "pointer"], ["stride", "size"], ["columns", "size"], ["dtype", "enum"]]);
const rowsTapeLayout = struct([["rows", rowsLayout], ["offsets", "pointer"]]);
const encodeStatsLayout = struct([["truncated", "size"], ["tokens", "size"]]);
const arenaInitLayout = struct([
  ["arena", "pointer"],
  ["executor", "pointer"],
  ["residency", "enum"],
  ["outcome", "pointer"],
]);
const closeLayout = struct([["handle", "pointer"], ["outcome", "pointer"]]);
const loadRAMBufferLayout = struct([
  ["model", "pointer"],
  ["executor", "pointer"],
  ["outcome", "pointer"],
  ["completion", "enum"],
  ["buffer", bytesViewLayout],
  ["ram", ramOptionsLayout],
  ["cpu_class_ceiling", "enum"],
  ["quantization", "enum"],
  ["progress", progressLayout],
]);
const descriptionLayout = struct([
  ["dimensions", "size"],
  ["context", "size"],
  ["quantization", "enum"],
  ["memory_usage", "size"],
  ["cpu_class", "enum"],
  ["gpu_class", "enum"],
  ["token_width", "size"],
  ["choice_temperature_groups", "size"],
]);
const describeLayout = struct([
  ["model", "pointer"],
  ["executor", "pointer"],
  ["outcome", "pointer"],
  ["completion", "enum"],
  ["description", "pointer"],
]);

/** The fields every encode structure opens with, then its inputs, then the fields
 *  it closes with. */
const encodeHead = [
  ["model", "pointer"],
  ["executor", "pointer"],
  ["outcome", "pointer"],
  ["completion", "enum"],
  ["count", "size"],
] as const;
const encodeTail = [
  ["embeddings", "pointer"],
  ["states", "pointer"],
  ["token_vectors", "pointer"],
  ["arena", "pointer"],
  ["outputs_dtype", "enum"],
  ["progress", progressLayout],
  ["stats", "pointer"],
] as const;
const textEncodeLayout = struct([...encodeHead, ["texts", tapeLayout], ...encodeTail]);
const pixelsEncodeLayout = struct([
  ...encodeHead,
  ["pixels", tapeLayout],
  ["heights", "pointer"],
  ["widths", "pointer"],
  ...encodeTail,
]);
const samplesEncodeLayout = struct([...encodeHead, ["samples", tapeLayout], ["sample_rate", "u32"], ...encodeTail]);
const textChooseLayout = struct([
  ...encodeHead,
  ["texts", tapeLayout],
  ["choices", tapeLayout],
  ["temperature_groups", "pointer"],
  ["probabilities", "pointer"],
  ["arena", "pointer"],
  ["progress", progressLayout],
  ["stats", "pointer"],
]);

/** The heap blocks one call allocates, freed together once its outputs are copied out. */
class Frame {
  readonly #module: WASMModule;
  readonly #blocks: number[] = [];

  constructor(module: WASMModule) {
    this.#module = module;
  }

  /** A zeroed block of `bytes`. */
  zeroed(bytes: number): number {
    const address = this.#module._malloc(Math.max(bytes, 4));
    if (!address) throw fail(Status.OutOfMemory, "The WebAssembly heap could not grow.");
    this.#blocks.push(address);
    this.#module.HEAPU8.fill(0, address, address + Math.max(bytes, 4));
    return address;
  }

  /** A copy of `view` on the heap. */
  copy(view: ArrayBufferView): number {
    const address = this.zeroed(view.byteLength);
    this.#module.HEAPU8.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength), address);
    return address;
  }

  /** Stores a four-byte field. */
  store(address: number, value: number): void {
    new DataView(this.#module.HEAPU8.buffer).setUint32(address, value >>> 0, true);
  }

  /** Loads a four-byte field. */
  load(address: number): number {
    return new DataView(this.#module.HEAPU8.buffer).getUint32(address, true);
  }

  free(): void {
    for (const address of this.#blocks) this.#module._free(address);
    this.#blocks.length = 0;
  }
}

/** The array type a dtype reads back as; kinds JavaScript spells no element for stay bytes. */
function viewOf(dtype: string, buffer: ArrayBuffer): ArrayBufferView {
  const half = (globalThis as { Float16Array?: new (buffer: ArrayBuffer) => ArrayBufferView }).Float16Array;
  if (dtype === "f64") return new Float64Array(buffer);
  if (dtype === "f32") return new Float32Array(buffer);
  if (dtype === "f16") return half ? new half(buffer) : new Uint16Array(buffer);
  if (dtype === "bf16") return new Uint16Array(buffer);
  if (dtype === "i8") return new Int8Array(buffer);
  return new Uint8Array(buffer);
}

/** Builds the backend over an instantiated module. */
function wasmBackend(module: WASMModule): Compiled {
  const text = (pointer: number) => (pointer ? module.UTF8ToString(pointer) : "");
  const names = (codes: number[], spell: (code: number) => number) =>
    Object.freeze(Object.fromEntries(codes.map((code) => [text(spell(code)), code])));
  const dtypes = names(dtypeCodes, module._uform_dtype_name);
  const cpuClasses = names(cpuClassCodes, module._uform_cpu_class_name);

  /** Spells a class through `spell`, or answers `null` for the unknown class. */
  const className = (spell: (code: number) => number, code: number) => (code ? text(spell(code)) : null);

  /** Closes `handle` through `verb`, as every close takes its handle, then its outcome, and
   *  answers the address of that outcome. */
  function closed(frame: Frame, verb: (arguments_: number) => void, handle: number): number {
    const outcome = frame.zeroed(outcomeLayout.size);
    const close = frame.zeroed(closeLayout.size);
    frame.store(close + closeLayout.at.handle, handle);
    frame.store(close + closeLayout.at.outcome, outcome);
    verb(close);
    return outcome;
  }

  // region: Executors and Arenas

  /** Refuses an executor that was closed, as the library does where it is told of one. */
  function refuseClosed(executor: CompiledExecutor | undefined): void {
    if (executor instanceof WASMExecutor && executor.closed)
      throw fail(Status.Uninitialized, "The executor was closed");
  }

  class WASMExecutor implements CompiledExecutor {
    static forRAM(): CompiledExecutor {
      return new WASMExecutor();
    }
    static forVRAM(): CompiledExecutor {
      throw fail(Status.Unsupported, "The WebAssembly build has no VRAM residency.");
    }
    /** The one residency this build computes in, the module's heap. */
    get residency(): Residency {
      return Residency.RAM;
    }
    /** Whether the executor refuses every later call, as the library is never told of it. */
    closed = false;
    drain(): void {
      refuseClosed(this);
    }
    close(): void {
      this.closed = true;
    }
    free(): void {
      this.closed = true;
    }
  }

  /** Throws the failure an outcome at `address` holds. */
  function check(frame: Frame, address: number): void {
    const status = frame.load(address + outcomeLayout.at.status);
    if (status === 0) return;
    const message = text(frame.load(address + outcomeLayout.at.message)) || "The operation failed";
    throw fail(text(module._uform_status_name(status)) as Status, message);
  }

  class WASMArena implements CompiledArena {
    handle = 0;
    readonly #views: WeakRef<ArrayBuffer>[] = [];

    constructor(executor?: CompiledExecutor, residency?: Residency) {
      if (executor !== undefined && !(executor instanceof WASMExecutor))
        throw fail(Status.InvalidArgument, "The 'executor' argument must be an Executor of this backend.");
      // In the order `uform_residency_t` numbers them, whose zero names none. The library is never
      // told of the executor, so an arena on one that names none is refused here
      const requested = [undefined, Residency.RAM, Residency.VRAM].indexOf(residency);
      if (requested < 0 || (executor && !requested))
        throw fail(Status.InvalidArgument, "The 'residency' argument names no residency");
      refuseClosed(executor);
      const frame = new Frame(module);
      try {
        const slot = frame.zeroed(4);
        const outcome = frame.zeroed(outcomeLayout.size);
        const init = frame.zeroed(arenaInitLayout.size);
        frame.store(init + arenaInitLayout.at.arena, slot);
        frame.store(init + arenaInitLayout.at.residency, requested);
        frame.store(init + arenaInitLayout.at.outcome, outcome);
        module._uform_arena_init(init);
        check(frame, outcome);
        this.handle = frame.load(slot);
      } finally {
        frame.free();
      }
    }

    /** The one residency this build has: the module's heap, whose outputs reach JavaScript as
     *  copies. */
    get residency(): Residency {
      if (!this.handle) throw fail(Status.Uninitialized, "The Arena was already freed");
      return Residency.RAM;
    }

    /** Detaches every copy handed out since the last rewind, as a call rewinding the
     *  arena invalidates them. */
    rewind(): void {
      for (const view of this.#views) {
        const buffer = view.deref();
        if (buffer && !buffer.detached) buffer.transfer(); // the page may have transferred it already
      }
      this.#views.length = 0;
    }

    /** Remembers `buffer`, so the next rewind or free detaches it. */
    adopt(buffer: ArrayBuffer): ArrayBuffer {
      this.#views.push(new WeakRef(buffer));
      return buffer;
    }

    /** Copies `bytes` bytes at `address` out of the heap into a buffer this arena detaches on
     *  its next rewind. */
    copy(address: number, bytes: number): ArrayBuffer {
      return this.adopt(module.HEAPU8.slice(address, address + bytes).buffer);
    }

    close(): void {
      if (!this.handle) return;
      const frame = new Frame(module);
      try {
        const outcome = closed(frame, module._uform_arena_close, this.handle);
        const status = text(module._uform_status_name(frame.load(outcome + outcomeLayout.at.status)));
        if (status !== Status.Contended) this.rewind();
        check(frame, outcome);
      } finally {
        frame.free();
      }
    }

    free(): void {
      if (!this.handle) return;
      this.rewind();
      module._uform_arena_free(this.handle);
      this.handle = 0;
    }
  }

  // endregion: Executors and Arenas

  // region: Calls

  /** Reads the rows at `address`, `count` of them, into a copy owned by `arena`. */
  function rowsAt(frame: Frame, arena: WASMArena, address: number, count: number): CompiledRows {
    const stride = frame.load(address + rowsLayout.at.stride);
    const dtype = text(module._uform_dtype_name(frame.load(address + rowsLayout.at.dtype)));
    const data = arena.copy(frame.load(address + rowsLayout.at.data), count * stride);
    return { data: viewOf(dtype, data), rows: count, columns: frame.load(address + rowsLayout.at.columns), stride, dtype };
  }

  /** Copies the `count + 1` wasm32 `size_t` offsets at `address` into 64-bit words
   *  owned by `arena`. */
  function offsetsAt(frame: Frame, arena: WASMArena, address: number, count: number): BigUint64Array {
    const offsets = new BigUint64Array(arena.adopt(new ArrayBuffer((count + 1) * 8)));
    for (let position = 0; position <= count; position++)
      offsets[position] = BigInt(frame.load(address + position * 4));
    return offsets;
  }

  /** Reads the ragged rows at `address`, `count` items of them, into copies owned by `arena`. */
  function rowsTapeAt(frame: Frame, arena: WASMArena, address: number, count: number): CompiledRowsTape {
    const offsets = offsetsAt(frame, arena, frame.load(address + rowsTapeLayout.at.offsets), count);
    return { ...rowsAt(frame, arena, address, Number(offsets[count])), offsets };
  }

  /** The tape fields of an encode structure: elements and `size_t` offsets, which a `Uint32Array`
   *  matches on wasm32. */
  type Inputs = { data: Uint8Array | Float32Array; offsets: Offsets; dtype: number };

  /** Lays `inputs` into the tape `tape` of the structure at `call`, narrowing 64-bit offsets
   *  to wasm32's `size_t`. */
  function storeTape(frame: Frame, call: number, layout: Layout, tape: string, inputs: Inputs): void {
    const given = inputs.offsets.slice(); // copied first, as another thread may write shared memory
    for (const offset of given)
      if (offset > inputs.data.length) throw fail(Status.ShapeMismatch, "The offsets reach past the end of the tape");
    const offsets = given instanceof BigUint64Array ? Uint32Array.from(given, Number) : given;
    frame.store(call + layout.at[`${tape}.data`], frame.copy(inputs.data));
    frame.store(call + layout.at[`${tape}.offsets`], frame.copy(offsets));
    frame.store(call + layout.at[`${tape}.dtype`], inputs.dtype);
  }

  /** Refuses anything but a live arena of this backend. */
  function liveArena(arena: CompiledArena): WASMArena {
    if (!(arena instanceof WASMArena))
      throw fail(Status.InvalidArgument, "The 'arena' argument must be an Arena of this backend.");
    if (!arena.handle) throw fail(Status.Uninitialized, "The Arena was already freed");
    return arena;
  }

  /** Runs `verb` on the structure at `call`, detaching the copies of the call before it once this
   *  one rewinds `arena`, which a refused one never does; a progress handler's throw cancels the
   *  call and goes to the uncaught-exception handlers, since no caller catches it. */
  function invoke(
    frame: Frame,
    verb: (arguments_: number) => void,
    call: number,
    layout: Layout,
    outcome: number,
    arena: WASMArena,
    progress: ProgressCallback | undefined,
  ): void {
    const generation = module._uform_arena_generation(arena.handle);
    const detachRewound = () => {
      if (module._uform_arena_generation(arena.handle) !== generation) arena.rewind();
    };
    let relay = 0;
    try {
      if (progress) {
        relay = module.addFunction((completed: number, total: number) => {
          detachRewound();
          try {
            return progress(completed, total) === false ? 1 : 0;
          } catch (error) {
            queueMicrotask(() => {
              throw error;
            });
            return 1;
          }
        }, "iiii");
        frame.store(call + layout.at["progress.callback"], relay);
      }
      verb(call);
      detachRewound();
      check(frame, outcome);
    } finally {
      if (relay) module.removeFunction(relay);
    }
  }

  /** Reads the report every encode and choose call fills. */
  function statsAt(frame: Frame, stats: number): CompiledEncoded["stats"] {
    return {
      truncated: frame.load(stats + encodeStatsLayout.at.truncated),
      tokens: frame.load(stats + encodeStatsLayout.at.tokens),
    };
  }

  /** Lays one encode structure out, runs it blocking, and copies its outputs out of `arena`. */
  function encode(
    model: number,
    verb: (arguments_: number) => void,
    layout: Layout,
    tape: string,
    inputs: Inputs,
    extra: (frame: Frame, arguments_: number) => void,
    arenaValue: CompiledArena,
    outputs: number,
    outputsDType: number,
    progress: ProgressCallback | undefined,
  ): CompiledEncoded {
    const arena = liveArena(arenaValue);
    const count = inputs.offsets.length - 1;
    const frame = new Frame(module);
    try {
      const call = frame.zeroed(layout.size);
      const outcome = frame.zeroed(outcomeLayout.size);
      const embeddings = outputs & 1 ? frame.zeroed(rowsLayout.size) : 0;
      const states = outputs & 2 ? frame.zeroed(rowsTapeLayout.size) : 0;
      const tokenVectors = outputs & 4 ? frame.zeroed(rowsTapeLayout.size) : 0;
      const stats = frame.zeroed(encodeStatsLayout.size);
      frame.store(call + layout.at.model, model);
      frame.store(call + layout.at.outcome, outcome);
      frame.store(call + layout.at.count, count);
      storeTape(frame, call, layout, tape, inputs);
      frame.store(call + layout.at.embeddings, embeddings);
      frame.store(call + layout.at.states, states);
      frame.store(call + layout.at.token_vectors, tokenVectors);
      frame.store(call + layout.at.arena, arena.handle);
      frame.store(call + layout.at.outputs_dtype, outputsDType);
      frame.store(call + layout.at.stats, stats);
      extra(frame, call);
      invoke(frame, verb, call, layout, outcome, arena, progress);
      const landed: CompiledEncoded = { stats: statsAt(frame, stats) };
      if (embeddings) landed.embeddings = rowsAt(frame, arena, embeddings, count);
      if (states) landed.states = rowsTapeAt(frame, arena, states, count);
      if (tokenVectors) landed.tokenVectors = rowsTapeAt(frame, arena, tokenVectors, count);
      return landed;
    } finally {
      frame.free();
    }
  }

  /** Refuses a verb that needs host decoders the browser build does not include. */
  function undecodable(): never {
    throw fail(Status.Unsupported, "The WebAssembly build decodes no media; pass decoded pixels or samples instead.");
  }

  /** Runs `call` now and answers a deferred call that is already final. */
  function settled(run: () => unknown): CompiledDeferred {
    let value: unknown;
    let failure: { error: unknown } | undefined;
    try {
      value = run();
    } catch (error) {
      failure = { error };
    }
    return {
      status: () => (failure ? ((failure.error as { code?: string }).code ?? Status.Internal) : Status.Success),
      wait: () => undefined,
      result: () => {
        if (failure) throw failure.error;
        return value;
      },
    };
  }

  /** Runs a blocking call now, or answers it as a deferred call already final. */
  function complete<Result>(
    executor: CompiledExecutor | undefined,
    completion: number,
    run: () => Result,
  ): Result | CompiledDeferred {
    const open = () => (refuseClosed(executor), run());
    return completion === 1 ? settled(open) : open();
  }

  // endregion: Calls

  // region: Models

  class WASMModel implements CompiledModel {
    handle: number;

    constructor(handle: number) {
      this.handle = handle;
    }

    static loadRAM(): CompiledModel {
      throw fail(Status.Unsupported, "The WebAssembly build has no filesystem; load the checkpoint with loadRAMBuffer.");
    }

    static loadVRAM(): CompiledModel {
      throw fail(Status.Unsupported, "The WebAssembly build has no VRAM residency.");
    }

    static loadVRAMBuffer(): CompiledModel {
      throw fail(Status.Unsupported, "The WebAssembly build has no VRAM residency.");
    }

    static loadRAMBuffer(
      buffer: ArrayBufferView,
      executor: CompiledExecutor | undefined,
      memoryDomains: number[] | undefined,
      quantization: number,
      cpuClassCeiling: string | undefined,
    ): CompiledModel {
      refuseClosed(executor);
      const ceiling = cpuClassCeiling === undefined ? 0 : cpuClasses[cpuClassCeiling];
      if (ceiling === undefined) throw fail(Status.UnknownKind, "The 'cpuClassCeiling' argument names no CPU class");
      const frame = new Frame(module);
      try {
        const slot = frame.zeroed(4);
        const outcome = frame.zeroed(outcomeLayout.size);
        const load = frame.zeroed(loadRAMBufferLayout.size);
        frame.store(load + loadRAMBufferLayout.at.model, slot);
        frame.store(load + loadRAMBufferLayout.at.outcome, outcome);
        frame.store(load + loadRAMBufferLayout.at["buffer.data"], frame.copy(buffer));
        frame.store(load + loadRAMBufferLayout.at["buffer.length"], buffer.byteLength);
        frame.store(load + loadRAMBufferLayout.at.cpu_class_ceiling, ceiling);
        frame.store(load + loadRAMBufferLayout.at.quantization, quantization);
        module._uform_model_load_ram_buffer(load);
        check(frame, outcome);
        return new WASMModel(frame.load(slot));
      } finally {
        frame.free();
      }
    }

    #live(): number {
      if (!this.handle) throw fail(Status.Uninitialized, "The model was freed");
      return this.handle;
    }

    close(): void {
      const frame = new Frame(module);
      try {
        check(frame, closed(frame, module._uform_model_close, this.handle));
      } finally {
        frame.free();
      }
    }

    free(): void {
      module._uform_model_free(this.handle);
      this.handle = 0;
    }

    describe(executor: CompiledExecutor | undefined, completion: number): CompiledDescription | CompiledDeferred {
      return complete(executor, completion, () => {
        const frame = new Frame(module);
        try {
          const outcome = frame.zeroed(outcomeLayout.size);
          const description = frame.zeroed(descriptionLayout.size);
          const describe = frame.zeroed(describeLayout.size);
          frame.store(describe + describeLayout.at.model, this.#live());
          frame.store(describe + describeLayout.at.outcome, outcome);
          frame.store(describe + describeLayout.at.description, description);
          module._uform_model_describe(describe);
          check(frame, outcome);
          return {
            dimensions: frame.load(description + descriptionLayout.at.dimensions),
            context: frame.load(description + descriptionLayout.at.context),
            quantization: text(module._uform_dtype_name(frame.load(description + descriptionLayout.at.quantization))),
            memoryUsage: frame.load(description + descriptionLayout.at.memory_usage),
            cpuClass: className(module._uform_cpu_class_name, frame.load(description + descriptionLayout.at.cpu_class)),
            gpuClass: className(module._uform_gpu_class_name, frame.load(description + descriptionLayout.at.gpu_class)),
            tokenWidth: frame.load(description + descriptionLayout.at.token_width),
            choiceTemperatureGroups: frame.load(description + descriptionLayout.at.choice_temperature_groups),
          };
        } finally {
          frame.free();
        }
      });
    }

    textEncode(
      executor: CompiledExecutor | undefined,
      completion: number,
      bytes: Uint8Array,
      offsets: Offsets,
      arena: CompiledArena,
      outputs: number,
      outputsDType: number,
      progress: ProgressCallback | undefined,
    ): CompiledEncoded | CompiledDeferred {
      const model = this.#live();
      return complete(executor, completion, () =>
        encode(
          model,
          module._uform_text_encode,
          textEncodeLayout,
          "texts",
          { data: bytes, offsets, dtype: dtypes.u8 },
          () => undefined,
          arena,
          outputs,
          outputsDType,
          progress,
        ),
      );
    }

    imageEncodePixels(
      executor: CompiledExecutor | undefined,
      completion: number,
      rgb: Uint8Array,
      offsets: Offsets,
      heights: Uint32Array,
      widths: Uint32Array,
      arena: CompiledArena,
      outputs: number,
      outputsDType: number,
      progress: ProgressCallback | undefined,
    ): CompiledEncoded | CompiledDeferred {
      const model = this.#live();
      return complete(executor, completion, () =>
        encode(
          model,
          module._uform_image_encode_pixels,
          pixelsEncodeLayout,
          "pixels",
          { data: rgb, offsets, dtype: dtypes.u8 },
          (frame, call) => {
            frame.store(call + pixelsEncodeLayout.at.heights, frame.copy(heights));
            frame.store(call + pixelsEncodeLayout.at.widths, frame.copy(widths));
          },
          arena,
          outputs,
          outputsDType,
          progress,
        ),
      );
    }

    audioEncodeSamples(
      executor: CompiledExecutor | undefined,
      completion: number,
      samples: Float32Array,
      offsets: Offsets,
      sampleRate: number,
      arena: CompiledArena,
      outputs: number,
      outputsDType: number,
      progress: ProgressCallback | undefined,
    ): CompiledEncoded | CompiledDeferred {
      const model = this.#live();
      return complete(executor, completion, () =>
        encode(
          model,
          module._uform_audio_encode_samples,
          samplesEncodeLayout,
          "samples",
          { data: samples, offsets, dtype: dtypes.f32 },
          (frame, call) => frame.store(call + samplesEncodeLayout.at.sample_rate, sampleRate),
          arena,
          outputs,
          outputsDType,
          progress,
        ),
      );
    }

    textChoose(
      executor: CompiledExecutor | undefined,
      completion: number,
      bytes: Uint8Array,
      offsets: Offsets,
      choices: Uint8Array,
      choiceOffsets: Offsets,
      temperatureGroups: Uint32Array | undefined,
      arenaValue: CompiledArena,
      progress: ProgressCallback | undefined,
    ): CompiledChosen | CompiledDeferred {
      const model = this.#live();
      return complete(executor, completion, () => {
        const arena = liveArena(arenaValue);
        const count = offsets.length - 1;
        if (choiceOffsets.length !== offsets.length)
          throw fail(Status.ShapeMismatch, "Every text needs one run of choices");
        const frame = new Frame(module);
        try {
          const call = frame.zeroed(textChooseLayout.size);
          const outcome = frame.zeroed(outcomeLayout.size);
          const probabilities = frame.zeroed(tapeLayout.size);
          const stats = frame.zeroed(encodeStatsLayout.size);
          frame.store(call + textChooseLayout.at.model, model);
          frame.store(call + textChooseLayout.at.outcome, outcome);
          frame.store(call + textChooseLayout.at.count, count);
          storeTape(frame, call, textChooseLayout, "texts", { data: bytes, offsets, dtype: dtypes.u8 });
          storeTape(frame, call, textChooseLayout, "choices", { data: choices, offsets: choiceOffsets, dtype: dtypes.u8 });
          if (temperatureGroups)
            frame.store(call + textChooseLayout.at.temperature_groups, frame.copy(temperatureGroups));
          frame.store(call + textChooseLayout.at.probabilities, probabilities);
          frame.store(call + textChooseLayout.at.arena, arena.handle);
          frame.store(call + textChooseLayout.at.stats, stats);
          invoke(frame, module._uform_text_choose, call, textChooseLayout, outcome, arena, progress);
          const landed = offsetsAt(frame, arena, frame.load(probabilities + tapeLayout.at.offsets), count);
          const total = Number(landed[count]);
          const data = arena.copy(frame.load(probabilities + tapeLayout.at.data), total * 4);
          return { probabilities: new Float32Array(data), offsets: landed, stats: statsAt(frame, stats) };
        } finally {
          frame.free();
        }
      });
    }

    imageEncode(): CompiledEncoded {
      return undecodable();
    }

    videoEncode(): CompiledEncoded {
      return undecodable();
    }

    audioEncode(): CompiledEncoded {
      return undecodable();
    }
  }

  // endregion: Models

  /** Refuses every name, as this backend drives no GPU: a malformed one first. */
  function deviceFromName(name: string): number {
    const frame = new Frame(module);
    try {
      const spelled = new TextEncoder().encode(name);
      const view = frame.zeroed(bytesViewLayout.size);
      frame.store(view + bytesViewLayout.at.data, frame.copy(spelled));
      frame.store(view + bytesViewLayout.at.length, spelled.byteLength);
      const device = frame.zeroed(4);
      const status = module._uform_device_from_name(view, device);
      if (status === 0) return frame.load(device);
      throw fail(text(module._uform_status_name(status)) as Status, "The name spells no GPU this process drives");
    } finally {
      frame.free();
    }
  }

  /** The list `read` writes, in a heap block grown until it fits. */
  function readNames(read: (names: number, capacity: number) => number): string {
    const frame = new Frame(module);
    try {
      for (let capacity = 64; ; capacity *= 2) {
        const names = frame.zeroed(capacity);
        if (read(names, capacity) + 1 < capacity) return text(names);
      }
    } finally {
      frame.free();
    }
  }

  const unsupported = () => {
    throw fail(Status.Unsupported, "Training needs GPUs, which the WebAssembly build never reaches.");
  };

  return {
    Executor: WASMExecutor,
    Arena: WASMArena,
    CompiledModel: WASMModel,
    CompiledMesh: { bootstrap: unsupported },
    CompiledTrainer: { initVRAM: unsupported },
    dtypes,
    modalities: names(modalityCodes, module._uform_modality_name),
    objectives: names(objectiveCodes, module._uform_objective_name),
    negatives: names(negativesCodes, module._uform_negatives_name),
    version: () => text(module._uform_version_name()),
    capabilitiesCompiled: () => readNames(module._uform_capabilities_compiled),
    trainingCompiled: () => module._uform_training_compiled() !== 0,
    encoderDTypesCompiled: () => BigInt.asUintN(64, BigInt(module._uform_encoder_dtypes_compiled())),
    capabilitiesAvailable: () => readNames(module._uform_capabilities_available),
    gpuDevices: () => [],
    deviceFromName,
  };
}

/**
 *  Instantiates the WebAssembly module and binds it, so every class made afterwards runs
 *  on it. Binding-only.
 *
 *  @param factory - The `uform.mjs` factory, or the URL to import it from; absent imports the
 *      copy the package ships beside this module.
 */
export async function initialize(factory?: WASMFactory | string): Promise<void> {
  let create = factory;
  if (typeof create !== "function") {
    const specifier: string = create ?? "../wasm/uform.mjs";
    create = ((await import(specifier)) as { default: WASMFactory }).default;
  }
  bind(wasmBackend(await create()));
}

export {
  Arena,
  ArenaView,
  Deferred,
  DType,
  Executor,
  LateInteractionSide,
  Library,
  Modality,
  Mood,
  Negatives,
  Objective,
  PairLossForm,
  Residency,
  Status,
  deviceFromName,
} from "./types.js";
export type {
  ExecutorForRAMConfig,
  ExecutorForVRAMConfig,
  GPUDevice,
  GPUVendor,
  MultimemTier,
  StatusError,
} from "./types.js";
export { Outputs, Rows, RowsTape, Tape } from "./encode.js";
export type { Chosen, EncodeConfig, EncodeStats, Encoded, Pixels, TapeView, TextChooseConfig } from "./encode.js";
export { Model, ModelDeferredOn, ModelOn } from "./model.js";
export type { ModelDescription, ModelLoadRAMConfig, ModelLoadVRAMConfig } from "./model.js";
export { Mesh, Trainer, TrainerDeferredOn } from "./train.js";
export type { Offsets, ProgressCallback } from "./library.js";
