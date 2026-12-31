/**
 *  @file javascript/encode.ts
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The forward passes: text, images, video and audio in, pooled embeddings, per-token
 *      states and token vectors out, one verb per input form, and the text choices, each body
 *      written once for every receiver.
 */
import type {
  CompiledChosen,
  CompiledEncoded,
  CompiledModel,
  CompiledRows,
  CompiledRowsTape,
  Completion,
  Offsets,
  ProgressCallback,
} from "./library.js";
import { Arena, ArenaView, type Call, DType, Executor, Status, callOf, dtypeCode, fail } from "./types.js";

/**
 *  The surfaces an encode call keeps, combined with `|`. The C verb fills whichever of
 *  `embeddings`, `states` and `token_vectors` is non-`NULL`, and these flags decide which
 *  it is handed.
 *  @enum {number}
 *  @readonly
 */
export enum Outputs {
  /** One pooled embedding per item. */
  Embeddings = 1,
  /** The final-norm states, one row per token kept after truncation. */
  States = 2,
  /** The token head's unit vectors, one row per token kept, `tokenWidth` wide; `unsupported`
   *  without a token head. */
  TokenVectors = 4,
}

/** Optional per-call settings of every encode verb. */
export interface EncodeConfig {
  /** The surfaces to keep; absent keeps `Outputs.Embeddings` alone. */
  outputs?: number;
  /** The dtype every output lands as; absent lands `f32`, which a `Float32Array` reads. */
  outputsDType?: DType;
  /** Hears the items encoded so far and may stop the call by answering `false`; only a model's own
   *  verbs, which run on the calling thread, take one. */
  progress?: ProgressCallback;
  /** Overwritten with the call's counts once a caller has its answer. */
  stats?: Partial<EncodeStats>;
}

/** One decoded image: `ImageData` as a canvas hands it out, or interleaved RGB or RGBA bytes
 *  with their shape. */
export interface Pixels {
  /** Rows end to end, three or four bytes per pixel. */
  data: Uint8Array | Uint8ClampedArray;
  /** Pixels per row. */
  width: number;
  /** Rows. */
  height: number;
}

/** What a call of any modality reports beside its outputs. Mirrors `uform_encode_stats_t`. */
export interface EncodeStats {
  /** Items cut at the model's context. */
  truncated: number;
  /** Tokens the call encoded, after truncation: bytes, patches, tubes or frames. */
  tokens: number;
}

/**
 *  Rows a call landed in its arena. Mirrors a `uform_rows_view_t` output.
 *
 *  `data` is a `Float32Array` for `f32`, a `Float16Array` for `f16` where the runtime has one, a
 *  `Uint16Array` for `bf16`, and raw bytes for the kinds JavaScript spells no element for.
 */
export class Rows extends ArenaView {
  /** Rows written. */
  readonly rows: number;
  /** Values in each row, the model's dimensions. */
  readonly columns: number;
  /** Bytes between consecutive rows. */
  readonly stride: number;
  /** The dtype the rows landed as. */
  readonly dtype: DType;
  readonly #data: ArrayBufferView | null;

  /** Made by a verb, never directly. */
  constructor(landed: CompiledRows) {
    super();
    this.#data = landed.data;
    this.rows = landed.rows;
    this.columns = landed.columns;
    this.stride = landed.stride;
    this.dtype = landed.dtype as DType;
  }

  /** Every row, laid `stride` bytes apart. */
  get data(): ArrayBufferView {
    return this.live(this.#data);
  }

  /** Views row `row` without copying. Binding-only. */
  row(row: number): ArrayBufferView {
    if (!Number.isInteger(row) || row < 0 || row >= this.rows)
      throw fail(Status.InvalidArgument, `No row ${row} in a run of ${this.rows}.`);
    const data = this.data as Uint8Array;
    const unit = data.BYTES_PER_ELEMENT;
    return data.subarray((row * this.stride) / unit, ((row + 1) * this.stride) / unit);
  }
}

/**
 *  The final-norm states or the token vectors a call landed in its arena: rows end to end, item `i`
 *  spanning rows `offsets[i]` up to `offsets[i + 1]`. Mirrors `uform_rows_tape_view_t`.
 */
export class RowsTape extends ArenaView {
  /** Every item's rows, end to end. */
  readonly rows: Rows;
  readonly #offsets: BigUint64Array | null;

  /** Made by a verb, never directly. */
  constructor(landed: CompiledRowsTape) {
    super();
    this.rows = new Rows(landed);
    this.#offsets = landed.offsets;
  }

  /** The `count + 1` row offsets, the last of them the total. */
  get offsets(): BigUint64Array {
    return this.live(this.#offsets);
  }

  /** Views the rows of item `item` without copying. Binding-only. */
  item(item: number): ArrayBufferView {
    const offsets = this.offsets;
    if (!Number.isInteger(item) || item < 0 || item + 1 >= offsets.length)
      throw fail(Status.InvalidArgument, `No item ${item} in a run of ${offsets.length - 1}.`);
    const data = this.rows.data as Uint8Array;
    const unit = data.BYTES_PER_ELEMENT;
    const stride = this.rows.stride / unit;
    return data.subarray(Number(offsets[item]) * stride, Number(offsets[item + 1]) * stride);
  }
}

/** The surfaces one encode call kept, present as they were asked for. */
export interface Encoded {
  /** One pooled embedding per item. */
  embeddings?: Rows;
  /** The final-norm states of every item. */
  states?: RowsTape;
  /** The token head's unit vectors of every item, sharing the states' offsets. */
  tokenVectors?: RowsTape;
}

/** Lifts a backend's answer into the binding's views. */
function encodedOf(landed: CompiledEncoded): Encoded {
  return {
    embeddings: landed.embeddings && new Rows(landed.embeddings),
    states: landed.states && new RowsTape(landed.states),
    tokenVectors: landed.tokenVectors && new RowsTape(landed.tokenVectors),
  };
}

/**
 *  One probability per choice a choose call landed in its arena, in the choices' order:
 *  item `i` spans `offsets[i]` up to `offsets[i + 1]`. Mirrors the `probabilities`
 *  output of `uform_text_choose_t`.
 */
export class Tape extends ArenaView {
  readonly #data: Float32Array | null;
  readonly #offsets: BigUint64Array | null;

  /** Made by a verb, never directly. */
  constructor(landed: CompiledChosen) {
    super();
    this.#data = landed.probabilities;
    this.#offsets = landed.offsets;
  }

  /** Every item's probabilities, end to end. */
  get data(): Float32Array {
    return this.live(this.#data);
  }

  /** The `count + 1` offsets, the last of them the total. */
  get offsets(): BigUint64Array {
    return this.live(this.#offsets);
  }

  /** Views the probabilities of item `item` without copying. Binding-only. */
  item(item: number): Float32Array {
    const offsets = this.offsets;
    if (!Number.isInteger(item) || item < 0 || item + 1 >= offsets.length)
      throw fail(Status.InvalidArgument, `No item ${item} in a run of ${offsets.length - 1}.`);
    return this.data.subarray(Number(offsets[item]), Number(offsets[item + 1]));
  }
}

/** Optional per-call settings of `textChoose`. */
export interface TextChooseConfig {
  /** The question type of each item, below the model's `choiceTemperatureGroups`; absent puts every
   *  item in group 0. */
  temperatureGroups?: Uint32Array | number[];
  /** Hears the items scored so far and may stop the call by answering `false`; only a model's own
   *  verbs take one. */
  progress?: ProgressCallback;
  /** Overwritten with the call's counts once a caller has its answer. */
  stats?: Partial<EncodeStats>;
}

/** What one choose call landed. */
export interface Chosen {
  /** One probability per choice, summing to one per item that offers any. */
  probabilities: Tape;
}

/** A ragged batch packed as the C interface reads it: elements end to end, and `count + 1` offsets
 *  into them. Mirrors `uform_tape_view_t`.
 *
 *  Every verb taking an array of entries also takes a packed tape, which the Node addon reads in
 *  place when its offsets are a `BigUint64Array`, so it must stay unchanged until the call is
 *  final; an array of entries is first gathered into one tape, the one copy that path makes. The
 *  {@link Tape} a choice answers reads as one, so it trains `choiceTargets` as it lands. */
export interface TapeView<Elements extends Uint8Array | Float32Array> {
  data: Elements;
  offsets: Offsets;
}

/** Passes a packed tape of `elements` through as it is, refusing anything that is neither one nor
 *  an array of entries. */
function packed<Elements extends Uint8Array | Float32Array>(
  tape: TapeView<Elements>,
  elements: new (length: number) => Elements,
): TapeView<Elements> {
  const offsets = tape?.offsets;
  if (!(tape?.data instanceof elements) || !(offsets instanceof BigUint64Array || offsets instanceof Uint32Array))
    throw fail(Status.InvalidArgument, "A batch is an array of entries, or a tape of data and offsets.");
  if (!offsets.length) throw fail(Status.InvalidArgument, "A tape holds one more offset than entries.");
  return tape;
}

/** Lays `entries` end to end, each measured by `length` and copied by `place`. */
function tapeOf<Entry, Elements extends Uint8Array | Float32Array>(
  entries: readonly Entry[],
  length: (entry: Entry) => number,
  allocate: (elements: number) => Elements,
  place: (data: Elements, entry: Entry, at: number) => void,
): TapeView<Elements> {
  if (!Array.isArray(entries)) throw fail(Status.InvalidArgument, "A batch is an array of entries.");
  const offsets = new BigUint64Array(entries.length + 1);
  let total = 0;
  for (let entry = 0; entry < entries.length; entry++) offsets[entry + 1] = BigInt((total += length(entries[entry])));
  const data = allocate(total);
  for (let entry = 0; entry < entries.length; entry++) place(data, entries[entry], Number(offsets[entry]));
  return { data, offsets };
}

/** Lays UTF-8 texts or byte runs end to end, so text and every encoded-file verb share one tape, or
 *  passes a packed tape through as it is. */
export function bytesTape(entries: readonly (string | Uint8Array)[] | TapeView<Uint8Array>): TapeView<Uint8Array> {
  if (!Array.isArray(entries)) return packed(entries as TapeView<Uint8Array>, Uint8Array);
  const encoder = new TextEncoder();
  const encoded = entries.map((entry) => (typeof entry === "string" ? encoder.encode(entry) : entry));
  for (const entry of encoded)
    if (!(entry instanceof Uint8Array)) throw fail(Status.InvalidArgument, "Every entry is a string or a Uint8Array.");
  return tapeOf(
    encoded,
    (entry) => entry.byteLength,
    (elements) => new Uint8Array(elements),
    (data, entry, at) => data.set(entry, at),
  );
}

/** Lays decoded images end to end as interleaved RGB, dropping the alpha of RGBA entries
 *  such as `ImageData`. */
function pixelsTape(images: readonly Pixels[]): TapeView<Uint8Array> & { heights: Uint32Array; widths: Uint32Array } {
  const heights = new Uint32Array(images.length);
  const widths = new Uint32Array(images.length);
  images.forEach((image, position) => {
    const pixels = image.width * image.height;
    if (image.data.length !== pixels * 3 && image.data.length !== pixels * 4)
      throw fail(Status.ShapeMismatch, `Image ${position} holds neither RGB nor RGBA of its width and height.`);
    heights[position] = image.height;
    widths[position] = image.width;
  });
  const tape = tapeOf(
    images,
    (image) => image.width * image.height * 3,
    (elements) => new Uint8Array(elements),
    (data, image, at) => {
      const pixels = image.width * image.height;
      if (image.data.length === pixels * 3) return data.set(image.data, at);
      for (let pixel = 0; pixel < pixels; pixel++) {
        data[at + pixel * 3] = image.data[pixel * 4];
        data[at + pixel * 3 + 1] = image.data[pixel * 4 + 1];
        data[at + pixel * 3 + 2] = image.data[pixel * 4 + 2];
      }
    },
  );
  return { ...tape, heights, widths };
}

/** Lays mono recordings or other runs of floats end to end, or passes a packed tape through as it
 *  is. */
export function samplesTape(recordings: readonly Float32Array[] | TapeView<Float32Array>): TapeView<Float32Array> {
  if (!Array.isArray(recordings)) return packed(recordings as TapeView<Float32Array>, Float32Array);
  for (const recording of recordings)
    if (!(recording instanceof Float32Array)) throw fail(Status.InvalidArgument, "Every recording is a Float32Array.");
  return tapeOf(
    recordings,
    (recording) => recording.length,
    (elements) => new Float32Array(elements),
    (data, recording, at) => data.set(recording, at),
  );
}

/** Lands one encode call's surfaces in `arena`, the tape already laid out by the verb. */
function encodeCall(
  run: (completion: Completion, ...landing: [Arena["compiled"], number, number, ProgressCallback | undefined]) => unknown,
  arena: Arena,
  config: EncodeConfig,
): Call<Encoded> {
  if (!(arena instanceof Arena)) throw fail(Status.InvalidArgument, "The 'arena' argument must be an Arena.");
  const outputs = config.outputs ?? Outputs.Embeddings;
  const dtype = dtypeCode(config.outputsDType ?? DType.F32);
  const { stats } = config;
  return callOf(
    (completion) => run(completion, arena.compiled, outputs, dtype, config.progress),
    (landed: CompiledEncoded) => {
      if (stats) Object.assign(stats, landed.stats);
      return encodedOf(landed);
    },
  );
}

/** The body of every receiver's `textEncode`. */
export function modelTextEncode(
  model: CompiledModel,
  executor: Executor | undefined,
  texts: readonly (string | Uint8Array)[] | TapeView<Uint8Array>,
  arena: Arena,
  config: EncodeConfig,
): Call<Encoded> {
  const tape = bytesTape(texts);
  const on = executor?.compiled;
  return encodeCall(
    (completion, ...landing) => model.textEncode(on, completion, tape.data, tape.offsets, ...landing),
    arena,
    config,
  );
}

/** The body of every receiver's `textChoose`. */
export function modelTextChoose(
  model: CompiledModel,
  executor: Executor | undefined,
  texts: readonly (string | Uint8Array)[] | TapeView<Uint8Array>,
  choices: readonly (string | Uint8Array)[] | TapeView<Uint8Array>,
  arena: Arena,
  config: TextChooseConfig,
): Call<Chosen> {
  if (!(arena instanceof Arena)) throw fail(Status.InvalidArgument, "The 'arena' argument must be an Arena.");
  const states = bytesTape(texts);
  const legal = bytesTape(choices);
  const groups = config.temperatureGroups;
  const temperatureGroups = groups === undefined || groups instanceof Uint32Array ? groups : Uint32Array.from(groups);
  const on = executor?.compiled;
  const { stats } = config;
  return callOf(
    (completion) =>
      model.textChoose(
        on,
        completion,
        states.data,
        states.offsets,
        legal.data,
        legal.offsets,
        temperatureGroups,
        arena.compiled,
        config.progress,
      ),
    (landed: CompiledChosen) => {
      if (stats) Object.assign(stats, landed.stats);
      return { probabilities: new Tape(landed) };
    },
  );
}

/** The body of every receiver's `imageEncode`. */
export function modelImageEncode(
  model: CompiledModel,
  executor: Executor | undefined,
  images: readonly Uint8Array[] | TapeView<Uint8Array>,
  arena: Arena,
  config: EncodeConfig,
): Call<Encoded> {
  const tape = bytesTape(images);
  const on = executor?.compiled;
  return encodeCall(
    (completion, ...landing) => model.imageEncode(on, completion, tape.data, tape.offsets, ...landing),
    arena,
    config,
  );
}

/** The body of every receiver's `imageEncodePixels`. */
export function modelImageEncodePixels(
  model: CompiledModel,
  executor: Executor | undefined,
  images: readonly Pixels[],
  arena: Arena,
  config: EncodeConfig,
): Call<Encoded> {
  const tape = pixelsTape(images);
  const on = executor?.compiled;
  return encodeCall(
    (completion, ...landing) =>
      model.imageEncodePixels(on, completion, tape.data, tape.offsets, tape.heights, tape.widths, ...landing),
    arena,
    config,
  );
}

/** The body of every receiver's `videoEncode`. */
export function modelVideoEncode(
  model: CompiledModel,
  executor: Executor | undefined,
  videos: readonly Uint8Array[] | TapeView<Uint8Array>,
  arena: Arena,
  config: EncodeConfig,
): Call<Encoded> {
  const tape = bytesTape(videos);
  const on = executor?.compiled;
  return encodeCall(
    (completion, ...landing) => model.videoEncode(on, completion, tape.data, tape.offsets, ...landing),
    arena,
    config,
  );
}

/** The body of every receiver's `audioEncode`. */
export function modelAudioEncode(
  model: CompiledModel,
  executor: Executor | undefined,
  recordings: readonly Uint8Array[] | TapeView<Uint8Array>,
  arena: Arena,
  config: EncodeConfig,
): Call<Encoded> {
  const tape = bytesTape(recordings);
  const on = executor?.compiled;
  return encodeCall(
    (completion, ...landing) => model.audioEncode(on, completion, tape.data, tape.offsets, ...landing),
    arena,
    config,
  );
}

/** The body of every receiver's `audioEncodeSamples`. */
export function modelAudioEncodeSamples(
  model: CompiledModel,
  executor: Executor | undefined,
  recordings: readonly Float32Array[] | TapeView<Float32Array>,
  sampleRate: number,
  arena: Arena,
  config: EncodeConfig,
): Call<Encoded> {
  const tape = samplesTape(recordings);
  const on = executor?.compiled;
  return encodeCall(
    (completion, ...landing) =>
      model.audioEncodeSamples(on, completion, tape.data, tape.offsets, sampleRate, ...landing),
    arena,
    config,
  );
}
