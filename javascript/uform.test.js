/**
 *  @file javascript/uform.test.js
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The binding suite: the Node addon first, then the WebAssembly module under Node, both
 *      over whichever C library the build linked.
 *
 *  The checkpoint is the one `UFORM_TEST_CHECKPOINT` names, or else stand-in bytes only the stub
 *  loads, so widths come from the model's description and only text, where every byte is a token,
 *  pins exact token counts.
 */
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const zlib = require("node:zlib");
const uform = require("@unum-cloud/uform");

const { Arena, DType, Executor, Library, Model, Outputs, Residency, Status } = uform;
const named = process.env.UFORM_TEST_CHECKPOINT;
const checkpointPath = named || path.join(fs.mkdtempSync(path.join(os.tmpdir(), "uform-")), "model.safetensors");
if (!named) fs.writeFileSync(checkpointPath, Buffer.from("a stand-in checkpoint"));
/** Whether this build's UFORM_ENCODER_DTYPES keeps a dtype, which the mask counts by its number
 *  in C; a left-out one loads as unsupported. */
const keeps = (dtype) => ((Library.encoderDTypesCompiled >> { bf16: 3n, e4m3: 6n }[dtype]) & 1n) === 1n;
const needsBf16 = keeps(DType.BF16) ? false : "needs bf16 in UFORM_ENCODER_DTYPES";
const described = needsBf16 ? null : Model.loadRAM(checkpointPath);
const { dimensions, context, tokenWidth, choiceTemperatureGroups } = described ? described.describe() : {};
described?.free();

const leftOut = [DType.BF16, DType.E4M3].filter((dtype) => !keeps(dtype));
const keepsBoth = leftOut.length ? false : "needs a left-out dtype";

const wasmModule = path.join(__dirname, "dist", "wasm", "uform.mjs");
const wasmSkip = fs.existsSync(wasmModule) ? false : "run `npm run build-wasm` first";

// Whether `verb` throws an error whose `code` is `status`.
function throwsStatus(verb, status) {
  assert.throws(verb, (error) => error.code === status, `expected ${status}`);
}

/** Embeddings the addon computed, which the WebAssembly module must match up to its rounding. */
const reference = {};

test("names come from the C tables", () => {
  assert.match(Library.version, /^4\./);
  assert.ok(Library.capabilitiesCompiled.length > 0 && Library.capabilitiesAvailable.length > 0);
  assert.strictEqual(DType.BF16, "bf16");
  assert.strictEqual(uform.Modality.Video, "video");
  assert.strictEqual(uform.PairLossForm.Ranked, "ranked");
  assert.strictEqual(uform.LateInteractionSide.QueryAndDocument, "query-and-document");
  assert.strictEqual(uform.Objective.Joint, "joint");
});

test("progress runs on the calling thread, and stops or reports its throw uncaught", { skip: needsBf16 }, () => {
  using model = Model.loadRAM(checkpointPath);
  using arena = new Arena();
  const heard = [];
  model.textEncode(["a", "b", "c", "d"], arena, { progress: (completed, total) => void heard.push([completed, total]) });
  assert.deepStrictEqual(heard.at(-1), [4, 4]);
  throwsStatus(() => model.textEncode(["a", "b"], arena, { progress: () => false }), Status.Cancelled);
  const reported = [];
  // The runner's own handler would fail the test, so only this one listens meanwhile.
  const runners = process.rawListeners("uncaughtException");
  process.removeAllListeners("uncaughtException");
  process.on("uncaughtException", (error) => reported.push(error));
  try {
    throwsStatus(
      () =>
        model.textEncode(["a", "b"], arena, {
          progress: () => {
            throw new RangeError("from the handler");
          },
        }),
      Status.Cancelled,
    );
  } finally {
    process.removeAllListeners("uncaughtException");
    for (const runner of runners) process.on("uncaughtException", runner);
  }
  assert.ok(reported.length === 1 && reported[0] instanceof RangeError);
  using executor = Executor.forRAM();
  throwsStatus(() => model.on(executor).textEncode(["a"], arena, { progress: () => true }), Status.InvalidArgument);
});

test("class ceilings take their C names and fall to the best class under them, and the GPU listing answers", { skip: needsBf16 }, () => {
  for (const device of Library.gpuDevices) assert.strictEqual(typeof device.gpuClass, "string");
  throwsStatus(() => uform.deviceFromName("cuda"), Status.InvalidArgument);
  throwsStatus(() => uform.deviceFromName("cuda:4096"), Status.Device);
  const classesOf = (options) => {
    using model = Model.loadRAM(checkpointPath, options);
    const { cpuClass, gpuClass } = model.describe();
    return { cpuClass, gpuClass };
  };
  const uncapped = classesOf();
  const isMonoversioned = uncapped.cpuClass === "monoversioned";
  // A ceiling of another family shares only the serial floor with this CPU.
  const ceilings = ["serial", process.arch === "x64" ? "apple-m2" : "intel-haswell"];
  let capped = null;
  try {
    capped = Executor.forRAM({ cpuClassCeiling: "serial" });
  } catch (error) {
    assert.ok(isMonoversioned && error.code === Status.Unsupported, error);
  }
  if (capped) {
    const floor = { cpuClass: isMonoversioned ? "monoversioned" : "serial", gpuClass: null };
    assert.deepStrictEqual(classesOf({ executor: capped }), uncapped); // its ceiling limits its threads alone
    for (const cpuClassCeiling of ceilings) assert.deepStrictEqual(classesOf({ cpuClassCeiling }), floor);
    capped.free();
  } else
    for (const cpuClassCeiling of ceilings)
      throwsStatus(() => Model.loadRAM(checkpointPath, { cpuClassCeiling }), Status.Unsupported);
  throwsStatus(() => Model.loadRAM(checkpointPath, { cpuClassCeiling: "intel-pentium" }), Status.InvalidArgument);
});

test("executors: RAM spawns, while VRAM without a device refuses", () => {
  const executor = Executor.forRAM({ threads: 2 });
  assert.strictEqual(executor.residency, Residency.RAM);
  executor.drain(uform.Mood.Spinning);
  throwsStatus(() => executor.drain("dozing"), Status.InvalidArgument);
  executor.free();
  executor.free();
  assert.strictEqual(executor.residency, Residency.RAM);
  throwsStatus(() => new Arena(executor, Residency.RAM), Status.Uninitialized);
  throwsStatus(() => Executor.forVRAM({ devices: [Library.gpuDevices.length] }), Status.Device);
  assert.throws(() => new Executor(Symbol(), {}), (error) => error.code === Status.InvalidArgument);
});

test("arenas keep the residency they were made with, and must name one on an executor", () => {
  using arena = new Arena();
  arena.compiled[Symbol.dispose](); // closes, as a freed arena names no residency
  assert.strictEqual(arena.residency, Residency.RAM);
  arena.free();
  throwsStatus(() => arena.residency, Status.Uninitialized);
  using executor = Executor.forRAM({ threads: 2 });
  using host = new Arena(executor, Residency.RAM);
  assert.strictEqual(host.residency, Residency.RAM);
  throwsStatus(() => new Arena(executor, Residency.VRAM), Status.Device);
  for (const unnamed of [undefined, "unknown", "RAM", 1])
    throwsStatus(() => new Arena(executor, unnamed), Status.InvalidArgument);
});

test("models load from paths and buffers and describe themselves", { skip: needsBf16 }, () => {
  const model = Model.loadRAM(checkpointPath);
  const description = model.describe();
  assert.ok(description.dimensions > 0 && description.context > 0);
  assert.strictEqual(description.quantization, DType.BF16);
  const quantization = keeps(DType.E4M3) ? DType.E4M3 : DType.BF16;
  const buffered = Model.loadRAMBuffer(fs.readFileSync(checkpointPath), { quantization });
  assert.strictEqual(buffered.describe().quantization, quantization);
  assert.strictEqual(buffered.describe().dimensions, dimensions);
  throwsStatus(() => Model.loadRAM(checkpointPath + ".missing"), Status.IO);
  throwsStatus(() => Model.loadRAM(checkpointPath, { quantization: DType.F32 }), Status.Unsupported);
  throwsStatus(() => Model.loadVRAM(checkpointPath, { devices: [] }), Status.InvalidArgument);
  throwsStatus(() => Model.loadVRAM(checkpointPath, { devices: [Library.gpuDevices.length] }), Status.Device);
  buffered.free();
  throwsStatus(() => buffered.describe(), Status.Uninitialized);
  model.close();
  throwsStatus(() => model.describe(), Status.Uninitialized);
  model.close();
  model.free();
});

test("loads in a dtype UFORM_ENCODER_DTYPES leaves out throw unsupported", { skip: keepsBoth }, () => {
  for (const quantization of leftOut) {
    throwsStatus(() => Model.loadRAM(checkpointPath, { quantization }), Status.Unsupported);
  }
});

test(
  "a GPU arena serves only its own executor's calls, and host pages no call on a GPU",
  { skip: needsBf16 || (Library.gpuDevices.length === 0 && "needs a GPU") },
  () => {
    using model = Model.loadRAM(checkpointPath);
    using gpu = Executor.forVRAM({ devices: [0] });
    using second = Executor.forVRAM({ devices: [0] });
    using host = Executor.forRAM({ threads: 2 });
    const pairs = [Residency.RAM, Residency.VRAM].flatMap((residency) => [
      [model, new Arena(gpu, residency)],
      [model.on(second), new Arena(gpu, residency)],
    ]);
    pairs.push([model.on(gpu), new Arena(host, Residency.RAM)]);
    for (const [receiver, arena] of pairs) throwsStatus(() => receiver.textEncode(["a"], arena), Status.Device);
  },
);

test(
  "a GPU's rows match the host's in an arena in RAM, and throw from one in VRAM, but on Apple",
  { skip: needsBf16 || (Library.gpuDevices.length === 0 && "needs a GPU") },
  () => {
    const texts = ["a caption", "another, longer caption"];
    using host = Model.loadRAM(checkpointPath);
    const expected = host.textEncode(texts, new Arena()).embeddings;
    using gpu = Executor.forVRAM({ devices: [0] });
    using model = Model.loadVRAM(checkpointPath, { executor: gpu, devices: [0] });
    assert.strictEqual(gpu.residency, Residency.VRAM);
    using inRAM = new Arena(gpu, Residency.RAM);
    const landed = model.on(gpu).textEncode(texts, inRAM).embeddings;
    for (const item of texts.keys()) {
      const [row, other] = [expected.row(item), landed.row(item)];
      const difference = row.reduce((sum, value, column) => sum + (value - other[column]) ** 2, 0);
      assert.ok(Math.sqrt(difference / row.reduce((sum, value) => sum + value ** 2, 0)) <= 0.05);
    }
    using inVRAM = new Arena(gpu, Residency.VRAM);
    assert.strictEqual(inVRAM.residency, Residency.VRAM);
    const devices = Library.gpuDevices;
    if (devices[0].vendor !== "apple") throwsStatus(() => model.on(gpu).textEncode(texts, inVRAM), Status.Device);
  },
);

test("text lands embeddings and states with Arrow offsets and stats", { skip: needsBf16 }, () => {
  using model = Model.loadRAM(checkpointPath);
  using arena = new Arena();
  const texts = ["hello", "", "a".repeat(context + 88)];
  const stats = {};
  const encoded = model.textEncode(texts, arena, { outputs: Outputs.Embeddings | Outputs.States, stats });
  assert.deepStrictEqual(stats, { truncated: 1, tokens: 5 + 0 + context });
  assert.strictEqual(encoded.embeddings.rows, 3);
  assert.strictEqual(encoded.embeddings.columns, dimensions);
  assert.ok(encoded.embeddings.data instanceof Float32Array);
  assert.strictEqual(encoded.embeddings.data.length, 3 * dimensions);
  assert.deepStrictEqual([...encoded.states.offsets], [0n, 5n, 5n, BigInt(5 + context)]);
  assert.strictEqual(encoded.states.rows.rows, 5 + context);
  assert.strictEqual(encoded.states.item(0).length, 5 * dimensions);
  assert.strictEqual(encoded.states.item(1).length, 0);
  reference.hello = Array.from(encoded.embeddings.row(0));
  const alone = model.textEncode(["hello"], new Arena());
  assert.strictEqual(alone.states, undefined);
  assert.deepStrictEqual(Array.from(alone.embeddings.row(0)), reference.hello);
  const packed = model.textEncode({ data: Buffer.from("hello"), offsets: Uint32Array.of(0, 5) }, new Arena());
  assert.deepStrictEqual(Array.from(packed.embeddings.row(0)), reference.hello);
  throwsStatus(() => model.textEncode({ data: Buffer.from("hello"), offsets: [0, 5] }, arena), Status.InvalidArgument);
  throwsStatus(() => model.textEncode(["hello"], arena, { outputs: 0 }), Status.InvalidArgument);
  throwsStatus(() => model.textEncode(["hello"], arena, { outputsDType: DType.I8 }), Status.Unsupported);
  const halves = model.textEncode(["hello"], arena, { outputsDType: DType.BF16 });
  assert.ok(halves.embeddings.data instanceof Uint16Array);
  assert.strictEqual(halves.embeddings.stride, dimensions * 2);
});

test("a call detaches the views of the call before it, unless refused at once", { skip: needsBf16 }, () => {
  using model = Model.loadRAM(checkpointPath);
  const arena = new Arena();
  const kept = new Arena();
  const first = model.textEncode(["first"], arena);
  const elsewhere = model.textEncode(["elsewhere"], kept);
  const view = first.embeddings.data;
  throwsStatus(() => model.textEncode(["refused"], arena, { outputs: 0 }), Status.InvalidArgument);
  assert.strictEqual(view.length, dimensions);
  model.textEncode(["second"], arena, { progress: () => void assert.strictEqual(view.length, 0) });
  assert.strictEqual(view.length, 0);
  throwsStatus(() => first.embeddings.data, Status.InvalidArgument);
  assert.strictEqual(elsewhere.embeddings.data.length, dimensions);
  arena.free();
  arena.free();
  throwsStatus(() => model.textEncode(["third"], arena), Status.Uninitialized);
  kept.free();
  throwsStatus(() => elsewhere.embeddings.data, Status.InvalidArgument);
});

test("receivers choose completion and the verb stays: blocking and deferred agree", { skip: needsBf16 }, async () => {
  using executor = Executor.forRAM();
  using model = Model.loadRAM(checkpointPath, { executor });
  using arena = new Arena(executor, Residency.RAM);
  const blocking = model.on(executor).textEncode(["hello"], arena);
  assert.deepStrictEqual(Array.from(blocking.embeddings.data), reference.hello);
  assert.strictEqual(model.on(executor).describe().dimensions, dimensions);

  const call = model.deferred(executor).textEncode(["hello"], arena);
  const awaited = await call;
  assert.strictEqual(call.status, Status.Success);
  assert.deepStrictEqual(Array.from(awaited.embeddings.data), reference.hello);
  assert.strictEqual(call.wait(), awaited);
  // A packed tape whose offsets are as wide as `size_t` is read in place, so the deferred call
  // holds both arrays.
  const tape = { data: new TextEncoder().encode("hello"), offsets: BigUint64Array.of(0n, 5n) };
  const packed = await model.deferred(executor).textEncode(tape, arena);
  assert.deepStrictEqual(Array.from(packed.embeddings.data), reference.hello);

  const waited = model.deferred(executor).describe().wait();
  assert.strictEqual(waited.dimensions, dimensions);
  throwsStatus(() => model.deferred(undefined), Status.InvalidArgument);
});

test("a final deferred call gives back its executor and its arena at once", { skip: needsBf16 }, async () => {
  using executor = Executor.forRAM();
  using model = Model.loadRAM(checkpointPath);
  using arena = new Arena(executor, Residency.RAM);
  const first = await model.deferred(executor).textEncode(["first"], arena);
  assert.strictEqual(first.embeddings.rows, 1);
  const second = await model.deferred(executor).textEncode(["second", "third"], arena);
  assert.strictEqual(second.embeddings.rows, 2);
  executor.drain();
});

test("a deferred call's answer is refused once its arena is closed or freed", { skip: needsBf16 }, () => {
  using executor = Executor.forRAM();
  using model = Model.loadRAM(checkpointPath);
  for (const release of ["close", "free"]) {
    using arena = new Arena(executor, Residency.RAM);
    const call = model.deferred(executor).textEncode(["hello"], arena);
    arena[release]();
    throwsStatus(() => call.wait(), Status.InvalidArgument);
  }
});

test("a call naming an arena another call holds throws contended without running", { skip: needsBf16 }, () => {
  using model = Model.loadRAM(checkpointPath);
  using arena = new Arena();
  const refused = [];
  const progress = () => {
    try {
      model.textEncode(["c"], arena);
    } catch (error) {
      refused.push(error.code);
    }
  };
  assert.strictEqual(model.textEncode(["a", "b"], arena, { progress }).embeddings.rows, 2);
  assert.ok(refused.length > 0 && refused.every((code) => code === Status.Contended));
});

/** An RGBA image of `width` x `height` pixels, shaped as a canvas `ImageData`, filled from
 *  `seed`. */
function imageData(width, height, seed) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let position = 0; position < data.length; position++) data[position] = (position * 31 + seed) & 0xff;
  return { data, width, height };
}

/** The same pixels as interleaved RGB, which the verb reads as the same image. */
function rgbOf(image) {
  const rgb = new Uint8Array(image.width * image.height * 3);
  for (let pixel = 0; pixel < image.width * image.height; pixel++)
    rgb.set(image.data.subarray(pixel * 4, pixel * 4 + 3), pixel * 3);
  return { data: rgb, width: image.width, height: image.height };
}

test("pixels take ImageData and RGB alike", { skip: needsBf16 }, () => {
  using model = Model.loadRAM(checkpointPath);
  using arena = new Arena();
  const rgba = imageData(17, 9, 3);
  const stats = {};
  const encoded = model.imageEncodePixels([rgba, rgbOf(rgba)], arena, { outputs: Outputs.States, stats });
  const [, first, both] = encoded.states.offsets;
  assert.ok(first > 0n && both === 2n * first);
  assert.deepStrictEqual(stats, { truncated: 0, tokens: Number(both) });
  const embedded = model.imageEncodePixels([rgba, rgbOf(rgba)], arena);
  assert.deepStrictEqual(Array.from(embedded.embeddings.row(0)), Array.from(embedded.embeddings.row(1)));
  reference.pixels = Array.from(embedded.embeddings.row(0));
  throwsStatus(() => model.imageEncodePixels([{ data: new Uint8Array(5), width: 2, height: 2 }], arena), Status.ShapeMismatch);
});

/** A valid 8 x 8 RGB PNG of a gradient. */
function png() {
  const chunk = (kind, data) => {
    const body = Buffer.concat([Buffer.from(kind), data]);
    const framing = Buffer.alloc(8);
    framing.writeUInt32BE(data.length, 0);
    framing.writeUInt32BE(zlib.crc32(body), 4);
    return Buffer.concat([framing.subarray(0, 4), body, framing.subarray(4)]);
  };
  const rows = Buffer.alloc(8 * 25);
  for (let row = 0; row < 8; row++)
    for (let byte = 0; byte < 24; byte++) rows[row * 25 + 1 + byte] = (row * 32 + byte * 8) & 0xff;
  const header = Buffer.from([0, 0, 0, 8, 0, 0, 0, 8, 8, 2, 0, 0, 0]);
  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const pixels = chunk("IDAT", zlib.deflateSync(rows));
  return Buffer.concat([signature, chunk("IHDR", header), pixels, chunk("IEND", Buffer.alloc(0))]);
}

/** A valid 16 kHz mono 16-bit WAV of a sawtooth. */
function wav(samples = 1600) {
  const wav = Buffer.alloc(44 + samples * 2);
  wav.write("RIFF", 0);
  wav.writeUInt32LE(36 + samples * 2, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(16000, 24);
  wav.writeUInt32LE(32000, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(samples * 2, 40);
  for (let sample = 0; sample < samples; sample++) wav.writeInt16LE((sample % 64) * 512 - 16384, 44 + sample * 2);
  return wav;
}

test("samples and encoded files count their tokens", { skip: needsBf16 }, () => {
  using model = Model.loadRAM(checkpointPath);
  using arena = new Arena();
  const stats = {};
  const samples = model.audioEncodeSamples([new Float32Array(1000).fill(0.5), new Float32Array(256)], 16000, arena, {
    outputs: Outputs.Embeddings | Outputs.States,
    stats,
  });
  const [, longer, both] = samples.states.offsets;
  assert.ok(longer >= both - longer && both - longer > 0n);
  assert.deepStrictEqual(stats, { truncated: 0, tokens: Number(both) });
  reference.samples = Array.from(samples.embeddings.row(0));
  throwsStatus(() => model.audioEncodeSamples([new Float32Array(4)], 0, arena), Status.InvalidArgument);
  for (const [verb, file] of [["imageEncode", png()], ["audioEncode", wav()]]) {
    const encoded = model[verb]([file, file], arena, { outputs: Outputs.States, stats });
    const [, first, twice] = encoded.states.offsets;
    assert.ok(first > 0n && twice === 2n * first, verb);
    assert.strictEqual(stats.tokens, Number(twice), verb);
  }
  // The engine fails an undecodable file whole as malformed; the stub decodes nothing, so it
  // encodes any bytes.
  let video;
  try {
    video = model.videoEncode([new Uint8Array(33)], arena);
  } catch (error) {
    assert.strictEqual(error.code, Status.Malformed);
  }
  if (video) assert.strictEqual(video.embeddings.rows, 1);
});

test("token vectors are unit rows beside the states, or unsupported without a token head", { skip: needsBf16 }, () => {
  using model = Model.loadRAM(checkpointPath);
  using arena = new Arena();
  const outputs = Outputs.States | Outputs.TokenVectors;
  if (!tokenWidth) return throwsStatus(() => model.textEncode(["hello"], arena, { outputs }), Status.Unsupported);
  const encoded = model.textEncode(["hello", "a".repeat(context + 4)], arena, { outputs });
  assert.strictEqual(encoded.tokenVectors.rows.columns, tokenWidth);
  assert.deepStrictEqual([...encoded.tokenVectors.offsets], [...encoded.states.offsets]);
  for (let row = 0; row < encoded.tokenVectors.rows.rows; row++) {
    const squares = encoded.tokenVectors.rows.row(row).reduce((sum, value) => sum + value * value, 0);
    assert.ok(squares > 0.98 && squares < 1.02, `row ${row}`);
  }
});

test("choices sum to one per item, or unsupported without the byte decoder", { skip: needsBf16 }, () => {
  using model = Model.loadRAM(checkpointPath);
  using arena = new Arena();
  const texts = ["keep this candidate?", "expand which neighbour?", "a".repeat(context + 4)];
  const choices = ["yn", "ABC", "s"];
  if (!choiceTemperatureGroups)
    return throwsStatus(() => model.textChoose(texts, choices, arena), Status.Unsupported);
  const stats = {};
  const chosen = model.textChoose(texts, choices, arena, { temperatureGroups: [0, 0, 0], stats });
  assert.strictEqual(stats.truncated, 1);
  assert.ok(chosen.probabilities instanceof uform.Tape);
  assert.deepStrictEqual([...chosen.probabilities.offsets], [0n, 2n, 5n, 6n]);
  for (let item = 0; item < texts.length; item++) {
    const sum = chosen.probabilities.item(item).reduce((total, value) => total + value, 0);
    assert.ok(Math.abs(sum - 1) < 1e-3, `item ${item}`);
  }
  const past = { temperatureGroups: [0, choiceTemperatureGroups, 0] };
  throwsStatus(() => model.textChoose(texts, choices, arena, past), Status.InvalidArgument);
});

test("the README's Quickstart runs as written and names a caption", { skip: needsBf16 }, () => {
  // The Node block of `## Quickstart`, run in a directory holding the files it names; only the
  // package specifier is pointed at the in-tree build.
  const readme = fs.readFileSync(path.join(__dirname, "README.md"), "utf8");
  const [, block] = readme.match(/\n## Quickstart\n.*?```js\n(.*?)\n```/s);
  const entry = require("node:url").pathToFileURL(path.join(__dirname, "dist", "esm", "uform.js")).href;
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "uform-quickstart-"));
  fs.copyFileSync(checkpointPath, path.join(directory, "model.safetensors"));
  fs.writeFileSync(path.join(directory, "cat.png"), png());
  fs.writeFileSync(path.join(directory, "quickstart.mjs"), block.replace('"@unum-cloud/uform"', JSON.stringify(entry)));
  const printed = require("node:child_process").execFileSync(
    process.execPath, ["--js-explicit-resource-management", "quickstart.mjs"], { cwd: directory, encoding: "utf8" });
  assert.match(printed, /^'(a cat on a mat|a sunrise over the bay)' describes the photo best\n$/);
  fs.rmSync(directory, { recursive: true });
});

test("training constructors refuse a RAM executor", () => {
  using executor = Executor.forRAM();
  const trainingRefusal = Library.trainingCompiled ? Status.Device : Status.Unsupported;
  throwsStatus(() => uform.Mesh.bootstrap(executor), trainingRefusal);
  const config = { depth: 2, hidden: 128, batch: { maxRowsPerDevice: 4 }, objective: uform.Objective.Masked, schedule: { steps: 1 } };
  throwsStatus(() => uform.Trainer.initVRAM(executor, config), trainingRefusal);
  const heads = {
    ...config,
    batch: { maxRowsPerDevice: 4, maxChoicesPerItem: 16 },
    lateInteraction: { weight: 1, pairLoss: uform.PairLossForm.Ranked },
    choices: { weight: 1, brierWeight: 0.5 },
  };
  throwsStatus(() => uform.Trainer.initVRAM(executor, heads), trainingRefusal);
  throwsStatus(() => uform.Trainer.initVRAM(executor, { ...heads, choices: { weight: "heavy" } }), Status.InvalidArgument);
  const steep = { ...heads, lateInteraction: { weight: 1, pairLoss: "steep" } };
  throwsStatus(() => uform.Trainer.initVRAM(executor, steep), Status.InvalidArgument);
});

test(
  "a closed mesh refuses every later call",
  { skip: (!Library.trainingCompiled || Library.gpuDevices.length === 0) && "needs training and a GPU" },
  () => {
    using gpu = Executor.forVRAM({ devices: [0] });
    const mesh = uform.Mesh.bootstrap(gpu);
    assert.strictEqual(mesh.describe().gpusPerHostDomain, 1);
    mesh.close();
    mesh.close();
    throwsStatus(() => mesh.describe(), Status.Uninitialized);
  },
);

test(
  "a deferred step returns before its GPU ends, and only a step given stats reports",
  { skip: (!Library.trainingCompiled || Library.gpuDevices.length === 0) && "needs training and a GPU" },
  async () => {
    using gpu = Executor.forVRAM({ devices: [0] });
    using trainer = uform.Trainer.initVRAM(gpu, {
      depth: 4,
      hidden: 512,
      batch: { maxRowsPerDevice: 32, maxSegmentsPerDevice: 64, maxColumnsPerRow: 1024 },
      objective: uform.Objective.Masked,
      schedule: { steps: 2 },
    });
    const batch = { modalities: [uform.Modality.Text], contents: [Buffer.from("a caption")] };
    const call = trainer.deferred().step(batch);
    assert.strictEqual(call.status, Status.Deferred);
    await call;
    assert.strictEqual(call.status, Status.Success);
    const stats = {};
    await trainer.deferred().step(batch, { stats });
    assert.strictEqual(stats.step, 2);
  },
);

/** Classes sum the dimensions of a product in different orders, so its Float32 result may differ in
 *  the last bits and round to the next BFloat16 of a block, 2^-7 away; a 17 x 9 image by 0.002. */
function assertReproduces(row, expected) {
  assert.strictEqual(row.length, expected.length);
  const difference = Math.hypot(...expected.map((value, column) => value - row[column]));
  assert.ok(difference <= 2 ** -7 * Math.hypot(...expected), `differs by ${difference}`);
}

test("wasm: text reproduces the addon's embeddings through heap-laid structures", { skip: wasmSkip || needsBf16 }, async () => {
  const wasm = require("@unum-cloud/uform/wasm");
  await wasm.initialize();
  assert.match(wasm.Library.version, /^4\./);
  assert.ok(wasm.Library.capabilitiesCompiled.length > 0 && wasm.Library.capabilitiesAvailable.length > 0);
  assert.strictEqual(wasm.Library.trainingCompiled, false);
  assert.strictEqual(wasm.Library.encoderDTypesCompiled & 0b1010n, 0b1000n); // BF16 and not F64
  const model = wasm.Model.loadRAMBuffer(fs.readFileSync(checkpointPath));
  assert.strictEqual(model.describe().dimensions, dimensions);
  const arena = new wasm.Arena();
  const stats = {};
  const encoded = model.textEncode(["hello", "", "a".repeat(context + 88)], arena, {
    outputs: wasm.Outputs.Embeddings | wasm.Outputs.States,
    stats,
  });
  assert.deepStrictEqual(stats, { truncated: 1, tokens: 5 + context });
  assertReproduces(encoded.embeddings.row(0), reference.hello);
  assert.deepStrictEqual([...encoded.states.offsets], [0n, 5n, 5n, BigInt(5 + context)]);
  assert.strictEqual(encoded.states.item(2).length, context * dimensions);
  const view = encoded.embeddings.data;
  throwsStatus(() => model.textEncode(["refused"], arena, { outputs: 0 }), Status.InvalidArgument);
  assert.strictEqual(view.length, 3 * dimensions);
  model.textEncode(["again"], arena);
  assert.strictEqual(view.byteLength, 0);
  throwsStatus(() => encoded.embeddings.data, Status.InvalidArgument);
});

test("wasm: pixels, samples, receivers and refusals", { skip: wasmSkip || needsBf16 }, async () => {
  const wasm = require("@unum-cloud/uform/wasm");
  const model = wasm.Model.loadRAMBuffer(new Uint8Array(fs.readFileSync(checkpointPath)).buffer);
  const arena = new wasm.Arena();
  const rgba = imageData(17, 9, 3);
  const pixels = model.imageEncodePixels([rgba, rgbOf(rgba)], arena, { outputsDType: DType.F32 });
  assertReproduces(pixels.embeddings.row(1), reference.pixels);
  const samples = model.audioEncodeSamples([new Float32Array(1000).fill(0.5), new Float32Array(256)], 16000, arena);
  assertReproduces(samples.embeddings.row(0), reference.samples);

  const executor = wasm.Executor.forRAM();
  assert.strictEqual(executor.residency, Residency.RAM);
  assert.deepStrictEqual(wasm.Library.gpuDevices, []);
  const call = model.deferred(executor).textEncode(["hello"], arena);
  assert.strictEqual(call.status, Status.Success);
  assertReproduces((await call).embeddings.data, reference.hello);
  assert.strictEqual(model.on(executor).describe().context, context);

  const heard = [];
  model.textEncode(["a", "b", "c"], arena, { progress: (completed) => void heard.push(completed) });
  assert.deepStrictEqual(heard, [1, 2, 3]);
  throwsStatus(() => model.textEncode(["a", "b"], arena, { progress: () => false }), Status.Cancelled);
  throwsStatus(() => model.imageEncode([new Uint8Array(4)], arena), Status.Unsupported);
  throwsStatus(() => wasm.Model.loadRAM(checkpointPath), Status.Unsupported);
  throwsStatus(() => wasm.Executor.forVRAM(), Status.Unsupported);
  throwsStatus(() => new wasm.Arena(undefined, "unknown"), Status.InvalidArgument);
  throwsStatus(() => new wasm.Arena(executor), Status.InvalidArgument);
  throwsStatus(() => wasm.Trainer.initVRAM(executor, { objective: uform.Objective.Masked }), Status.Unsupported);
  throwsStatus(() => model.textEncode(["a"], arena, { outputs: 0 }), Status.InvalidArgument);
  const { tokenWidth: heads, choiceTemperatureGroups: groups } = model.describe();
  assert.deepStrictEqual([heads, groups], [tokenWidth, choiceTemperatureGroups]);
  if (!groups) throwsStatus(() => model.textChoose(["stop?"], ["yn"], arena), Status.Unsupported);
  else assert.strictEqual(model.textChoose(["stop?"], ["yn"], arena).probabilities.data.length, 2);
  const bytes = new Uint8Array(fs.readFileSync(checkpointPath)).buffer;
  for (const cpuClassCeiling of ["ibm-power10", "wasm32-v128", "wasm64-extended", "loongson-3a6000"]) {
    const capped = wasm.Model.loadRAMBuffer(bytes, { cpuClassCeiling });
    assert.strictEqual(capped.describe().context, context);
    capped.free();
  }
  throwsStatus(() => wasm.Model.loadRAMBuffer(bytes, { cpuClassCeiling: "unrecognized" }), Status.UnknownKind);
  assert.strictEqual(arena.residency, Residency.RAM);
  arena.free();
  throwsStatus(() => arena.residency, Status.Uninitialized);
  throwsStatus(() => model.textEncode(["a"], arena), Status.Uninitialized);
  model.free();
  throwsStatus(() => model.describe(), Status.Uninitialized);
});

/** Binds a module whose verbs all succeed and hand out the handle 1, but for `overrides`, and
 *  answers a view of its heap. */
async function bindFakeModule(wasm, overrides = {}) {
  const HEAPU8 = new Uint8Array(4096);
  const heap = new DataView(HEAPU8.buffer);
  let allocated = 8;
  const makeHandle = (arguments_) => heap.setUint32(heap.getUint32(arguments_, true), 1, true);
  const verbs = {
    HEAPU8,
    UTF8ToString: (pointer) => ({ 14: "contended", 102: "f32", 103: "bf16" })[pointer] ?? "",
    _malloc: (bytes) => (allocated += bytes + 8) - bytes,
    _uform_status_name: (status) => status,
    _uform_dtype_name: (dtype) => dtype + 100,
    _uform_arena_init: makeHandle,
    _uform_model_load_ram_buffer: makeHandle,
    ...overrides,
  };
  const answer = (known, name) => known[name] ?? (String(name).startsWith("_") ? () => 0 : undefined);
  await wasm.initialize(async () => new Proxy(verbs, { get: answer }));
  return heap;
}

test("wasm: an arena frees after the page transferred one of its buffers", async () => {
  const wasm = require("@unum-cloud/uform/wasm");
  const freed = [];
  await bindFakeModule(wasm, { _uform_arena_free: (arena) => void freed.push(arena) });
  const arena = new wasm.Arena();
  arena.compiled.adopt(new ArrayBuffer(8)).transfer();
  const kept = arena.compiled.adopt(new ArrayBuffer(8));
  arena.free();
  assert.strictEqual(kept.detached, true);
  assert.deepStrictEqual(freed, [1]);
});

test("wasm: a tape without offsets is refused", async () => {
  const wasm = require("@unum-cloud/uform/wasm");
  await bindFakeModule(wasm);
  const arena = new wasm.Arena();
  const model = wasm.Model.loadRAMBuffer(new Uint8Array(4));
  const empty = { data: new Uint8Array(0), offsets: new Uint32Array(0) };
  throwsStatus(() => model.textEncode(empty, arena), Status.InvalidArgument);
  throwsStatus(() => model.textChoose(empty, empty, arena), Status.InvalidArgument);
});

test("wasm: offsets past the end of a tape are refused", async () => {
  const wasm = require("@unum-cloud/uform/wasm");
  await bindFakeModule(wasm);
  const arena = new wasm.Arena();
  const model = wasm.Model.loadRAMBuffer(new Uint8Array(4));
  // Narrowed to 32 bits first, this one would read as 5
  const long = { data: Buffer.from("hello"), offsets: BigUint64Array.of(0n, 2n ** 32n + 5n) };
  const whole = { data: Buffer.from("hello"), offsets: Uint32Array.of(0, 5) };
  throwsStatus(() => model.textEncode(long, arena), Status.ShapeMismatch);
  const middle = { ...long, offsets: BigUint64Array.of(0n, 2n ** 32n + 2n, 5n) };
  throwsStatus(() => model.textEncode(middle, arena), Status.ShapeMismatch);
  const unsized = { data: new DataView(new ArrayBuffer(1)), offsets: Uint32Array.of(0, 4096) };
  throwsStatus(() => model.textEncode(unsized, arena), Status.InvalidArgument);
  throwsStatus(() => model.textChoose(whole, { ...whole, offsets: Uint32Array.of(0, 6) }, arena), Status.ShapeMismatch);
});

test("wasm: a closed executor refuses every later call and arena", async () => {
  const wasm = require("@unum-cloud/uform/wasm");
  await bindFakeModule(wasm);
  const arena = new wasm.Arena();
  const model = wasm.Model.loadRAMBuffer(new Uint8Array(4));
  const executor = wasm.Executor.forRAM();
  executor.close();
  throwsStatus(() => new wasm.Arena(executor, Residency.RAM), Status.Uninitialized);
  throwsStatus(() => wasm.Model.loadRAMBuffer(new Uint8Array(4), { executor }), Status.Uninitialized);
  throwsStatus(() => model.on(executor).textEncode(["a"], arena), Status.Uninitialized);
  throwsStatus(() => executor.drain(), Status.Uninitialized);
});

test("wasm: a refused close leaves the arena and its views as they were", async () => {
  const wasm = require("@unum-cloud/uform/wasm");
  let closed = 14; // `uform_status_contended_k`, as no wasm caller can hold the outputs
  const close = (arguments_) => heap.setUint32(heap.getUint32(arguments_ + 4, true), closed, true);
  const heap = await bindFakeModule(wasm, { _uform_arena_close: close });
  const arena = new wasm.Arena();
  const buffer = arena.compiled.adopt(new ArrayBuffer(8));
  throwsStatus(() => arena.close(), Status.Contended);
  assert.strictEqual(buffer.detached, false);
  closed = 0;
  arena.close();
  assert.strictEqual(buffer.detached, true);
});
