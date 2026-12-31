# UForm for Swift

The Swift package binds the C ABI in `c/uform/` through `UFormC`, the `libuform_static` engine CMake builds, packed with those headers.
It requires Swift 6.4 or newer, on macOS 26, iOS 26, tvOS 26, watchOS 26, visionOS 26, or Linux.
Models are tokenizer-free, so the package has no dependencies beyond the C library: text crosses as UTF-8 bytes, media as encoded files or decoded samples.

## Installation

Add the package to the `dependencies` of your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/unum-cloud/UForm", .upToNextMajor(from: "4.0.0-rc.1"))
]
```

The package compiles the Swift surface only.
SwiftPM downloads the engine prebuilt, as the release's `UFormC` artifact bundle, and the engine opens the system codecs, libjpeg-turbo, libpng, libwebp and FFmpeg, once a call decodes a file.
A checkout builds its own with CMake and points `UFORM_SWIFT_ARTIFACT` at it, relative to the package root:

```sh
cmake --preset swift
cmake --build --preset swift
UFORM_SWIFT_ARTIFACT=build_swift/UFormC.artifactbundle swift build
```

The test suite runs in seconds against the stub library, which answers every verb with deterministic rows of the right shape:

```sh
cmake --preset swift -D UFORM_BUILD_STUB=ON
cmake --build --preset swift
UFORM_SWIFT_ARTIFACT=build_swift/UFormC.artifactbundle swift test
```

`version` names the release a build came from, `capabilitiesCompiled` the hardware it was compiled for, and `capabilitiesAvailable` what the machine offers.

## Quickstart

Encode two captions and a photo into one space, then pick the caption closest to the photo:

```swift
import Foundation
import UForm

let executor = try Executor.forRAM()                             // the threads every receiver names
let textsArena = try Arena(on: executor, residency: .ram)        // a call rewinds its arena, so two outputs need two
let imagesArena = try Arena(on: executor, residency: .ram)
let model = try Model.loadRAM(path: "model.safetensors")

let captions = ["a cat on a mat", "a sunrise over the bay"]
let photo = [UInt8](try Data(contentsOf: URL(fileURLWithPath: "cat.png")))
let texts = try model.on(executor).textEncode(captions, arena: textsArena).embeddings!
let photos = try model.on(executor).imageEncode([photo], arena: imagesArena).embeddings!
let image = Array(photos[0])

func cosine(_ text: Rows.Row) -> Float {             // embeddings come unnormalized
    let dot = zip(text, image).reduce(Float(0)) { $0 + $1.0 * $1.1 }
    return dot / (text.reduce(Float(0)) { $0 + $1 * $1 } * image.reduce(Float(0)) { $0 + $1 * $1 }).squareRoot()
}
let best = cosine(texts[1]) > cosine(texts[0]) ? 1 : 0
print("'\(captions[best])' describes the photo best")
```

## Encoding

Every verb runs one forward and keeps the surfaces `outputs` names, deciding which C output pointers the binding passes:

- `.embeddings`, the default, lands one pooled row per item as `Rows`;
- `.states` lands the final-norm states, one row per token each item kept after truncation, as `RowsTape`;
- `.tokenVectors` lands the token head's unit vectors, `tokenWidth` wide, on the same offsets as the states, and a model without a token head refuses it with `unsupported`;
- naming none is refused with `invalidArgument`.

```swift
let stats = EncodeStats()                         // overwritten with the call's counts
let encoded = try model.textEncode(
    texts, outputs: [.embeddings, .states], arena: arena, config: EncodeConfig(stats: stats))
let pooled = encoded.embeddings!                  // pooled[i] is item i's row
let states = encoded.states!                      // states[i] is item i's rows, one per byte of its text
print(pooled.columns, pooled.stride, pooled.dtype, states[0].count, stats.truncated)
```

The six verbs take one input form each:

```swift
try model.textEncode(["a caption"], arena: arena)                                     // UTF-8, a byte per token
try model.imageEncode([jpeg, png], arena: arena)                                      // JPEG, PNG or WebP files
try model.imageEncodePixels([rgb], heights: [480], widths: [640], arena: arena)       // interleaved 8-bit RGB
try model.videoEncode([mp4], arena: arena)                                            // MP4 or WebM files
try model.audioEncode([wav], arena: arena)                                            // WAV, FLAC, MP3 or Opus
try model.audioEncodeSamples([samples], sampleRate: 16_000, arena: arena)             // mono Float samples
```

`EncodeConfig` holds the rest: `outputsDType`, `f32` by default, and a `progress` handler with its `progressSteps`.
Rows of `f32`, `bf16` and `f16` read as `Float`, and `withUnsafeBytes` hands any scalar on as stored, such as to a USearch index.

```swift
let config = EncodeConfig(outputsDType: .bf16, progress: { done, total in done < limit ? .continue : .cancel })
let narrow = try model.textEncode(texts, arena: arena, config: config)
narrow.embeddings!.withUnsafeBytes { bytes in index.add(bytes) }
```

A handler never runs on two threads at once, but may run on whichever thread advanced the work, hence `@Sendable`; returning `.cancel` stops the call with `cancelled`.

## Choices

`textChoose` scores each text's legal choices, one byte each, through one forward of the byte decoder, a softmax over that item's choices alone at its question type's calibrated inverse temperature.
The call appends the mask byte, and a text longer than the context loses its head, never its end.
A model whose `choiceTemperatureGroups` is zero has no byte decoder and refuses with `unsupported`.

```swift
let chosen = try model.textChoose(
    ["keep this candidate? ", "expand which neighbor? "],
    choices: [Array("yn".utf8), Array("ABCD".utf8)],
    temperatureGroups: [0, 1],
    arena: arena)
let keep = chosen.probabilities[0][0]           // one Float per choice, in the order offered
```

## Models

Residency is the constructor's name, as in the C lifecycle verbs, so a residency a build lacks has no constructor to call.

```swift
let inRAM = try Model.loadRAM(path: "model.safetensors", memoryDomains: [0], quantization: .bf16)
let inVRAM = try Model.loadVRAM(path: "model.safetensors", executor: deviceStreams, devices: [0, 1])
let fromBytes = try Model.loadRAMBuffer(checkpoint.span.bytes, quantization: .e4m3)
let description = try inRAM.describe()
print(description.dimensions, description.context, description.quantization, description.memoryUsage)
print(description.cpuClass, description.tokenWidth, description.choiceTemperatureGroups)
```

`quantization` is the scalar the transformer blocks run in: `bf16` as the checkpoint stores it, or `e4m3` quantized at load.
Every RAM load takes a `cpuClassCeiling`, and every VRAM one a `gpuClassCeiling`, dispatching as the best class under it the hardware runs; nil sets no ceiling, and an executor's own ceilings never limit a model.
`describe()` reports the class the model runs as, nil on the other residency, the `tokenWidth` of its token head, and its `choiceTemperatureGroups`, each zero when the checkpoint has no such head.
`gpuDevices` lists every GPU the process can drive, and `devices`, which a VRAM load requires, names each by its position in that listing.
Each read lists them anew and opens every GPU in the listing, while `device(named: "cuda:1")` answers one's position by the vendor's own numbering, `cuda:N`, `rocm:N` or `metal:N`, and an executor for it opens that GPU alone.

```swift
let capped = try Model.loadRAM(path: "model.safetensors", cpuClassCeiling: CPUClass(name: "intel-haswell"))
for (position, device) in try gpuDevices.enumerated() { print(position, device.name, device.gpuClass!) }
```

## Training

`trainingCompiled` says whether the linked library was built with training.
Training is GPU-only, so every constructor takes a VRAM executor, and the trainer's verbs block on it; `trainer.on(executor)` names that executor, and `trainer.deferred(executor)` submits the same `step` and `save` there, each answered at once as a `Deferred`.

```swift
let mesh = try Mesh.bootstrap(executor: deviceStreams, options: MeshOptions(
    hostDomainIndex: node, hostDomainCount: nodes, directory: "/shared/rendezvous", job: "run-42"))
let trainer = try Trainer.initVRAM(
    executor: deviceStreams, depth: 12, hidden: 512,
    batch: BatchShape(maxRowsPerDevice: 64, maxSegmentsPerDevice: 256, maxColumnsPerRow: 1024,
                      maxCliquesPerDevice: 128, image: ImageShape(patchSide: 16)),
    objective: .joint, schedule: Schedule(steps: 100_000), mesh: mesh, seed: 42)
let stats = TrainerStepStats()
try trainer.step(
    modalities: [.text, .image, .text, .image], contents: items, cliques: [0, 0, 1, 1],
    relations: Relations(attract: Edges(offsets: [0, 1, 2, 3, 4], ids: [1, 0, 3, 2])), stats: stats)
print(stats.step, stats.loss, stats.contrastiveLoss)
try trainer.save(path: "checkpoint.safetensors")
```

`Modality`, `Objective`, `Negatives`, `MultimemTier`, `PairLossForm` and `LateInteractionSide` spell themselves through the library's own name tables.
Each loss and the schedule start from the C defaults, so `Choices(weight: 1, brierWeight: 0)` trains the soft cross-entropy alone.
`Contrastive(pairLoss:)` takes its `PairLossForm` at creation, as its starting temperature and bias follow it, `LateInteraction` takes one as a property, and a positive `LateInteraction.weight` trains the token head over the items whose `sides` name them a query, a document or both.
A positive `Choices.weight` trains calibrated choices, which needs `BatchShape.maxChoicesPerItem`, over the legal bytes each step's `choices` names, as `textChoose` takes them, and their `choiceTargets`.
A step given a `TrainerStepStats` overwrites it with its losses, both terms among them as `lateInteractionLoss` and `choicesLoss`, and one given none skips their readback.
A step over arrays of items gathers each into one tape, its one copy, while a step over `(data, offsets)` tapes has the library read their storage in place.
The same types read a spelling back with `init?(name:)`, answering nil for a name the library's table would quietly read as its default.

## Receivers & Deferred Calls

The receiver chooses where a verb runs and how it completes, and the verb stays the same.
Called on the model, a verb runs on the calling thread; on `model.on(executor)` it blocks on that executor, throwing `contended` while another call holds it; on `model.deferred(executor)` it submits there and answers a `Deferred` at once.

```swift
let here = try model.textEncode(texts, arena: arena)                     // the calling thread
let blocking = try model.on(executor).textEncode(texts, arena: arena)    // blocking, on the executor
let call = try model.deferred(executor).imageEncode(files, arena: arena) // Deferred<Encoded>
let images = try await call.value                                        // or: try call.wait()
```

A `Deferred` owns its outcome, its outputs and copies of its inputs until the call is final, so the caller's arrays may go at once.
`status` reads `deferred` until then, through `uform_outcome_status`, and `wait()` blocks through `uform_outcome_wait` and answers the result or throws the failure, the same every time it is asked.
`value` polls `status` from the awaiting task, sleeping between reads, and then reads the result in the caller's isolation, so an `async` caller suspends rather than blocks.
Releasing an unfinished one waits for it first.

```swift
let call = try model.deferred(executor).audioEncode(recordings, arena: arena)
if call.status == .deferred {
    // other work
}
let encoded = try await call.value  // or: try call.wait()
```

A failure this binding catches before the call crosses, like heights and widths that do not name one per image, throws at submission, and one the library catches arrives through `status` and `wait`.
The rules every binding shares, such as contention and when the library reads inputs, are in the [C guide](../c/README.md#receivers--deferred-calls).

## Executors

A model says where its weights live; an `Executor` says who runs the calls on them.

```swift
let hostThreads = try Executor.forRAM(memoryDomains: [0, 1], threads: 0)
let cappedThreads = try Executor.forRAM(scratchLimit: 64 << 20)  // 64 MB of scratch per thread, past which calls fail
let deviceStreams = try Executor.forVRAM(devices: [0, 1], streams: nil, threads: 0, scratchLimit: 1 << 30)
try hostThreads.drain(mood: .parked)
```

Each factory takes every argument its C constructor has, and only those.
A thread count of zero takes the default for the cores near the one memory domain named, or the whole machine, and the submitting thread drives `forVRAM`'s streams beside its decoder threads, counting itself among them.
`drain(mood:)` waits until no call holds the executor and its devices are idle, then picks whether its threads park or spin.
`executor.residency` reads `.vram` for an executor driving GPUs and `.ram` for any other.
What an executor owns, and how it serves models of its residency, is in the [C guide](../c/README.md#executors).

## Arenas

Every output whose length scales with the call - pooled embeddings, per-token states and their offsets - lands in an `Arena` you pass, and the verb answers views over it without copying.
There is one verb per operation: no allocating twin, no caller buffers, and no default arena.
`Arena(on: executor, residency: .ram)` makes host pages near a RAM executor, and page-locked ones on a VRAM executor, whose calls copy their outputs into them, while `Arena()` makes host pages for the calling thread.
On an Apple GPU that RAM is storage it shares with the host, with no copy.
A view read after a later call took its arena, or after its close, refuses with a trap.
A slice or segment an accessor returned is valid only until the arena's next call.
`Arena(on: executor, residency: .vram)` holds a VRAM executor's device memory, whose host accessors refuse with a trap, except on an Apple GPU, whose memory reads like host pages.
An arena never outlives the executor that made it: it holds that executor, so ARC releases the arena first, while one from `Arena()` has no executor and lives until its last reference goes.

```swift
let arena = try Arena(on: executor, residency: .ram)
for batch in batches {
    let encoded = try model.on(executor).textEncode(batch, arena: arena) // rewinds: the last batch's rows are gone
    index.add(encoded.embeddings!)
}
let calls = try zip(shards, arenas).map { shard, arena in
    try model.deferred(executor).imageEncode(shard, arena: arena)        // one arena per submitted call
}
for call in calls { consume(try await call.value) }                      // or: try call.wait()
```

A result keeps the arena it reads alive, so it outlives the model and the caller's reference alike.
The rewind and one-call-at-a-time rules every binding shares are in the [C guide](../c/README.md#arenas).

## Errors

`Error` is the only error the SDK throws, and every method says so with `throws(Error)`, so a `catch` reads `error.status` with no cast.
The package declares its own `Error`, so a file that imports it writes `Swift.Error` for the standard protocol.
`Status` has one constant per `uform_status_*_k` of the C interface, and its `description` spells it as the library does, like `invalid-argument`.
The [C guide](../c/README.md#errors) lists what each status means.

```swift
do {
    _ = try Model.loadRAM(path: "missing.safetensors")
} catch {
    print(error.status, error.message) // io The checkpoint could not be opened or mapped
}
```

`DType`, `Mood` and every other closed set read a spelling back with `init?(name:)`, and nil for one the library does not spell.

## Design

The Swift package keeps the rules every UForm binding shares, spelled in its own idioms:

- __A thin layer over the C ABI.__
  One Swift file per header - `Types`, `Model`, `Encode`, `Train` - and a C verb `uform_<noun>_<verb>` is a camel-cased method here, such as `imageEncodePixels`.
- __The receiver chooses, the verb stays.__
  The model runs a verb on the calling thread, `on(executor)` blocks on an executor, and `deferred(executor)` submits it, all with the same arguments.
- __Deferred calls use the language's own idioms.__
  `status` polls through `uform_outcome_status`, `wait()` blocks through `uform_outcome_wait`, and `try await call.value` polls with sleeps between reads, so an `async` caller suspends.
- __No life of its own.__
  The binding starts no threads, keeps no queues and caches nothing; releasing a `Deferred` rides its `deinit`, which waits for the call first.
- __Arenas belong to the caller and are reused, never shared.__
  Every output verb takes an arena and answers views into it; a view remembers which call wrote it and traps once a later one did.
- __Statuses and modes are enums.__
  `Status`, `DType`, `Mood`, `CPUClass`, `GPUClass`, `GPUVendor`, `Modality`, `Objective`, `Negatives`, `MultimemTier`, `PairLossForm` and `LateInteractionSide` mirror their C enumerators and spell themselves through the C name functions, never strings.
- __Nothing costs anything until it is used.__
  Blocking calls take no deferred-table entry, a surface `outputs` leaves out is never computed, and an arena allocates only when a call writes into it.
- __What this binding does not expose.__
  The constructors address no model or trainer yet, so no receiver offers them; each blocks, the model loads on an optional `executor` and the trainer and mesh on a required one.
  A trainer is bound to the executor it was made on, so its verbs block there and take no receiver.
