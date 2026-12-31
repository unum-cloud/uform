/**
 *  @file swift/Test.swift
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The boundary suite: what the binding itself decides - name tables, handle lifetimes, tape
 *      lowering, which surfaces a call keeps, the rows it wrote, the progress trampoline, the arena
 *      views, and how blocking and deferred calls complete.
 *
 *  The checkpoint is the one `UFORM_TEST_CHECKPOINT` names, or else stand-in bytes only the stub
 *  loads, so widths come from the model's description and only text, a byte per token, pins
 *  counts. Suites run in parallel and every test gets a fresh instance, so each test spawns the
 *  executor it drives.
 */

import Foundation
import Testing
import UForm

/// Whether the library compiles each dtype, which the mask counts by its number in C.
private let (compilesBF16, compilesE4M3) = (encoderDTypesCompiled >> 3 & 1 == 1, encoderDTypesCompiled >> 6 & 1 == 1)

/// The dtypes this build's `UFORM_ENCODER_DTYPES` leaves out, whose loads answer unsupported.
private let leftOut = (compilesBF16 ? [] : [DType.bf16]) + (compilesE4M3 ? [] : [.e4m3])

/// The error a call failed with, and nil when it succeeded.
private func failure<Value>(of body: @autoclosure () throws(UForm.Error) -> Value) -> UForm.Error? {
    do {
        _ = try body()
        return nil
    }
    catch {
        return error
    }
}

/// The status a call failed with, and nil when it succeeded.
private func failureStatus<Value>(of body: @autoclosure () throws(UForm.Error) -> Value) -> UForm.Status? {
    failure(of: try body())?.status
}

/// The checkpoint `UFORM_TEST_CHECKPOINT` names, or a file of stand-in bytes only the stub loads.
private func checkpoint() throws -> String {
    if let named = ProcessInfo.processInfo.environment["UFORM_TEST_CHECKPOINT"] { return named }
    let path = FileManager.default.temporaryDirectory.appendingPathComponent("uform-swift-\(UUID().uuidString)").path
    try Data(repeating: 7, count: 100).write(to: URL(fileURLWithPath: path))
    return path
}

/// A model over the checkpoint.
private func model() throws -> Model { try Model.loadRAM(path: try checkpoint()) }

@Suite("Vocabulary")
struct VocabularyTests {

    /// Every closed set spells itself through the library's own tables, and reads only
    /// those spellings back.
    @Test func namesAreTheLibrarys() {
        #expect(UForm.Status.invalidArgument.description == "invalid-argument")
        #expect(UForm.Status(name: "contended") == .contended)
        #expect(UForm.Status(name: "uninitialized") == .uninitialized)
        #expect(UForm.Status(name: "not-a-status") == nil)
        #expect(DType.bf16.description == "bf16")
        #expect(DType(name: "u1x8") == .u1x8)
        #expect(DType(name: "f128") == nil)
        #expect(Mood.spinning.description == "spinning")
        #expect(Mood(name: "asleep") == nil)
        #expect(Modality.audio.description == "audio")
        #expect(Modality(name: "video") == .video)
        #expect(Modality(name: "smell") == nil)
        #expect(Objective.joint.description == "joint")
        #expect(Objective(name: "masked") == .masked)
        #expect(Objective(name: "greedy") == nil)
        #expect(Negatives.named.description == "named")
        #expect(Negatives(name: "ambient") == .ambient)
        #expect(MultimemTier.peerRead.description == "peer-read")
        #expect(MultimemTier(name: "switch-reduced") == .switchReduced)
        #expect(MultimemTier(name: "ring") == nil)
        for form in [PairLossForm.derived, .balanced, .ranked, .sigmoid] {
            #expect(PairLossForm(name: form.description) == form)
        }
        #expect(PairLossForm(name: "steep") == nil)
        for side in [LateInteractionSide.none, .query, .document, .queryAndDocument] {
            #expect(LateInteractionSide(name: side.description) == side)
        }
        #expect(LateInteractionSide.queryAndDocument.description == "query-and-document")
        #expect(CPUClass.intelHaswell.description == "intel-haswell")
        #expect(CPUClass(name: "wasm64-extended") == .wasm64Extended)
        #expect(CPUClass(name: "pentium") == nil && CPUClass(name: "unknown") == nil)
        #expect(GPUClass.nvidiaBlackwellRTX.description == "nvidia-blackwellrtx")
        #expect(GPUClass(name: "amd-cdna4") == .amdCDNA4 && GPUClass(name: "unknown") == nil)
        #expect(Residency.vram.description == "vram")
    }

    /// Every listed device has a vendor, and a machine without GPUs lists none
    /// rather than failing.
    @Test func gpuDevicesListWhatTheProcessDrives() throws {
        #expect(try gpuDevices.allSatisfy { $0.vendor != .unknown && $0.gpuClass != nil })
        #expect(failureStatus(of: try device(named: "cuda")) == .invalidArgument)
        #expect(failureStatus(of: try device(named: "cuda:4096")) == .device)
    }

    @Test(.enabled(if: compilesBF16, "needs bf16 in UFORM_ENCODER_DTYPES"))
    func aMissingCheckpointFailsWithTheIOStatus() {
        #expect(failure(of: try Model.loadRAM(path: "/nonexistent/uform.safetensors"))?.status == .io)
    }

    @Test(.enabled(if: !leftOut.isEmpty, "needs a dtype UFORM_ENCODER_DTYPES leaves out"))
    func leftOutDTypesLoadAsUnsupported() throws {
        let path = try checkpoint()
        for quantization in leftOut {
            #expect(failureStatus(of: try Model.loadRAM(path: path, quantization: quantization)) == .unsupported)
        }
    }

    @Test func theLibraryNamesItsCapabilities() {
        #expect(version.hasPrefix("4."))
        #expect(!capabilitiesCompiled.isEmpty)
        #expect(!capabilitiesAvailable.isEmpty)
    }
}

@Suite("Executors")
struct ExecutorTests {

    @Test func factoriesMirrorTheirConstructors() throws {
        let executor = try Executor.forRAM(memoryDomains: [], threads: 2)
        try executor.drain(mood: .spinning)
        let arena = try Arena(on: executor, residency: .ram)
        #expect(try arena.residency == .ram && Arena().residency == .ram)
        #expect(executor.residency == .ram)
        #expect(failureStatus(of: try Arena(on: executor, residency: .vram)) == .device)
        if try gpuDevices.isEmpty { #expect(failureStatus(of: try Executor.forVRAM(devices: [0])) == .device) }
        // The streams cross behind a pointer that has no count, so the binding counts them.
        #expect(failureStatus(of: try Executor.forVRAM(devices: [0, 1], streams: [nil])) == .shapeMismatch)
    }

    /// A closed executor refuses later drains and arenas, and an arena it made closes after it.
    @Test func closedExecutorsAndArenasRefuseLaterCalls() throws {
        let executor = try Executor.forRAM(threads: 1)
        let arena = try Arena(on: executor, residency: .ram)
        try executor.close()
        try executor.close()
        #expect(failureStatus(of: try executor.drain()) == .uninitialized)
        #expect(failureStatus(of: try Arena(on: executor, residency: .ram)) == .uninitialized)
        try arena.close()
        try arena.close()
    }

    /// A GPU's rows match the host's in an arena in RAM, and stay on the GPU in one in VRAM, which
    /// this test never reads.
    @Test(.enabled(if: try !gpuDevices.isEmpty, "needs a GPU"))
    func aGPUWritesWhereItsArenaIs() throws {
        let gpu = try Executor.forVRAM(devices: [0])
        #expect(gpu.residency == .vram)
        let path = try checkpoint()
        let texts = ["a caption", "another, longer caption"]
        let expected = try #require(try Model.loadRAM(path: path).textEncode(texts, arena: Arena()).embeddings)
        let onGPU = try Model.loadVRAM(path: path, executor: gpu, devices: [0]).on(gpu)
        #expect(failureStatus(of: try onGPU.textEncode(texts, arena: Arena())) == .device)
        for residency in [Residency.ram, .vram] {
            let arena = try Arena(on: gpu, residency: residency)
            let rows = try #require(try onGPU.textEncode(texts, arena: arena).embeddings)
            #expect(arena.residency == residency && rows.count == texts.count)
            guard residency == .ram else { continue }
            for (landed, row) in zip(rows, expected) {
                let difference = zip(landed, row).reduce(Float(0)) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
                #expect((difference / row.reduce(0) { $0 + $1 * $1 }).squareRoot() <= 0.05)
            }
            try arena.close()
            #expect(failureStatus(of: try Model.loadRAM(path: path).textEncode(texts, arena: arena)) == .uninitialized)
        }
    }
}

/// Counts reports, which never arrive on two threads at once.
private final class Reports: @unchecked Sendable {
    var count = 0
    var completed = 0
}

@Suite("Models", .enabled(if: compilesBF16, "needs bf16 in UFORM_ENCODER_DTYPES"))
struct ModelTests {

    @Test func loadsDescribeTheirCheckpoint() throws {
        let executor = try Executor.forRAM()
        let path = try checkpoint()
        let quantization: DType = compilesE4M3 ? .e4m3 : .bf16
        let loaded = try Model.loadRAM(path: path, executor: executor, quantization: quantization)
        let description = try loaded.describe()
        #expect(description.dimensions > 0 && description.context > 0)
        #expect(description.quantization == quantization)
        #expect(description.memoryUsage > 0)
        #expect(try loaded.on(executor).describe().memoryUsage == description.memoryUsage)
        #expect(try loaded.deferred(executor).describe().wait().dimensions == description.dimensions)

        let bytes = [UInt8](try Data(contentsOf: URL(fileURLWithPath: path)))
        #expect(try Model.loadRAMBuffer(bytes.span.bytes).describe().dimensions == description.dimensions)
    }

    /// A closed model refuses every later verb, and closing it again does nothing.
    @Test func aClosedModelRefusesEveryLaterVerb() throws {
        let closed = try model()
        try closed.close()
        #expect(failureStatus(of: try closed.describe()) == .uninitialized)
        try closed.close()
    }

    /// Serial and a family this CPU does not run cap a load at serial, and an executor's ceiling
    /// caps none; a build of one class loads it or refuses both. A RAM model names no GPU class.
    @Test func aCeilingLoadsTheBestClassUnderIt() throws {
        let path = try checkpoint()
        let ceilings = [CPUClass.serial, .wasm64Extended]
        let isMonoversioned = try Model.loadRAM(path: path).describe().cpuClass == .monoversioned
        if failureStatus(of: try Executor.forRAM(cpuClassCeiling: .serial, threads: 1)) == .unsupported {
            #expect(isMonoversioned)
            for ceiling in ceilings {
                #expect(failureStatus(of: try Model.loadRAM(path: path, cpuClassCeiling: ceiling)) == .unsupported)
            }
            return
        }
        let capped = try Executor.forRAM(cpuClassCeiling: .serial, threads: 1)
        let uncapped = try Model.loadRAM(path: path).describe().cpuClass
        #expect(try Model.loadRAM(path: path, executor: capped).describe().cpuClass == uncapped)
        for ceiling in ceilings {
            let description = try Model.loadRAM(path: path, cpuClassCeiling: ceiling).describe()
            #expect(description.cpuClass == (isMonoversioned ? .monoversioned : .serial) && description.gpuClass == nil)
        }
    }

    @Test func refusalsArriveAsStatuses() throws {
        let path = try checkpoint()
        #expect(failureStatus(of: try Model.loadRAM(path: path, quantization: .f32)) == .unsupported)
        // The engine refuses an empty path as an argument, and the stub fails to open it.
        #expect([.invalidArgument, .io].contains(failureStatus(of: try Model.loadRAM(path: ""))))
        #expect(failureStatus(of: try Model.loadRAMBuffer([UInt8]().span.bytes)) == .invalidArgument)
        // A VRAM load names its GPUs, and refuses one past those listed.
        let missing = Int32(try gpuDevices.count)
        for (devices, refusal) in [([Int32](), UForm.Status.invalidArgument), ([missing], .device)] {
            let bytes = [UInt8](repeating: 1, count: 8)
            #expect(failureStatus(of: try Model.loadVRAM(path: path, devices: devices)) == refusal)
            #expect(failureStatus(of: try Model.loadVRAMBuffer(bytes.span.bytes, devices: devices)) == refusal)
        }
    }

    @Test func aLoadHearsItsModelAndStops() throws {
        let path = try checkpoint()
        let reports = Reports()
        _ = try Model.loadRAM(path: path) { completed, _ in
            reports.count += 1
            reports.completed = completed
            return .continue
        }
        #expect(reports.count == 1 && reports.completed == 1)
        #expect(failureStatus(of: try Model.loadRAM(path: path) { _, _ in .cancel }) == .cancelled)
    }
}

/// CRC-32 of `bytes`, as PNG chunks store it.
private func crc32(_ bytes: [UInt8]) -> UInt32 {
    ~bytes.reduce(~UInt32(0)) { crc, byte in
        (0 ..< 8).reduce(crc ^ UInt32(byte)) { crc, _ in (crc >> 1) ^ (0xEDB8_8320 & (0 &- (crc & 1))) }
    }
}

/// The big-endian bytes of `value`.
private func bigEndian(_ value: UInt32) -> [UInt8] {
    (0 ..< 4).map { UInt8(truncatingIfNeeded: value >> (24 - 8 * $0)) }
}

/// A valid 8 x 8 RGB PNG of a gradient, its pixels in one stored deflate block.
private func png() -> [UInt8] {
    let raw: [UInt8] = (0 ..< 8).flatMap { row in
        [0] + (0 ..< 24).map { UInt8(truncatingIfNeeded: row * 32 + $0 * 8) }
    }
    var low: UInt32 = 1
    var high: UInt32 = 0
    for byte in raw {
        low = (low + UInt32(byte)) % 65521
        high = (high + low) % 65521
    }
    let length = UInt16(raw.count)
    let lengths = [UInt8(length & 0xFF), UInt8(length >> 8), UInt8(~length & 0xFF), UInt8(~length >> 8)]
    let stored = [0x78, 0x01, 0x01] + lengths
    let chunks: [(String, [UInt8])] = [
        ("IHDR", [0, 0, 0, 8, 0, 0, 0, 8, 8, 2, 0, 0, 0]),
        ("IDAT", stored + raw + bigEndian(high << 16 | low)),
        ("IEND", []),
    ]
    return chunks.reduce([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) { png, chunk in
        let body = Array(chunk.0.utf8) + chunk.1
        return png + bigEndian(UInt32(chunk.1.count)) + body + bigEndian(crc32(body))
    }
}

/// A valid 16 kHz mono 16-bit WAV of a sawtooth.
private func wav(samples: Int = 1600) -> [UInt8] {
    func littleEndian<Value: FixedWidthInteger>(_ value: Value) -> [UInt8] {
        (0 ..< Value.bitWidth / 8).map { UInt8(truncatingIfNeeded: value >> (8 * $0)) }
    }
    let riff = Array("RIFF".utf8) + littleEndian(UInt32(36 + samples * 2)) + Array("WAVEfmt ".utf8)
    let format = littleEndian(UInt32(16)) + littleEndian(UInt16(1)) + littleEndian(UInt16(1))
    let rates = littleEndian(UInt32(16000)) + littleEndian(UInt32(32000))
    let framing = littleEndian(UInt16(2)) + littleEndian(UInt16(16))
    let data = Array("data".utf8) + littleEndian(UInt32(samples * 2))
    let sawtooth = (0 ..< samples).flatMap { littleEndian(Int16($0 % 64 * 512 - 16384)) }
    return riff + format + rates + framing + data + sawtooth
}

/// Every row of a run, widened to `Float`.
private func values(_ rows: Rows?) -> [[Float]] { rows.map { $0.map { Array($0) } } ?? [] }

@Suite("Encoding", .enabled(if: compilesBF16, "needs bf16 in UFORM_ENCODER_DTYPES"))
struct EncodeTests {

    /// Both surfaces come from one call, the states one row per byte of text, and nothing past
    /// what was written.
    @Test func textLandsBothSurfaces() throws {
        let model = try model()
        let dimensions = try model.describe().dimensions
        let arena = try Arena()
        let stats = EncodeStats()
        let encoded = try model.textEncode(
            ["ab", "cde"],
            outputs: [.embeddings, .states],
            arena: arena,
            config: EncodeConfig(stats: stats)
        )
        let embeddings = try #require(encoded.embeddings)
        let states = try #require(encoded.states)
        #expect(embeddings.count == 2 && embeddings.columns == dimensions && embeddings.dtype == .f32)
        #expect(embeddings.stride == dimensions * 4)
        #expect(embeddings.allSatisfy { row in row.count == dimensions && row.allSatisfy(\.isFinite) })
        #expect(states.map(\.count) == [2, 3])
        #expect(states.rows.count == 5)
        #expect(stats.truncated == 0 && stats.tokens == 5)
        #expect(embeddings.withUnsafeBytes(\.count) == 2 * dimensions * 4)
    }

    /// `outputs` decides which C pointers cross, so a surface it leaves out is nil, and naming
    /// none is refused.
    @Test func outputsChooseTheSurfaces() throws {
        let model = try model()
        let arena = try Arena()
        let embedded = try model.textEncode(["blue house"], arena: arena)
        #expect(embedded.embeddings?.count == 1 && embedded.states == nil)
        let stated = try model.textEncode(["blue house"], outputs: .states, arena: arena)
        #expect(stated.embeddings == nil && stated.states?[0].count == 10)
        #expect(failureStatus(of: try model.textEncode(["blue house"], outputs: [], arena: arena)) == .invalidArgument)
    }

    /// Token vectors share the states' offsets and have unit length, or are refused by a model
    /// without a token head.
    @Test func tokenVectorsFollowTheTokenHead() throws {
        let model = try model()
        let tokenWidth = try model.describe().tokenWidth
        let arena = try Arena()
        let texts = ["ab", "cde"]
        let outputs: Outputs = [.states, .tokenVectors]
        guard tokenWidth > 0 else {
            #expect(failureStatus(of: try model.textEncode(texts, outputs: outputs, arena: arena)) == .unsupported)
            return
        }
        let encoded = try model.textEncode(texts, outputs: outputs, arena: arena)
        let vectors = try #require(encoded.tokenVectors)
        #expect(vectors.map(\.count) == encoded.states?.map(\.count))
        #expect(vectors.rows.columns == tokenWidth)
        #expect(vectors.rows.allSatisfy { row in abs(row.reduce(0) { $0 + $1 * $1 } - 1) < 0.02 })
    }

    /// Each item's probabilities cover its choices and sum to one, or a model without the
    /// byte decoder refuses.
    @Test func choicesSumToOnePerItem() throws {
        let model = try model()
        let groups = try model.describe().choiceTemperatureGroups
        let arena = try Arena()
        let choices: [[UInt8]] = [Array("yn".utf8), Array("ABC".utf8), Array("s".utf8)]
        let texts = ["keep this candidate? ", "expand which neighbor? ", "stop? "]
        guard groups > 0 else {
            #expect(failureStatus(of: try model.textChoose(texts, choices: choices, arena: arena)) == .unsupported)
            return
        }
        let stats = EncodeStats()
        let chosen = try model.textChoose(
            texts,
            choices: choices,
            temperatureGroups: [0, 0, 0],
            arena: arena,
            stats: stats
        )
        #expect(stats.truncated == 0 && stats.tokens > 0)
        #expect(chosen.probabilities.map(\.count) == [2, 3, 1])
        #expect(chosen.probabilities.allSatisfy { abs($0.reduce(0, +) - 1) < 0.001 })
        let past = [0, UInt32(groups), 0]
        let refused = failureStatus(
            of: try model.textChoose(texts, choices: choices, temperatureGroups: past, arena: arena)
        )
        #expect(refused == .invalidArgument)
    }

    @Test func longItemsAreTruncatedAtTheContext() throws {
        let model = try model()
        let context = try model.describe().context
        let stats = EncodeStats()
        let encoded = try model.textEncode(
            [String(repeating: "x", count: context + 88), "short"],
            outputs: .states,
            arena: try Arena(),
            config: EncodeConfig(stats: stats)
        )
        #expect(encoded.states?.map(\.count) == [context, 5])
        #expect(stats.truncated == 1 && stats.tokens == context + 5)
        // One report serves every modality, each call overwriting the last one's counts.
        let config = EncodeConfig(stats: stats)
        let images = try model.imageEncode([png()], outputs: .states, arena: try Arena(), config: config)
        #expect(images.states?.map(\.count) == [stats.tokens] && stats.truncated == 0)
    }

    /// Every verb lowers its inputs into the tape its C structure reads, and equal items
    /// span equal tokens.
    @Test func everyVerbLandsItsShapes() throws {
        let model = try model()
        let arena = try Arena()
        // Each call rewinds the arena, so every result is read before the next call.
        let images = try #require(try model.imageEncode([png(), png()], outputs: .states, arena: arena).states)
        #expect(images[0].count > 0 && images.map(\.count) == [images[0].count, images[0].count])
        let recordings = try #require(try model.audioEncode([wav(), wav()], outputs: .states, arena: arena).states)
        #expect(recordings[0].count > 0 && recordings.map(\.count) == [recordings[0].count, recordings[0].count])
        // The engine fails an undecodable file whole as malformed; the stub decodes nothing, so it
        // encodes any bytes.
        let clip: [UInt8] = Array(repeating: 1, count: 40)
        if let status = failureStatus(of: try model.videoEncode([clip], arena: arena)) { #expect(status == .malformed) }

        let pixels = try model.imageEncodePixels(
            [Array(repeating: 9, count: 16 * 8 * 3)],
            heights: [16],
            widths: [8],
            outputs: .states,
            arena: arena
        )
        let pixelStates = try #require(pixels.states)
        #expect(pixelStates[0].count > 0)

        let stats = EncodeStats()
        let samples = try model.audioEncodeSamples(
            [Array(repeating: 0.5, count: 600)],
            sampleRate: 16000,
            arena: arena,
            config: EncodeConfig(stats: stats)
        )
        #expect(samples.embeddings?.count == 1 && stats.tokens > 0)
    }

    @Test func malformedInputsAreRefused() throws {
        let model = try model()
        let arena = try Arena()
        let pixels: [[UInt8]] = [Array(repeating: 9, count: 10)]
        #expect(
            failureStatus(of: try model.imageEncodePixels(pixels, heights: [2], widths: [2], arena: arena))
                == .shapeMismatch
        )
        // The heights and widths cross behind pointers that have no count, so the
        // binding counts them.
        #expect(
            failureStatus(of: try model.imageEncodePixels(pixels, heights: [], widths: [], arena: arena))
                == .shapeMismatch
        )
        #expect(failureStatus(of: try model.audioEncodeSamples([[1]], sampleRate: 0, arena: arena)) == .invalidArgument)
        let f64 = EncodeConfig(outputsDType: .f64)
        #expect(failureStatus(of: try model.textEncode(["a"], arena: arena, config: f64)) == .unsupported)
    }

    /// Narrower outputs widen back to `Float` within their precision, from the same seeded draws.
    @Test func narrowDTypesWidenOnRead() throws {
        let model = try model()
        let dimensions = try model.describe().dimensions
        let wide = values(try model.textEncode(["scalars"], arena: try Arena()).embeddings)
        for (dtype, tolerance) in [(DType.bf16, Float(1) / 128), (DType.f16, Float(1) / 1024)] {
            let config = EncodeConfig(outputsDType: dtype)
            let encoded = try model.textEncode(["scalars"], arena: try Arena(), config: config)
            #expect(encoded.embeddings?.dtype == dtype && encoded.embeddings?.stride == dimensions * 2)
            let narrow = values(encoded.embeddings)
            #expect(zip(wide[0], narrow[0]).allSatisfy { abs($0 - $1) <= tolerance })
        }
    }

    @Test func progressReportsAndStops() throws {
        let model = try model()
        let arena = try Arena()
        let reports = Reports()
        let texts = (0 ..< 8).map { "item \($0)" }
        let reporting = EncodeConfig(
            progress: { completed, _ in
                reports.count += 1
                reports.completed = completed
                return .continue
            },
            progressSteps: 4
        )
        _ = try model.textEncode(texts, arena: arena, config: reporting)
        #expect(reports.count == 4 && reports.completed == 8)
        let stopped = EncodeConfig(progress: { _, _ in .cancel })
        #expect(failureStatus(of: try model.textEncode(texts, arena: arena, config: stopped)) == .cancelled)
        #expect(try model.textEncode(texts, arena: arena).embeddings?.count == 8)
    }

    /// A view keeps its arena alive, so a result outlives the caller's references to the model
    /// and the arena.
    @Test func resultsOutliveTheirModelAndArena() throws {
        var model: Model? = try model()
        var arena: Arena? = try Arena()
        let encoded = try #require(model).textEncode(["kept"], arena: try #require(arena))
        let expected = values(encoded.embeddings)
        model = nil
        arena = nil
        #expect(values(encoded.embeddings) == expected)
    }

    /// An arena refuses to close while one of its views is read, and serves on until it closes.
    @Test func aViewBeingReadKeepsItsArenaOpen() throws {
        let model = try model()
        let arena = try Arena()
        let rows = try #require(try model.textEncode(["read"], arena: arena).embeddings)
        let refused = try rows.withUnsafeBytes { _ in failureStatus(of: try arena.close()) }
        #expect(refused == .contended)
        #expect(try model.textEncode(["served"], arena: arena).embeddings?.count == 1)
        try arena.close()
        #expect(failureStatus(of: try model.textEncode(["refused"], arena: arena)) == .uninitialized)
    }

    /// The arena's next call rewinds it, so a view an earlier call answered traps on its next read
    /// rather than reading what the later call wrote there.
    #if os(macOS) || os(Linux)
        @Test func aLaterCallEndsTheEarlierViews() async {
            await #expect(processExitsWith: .failure) {
                let model = try Model.loadRAM(path: try checkpoint())
                let arena = try Arena()
                let first = try model.textEncode(["first"], arena: arena)
                _ = try model.textEncode(["second"], arena: arena)
                _ = first.embeddings?[0]
            }
        }
    #endif
}

/// The statuses a handler's own calls failed with; a handler never runs on two threads at once.
private final class Refusals: @unchecked Sendable {
    var statuses: [UForm.Status?] = []
}

@Suite("Deferred", .enabled(if: compilesBF16, "needs bf16 in UFORM_ENCODER_DTYPES"))
struct DeferredTests {

    /// The calling thread, a blocking executor call and a deferred one land the same rows, and a
    /// deferred call answers the same every time it is waited on.
    @Test func everyReceiverLandsTheSameRows() throws {
        let model = try model()
        let executor = try Executor.forRAM()
        let texts = ["one", "two words"]
        let here = values(try model.textEncode(texts, arena: try Arena()).embeddings)
        let arena = try Arena(on: executor, residency: .ram)
        let blocking = values(try model.on(executor).textEncode(texts, arena: arena).embeddings)
        let call = try model.deferred(executor).textEncode(texts, arena: arena)
        let deferred = values(try call.wait().embeddings)
        #expect(call.status == .success)
        #expect(here == blocking && blocking == deferred)
        #expect(values(try call.wait().embeddings) == deferred)
    }

    /// A call made from the handler of a call holding the executor finishes `contended` without
    /// running, as closing that executor there does, and the holding call continues.
    @Test func aHeldExecutorRefusesOtherCalls() throws {
        let model = try model()
        let executor = try Executor.forRAM()
        let refusals = Refusals()
        let config = EncodeConfig(progress: { _, _ in
            do throws(UForm.Error) {
                _ = try model.on(executor).describe()
                refusals.statuses.append(nil)
            }
            catch {
                refusals.statuses.append(error.status)
            }
            do throws(UForm.Error) {
                try executor.close()
                refusals.statuses.append(nil)
            }
            catch {
                refusals.statuses.append(error.status)
            }
            return .continue
        })
        let arena = try Arena(on: executor, residency: .ram)
        let call = try model.deferred(executor).textEncode(["a", "b"], arena: arena, config: config)
        #expect(try call.wait().embeddings?.count == 2)
        #expect(!refusals.statuses.isEmpty && refusals.statuses.allSatisfy { $0 == .contended })
        _ = try model.on(executor).describe()
    }

    /// Draining waits until no call holds the executor, and the deferred inputs were copied at
    /// submission.
    @Test func drainingFinishesTheCopiedCalls() throws {
        let model = try model()
        let executor = try Executor.forRAM()
        let arena = try Arena(on: executor, residency: .ram)
        var texts = ["copied"]
        let call = try model.deferred(executor).textEncode(texts, outputs: .states, arena: arena)
        texts = []
        try executor.drain()
        #expect(call.status == .success)
        #expect(try call.wait().states?[0].count == 6)
    }

    /// Awaiting suspends rather than blocks, and reads the views back in the
    /// awaiting actor's isolation.
    @MainActor @Test func awaitingSuspendsOnTheConcurrencyRuntime() async throws {
        let model = try model()
        let executor = try Executor.forRAM()
        let call = try model.deferred(executor).audioEncodeSamples(
            [Array(repeating: 0.25, count: 512)],
            sampleRate: 8000,
            outputs: [.embeddings, .states],
            arena: try Arena(on: executor, residency: .ram)
        )
        let encoded = try await call.value
        let states = try #require(encoded.states)
        #expect(states[0].count > 0 && encoded.embeddings?.count == 1)
    }

    /// A failure the library catches arrives through the call's status and wait.
    @Test func failuresArriveOnceFinal() throws {
        let model = try model()
        let executor = try Executor.forRAM()
        let arena = try Arena(on: executor, residency: .ram)
        let call = try model.deferred(executor).textEncode(["a"], outputs: [], arena: arena)
        #expect(failureStatus(of: try call.wait()) == .invalidArgument)
        #expect(call.status == .invalidArgument)
        let stopped = EncodeConfig(progress: { _, _ in .cancel })
        let cancelled = try model.deferred(executor).textEncode(["a"], arena: arena, config: stopped)
        #expect(failureStatus(of: try cancelled.wait()) == .cancelled)
    }

    /// A final deferred call gives back its executor and its arena, so both serve the next call.
    @Test func aFinalDeferredCallGivesBackItsArena() throws {
        let model = try model()
        let executor = try Executor.forRAM()
        let arena = try Arena(on: executor, residency: .ram)
        let call = try model.deferred(executor).textEncode(["held"], arena: arena)
        let held = try call.wait()
        #expect(held.embeddings?.count == 1)
        #expect(try model.textEncode(["other", "again"], arena: arena).embeddings?.count == 2)
    }

    /// Releasing a deferred call waits until it is final, so its outcome and copied inputs never
    /// dangle.
    @Test func releasingADeferredCallWaitsForIt() throws {
        let model = try model()
        let executor = try Executor.forRAM()
        let reports = Reports()
        let config = EncodeConfig(progress: { completed, _ in
            reports.completed = completed
            return .continue
        })
        _ = try model.deferred(executor).textEncode(["a", "b"], arena: try Arena(), config: config)
        #expect(reports.completed == 2)
    }
}

@Suite("Training")
struct TrainTests {

    /// The defaults are the library's own, those of the contrastive loss following its form.
    @Test func defaultsAreTheLibrarys() {
        let (sigmoid, balanced) = (Contrastive(), Contrastive(pairLoss: .balanced))
        #expect(sigmoid.inverseTemperature == 10 && sigmoid.bias == -10)
        #expect(balanced.inverseTemperature == 1 && balanced.bias == 0)
        #expect(Choices().brierWeight == 0.5 && Choices(brierWeight: 0).brierWeight == 0)
        #expect(Schedule().learningRate == 5e-4 && Masking().audioWeight == 1)
        #expect(LateInteraction().inverseTemperature == 1)
    }

    /// Training constructors refuse a RAM executor, with the status depending on the build.
    @Test func constructorsRefuseRAMExecutor() throws {
        let executor = try Executor.forRAM()
        let trainingRefusal: UForm.Status = trainingCompiled ? .device : .unsupported
        #expect(failureStatus(of: try Mesh.bootstrap(executor: executor)) == trainingRefusal)
        let refused = failureStatus(
            of: try Trainer.initVRAM(
                executor: executor,
                depth: 2,
                hidden: 128,
                batch: BatchShape(maxRowsPerDevice: 4, maxSegmentsPerDevice: 8, maxColumnsPerRow: 64),
                schedule: Schedule(steps: 10)
            )
        )
        #expect(refused == trainingRefusal)
    }

    /// A closed mesh refuses every later call, and closing it again does nothing.
    @Test(.enabled(if: try trainingCompiled && !gpuDevices.isEmpty, "needs training and a GPU"))
    func aClosedMeshRefusesLaterCalls() throws {
        let mesh = try Mesh.bootstrap(executor: try Executor.forVRAM(devices: [0]))
        #expect(try mesh.describe().gpusPerHostDomain == 1)
        try mesh.close()
        try mesh.close()
        #expect(failureStatus(of: try mesh.describe()) == .uninitialized)
    }

    /// The receivers expose the trainer's own verbs, blocking or deferred; without a GPU no trainer
    /// exists, so only their shapes are checked here.
    @Test func receiversCarryTheTrainersVerbs() {
        let blocking: (Trainer, Executor) throws(UForm.Error) -> TrainerStep = {
            trainer,
            executor throws(UForm.Error) in
            try trainer.on(executor).step(modalities: [.text], contents: [[1]])
        }
        let deferred: (Trainer, Executor) throws(UForm.Error) -> Deferred<TrainerStep> = {
            trainer,
            executor throws(UForm.Error) in
            try trainer.deferred(executor).step(modalities: [.text], contents: (data: [1], offsets: [0, 1]))
        }
        let saved: (Trainer, Executor) throws(UForm.Error) -> Deferred<Void> = {
            trainer,
            executor throws(UForm.Error) in
            try trainer.deferred(executor).save(path: "checkpoint.safetensors")
        }
        _ = (blocking, deferred, saved)
    }

    /// A deferred step returns before its GPU ends, and only a step given stats reports, counting
    /// those before it.
    @Test(.enabled(if: try trainingCompiled && !gpuDevices.isEmpty, "needs training and a GPU"))
    func aDeferredStepReturnsBeforeItsGPUEnds() throws {
        let gpu = try Executor.forVRAM(devices: [0])
        let trainer = try Trainer.initVRAM(
            executor: gpu,
            depth: 4,
            hidden: 512,
            batch: BatchShape(maxRowsPerDevice: 32, maxSegmentsPerDevice: 64, maxColumnsPerRow: 1024),
            objective: .masked,
            schedule: Schedule(steps: 2)
        )
        let contents = [Array("a caption".utf8)]
        let call = try trainer.deferred(gpu).step(modalities: [.text], contents: contents)
        #expect(call.status == .deferred)
        _ = try call.wait()
        #expect(call.status == .success)
        let stats = TrainerStepStats()
        _ = try trainer.deferred(gpu).step(modalities: [.text], contents: contents, stats: stats).wait()
        #expect(stats.step == 2)
    }
}

/// The Quickstart of `swift/README.md`, line for line. It reads the checkpoint and the photo from
/// the paths the suite owns rather than `model.safetensors` and `cat.png` in the working directory,
/// since suites run in parallel and share one, and it returns the caption it would print.
@Suite("Quickstart", .enabled(if: compilesBF16, "needs bf16 in UFORM_ENCODER_DTYPES"))
struct QuickstartTests {
    @Test func theCaptionClosestToThePhotoIsNamed() throws {
        let photoPath = FileManager.default.temporaryDirectory.appendingPathComponent("cat-\(UUID().uuidString).png")
        try Data(png()).write(to: photoPath)

        let executor = try Executor.forRAM()
        let textsArena = try Arena(on: executor, residency: .ram)
        let imagesArena = try Arena(on: executor, residency: .ram)
        let model = try Model.loadRAM(path: try checkpoint())

        let captions = ["a cat on a mat", "a sunrise over the bay"]
        let photo = [UInt8](try Data(contentsOf: photoPath))
        let texts = try model.on(executor).textEncode(captions, arena: textsArena).embeddings!
        let photos = try model.on(executor).imageEncode([photo], arena: imagesArena).embeddings!
        let image = Array(photos[0])

        func cosine(_ text: Rows.Row) -> Float {
            let dot = zip(text, image).reduce(Float(0)) { $0 + $1.0 * $1.1 }
            return dot / (text.reduce(Float(0)) { $0 + $1 * $1 } * image.reduce(Float(0)) { $0 + $1 * $1 }).squareRoot()
        }
        let best = cosine(texts[1]) > cosine(texts[0]) ? 1 : 0
        #expect(captions.contains(captions[best]))
        #expect(!cosine(texts[best]).isNaN)
    }
}
