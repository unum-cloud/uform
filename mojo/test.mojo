"""The Mojo binding's tests, registered in `main` since Mojo has no test discovery.

The pure-logic group needs no library. The rest call the library and are skipped when it is not on
the loader path, and the model checks also need the tiny checkpoint `UFORM_TEST_CHECKPOINT` names,
which `uform_tiny_checkpoint` writes; without one they are skipped.

File: mojo/test.mojo
Author: Ash Vardanian
Date: November 8, 2026
"""

from std.ffi import c_int
from std.math import sqrt
from std.os import getenv
from std.runtime._asyncrt import create_raising_task
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from uform import (
    Arena,
    BytesView,
    Completion,
    Continuation,
    Contrastive,
    CPUClass,
    Deferred,
    Edges,
    EncodeConfig,
    EncodeStats,
    Error,
    Executor,
    GPUClass,
    GPUDevice,
    GPUVendor,
    ImageShape,
    LateInteractionSide,
    Library,
    Mesh,
    Modality,
    Model,
    Mood,
    MultimemTier,
    Negatives,
    Objective,
    Outputs,
    PairLossForm,
    Progress,
    RAMOptions,
    Relations,
    Residency,
    ScalarKind,
    Status,
    TapeView,
    TextChooseConfig,
    Trainer,
    TrainerInitVRAMConfig,
    TrainerStepConfig,
    TrainerStepStats,
    VRAMOptions,
)
from uform.types import NULL_ADDRESS, Address, Call, Outcome, Unwritten, _block

comptime library_missing_k = "the shared library is not on the loader path"
comptime checkpoint_missing_k = "needs UFORM_TEST_CHECKPOINT"
comptime bf16_missing_k = "needs bf16 in UFORM_ENCODER_DTYPES"


# region Shared Testing
def _skipped(reason: String):
    """Announces a skipped test, so a run shows what it left out rather than passing in silence."""
    print("skipped:", reason)


def _split_mix_bits(value: UInt64) -> UInt64:
    """SplitMix64's finalizer, a bijection that spreads every input bit over all 64 output bits."""
    var mixed = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EB
    return mixed ^ (mixed >> 31)


def _stream_key(seed: UInt64, name: String, index: UInt64 = 0) -> UInt64:
    """The `index`-th stream of the family `name` under `seed`, identical in C, C++, Rust and Python."""
    var hashed: UInt64 = 0xCBF29CE484222325
    for byte in name.as_bytes():
        hashed = (hashed ^ UInt64(byte)) * 0x100000001B3
    return _split_mix_bits(_split_mix_bits(seed ^ hashed) + index)


# endregion Shared Testing

# region Pure Logic


def test_outputs_combine_as_flags() raises:
    """`Outputs` combines with `|`, and each flag is contained only where it was named."""
    var both = Outputs.EMBEDDINGS | Outputs.STATES
    assert_true(both.contains(Outputs.EMBEDDINGS) and both.contains(Outputs.STATES))
    assert_false(both.contains(Outputs.TOKEN_VECTORS))


def test_dtypes_follow_their_element_types() raises:
    """Each Mojo element type maps to the kind that stores it, and the rest to `UNKNOWN`."""
    assert_true(ScalarKind.of[DType.float32]() == ScalarKind.F32)
    assert_true(ScalarKind.of[DType.bfloat16]() == ScalarKind.BF16)
    assert_true(ScalarKind.of[DType.uint8]() == ScalarKind.U8)
    assert_true(ScalarKind.of[DType.uint16]() == ScalarKind.UNKNOWN)

    assert_equal(ScalarKind.I32.bits_per_scalar(), 32)
    assert_equal(ScalarKind.U4X2.bits_per_scalar(), 4)
    assert_equal(ScalarKind.UNKNOWN.bits_per_scalar(), 0)
    assert_equal(ScalarKind(99).bits_per_scalar(), 8)


def test_empty_buffers_preserve_pointer_contracts() raises:
    var bytes = BytesView.of(Span[UInt8, ImmUntrackedOrigin]()).arguments()
    assert_true(bytes.data != NULL_ADDRESS)
    assert_equal(bytes.length, UInt(0))
    var ids: List[Int32] = [1]
    ids.clear()
    assert_false(Bool(RAMOptions.on(ids).arguments().memory_domains))
    assert_false(Bool(VRAMOptions.on(ids).arguments().devices))
    var config = Contrastive()
    assert_false(Bool(config._arguments().matryoshka_dimensions))
    config.matryoshka_dimensions.append(8)
    assert_equal(config._arguments().matryoshka_dimensions.value()[], UInt(8))
    _ = config^


def test_tapes_refuse_offsets_past_their_elements() raises:
    """A tape whose last offset ends past its elements is refused before any call reads it."""
    var data: List[UInt8] = [1, 2, 3]
    var offsets: List[UInt] = [0, 2, 4]
    var refused = Status.SUCCESS
    try:
        _ = TapeView.of(data, offsets)
    except error:
        refused = error.status
    assert_true(refused == Status.SHAPE_MISMATCH, "offsets past the elements must be refused")
    var fitting: List[UInt] = [0, 1, 3]
    assert_equal(len(TapeView.of(data, fitting)), 2)
    var empty = List[UInt8]()
    var start: List[UInt] = [0]
    assert_equal(len(TapeView.of(empty, start)), 0)


def test_relations_view_the_callers_arrays() raises:
    """Gathering edge sets keeps the original arrays and leaves absent weights empty."""
    var offsets: List[UInt] = [0, 1, 1]
    var ids: List[UInt32] = [1]
    var weights = List[Float32]()
    var relations = Relations.of(Edges.of(offsets, ids, weights))
    assert_equal(Int(relations.attract.ids.unsafe_ptr()), Int(ids.unsafe_ptr()))
    assert_equal(len(relations.attract.weights), 0)
    assert_equal(len(relations.repel.offsets), 0)


# endregion Pure Logic

# region Engine


def _library_is_present() raises -> Bool:
    """Whether the shared library is on the loader path; any other failure to load it raises rather than skips."""
    try:
        _ = Library()
        return True
    except error:
        if error.status != Status.LIBRARY_MISSING:
            raise error
        return False


def test_names_round_trip_through_the_library_and_refuse_strangers() raises:
    """Every enumerator's spelling reads back as the same enumerator, and a spelling no table holds is refused."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    assert_equal(library.status_name(Status.SHAPE_MISMATCH), "shape-mismatch")
    assert_true(library.status_from_name("io") == Status.IO)
    assert_equal(library.dtype_name(ScalarKind.F32), "f32")
    assert_true(library.dtype_from_name("bf16") == ScalarKind.BF16)
    assert_equal(library.mood_name(Mood.SPINNING), "spinning")
    assert_true(library.mood_from_name("parked") == Mood.PARKED)
    assert_equal(library.cpu_class_name(CPUClass.INTEL_HASWELL), "intel-haswell")
    assert_true(library.cpu_class_from_name("intel-haswell") == CPUClass.INTEL_HASWELL)
    assert_equal(library.gpu_class_name(GPUClass.NVIDIA_HOPPER), "nvidia-hopper")
    assert_true(library.gpu_class_from_name("nvidia-hopper") == GPUClass.NVIDIA_HOPPER)
    assert_equal(library.modality_name(Modality.AUDIO), "audio")
    assert_true(library.modality_from_name("image") == Modality.IMAGE)
    assert_equal(library.objective_name(Objective.JOINT), "joint")
    assert_true(library.objective_from_name("contrastive") == Objective.CONTRASTIVE)
    assert_equal(library.negatives_name(Negatives.NAMED), "named")
    assert_true(library.negatives_from_name("ambient") == Negatives.AMBIENT)
    assert_equal(library.multimem_tier_name(MultimemTier.PEER_READ), "peer-read")
    assert_true(library.multimem_tier_from_name("peer-read") == MultimemTier.PEER_READ)
    for code in range(4):
        var form = PairLossForm(c_int(code))
        assert_true(library.pair_loss_form_from_name(library.pair_loss_form_name(form)) == form)
        var side = LateInteractionSide(c_int(code))
        assert_true(library.late_interaction_side_from_name(library.late_interaction_side_name(side)) == side)
    assert_equal(library.pair_loss_form_name(PairLossForm.SIGMOID), "sigmoid")
    assert_equal(library.late_interaction_side_name(LateInteractionSide.QUERY_AND_DOCUMENT), "query-and-document")
    assert_equal(library.gpu_vendor_name(GPUVendor.NVIDIA), "nvidia")
    assert_equal(library.residency_name(Residency.VRAM), "vram")
    assert_equal(library.status_name(Status.UNINITIALIZED), "uninitialized")
    for status in [
        Status.SHAPE_MISMATCH,
        Status.UNSUPPORTED_LAYOUT,
        Status.INVALID_ARGUMENT,
        Status.CONTENDED,
        Status.UNINITIALIZED,
        Status.OVERFLOW,
        Status.DEVICE,
    ]:
        var printed = String(Error(status, "probe"))
        assert_equal(printed, "UForm: " + library.status_name(status) + " [probe]", "as the engine spells it")
    var refused = Status.SUCCESS
    try:
        _ = library.mood_from_name("sleepy")
    except error:
        refused = error.status
    assert_true(refused == Status.INVALID_ARGUMENT, "an unrecognized spelling must be refused, not read as a default")


def test_gpu_devices_count_what_the_process_drives() raises:
    """The listing fills no more entries than it is given, and a host-only build counts none."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var devices = List[GPUDevice]()
    for _ in range(4):
        devices.append(GPUDevice())
    var count = library.gpu_devices(devices)
    assert_true(count >= 0)
    for position in range(min(count, len(devices))):
        assert_true(devices[position].memory_bytes > 0 and devices[position].name().byte_length() > 0)
    var refusals = List[Status]()
    for name in ["cuda", "cuda:4096"]:
        try:
            _ = library.device_from_name(name)
        except error:
            refusals.append(error.status)
    assert_true(refusals == [Status.INVALID_ARGUMENT, Status.DEVICE])


def test_a_device_executor_needs_a_device() raises:
    """Without a drivable GPU, a device executor is refused rather than made."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var streams: List[Int] = [1 << 12]
    var mismatched = Status.SUCCESS
    try:
        _ = Executor.for_vram(library, streams=streams)
    except error:
        mismatched = error.status
    assert_true(mismatched == Status.SHAPE_MISMATCH, "streams beside no named device must be refused")
    var none = List[GPUDevice]()
    if library.gpu_devices(none) > 0:
        _skipped("needs a machine without a GPU")
        return
    var refused = Status.SUCCESS
    try:
        _ = Executor.for_vram(library)
    except error:
        refused = error.status
    assert_true(refused == Status.UNSUPPORTED or refused == Status.DEVICE, "a device executor needs a device")


def test_executors_and_arenas_open_and_drain() raises:
    """A RAM executor drains, and arenas open in host pages on the calling thread and on the executor."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, RAMOptions(), threads=2)
    executor.drain(Mood.SPINNING)
    executor.drain()
    assert_true(executor.residency() == Residency.RAM and Executor(library).residency() == Residency.RAM)
    var inline_arena = Arena(library)
    var pooled_arena = Arena(executor, Residency.RAM)
    assert_true(inline_arena.residency() == Residency.RAM and pooled_arena.residency() == Residency.RAM)
    var refused = Status.SUCCESS
    try:
        _ = Arena(executor, Residency.VRAM)
    except error:
        refused = error.status
    assert_true(refused == Status.DEVICE, "device memory needs a GPU executor")
    # The arena shares its executor, so giving the variable another one leaves the arena usable.
    executor = Executor.for_ram(library, threads=1)
    assert_true(pooled_arena.residency() == Residency.RAM)
    executor.drain()


def _stop_at_first_report(completed: Int, total: Int, reports: Pointer[Int, MutAnyOrigin]) -> Continuation:
    """A progress handler counting its reports and cancelling at the first."""
    reports[] += 1
    return Continuation.CANCEL


def test_negative_counts_are_refused() raises:
    """A negative count raises before C can read it as a huge one, whether nested, blocking or deferred."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=1)
    var refusals = List[String]()
    try:
        _ = Executor.for_ram(library, threads=1, scratch_limit=-1)
    except error:
        refusals.append(String(error))
    var config = TrainerInitVRAMConfig()
    config.batch.image = ImageShape(patch_side=-1)
    try:
        _ = Trainer.init_vram(executor, config)
    except error:
        refusals.append(String(error))
    var trainer = Trainer(address=NULL_ADDRESS, mesh=None, executor=executor)
    var reports = 0
    var progress = Progress.of[_stop_at_first_report](Pointer(to=reports), steps=-1)
    var saving = trainer.deferred(executor).save("uform-mojo-refused.safetensors", progress)
    try:
        _ = saving.wait()
    except error:
        refusals.append(String(error))
    var reason = "]: Counts and limits must not be negative"
    assert_equal(
        refusals,
        [
            "UForm: invalid-argument [uform_executor_for_ram" + reason,
            "UForm: invalid-argument [uform_trainer_init_vram" + reason,
            "UForm: invalid-argument [uform_trainer_save" + reason,
        ],
    )


def _keeps(library: Library, dtype: ScalarKind) -> Bool:
    """Whether this build's `UFORM_ENCODER_DTYPES` keeps `dtype`, so a model loads in it."""
    return (library.encoder_dtypes_compiled() >> UInt64(dtype.code)) & 1 == 1


def test_a_missing_checkpoint_is_refused_with_its_status() raises:
    """Loading a path that does not exist raises `IO`."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if not _keeps(library, ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var refused = Status.SUCCESS
    try:
        _ = Model.load_ram(Executor(library), "/nonexistent/uform/model.safetensors")
    except error:
        refused = error.status
    assert_true(refused == Status.IO, "a missing checkpoint must be refused")


def test_left_out_dtypes_load_as_unsupported() raises:
    """A dtype `UFORM_ENCODER_DTYPES` leaves out raises `UNSUPPORTED`, whatever the checkpoint."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var left_out = 0
    for dtype in [ScalarKind.BF16, ScalarKind.E4M3]:
        if _keeps(library, dtype):
            continue
        left_out += 1
        var refused = Status.SUCCESS
        try:
            _ = Model.load_ram(Executor(library), "/nonexistent/uform/model.safetensors", quantization=dtype)
        except error:
            refused = error.status
        assert_true(refused == Status.UNSUPPORTED, "a left-out dtype must be refused as unsupported")
    if left_out == 0:
        _skipped("needs a dtype UFORM_ENCODER_DTYPES leaves out")


def test_undecodable_bytes_are_refused() raises:
    """A buffer holding no safetensors checkpoint is refused rather than loaded."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var bytes = "stand-in checkpoint bytes".as_bytes()
    var refused = Status.SUCCESS
    try:
        _ = Model.load_ram_buffer(Executor(library), bytes)
    except error:
        refused = error.status
    assert_true(refused != Status.SUCCESS and refused != Status.DEFERRED, "stand-in bytes must be refused")


def test_training_verbs_refuse_a_host_executor() raises:
    """Training constructors refuse a RAM executor with `DEVICE` when training is compiled and
    `UNSUPPORTED` otherwise. Null handles, a mesh's among them, answer `UNINITIALIZED`."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=1)
    var statuses = List[Status]()
    try:
        _ = Mesh.bootstrap(executor)
    except error:
        statuses.append(error.status)
    var config = TrainerInitVRAMConfig()
    try:
        _ = Trainer.init_vram(executor, config)
    except error:
        statuses.append(error.status)
    config.mesh = Mesh(address=NULL_ADDRESS, executor=executor)
    try:
        _ = Trainer.init_vram(executor, config)
    except error:
        statuses.append(error.status)
    var trainer = Trainer(address=NULL_ADDRESS, mesh=None, executor=executor)
    var modalities: List[Modality] = [Modality.TEXT]
    var contents = "a".as_bytes()
    var offsets: List[UInt] = [0, 1]
    var arena = Arena(executor, Residency.RAM)
    try:
        trainer.on(executor).step(modalities, TapeView.of(contents, offsets))
    except error:
        statuses.append(error.status)
    try:
        _ = trainer.on(executor).step(modalities, TapeView.of(contents, offsets), arena)
    except error:
        statuses.append(error.status)
    try:
        trainer.on(executor).save("uform-mojo-refused.safetensors")
    except error:
        statuses.append(error.status)
    var call = trainer.deferred(executor).save("uform-mojo-refused.safetensors")
    for _ in range(2):
        try:
            _ = call.wait()
        except error:
            statuses.append(error.status)
    var step = trainer.deferred(executor).step(modalities, TapeView.of(contents, offsets))
    try:
        _ = step.wait()
    except error:
        statuses.append(error.status)
    var embedding_step = trainer.deferred(executor).step(modalities, TapeView.of(contents, offsets), arena)
    try:
        _ = embedding_step.wait()
    except error:
        statuses.append(error.status)
    var no_offsets: List[UInt] = [0]
    var past_ids: List[UInt] = [0, 2]
    var ids: List[UInt32] = [0]
    var short_choices = TrainerStepConfig(choices=TapeView.of(contents, no_offsets))
    var short_edges = TrainerStepConfig(relations=Relations.of(Edges.of(no_offsets, ids, List[Float32]())))
    var long_edges = TrainerStepConfig(relations=Relations.of(Edges.of(past_ids, ids, List[Float32]())))
    var mismatches = List[Status]()
    try:
        trainer.on(executor).step(modalities, TapeView.of(contents, offsets), short_choices)
    except error:
        mismatches.append(error.status)
    try:
        trainer.on(executor).step(modalities, TapeView.of(contents, offsets), short_edges)
    except error:
        mismatches.append(error.status)
    try:
        trainer.on(executor).step(modalities, TapeView.of(contents, offsets), long_edges)
    except error:
        mismatches.append(error.status)
    assert_equal(len(mismatches), 3, "every short tape or edge set must be refused")
    for status in mismatches:
        assert_true(status == Status.SHAPE_MISMATCH, "a short tape or edge set is refused before the library reads it")
    var training_refusal = Status.DEVICE if library.training_compiled() else Status.UNSUPPORTED
    assert_equal(len(statuses), 10, "every training verb must be refused")
    for position in range(len(statuses)):
        if position < 2:
            assert_true(statuses[position] == training_refusal, "a training constructor refuses a RAM executor")
        else:
            assert_true(statuses[position] == Status.UNINITIALIZED, "a null handle is refused before its executor")
    var refused = Status.SUCCESS
    try:
        config.mesh.value().close()  # a null handle holds nothing to close
        _ = config.mesh.value().describe()
    except error:
        refused = error.status
    assert_true(refused == Status.UNINITIALIZED, "a null mesh is refused before the build's own refusal")


# endregion Engine

# region Model


def _checkpoint() -> String:
    """The tiny checkpoint the suites share, or empty when none is named."""
    return getenv("UFORM_TEST_CHECKPOINT")


def test_a_loaded_model_describes_itself_on_every_receiver() raises:
    """A loaded model reports a geometry, the same from its path as from its bytes."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var model = Model.load_ram(executor, path)
    var description = model.describe()
    assert_true(description.dimensions > 0 and description.context > 0)
    assert_true(description.quantization == ScalarKind.BF16)
    var bytes = open(path, "r").read_bytes()
    var from_buffer = Model.load_ram_buffer(executor, bytes).on(executor).describe()
    assert_equal(Int(from_buffer.dimensions), Int(description.dimensions))


def test_a_ceiling_loads_the_best_class_under_it() raises:
    """A serial or foreign ceiling loads the serial class, or is refused without one, and an executor's caps no load."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var uncapped = Model.load_ram(executor, path).describe().cpu_class
    var is_monoversioned = uncapped == CPUClass.MONOVERSIONED
    var floor = CPUClass.UNKNOWN  # stays unknown where the build refuses a serial ceiling
    var under_capped_threads = uncapped
    try:
        var capped = Executor.for_ram(library, cpu_class_ceiling=CPUClass.SERIAL, threads=1)
        floor = CPUClass.MONOVERSIONED if is_monoversioned else CPUClass.SERIAL
        under_capped_threads = Model.load_ram(capped, path).describe().cpu_class
    except error:
        assert_true(is_monoversioned and error.status == Status.UNSUPPORTED)
    assert_true(under_capped_threads == uncapped)
    for ceiling in [CPUClass.SERIAL, CPUClass.WASM64_EXTENDED]:
        var loaded = CPUClass.UNKNOWN
        try:
            loaded = Model.load_ram(executor, path, cpu_class_ceiling=ceiling).describe().cpu_class
        except error:
            assert_true(error.status == Status.UNSUPPORTED)
        assert_true(loaded == floor)


def test_texts_land_one_embedding_per_item_and_one_state_per_byte() raises:
    """Embeddings land one row per text at the model's width, and states one row per byte."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var model = Model.load_ram(executor, path)
    var dimensions = Int(model.describe().dimensions)
    var texts = "a caturban dog".as_bytes()
    var offsets: List[UInt] = [0, 5, 14]
    var arena = Arena(executor, Residency.RAM)
    var stats = EncodeStats()
    var encoded = model.on(executor).text_encode(
        TapeView.of(texts, offsets),
        Outputs.EMBEDDINGS | Outputs.STATES,
        arena,
        EncodeConfig(stats=Pointer(to=stats)),
    )
    var embeddings = encoded.embeddings().value()
    assert_equal(len(embeddings), 2)
    assert_equal(embeddings.columns(), dimensions)
    assert_equal(len(embeddings.row[DType.float32](1)), dimensions)
    assert_equal(len(embeddings.values[DType.float32]()), 2 * dimensions)
    var states = encoded.states().value()
    var state_offsets = states.offsets()
    assert_equal(Int(state_offsets[2]), Int(stats.tokens))
    assert_false(Bool(encoded.token_vectors()))


def test_arenas_serve_only_their_executors_calls() raises:
    """A GPU arena serves only its own executor's calls, and host pages none on a GPU."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    var library = Library()
    var listed = List[GPUDevice]()
    if not _keeps(library, ScalarKind.BF16) or library.gpu_devices(listed) == 0:
        _skipped("needs bf16 and a GPU")
        return
    var host = Executor.for_ram(library, threads=2)
    var gpu = Executor.for_vram(library)
    var second = Executor.for_vram(library)
    assert_true(gpu.residency() == Residency.VRAM)
    var model = Model.load_ram(host, path)
    var texts = "a cat".as_bytes()
    var offsets: List[UInt] = [0, 5]
    var host_arena = Arena(host, Residency.RAM)
    var statuses = List[Status]()
    for residency in [Residency.RAM, Residency.VRAM]:
        var gpu_arena = Arena(gpu, residency)
        try:
            _ = model.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, gpu_arena)
        except error:
            statuses.append(error.status)
        try:
            _ = model.on(second).text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, gpu_arena)
        except error:
            statuses.append(error.status)
    try:
        _ = model.on(gpu).text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, host_arena)
    except error:
        statuses.append(error.status)
    var call = model.deferred(gpu).text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, host_arena)
    try:
        _ = call.wait()
    except error:
        statuses.append(error.status)
    assert_equal(len(statuses), 6, "every foreign pairing must be refused")
    for position in range(len(statuses)):
        assert_true(statuses[position] == Status.DEVICE, "a foreign pairing is refused as DEVICE")


def test_a_gpu_writes_where_its_arena_is() raises:
    """A GPU's rows match the host's in an arena in RAM, and refuse the host in one in VRAM, but on Apple."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    var library = Library()
    var listed: List[GPUDevice] = [GPUDevice()]
    if not _keeps(library, ScalarKind.BF16) or library.gpu_devices(listed) == 0:
        _skipped("needs bf16 and a GPU")
        return
    var host = Executor.for_ram(library, threads=2)
    var positions: List[Int32] = [0]
    var gpu = Executor.for_vram(library, VRAMOptions.on(positions))
    var texts = "a caturban dog".as_bytes()
    var offsets: List[UInt] = [0, 5, 14]
    var host_arena = Arena(host, Residency.RAM)
    var host_model = Model.load_ram(host, path)
    var encoded = host_model.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, host_arena)
    var expected = encoded.embeddings().value()
    var refused = Status.SUCCESS
    try:
        _ = Model.load_vram(gpu, path, VRAMOptions())
    except error:
        refused = error.status
    assert_true(refused == Status.INVALID_ARGUMENT, "a load names its devices, whatever its executor drives")
    var model = Model.load_vram(gpu, path, VRAMOptions.on(positions))

    var ram_arena = Arena(gpu, Residency.RAM)
    var in_ram = model.on(gpu).text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, ram_arena)
    var landed = in_ram.embeddings().value()
    for item in range(2):
        var difference = Float32(0)
        var norm = Float32(0)
        var landed_row = landed.row[DType.float32](item)
        var row = expected.row[DType.float32](item)
        for column in range(len(row)):
            difference += (landed_row[column] - row[column]) ** 2
            norm += row[column] ** 2
        assert_true(sqrt(difference / norm) <= 0.05, "the GPU and the host agree")

    var vram_arena = Arena(gpu, Residency.VRAM)
    var in_vram = model.on(gpu).text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, vram_arena)
    assert_true(vram_arena.residency() == Residency.VRAM)
    assert_equal(len(in_vram.embeddings().value()), 2)
    var status = Status.SUCCESS
    try:
        _ = in_vram.embeddings().value().values[DType.float32]()
    except error:
        status = error.status
    assert_true(status == (Status.SUCCESS if listed[0].vendor == GPUVendor.APPLE else Status.DEVICE))


def test_training_defaults_are_the_librarys() raises:
    """The library writes every default, those of the contrastive loss following its form."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var sigmoid = library.contrastive_defaults(PairLossForm.DERIVED)
    var balanced = library.contrastive_defaults(PairLossForm.BALANCED)
    assert_equal(sigmoid.inverse_temperature, 10)
    assert_equal(sigmoid.bias, -10)
    assert_equal(balanced.inverse_temperature, 1)
    assert_equal(balanced.bias, 0)
    assert_true(balanced.pair_loss == PairLossForm.BALANCED)
    assert_equal(library.masking_defaults().audio_weight, 1)
    assert_equal(library.late_interaction_defaults().inverse_temperature, 1)
    assert_equal(library.choices_defaults().brier_weight, 0.5)
    assert_equal(library.schedule_defaults().learning_rate, 5e-4)


def test_a_deferred_step_counts_in_the_next_report() raises:
    """A deferred step its GPU's stream finishes answers once final, and the next step's report counts it, over a
    mesh closed once the trainer was made."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var listed = List[GPUDevice]()
    if not library.training_compiled() or library.gpu_devices(listed) == 0:
        _skipped("needs training and a GPU")
        return
    var positions: List[Int32] = [0]
    var gpu = Executor.for_vram(library, VRAMOptions.on(positions))
    var config = TrainerInitVRAMConfig()
    config.depth = 2
    config.hidden = 128
    config.batch.max_rows_per_device = 4
    config.batch.max_segments_per_device = 8
    config.batch.max_columns_per_row = 64
    config.masking = library.masking_defaults()
    config.schedule = library.schedule_defaults()
    config.schedule.steps = 2
    var mesh = Mesh.bootstrap(gpu)
    config.mesh = mesh
    var trainer = Trainer.init_vram(gpu, config)
    mesh.close()
    mesh.close()
    var refused = Status.SUCCESS
    try:
        _ = mesh.describe()
    except error:
        refused = error.status
    assert_true(refused == Status.UNINITIALIZED, "a closed mesh refuses calls, while its trainer keeps stepping")
    var modalities: List[Modality] = [Modality.TEXT]
    var contents = "a caption".as_bytes()
    var offsets: List[UInt] = [0, 9]
    var call = trainer.deferred(gpu).step(modalities, TapeView.of(contents, offsets))
    _ = call.wait()
    var stats = TrainerStepStats()
    trainer.on(gpu).step(modalities, TapeView.of(contents, offsets), TrainerStepConfig(stats=Pointer(to=stats)))
    assert_equal(stats.step, 2, "both steps must count")


def test_a_later_call_retires_earlier_rows() raises:
    """A second call on the same arena rewinds it, so reading the first call's rows is refused."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var model = Model.load_ram(Executor(library), path)
    var texts = "first".as_bytes()
    var offsets: List[UInt] = [0, 5]
    var arena = Arena(library)
    var first = model.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, arena).embeddings().value()
    _ = model.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, arena)
    var refused = Status.SUCCESS
    try:
        _ = first.row[DType.float32](0)
    except error:
        refused = error.status
    assert_true(refused == Status.CONTENDED, "a rewound arena's rows must be refused")


struct _StampedCall(Call):
    """A call whose generation moves as it is submitted, as an engine thread rewinding its arena at once does."""

    comptime Outputs = Unwritten
    comptime Result = Int
    comptime symbol = StaticString("stamped")
    var submitted: Bool

    def __init__(out self):
        self.submitted = False

    def submit(
        mut self,
        library: Library,
        handle: Address,
        executor: Address,
        completion: Completion,
        outcome: Pointer[Outcome, MutUntrackedOrigin],
        outputs: Pointer[Unwritten, MutUntrackedOrigin],
    ):
        self.submitted = True
        outcome.unsafe_origin_cast[MutAnyOrigin]()[] = Outcome(c_int(Status.SUCCESS.code), None)

    def served(self) -> Int:
        return 2 if self.submitted else 1

    def conclude(deinit self, outputs: Unwritten, generation: Int) -> Int:
        return generation


def test_results_are_stamped_before_their_call_is_submitted() raises:
    """A blocking and a deferred call both read their arena's generation before the engine can move it."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    assert_equal(_block(library, _StampedCall(), NULL_ADDRESS, NULL_ADDRESS), 1)
    var deferred = Deferred[_StampedCall, ImmStaticOrigin](library, _StampedCall(), NULL_ADDRESS, NULL_ADDRESS)
    assert_equal(deferred.wait(), 1)


def test_deferred_encoding_matches_the_blocking_one() raises:
    """A deferred call reads `DEFERRED` or final, and its waited rows equal a blocking call's."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var model = Model.load_ram(executor, path)
    var texts = "a deferred caption".as_bytes()
    var offsets: List[UInt] = [0, UInt(len(texts))]
    var blocking_arena = Arena(executor, Residency.RAM)
    var deferred_arena = Arena(executor, Residency.RAM)
    var blocking = model.on(executor).text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, blocking_arena)
    var deferred = model.deferred(executor)
    _ = deferred.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, deferred_arena)
    var call = deferred.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, deferred_arena)
    var status = call.status()
    assert_true(status == Status.DEFERRED or status == Status.SUCCESS)
    var expected = blocking.embeddings().value()
    for _ in range(2):
        var waited = call.wait().embeddings().value()
        var waited_row = waited.row[DType.float32](0)
        var expected_row = expected.row[DType.float32](0)
        for position in range(expected.columns()):
            assert_equal(waited_row[position], expected_row[position])


async def _encode_both[
    texts_origin: ImmOrigin, //
](
    first: Model, second: Model, first_executor: Executor, second_executor: Executor, texts: TapeView[texts_origin]
) raises -> Int:
    """Encodes the same texts on two models at once, each on its own executor and arena, and counts the rows."""
    var first_arena = Arena(first_executor, Residency.RAM)
    var second_arena = Arena(second_executor, Residency.RAM)
    var first_call = first.deferred(first_executor).text_encode(texts, Outputs.EMBEDDINGS, first_arena)
    var second_call = second.deferred(second_executor).text_encode(texts, Outputs.EMBEDDINGS, second_arena)
    ref first_encoded = await first_call
    ref second_encoded = await second_call
    return len(first_encoded.embeddings().value()) + len(second_encoded.embeddings().value())


def test_awaited_fan_out_answers_both_models() raises:
    """Two deferred encodings submitted before either is awaited both answer inside one task."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var first_executor = Executor.for_ram(library, threads=2)
    var second_executor = Executor.for_ram(library, threads=2)
    var first = Model.load_ram(first_executor, path)
    var second = Model.load_ram(second_executor, path)
    var texts = "onetwo".as_bytes()
    var offsets: List[UInt] = [0, 3, 6]
    var both = create_raising_task(
        _encode_both(first, second, first_executor, second_executor, TapeView.of(texts, offsets))
    )
    assert_equal(both^.wait(), 4, "two rows from each model")


async def _encode_pixels_once[
    pixels_origin: ImmOrigin, heights_origin: ImmOrigin, widths_origin: ImmOrigin, //
](
    model: Model,
    executor: Executor,
    pixels: TapeView[pixels_origin],
    heights: Span[UInt32, heights_origin],
    widths: Span[UInt32, widths_origin],
) raises -> Int:
    """Awaits one deferred pixel encoding and answers the status code it failed with, or zero when it succeeded."""
    var arena = Arena(executor, Residency.RAM)
    var call = model.deferred(executor).image_encode_pixels(pixels, heights, widths, Outputs.EMBEDDINGS, arena)
    try:
        ref encoded = await call
        _ = len(encoded.embeddings().value())
    except error:
        return Int(error.status.code)
    return 0


def test_awaited_failures_raise() raises:
    """A deferred call the binding refuses raises its failure through `await` and the task's wait."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var model = Model.load_ram(executor, path)
    var pixels = List[UInt8](length=12, fill=0)
    var offsets: List[UInt] = [0, 12]
    var heights = List[UInt32]()
    var widths: List[UInt32] = [2]
    var failing = create_raising_task(
        _encode_pixels_once(model, executor, TapeView.of(pixels, offsets), heights, widths)
    )
    assert_equal(failing^.wait(), Int(Status.SHAPE_MISMATCH.code), "the refusal reaches the awaiting task")


def test_arenas_free_before_their_executor() raises:
    """An arena refers to the executor that made it, so the executor outlives it past its own last use."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var model = Model.load_ram(Executor(library), path)
    var executor = Executor.for_ram(library, threads=2)
    var arena = Arena(executor, Residency.RAM)
    var texts = "onetwo".as_bytes()
    var offsets: List[UInt] = [0, 3, 6]
    for _ in range(2):
        var encoded = model.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, arena)
        assert_equal(len(encoded.embeddings().value()), 2, "the arena serves calls after its executor's last use")


def test_a_receiver_keeps_a_replaced_executor() raises:
    """Giving a variable another executor or model frees the old one only after the receivers and calls naming it."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var model = Model.load_ram(Executor(library), path)
    var dimensions = Int(model.describe().dimensions)
    var executor = Executor.for_ram(library, threads=2)
    var blocking = model.on(executor)
    var deferred = model.deferred(executor)
    var executors = executor.shared
    executor = Executor(library)
    assert_equal(Int(executors.count()), 3, "both receivers share the replaced executor")
    assert_equal(Int(blocking.describe().dimensions), dimensions)
    var call = deferred.describe()
    model = Model.load_ram(executor, path)
    assert_equal(Int(call.wait().dimensions), dimensions, "a replaced model waits out the call naming it")
    assert_equal(Int(blocking.describe().dimensions), dimensions, "and its receivers address the new one")


def test_rows_a_loop_reads_keep_their_arena() raises:
    """Rows and a span that only a loop still reads keep their arena and its executor open."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var model = Model.load_ram(Executor(library), path)
    var executor = Executor.for_ram(library, threads=2)
    var arena = Arena(executor, Residency.RAM)
    var texts = "onetwo".as_bytes()
    var offsets: List[UInt] = [0, 3, 6]
    var rows = model.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, arena).embeddings().value()
    var expected = List[Float32]()
    for item in range(len(rows)):
        expected.extend(rows.row[DType.float32](item))

    var values = rows.values[DType.float32]()
    # A second arena would take the pages of a closed one
    var other_arena = Arena(library)
    _ = model.text_encode(TapeView.of("twoone".as_bytes(), offsets), Outputs.EMBEDDINGS, other_arena)
    var position = 0
    for value in values:
        assert_equal(value, expected[position])
        position += 1


@fieldwise_init
struct _Reentry(Movable):
    """The model and executor a handler calls again on, and how its calls ended."""

    var model: Pointer[Model, MutUntrackedOrigin]
    var executor: Pointer[Executor, MutUntrackedOrigin]
    var calls: Int
    var refusals: Int


def _call_again(completed: Int, total: Int, reentry: Pointer[_Reentry, MutAnyOrigin]) -> Continuation:
    """A progress handler calling `describe` on the executor its own call holds."""
    reentry[].calls += 1
    try:
        _ = reentry[].model[].on(reentry[].executor[]).describe()
    except error:
        if error.status == Status.CONTENDED:
            reentry[].refusals += 1
    return Continuation.CONTINUE


def test_a_held_executor_refuses_other_calls() raises:
    """A call made from the handler of a call holding the executor raises `CONTENDED` without running."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var model = Model.load_ram(executor, path)
    var texts = "onetwo".as_bytes()
    var offsets: List[UInt] = [0, 3, 6]
    var arena = Arena(executor, Residency.RAM)
    var reentry = _Reentry(
        Pointer(to=model).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=executor).unsafe_origin_cast[MutUntrackedOrigin](),
        0,
        0,
    )
    var progress = Progress.of[_call_again](Pointer(to=reentry))
    var encoded = model.on(executor).text_encode(
        TapeView.of(texts, offsets), Outputs.EMBEDDINGS, arena, EncodeConfig(progress=progress)
    )
    assert_equal(len(encoded.embeddings().value()), 2)
    assert_true(reentry.calls > 0, "the handler must hear a report")
    assert_equal(reentry.refusals, reentry.calls)
    _ = model.on(executor).describe()


def test_a_stopping_handler_cancels_the_call() raises:
    """A handler answering `CANCEL` stops the call, which finishes `CANCELLED` after one report."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var model = Model.load_ram(Executor(library), path)
    var texts = "onetwothreefour".as_bytes()
    var offsets: List[UInt] = [0, 3, 6, 11, 15]
    var arena = Arena(library)
    var reports = 0
    var progress = Progress.of[_stop_at_first_report](Pointer(to=reports), steps=4)
    var refused = Status.SUCCESS
    try:
        _ = model.text_encode(TapeView.of(texts, offsets), Outputs.EMBEDDINGS, arena, EncodeConfig(progress=progress))
    except error:
        refused = error.status
    assert_true(refused == Status.CANCELLED, "a cancelling handler must stop the call")
    assert_equal(reports, 1)


struct _WatchedState:
    """A handler's state that records when Mojo frees it."""

    var reports: Int
    var freed: Pointer[Bool, MutUntrackedOrigin]

    def __init__(out self, mut freed: Bool):
        self.reports = 0
        self.freed = Pointer(to=freed).unsafe_origin_cast[MutUntrackedOrigin]()

    def __deinit__(deinit self):
        self.freed[] = True


def _count_reports(completed: Int, total: Int, state: Pointer[_WatchedState, MutAnyOrigin]) -> Continuation:
    """A progress handler that only counts its reports."""
    state[].reports += 1
    return Continuation.CONTINUE


def test_a_deferred_call_keeps_its_handlers_state() raises:
    """The state a deferred call was given lives until the call is dropped, though the caller names it no more."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=1)
    var model = Model(library=library, address=NULL_ADDRESS)
    var texts = "onetwo".as_bytes()
    var offsets: List[UInt] = [0, 3, 6]
    var arena = Arena(executor, Residency.RAM)
    var freed = False
    var state = _WatchedState(freed)
    var call = model.deferred(executor).text_encode(
        TapeView.of(texts, offsets),
        Outputs.EMBEDDINGS,
        arena,
        EncodeConfig(progress=Progress.of[_count_reports](Pointer(to=state))),
    )
    assert_true(not freed, "Mojo must keep the state for as long as its call")
    try:
        _ = call.wait()
    except:
        pass


def test_choices_sum_to_one_or_are_refused() raises:
    """Each item's probabilities sum to one over its legal choices, or a model without the byte decoder refuses them."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var model = Model.load_ram(Executor(library), path)
    var states = "yes or no? ".as_bytes()
    var state_offsets: List[UInt] = [0, UInt(len(states))]
    var choices = "yn".as_bytes()
    var choice_offsets: List[UInt] = [0, 2]
    var groups: List[UInt32] = [0]
    var arena = Arena(library)
    if model.describe().choice_temperature_groups == 0:
        var refused = Status.SUCCESS
        try:
            _ = model.text_choose(TapeView.of(states, state_offsets), TapeView.of(choices, choice_offsets), arena)
        except error:
            refused = error.status
        assert_true(refused == Status.UNSUPPORTED, "a model without the byte decoder must refuse choices")
        return
    var probabilities = model.text_choose(
        TapeView.of(states, state_offsets),
        TapeView.of(choices, choice_offsets),
        arena,
        TextChooseConfig(temperature_groups=groups),
    )
    var item = probabilities.item[DType.float32](0)
    assert_equal(len(item), 2)
    assert_true(abs(item[0] + item[1] - 1) < 1e-3)


def test_pixels_and_samples_encode_without_codecs() raises:
    """Decoded pixels and samples encode into one embedding each."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var model = Model.load_ram(Executor(library), path)
    var arena = Arena(library)
    var pixels = List[UInt8](length=16 * 16 * 3, fill=128)
    var pixel_offsets: List[UInt] = [0, UInt(len(pixels))]
    var heights: List[UInt32] = [16]
    var widths: List[UInt32] = [16]
    var image = model.image_encode_pixels(
        TapeView.of(pixels, pixel_offsets), heights, widths, Outputs.EMBEDDINGS, arena
    )
    assert_equal(len(image.embeddings().value()), 1)
    var samples = List[Float32](length=4096, fill=0.25)
    var sample_offsets: List[UInt] = [0, UInt(len(samples))]
    for sample_rate in [-16000, 16000 + (1 << 32)]:
        var refused = Status.SUCCESS
        try:
            _ = model.audio_encode_samples(TapeView.of(samples, sample_offsets), sample_rate, Outputs.EMBEDDINGS, arena)
        except error:
            refused = error.status
        assert_true(refused == Status.INVALID_ARGUMENT, "a rate past 32 bits never wraps into another one")
    var recording = model.audio_encode_samples(TapeView.of(samples, sample_offsets), 16000, Outputs.EMBEDDINGS, arena)
    assert_equal(len(recording.embeddings().value()), 1)


def test_mismatched_pixel_shapes_are_refused_before_the_call() raises:
    """Heights and widths must name every item, which the binding checks before crossing."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var model = Model.load_ram(Executor(library), path)
    var arena = Arena(library)
    var pixels = List[UInt8](length=12, fill=0)
    var offsets: List[UInt] = [0, 12]
    var heights = List[UInt32]()
    var widths: List[UInt32] = [2]
    var refused = Status.SUCCESS
    try:
        _ = model.image_encode_pixels(TapeView.of(pixels, offsets), heights, widths, Outputs.EMBEDDINGS, arena)
    except error:
        refused = error.status
    assert_true(refused == Status.SHAPE_MISMATCH, "missing heights must be refused")


# endregion Model

# region Quickstart


def _cosine(text: Span[Float32, _], image: Span[Float32, _]) -> Float32:
    var dot: Float32 = 0  # embeddings come unnormalized
    var text_norm: Float32 = 0
    var image_norm: Float32 = 0
    for i in range(len(image)):
        dot += text[i] * image[i]
        text_norm += text[i] * text[i]
        image_norm += image[i] * image[i]
    return dot / sqrt(text_norm * image_norm)


def test_readme_quickstart() raises:
    """The Quickstart of `mojo/README.md`, line for line, but loading the suite's checkpoint in place
    of `model.safetensors` and an 8 x 8 PNG in place of reading `cat.png`; a build without host
    decoders refuses the photo, which the README's build decodes."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var path = _checkpoint()
    if path.byte_length() == 0:
        _skipped(checkpoint_missing_k)
        return
    if not _keeps(Library(), ScalarKind.BF16):
        _skipped(bf16_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library)
    var model = Model.load_ram(executor, path)
    var texts_arena = Arena(executor, Residency.RAM)
    var images_arena = Arena(executor, Residency.RAM)

    var captions: List[String] = ["a cat on a mat", "a sunrise over the bay"]
    var caption_offsets: List[UInt] = [0, 14, 36]
    # fmt: off
    var photo: List[UInt8] = [
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 8, 0, 0, 0, 8,
        8, 2, 0, 0, 0, 75, 109, 41, 220, 0, 0, 0, 75, 73, 68, 65, 84, 120, 156, 99, 96, 224, 16, 144,
        80, 208, 48, 176, 112, 240, 8, 136, 72, 200, 40, 168, 104, 232, 152, 48, 99, 193, 138, 13, 59, 24, 176, 9,
        30, 56, 113, 225, 6, 3, 54, 193, 7, 47, 62, 252, 96, 192, 42, 8, 52, 158, 1, 155, 32, 200, 120, 6,
        108, 130, 32, 227, 25, 176, 9, 130, 140, 103, 192, 38, 8, 50, 30, 0, 179, 100, 93, 1, 16, 63, 179, 153,
        0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ]
    # fmt: on
    var photo_offsets: List[UInt] = [0, UInt(len(photo))]
    var tape = TapeView.of("a cat on a mata sunrise over the bay".as_bytes(), caption_offsets)
    var texts = model.on(executor).text_encode(tape, Outputs.EMBEDDINGS, texts_arena).embeddings().value()
    var best = -1
    var refused = Status.SUCCESS
    try:
        var images = model.on(executor).image_encode(
            TapeView.of(photo, photo_offsets), Outputs.EMBEDDINGS, images_arena
        )
        var image = images.embeddings().value().row[DType.float32](0)
        best = 1 if _cosine(texts.row[DType.float32](1), image) > _cosine(texts.row[DType.float32](0), image) else 0
    except error:
        refused = error.status
    if best >= 0:
        assert_true(captions[best].byte_length() > 0)
    else:
        assert_true(refused == Status.UNSUPPORTED, "only a build without host decoders refuses the photo")


# endregion Quickstart


def test_library_reports_its_version_and_capabilities() raises:
    """The loaded engine is of the binding's major, and both capability lists are non-empty."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var version = library.version()
    assert_equal(version[0], 4)
    assert_true(library.version_name().byte_length() > 0)
    assert_true(library.capabilities_compiled().byte_length() > 0)
    assert_true(library.capabilities_available().byte_length() > 0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_outputs_combine_as_flags]()
    suite.test[test_arenas_serve_only_their_executors_calls]()
    suite.test[test_a_gpu_writes_where_its_arena_is]()
    suite.test[test_dtypes_follow_their_element_types]()
    suite.test[test_empty_buffers_preserve_pointer_contracts]()
    suite.test[test_tapes_refuse_offsets_past_their_elements]()
    suite.test[test_relations_view_the_callers_arrays]()
    suite.test[test_library_reports_its_version_and_capabilities]()
    suite.test[test_names_round_trip_through_the_library_and_refuse_strangers]()
    suite.test[test_gpu_devices_count_what_the_process_drives]()
    suite.test[test_executors_and_arenas_open_and_drain]()
    suite.test[test_negative_counts_are_refused]()
    suite.test[test_a_missing_checkpoint_is_refused_with_its_status]()
    suite.test[test_left_out_dtypes_load_as_unsupported]()
    suite.test[test_undecodable_bytes_are_refused]()
    suite.test[test_a_device_executor_needs_a_device]()
    suite.test[test_training_verbs_refuse_a_host_executor]()
    suite.test[test_training_defaults_are_the_librarys]()
    suite.test[test_a_deferred_step_counts_in_the_next_report]()
    suite.test[test_a_loaded_model_describes_itself_on_every_receiver]()
    suite.test[test_a_ceiling_loads_the_best_class_under_it]()
    suite.test[test_texts_land_one_embedding_per_item_and_one_state_per_byte]()
    suite.test[test_a_later_call_retires_earlier_rows]()
    suite.test[test_results_are_stamped_before_their_call_is_submitted]()
    suite.test[test_deferred_encoding_matches_the_blocking_one]()
    suite.test[test_awaited_fan_out_answers_both_models]()
    suite.test[test_awaited_failures_raise]()
    suite.test[test_arenas_free_before_their_executor]()
    suite.test[test_a_receiver_keeps_a_replaced_executor]()
    suite.test[test_rows_a_loop_reads_keep_their_arena]()
    suite.test[test_a_stopping_handler_cancels_the_call]()
    suite.test[test_a_deferred_call_keeps_its_handlers_state]()
    suite.test[test_a_held_executor_refuses_other_calls]()
    suite.test[test_choices_sum_to_one_or_are_refused]()
    suite.test[test_pixels_and_samples_encode_without_codecs]()
    suite.test[test_mismatched_pixel_shapes_are_refused_before_the_call]()
    suite.test[test_readme_quickstart]()
    suite^.run()
