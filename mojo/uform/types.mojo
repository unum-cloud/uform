"""The vocabulary every verb shares: statuses, dtypes, views, executors, arenas, and the one error type.

`Error` is the only error type the binding raises: Mojo allows at most one per function, so a second
would force every caller raising `Error` to catch and convert. A refusal is a failure, not an
absence, so a call the engine declines raises.

`MutAnyOrigin` rather than `MutUntrackedOrigin` is load-bearing on anything C writes through: with
a narrower origin the compiler folds a read of the slot back to whatever the caller last stored
there, and every out-parameter reads back as zero.

A struct whose address crosses to C is materialized into a `stack_allocation` slot rather than held
in a local whose address is taken. An `alloca` is not a value Mojo owns, so nothing destroys it and
nothing folds its store away, where a local's last tracked use is the address-taking itself. A
deferred call's slots outlive the verb that submitted them, so they live inside its `Deferred`,
which is built in the caller's place and never moves.

File: mojo/uform/types.mojo
Author: Ash Vardanian
Date: November 8, 2026
"""

from std.ffi import c_char, c_int, c_size_t
from std.builtin._coroutine import AnyCoroutine, _suspend_async
from std.memory import ArcPointer, stack_allocation
from std.os import abort
from std.reflection import reflect
from std.runtime._asyncrt import _async_execute
from std.sys.info import size_of
from std.utils import StaticTuple

from uform.library import Library

# region Pointers

comptime Address = Int
"""An opaque C handle or untyped pointer crossing as its numeric value, which is how a null one is
expressed. The integer is pointer-width and shares the pointer's argument class on both x86-64 and
AArch64, so it lands in the same register a pointer would."""

comptime NULL_ADDRESS = 0
"""The null pointer, as `Address` spells it."""

comptime ARROW_DEVICE_CPU = Int32(1)
"""Arrow's number for memory the host reads."""
comptime ARROW_DEVICE_CUDA = Int32(2)
"""Arrow's number for CUDA device memory."""
comptime ARROW_DEVICE_ROCM = Int32(10)
"""Arrow's number for ROCm device memory."""

comptime CString = Pointer[c_char, ImmUntrackedOrigin]
"""A static null-terminated C string the engine owns, as the name tables and messages hand them out."""


def _anchor[origin: Origin]() -> ref[origin] NoneType:
    """A reference of the given origin, read only inside `origin_of` to union parameter origins."""
    return Pointer[NoneType, origin](unsafe_from_address=NULL_ADDRESS)[]


comptime _UnionOrigin[first: ImmOrigin, second: ImmOrigin] = ImmOrigin(origin_of(_anchor[first](), _anchor[second]()))
"""Both origins at once, for a value that borrows from each."""

# endregion Pointers

# region Signatures

comptime Verb[Arguments: AnyType] = def(Pointer[Arguments, MutAnyOrigin]) thin abi("C") -> None
"""Every struct verb: one argument structure named after it, its outputs written through its pointers."""

comptime Release = def(Address) thin abi("C") -> None
"""The positional `_free` family; `NULL` is safe."""

comptime ArenaGeneration = def(Address) thin abi("C") -> UInt64
"""`uform_arena_generation`: the calls that landed outputs in an arena, advanced once by each as it rewinds it."""

comptime ResidencyOf = def(Address) thin abi("C") -> c_int
"""`uform_arena_residency` and `uform_executor_residency`: where an arena's outputs live or an executor computes."""

comptime ArenaDevice = def(Address, Pointer[Int32, MutAnyOrigin], Pointer[Int64, MutAnyOrigin]) thin abi("C") -> None
"""`uform_arena_device`: Arrow's device type and the vendor's ordinal of an arena's outputs."""

comptime OutcomeStatus = def(Pointer[Outcome, MutAnyOrigin]) thin abi("C") -> c_int
"""`uform_outcome_wait` and `uform_outcome_status`: an outcome's status, the first once it is final."""

comptime NameOf = def(c_int) thin abi("C") -> CString
"""The `_name` family: an enumerator's static spelling."""

comptime FromName = def(BytesViewArguments, Pointer[c_int, MutAnyOrigin]) thin abi("C") -> c_int
"""The `_from_name` family: reads a spelling back into its enumerator, or fails with `INVALID_ARGUMENT`."""

comptime GPUDevices = Verb[GPUDevicesArguments]
"""`uform_gpu_devices`."""
comptime ExecutorForRAM = Verb[ExecutorForRAMArguments]
"""`uform_executor_for_ram`."""
comptime ExecutorForVRAM = Verb[ExecutorForVRAMArguments]
"""`uform_executor_for_vram`."""
comptime ExecutorDrain = Verb[ExecutorDrainArguments]
"""`uform_executor_drain`."""
comptime ArenaInit = Verb[ArenaInitArguments]
"""`uform_arena_init`."""
comptime ArenaHoldOutputs = Verb[ArenaHoldOutputsArguments]
"""`uform_arena_hold_outputs`: `contended`, with nothing held, while a call holds the arena."""


@fieldwise_init
struct BytesViewArguments(ImplicitlyCopyable, TrivialRegisterPassable):
    """`uform_bytes_view_t`, laid out as the ABI declares it; register-passable, since the name tables
    take it by value, which an `Optional` field would forbid."""

    var data: Address
    var length: c_size_t


@fieldwise_init
struct TapeViewArguments(Defaultable, ImplicitlyCopyable):
    """`uform_tape_view_t`, laid out as the ABI declares it."""

    var data: Address
    var offsets: Optional[Pointer[c_size_t, ImmUntrackedOrigin]]
    var dtype: ScalarKind

    def __init__(out self):
        """Nothing written, which is what a failed call leaves and an absent tape crosses as."""
        self = Self(NULL_ADDRESS, None, ScalarKind.UNKNOWN)


@fieldwise_init
struct RowsViewArguments(Defaultable, ImplicitlyCopyable, TrivialRegisterPassable):
    """`uform_rows_view_t`, laid out as the ABI declares it."""

    var data: Address
    var stride: c_size_t
    var columns: c_size_t
    var dtype: ScalarKind

    def __init__(out self):
        """Nothing written, which is what a failed call leaves."""
        self = Self(NULL_ADDRESS, 0, 0, ScalarKind.UNKNOWN)


@fieldwise_init
struct RowsTapeViewArguments(Defaultable, ImplicitlyCopyable):
    """`uform_rows_tape_view_t`, laid out as the ABI declares it."""

    var rows: RowsViewArguments
    var offsets: Optional[Pointer[c_size_t, ImmUntrackedOrigin]]

    def __init__(out self):
        """Nothing written, which is what a failed call leaves."""
        self = Self(RowsViewArguments(), None)


@fieldwise_init
struct RAMOptionsArguments(ImplicitlyCopyable):
    """`uform_ram_options_t`, laid out as the ABI declares it."""

    var memory_domains: Optional[Pointer[Int32, ImmUntrackedOrigin]]
    var memory_domains_count: c_size_t


@fieldwise_init
struct VRAMOptionsArguments(ImplicitlyCopyable):
    """`uform_vram_options_t`, laid out as the ABI declares it."""

    var devices: Optional[Pointer[Int32, ImmUntrackedOrigin]]
    var devices_count: c_size_t


@fieldwise_init
struct GPUDevicesArguments(ImplicitlyCopyable):
    """`uform_gpu_devices_t`, laid out as the ABI declares it."""

    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var devices: Optional[Pointer[GPUDevice, MutUntrackedOrigin]]
    var devices_capacity: c_size_t
    var devices_count: Optional[Pointer[c_size_t, MutUntrackedOrigin]]


@fieldwise_init
struct ExecutorForRAMArguments(ImplicitlyCopyable):
    """`uform_executor_for_ram_t`, laid out as the ABI declares it."""

    var executor: Optional[Pointer[Address, MutUntrackedOrigin]]
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var ram: RAMOptionsArguments
    var cpu_class_ceiling: CPUClass
    var threads: c_size_t
    var scratch_limit: c_size_t


@fieldwise_init
struct ExecutorForVRAMArguments(ImplicitlyCopyable):
    """`uform_executor_for_vram_t`, laid out as the ABI declares it."""

    var executor: Optional[Pointer[Address, MutUntrackedOrigin]]
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var vram: VRAMOptionsArguments
    var gpu_class_ceiling: GPUClass
    var streams: Optional[Pointer[Address, ImmUntrackedOrigin]]
    var ram: RAMOptionsArguments
    var cpu_class_ceiling: CPUClass
    var threads: c_size_t
    var scratch_limit: c_size_t


@fieldwise_init
struct ExecutorDrainArguments(ImplicitlyCopyable):
    """`uform_executor_drain_t`, laid out as the ABI declares it."""

    var executor: Address
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var mood: Mood


@fieldwise_init
struct ArenaInitArguments(ImplicitlyCopyable):
    """`uform_arena_init_t`, laid out as the ABI declares it."""

    var arena: Optional[Pointer[Address, MutUntrackedOrigin]]
    var executor: Address
    var residency: Residency
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]


@fieldwise_init
struct ArenaHoldOutputsArguments(ImplicitlyCopyable):
    """`uform_arena_hold_outputs_t`, laid out as the ABI declares it."""

    var arena: Address
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]


# endregion Signatures

# region Errors


@fieldwise_init
struct Status(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Why a call into the engine failed, the `uform_status_t` vocabulary verbatim.

    An `Error` never holds `SUCCESS` or `DEFERRED`: only a `Deferred` reports the latter, and only
    until its call is final. `Library.status_name` spells each one as the engine does.
    """

    var code: Int32
    """The raw `uform_status_t` value, kept even when this build does not name it."""
    comptime SUCCESS = Self(0)
    """The call completed."""
    comptime DEFERRED = Self(1)
    """The call was submitted deferred and is not final yet; the one non-final status."""
    comptime OUT_OF_MEMORY = Self(2)
    """Device, pinned or host memory could not be allocated, or the scratch ceiling is too low."""
    comptime SHAPE_MISMATCH = Self(3)
    """Item counts, a pixel shape, or a batch envelope disagree with the call or the model."""
    comptime UNSUPPORTED_LAYOUT = Self(4)
    """A stride or packing the model cannot read."""
    comptime UNKNOWN_KIND = Self(5)
    """A dtype, modality or name this build does not know."""
    comptime IO = Self(7)
    """A checkpoint file could not be opened, read or written."""
    comptime DEVICE = Self(8)
    """The driver refused or the device faulted; after a fault the executor refuses every later call."""
    comptime MALFORMED = Self(9)
    """Supplied bytes could not be decoded: a checkpoint, an image, a clip or a recording."""
    comptime INTERNAL = Self(10)
    """The library reported neither success nor a failure, which names a defect rather than a state."""
    comptime OVERFLOW = Self(11)
    """A count would pass the largest value its type holds."""
    comptime UNINITIALIZED = Self(12)
    """The handle the call operates on is missing or closed, refused before any other check."""
    comptime CONFIG_MISMATCH = Self(13)
    """The request contradicts a frozen configuration, like resuming a checkpoint of another geometry."""
    comptime CONTENDED = Self(14)
    """The call was refused rather than waited for: another call holds its executor or its arena,
    or a later one rewound the arena of the result it reads."""
    comptime CANCELLED = Self(15)
    """A progress handler asked the call to stop; it unwound and published nothing."""
    comptime UNSUPPORTED = Self(16)
    """The verb is declared for every residency or model, but this one does not implement it."""
    comptime INVALID_ARGUMENT = Self(17)
    """An argument breaks the verb's contract."""
    comptime LIBRARY_MISSING = Self(-1)
    """Nothing to `dlopen`, the binding's own."""
    comptime SYMBOL_MISSING = Self(-2)
    """The library loaded but does not export a symbol the binding needs, the binding's own."""
    comptime VERSION_MISMATCH = Self(-3)
    """The library loaded but reports a different major version than the binding's, the binding's own."""

    @staticmethod
    def of(code: c_int) -> Self:
        """Lifts a raw `uform_status_t`, keeping an unnamed one rather than guessing."""
        return Self(Int32(code))


@fieldwise_init
struct Outcome(ImplicitlyCopyable):
    """The `uform_outcome_t` every verb reports through, laid out as the ABI declares it."""

    var status: c_int
    """The `uform_status_t` the call reported."""
    var message: Optional[CString]
    """The engine's own static message, absent when the call succeeded."""

    def __init__(out self):
        """Zeroes the slot, so a call that writes nothing still reads as a success."""
        self.status = c_int(0)
        self.message = None


@fieldwise_init
struct Error(Copyable, ImplicitlyCopyable, Writable):
    """What went wrong inside the engine, and which entry point it was about."""

    var status: Status
    """Which class of failure the engine reported."""
    var detail: StaticString
    """The entry point it was about, for a reader rather than for a branch."""
    var message: Optional[CString]
    """The engine's own static message, which outlives the call and needs no freeing."""
    var name: Optional[CString]
    """The engine's spelling of `status`, absent where no engine named it."""
    var library: Optional[Library]
    """The engine `message` and `name` live in, kept mapped for as long as the error is; Mojo would
    otherwise unload it at the last handle's last use, while the error is still being read."""

    def __init__(out self, status: Status, detail: StaticString):
        """A failure the binding caught before any engine could name it.

        Args:
            status: Which class of failure it is.
            detail: The entry point or binding type it was about.
        """
        self.status = status
        self.detail = detail
        self.message = None
        self.name = None
        self.library = None

    def write_to(self, mut writer: Some[Writer]):
        """Writes the status name, the entry point, and the engine's own message together.

        Args:
            writer: The sink the message is appended to.
        """
        writer.write("UForm: ")
        if case .some(name) = self.name:
            writer.write(text_at(name))
        else:
            match self.status:
                case == Status.LIBRARY_MISSING:
                    writer.write("library-missing")
                case == Status.SYMBOL_MISSING:
                    writer.write("symbol-missing")
                case == Status.VERSION_MISMATCH:
                    writer.write("version-mismatch")
                case == Status.SHAPE_MISMATCH:
                    writer.write("shape-mismatch")
                case == Status.UNSUPPORTED_LAYOUT:
                    writer.write("unsupported-layout")
                case == Status.INVALID_ARGUMENT:
                    writer.write("invalid-argument")
                case == Status.CONTENDED:
                    writer.write("contended")
                case == Status.UNINITIALIZED:
                    writer.write("uninitialized")
                case == Status.OVERFLOW:
                    writer.write("overflow")
                case == Status.DEVICE:
                    writer.write("device")
                case _:
                    writer.write("status ", self.status.code)
        writer.write(" [", self.detail, "]")
        if case .some(message) = self.message:
            var text = text_at(message)
            if not self.name or text != text_at(self.name.value()):
                writer.write(": ", text)


def text_at(text: CString) -> String:
    """Copies a null-terminated C string the engine owns, stopping at its terminator."""
    return String(unsafe_from_utf8_ptr=text.unsafe_bitcast[UInt8]())


# endregion Errors

# region DTypes


@fieldwise_init
struct ScalarKind(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The dtypes a model computes in and its outputs land as, `uform_dtype_t` named by width.

    Named `ScalarKind` because `DType` and `Scalar` are Mojo's own names. The `xN`
    suffixes spell how many logical dimensions share one byte. `Library.dtype_name` spells each one
    as the engine does.
    """

    var code: c_int
    """The raw `uform_dtype_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """No dtype named, an unset field refused rather than written at the wrong width."""
    comptime F64 = Self(1)
    """IEEE-754 binary64."""
    comptime F32 = Self(2)
    """IEEE-754 binary32."""
    comptime BF16 = Self(3)
    """Truncated f32 with an 8-bit exponent and a 7-bit mantissa."""
    comptime F16 = Self(4)
    """IEEE-754 binary16."""
    comptime E5M2 = Self(5)
    """FP8 with a 5-bit exponent, with infinities and NaNs."""
    comptime E4M3 = Self(6)
    """FP8 with a 4-bit exponent, no infinities."""
    comptime E3M2 = Self(7)
    """FP6 with a 3-bit exponent, byte-aligned with two padding bits."""
    comptime E2M3 = Self(8)
    """FP6 with a 2-bit exponent, byte-aligned with two padding bits."""
    comptime I8 = Self(10)
    """8-bit signed integer."""
    comptime I4X2 = Self(11)
    """Two signed nibbles per byte, even dimensions in the low nibble."""
    comptime I32 = Self(12)
    """32-bit signed integer."""
    comptime U8 = Self(20)
    """8-bit unsigned integer, the element of UTF-8 text and of encoded files."""
    comptime U4X2 = Self(21)
    """Two unsigned nibbles per byte, even dimensions in the low nibble."""
    comptime U1X8 = Self(22)
    """Eight single-bit dimensions per byte, the sign of each embedding dimension."""

    @staticmethod
    def of[dtype: DType]() -> Self:
        """The kind a Mojo scalar type stores one-to-one; the packed and FP6 kinds have none. Binding-only."""
        comptime match dtype:
            case == DType.float64:
                return Self.F64
            case == DType.float32:
                return Self.F32
            case == DType.bfloat16:
                return Self.BF16
            case == DType.float16:
                return Self.F16
            case == DType.float8_e5m2:
                return Self.E5M2
            case == DType.float8_e4m3fn:
                return Self.E4M3
            case == DType.int32:
                return Self.I32
            case == DType.int8:
                return Self.I8
            case == DType.uint8:
                return Self.U8
            case _:
                return Self.UNKNOWN

    def bits_per_scalar(self) -> Int:
        """How many bits one logical dimension occupies, which sub-byte kinds share; zero for `UNKNOWN`."""
        match self:
            case == Self.F64:
                return 64
            case == Self.F32 | == Self.I32:
                return 32
            case == Self.BF16 | == Self.F16:
                return 16
            case == Self.I4X2 | == Self.U4X2:
                return 4
            case == Self.U1X8:
                return 1
            case == Self.UNKNOWN:
                return 0
            case _:
                return 8

    def stores[dtype: DType](self) -> Bool:
        """Whether values of this kind read as whole `dtype` elements: equal widths, or bytes for packed
        kinds. Binding-only."""
        var bits = self.bits_per_scalar()
        if bits == 0:
            return False
        if bits < 8:
            return size_of[dtype]() == 1
        return size_of[dtype]() * 8 == bits


# endregion DTypes

# region Inputs


@fieldwise_init
struct BytesView[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """A run of the caller's bytes and its length, never null-terminated: every path, buffer and name.

    Parameters:
        origin: The caller's storage, which the view keeps alive for as long as it is used.
    """

    var data: Pointer[UInt8, Self.origin]
    """The first byte."""
    var length: Int
    """How many bytes the run covers, since nothing terminates it."""

    @staticmethod
    def of[text_origin: ImmOrigin, //](text: StringSpan[text_origin]) -> BytesView[text_origin]:
        """Points at a string's bytes, with no terminator manufactured."""
        return BytesView[text_origin](text.unsafe_ptr(), text.byte_length())

    @staticmethod
    def of[bytes_origin: ImmOrigin, //](bytes: Span[UInt8, bytes_origin]) -> BytesView[bytes_origin]:
        """Points at a run of raw bytes, such as a checkpoint held in memory."""
        if len(bytes) == 0:
            return BytesView[bytes_origin](BytesView.of(StaticString("")).data.unsafe_origin_cast[bytes_origin](), 0)
        return BytesView[bytes_origin](bytes.unsafe_ptr(), len(bytes))

    def arguments(self) -> BytesViewArguments:
        """The C layout, erased only inside a verb so the storage outlives the call."""
        return BytesViewArguments(Int(self.data), c_size_t(self.length))


@fieldwise_init
struct TapeView[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable, Sized):
    """A ragged batch the caller owns, laid out as Apache Arrow lays one out: elements end to end, and one more
    offset than entries around them.

    Entry `i` spans elements `offsets[i]` up to `offsets[i + 1]`. The elements may live in host or
    device memory; the offsets always live in host memory, since they drive host-side dispatch.

    Parameters:
        origin: The caller's elements and offsets, which the view keeps alive for as long as it is used.
    """

    var data: Pointer[NoneType, Self.origin]
    """The first element, which every offset counts from."""
    var offsets: Pointer[c_size_t, Self.origin]
    """The entries' boundaries, one more of them than entries."""
    var count: Int
    """Entries in the tape, which the verb takes as its `count`."""
    var dtype: ScalarKind
    """The dtype the elements hold: `U8` for text and encoded files, `F32` for decoded samples."""

    def __len__(self) -> Int:
        """The entries in the tape."""
        return self.count

    @staticmethod
    def of[
        dtype: DType, data_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](
        data: Span[Scalar[dtype], data_origin],
        offsets: Span[c_size_t, offsets_origin],
        kind: ScalarKind = ScalarKind.of[dtype](),
    ) raises Error -> TapeView[_UnionOrigin[data_origin, offsets_origin]]:
        """Reads host elements and their offsets as a tape, refusing offsets that end past the elements.

        Raises:
            `Error` with `SHAPE_MISMATCH` when no offset is given or the last one exceeds `len(data)`.
        """
        if len(offsets) == 0 or Int(offsets[len(offsets) - 1]) > len(data):
            raise Error(Status.SHAPE_MISMATCH, "TapeView.of")
        # An empty run is never read, so the offsets' address stands in for its possibly null base.
        if len(data) == 0:
            comptime combined = _UnionOrigin[data_origin, offsets_origin]
            return TapeView[combined](
                offsets.unsafe_ptr().unsafe_bitcast[NoneType](), offsets.unsafe_ptr(), len(offsets) - 1, kind
            )
        return Self.of(data.unsafe_ptr(), offsets, kind)

    @staticmethod
    def of[
        dtype: DType, data_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](
        data: Pointer[Scalar[dtype], data_origin],
        offsets: Span[c_size_t, offsets_origin],
        kind: ScalarKind = ScalarKind.of[dtype](),
    ) raises Error -> TapeView[_UnionOrigin[data_origin, offsets_origin]]:
        """Reads elements behind a host or device pointer, such as `buffer.unsafe_ptr()` of a MAX
        `DeviceBuffer`, with their offsets in host memory.

        Raises:
            `Error` with `SHAPE_MISMATCH` when no offset is given.
        """
        comptime combined = _UnionOrigin[data_origin, offsets_origin]
        if len(offsets) == 0:
            raise Error(Status.SHAPE_MISMATCH, "TapeView.of")
        return TapeView[combined](
            data.unsafe_bitcast[NoneType](),
            offsets.unsafe_ptr(),
            len(offsets) - 1,
            kind,
        )

    def arguments(self) -> TapeViewArguments:
        """The C layout, erased only inside a verb so the storage outlives the call."""
        return TapeViewArguments(Int(self.data), self.offsets.unsafe_origin_cast[ImmUntrackedOrigin](), self.dtype)


# endregion Inputs

# region Outputs


def _address_of[T: AnyType, origin: Origin, //](pointer: Optional[Pointer[T, origin]]) -> Address:
    """The numeric value of a pointer the engine may have left null."""
    if case .some(present) = pointer:
        return Int(present)
    return NULL_ADDRESS


def _in_arena[T: Copyable, origin: Origin](address: Address, length: Int) -> Span[T, origin]:
    """`length` values a call wrote into an arena; a failed or empty call left `address` null."""
    if length == 0 or address == NULL_ADDRESS:
        return Span[T, origin]()
    return Span[T, origin](unsafe_ptr=Pointer[T, origin](unsafe_from_address=address), length=length)


@fieldwise_init
struct Rows[origin: ImmOrigin](ImplicitlyCopyable, Sized):
    """Rows a call wrote into the caller's arena, one per item, packed, `uform_rows_view_t` read in place.

    Parameters:
        origin: The arena the rows live in, kept alive by this result.
    """

    var arena: Pointer[Arena, Self.origin]
    """The arena holding the rows."""
    var generation: Int
    """The arena's call these rows came from, so a read after a later call is refused."""
    var view: RowsViewArguments
    """The first row, the stride, the width and the kind, as the engine wrote them."""
    var count: Int
    """Rows written."""

    def __len__(self) -> Int:
        """The rows written."""
        return self.count

    def columns(self) -> Int:
        """Values per row, the model's embedding dimensions or token width."""
        return Int(self.view.columns)

    def stride(self) -> Int:
        """Bytes between the starts of consecutive rows."""
        return Int(self.view.stride)

    def dtype(self) -> ScalarKind:
        """The dtype the rows hold."""
        return self.view.dtype

    def row[dtype: DType](ref self, row: Int) raises Error -> Span[Scalar[dtype], Self.origin]:
        """One row's values, or its packed bytes for a sub-byte kind, read in place from the arena.

        Raises:
            `Error` with `DEVICE` over device memory, `CONTENDED` once a later call rewound the arena, or when the rows hold
            a kind `dtype` does not store.
        """
        _readable(self.arena, self.generation, "Rows.row")
        if not self.view.dtype.stores[dtype]():
            raise Error(Status.INVALID_ARGUMENT, "Rows.row")
        var row_bytes = (Int(self.view.columns) * self.view.dtype.bits_per_scalar() + 7) // 8
        return _in_arena[Scalar[dtype], Self.origin](
            self.view.data + row * Int(self.view.stride), row_bytes // size_of[dtype]()
        )

    def values[dtype: DType](ref self) raises Error -> Span[Scalar[dtype], Self.origin]:
        """Every row's values end to end, refused for padded rows.

        Raises:
            `Error` with `DEVICE` over device memory, `CONTENDED` once a later call rewound the arena or for another kind,
            and with `UNSUPPORTED_LAYOUT` when the rows are padded.
        """
        _readable(self.arena, self.generation, "Rows.values")
        if not self.view.dtype.stores[dtype]():
            raise Error(Status.INVALID_ARGUMENT, "Rows.values")
        var row_bytes = (Int(self.view.columns) * self.view.dtype.bits_per_scalar() + 7) // 8
        if row_bytes != Int(self.view.stride):
            raise Error(Status.UNSUPPORTED_LAYOUT, "Rows.values")
        return _in_arena[Scalar[dtype], Self.origin](self.view.data, self.count * row_bytes // size_of[dtype]())


@fieldwise_init
struct RowsTape[origin: ImmOrigin](ImplicitlyCopyable, Sized):
    """A ragged run of rows a call wrote into the caller's arena, as many per item as the item had
    tokens left after truncation, `uform_rows_tape_view_t` read in place.

    Parameters:
        origin: The arena the rows live in, kept alive by this result.
    """

    var arena: Pointer[Arena, Self.origin]
    """The arena holding the rows."""
    var generation: Int
    """The arena's call these rows came from, so a read after a later call is refused."""
    var view: RowsTapeViewArguments
    """The rows and their offsets, as the engine wrote them."""
    var count: Int
    """Items the call wrote rows for."""

    def __len__(self) -> Int:
        """The items the call wrote rows for."""
        return self.count

    def offsets(
        ref self,
    ) raises Error -> Span[c_size_t, Self.origin]:
        """The items' boundaries in rows, one more of them than items.

        Raises:
            `Error` with `CONTENDED` once a later call rewound the arena, or `DEVICE` over device memory.
        """
        _readable(self.arena, self.generation, "RowsTape.offsets")
        return _in_arena[c_size_t, Self.origin](_address_of(self.view.offsets), self.count + 1)

    def rows(self) raises Error -> Rows[Self.origin]:
        """Every item's rows end to end, as one run.

        Raises:
            `Error` with `CONTENDED` once a later call rewound the arena, or `DEVICE` over device memory.
        """
        _open_read(self.arena, self.generation, "RowsTape.rows")
        var total = _in_arena[c_size_t, ImmUntrackedOrigin](_address_of(self.view.offsets), self.count + 1)
        var count = Int(total[self.count])
        _close_read(self.arena)
        return Rows[Self.origin](self.arena, self.generation, self.view.rows, count)

    def item(self, item: Int) raises Error -> Rows[Self.origin]:
        """One item's rows.

        Raises:
            `Error` with `CONTENDED` once a later call rewound the arena, or `DEVICE` over device memory.
        """
        _open_read(self.arena, self.generation, "RowsTape.item")
        var offsets = _in_arena[c_size_t, ImmUntrackedOrigin](_address_of(self.view.offsets), self.count + 1)
        var first = Int(offsets[item])
        var count = Int(offsets[item + 1]) - first
        _close_read(self.arena)
        var view = self.view.rows
        view.data += first * Int(view.stride)
        return Rows[Self.origin](self.arena, self.generation, view, count)


@fieldwise_init
struct Tape[origin: ImmOrigin](ImplicitlyCopyable, Sized):
    """A ragged run of values a call wrote into the caller's arena, `uform_tape_view_t` read in place.

    Parameters:
        origin: The arena the values live in, kept alive by this result.
    """

    var arena: Pointer[Arena, Self.origin]
    """The arena holding the values."""
    var generation: Int
    """The arena's call these values came from, so a read after a later call is refused."""
    var view: TapeViewArguments
    """The values and their offsets, as the engine wrote them."""
    var count: Int
    """Items the call wrote values for."""

    def __len__(self) -> Int:
        """The items the call wrote values for."""
        return self.count

    def dtype(self) -> ScalarKind:
        """The dtype the values hold."""
        return self.view.dtype

    def offsets(
        ref self,
    ) raises Error -> Span[c_size_t, Self.origin]:
        """The items' boundaries in values, one more of them than items.

        Raises:
            `Error` with `CONTENDED` once a later call rewound the arena, or `DEVICE` over device memory.
        """
        _readable(self.arena, self.generation, "Tape.offsets")
        return _in_arena[c_size_t, Self.origin](_address_of(self.view.offsets), self.count + 1)

    def item[dtype: DType](ref self, item: Int) raises Error -> Span[Scalar[dtype], Self.origin]:
        """One item's values.

        Raises:
            `Error` with `DEVICE` over device memory, `CONTENDED` once a later call rewound the arena, or when the values
            hold a kind `dtype` does not store.
        """
        if not self.view.dtype.stores[dtype]():
            raise Error(Status.INVALID_ARGUMENT, "Tape.item")
        _open_read(self.arena, self.generation, "Tape.item")
        var offsets = _in_arena[c_size_t, ImmUntrackedOrigin](_address_of(self.view.offsets), self.count + 1)
        var first = Int(offsets[item])
        var count = Int(offsets[item + 1]) - first
        _close_read(self.arena)
        return _in_arena[Scalar[dtype], Self.origin](self.view.data + first * size_of[dtype](), count)


# endregion Outputs

# region Progress and Classes


@fieldwise_init
struct Continuation(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Whether the call a progress handler is watching continues or unwinds, `uform_continuation_t`."""

    var code: c_int
    """The raw `uform_continuation_t` value the ABI exchanges."""
    comptime CONTINUE = Self(0)
    """Continue to the next unit of work."""
    comptime CANCEL = Self(1)
    """Stop, and finish the call with `CANCELLED`."""


def _progress[
    T: AnyType, handler: def(Int, Int, Pointer[T, MutAnyOrigin]) thin -> Continuation
](completed: c_size_t, total: c_size_t, state: Pointer[T, MutAnyOrigin]) abi("C") -> c_int:
    """The C callback of one handler, instantiated per handler since a capturing closure cannot cross."""
    return handler(Int(completed), Int(total), state).code


@fieldwise_init
struct Progress[origin: MutOrigin = MutUntrackedOrigin](Defaultable, ImplicitlyCopyable):
    """How a long call reports its advance, `uform_progress_t`: a handler, its state, and how many reports
    it hears. The handler is never invoked concurrently, nor after its call is final.

    Parameters:
        origin: The handler's state, kept alive for as long as a call may report to it.
    """

    var callback: Address
    """The handler's C entry point; `NULL_ADDRESS` skips every report."""
    var state: Address
    """Forwarded into every report."""
    var steps: c_size_t
    """Reports a call makes at most, the last at completion; zero derives to ten."""

    def __init__(out self):
        """No handler: the call runs as one slice and reports nothing."""
        self = Self(NULL_ADDRESS, NULL_ADDRESS, 0)

    @staticmethod
    def of[
        T: AnyType, state_origin: MutOrigin, //, handler: def(Int, Int, Pointer[T, MutAnyOrigin]) thin -> Continuation
    ](state: Pointer[T, state_origin], steps: Int = 0) -> Progress[state_origin]:
        """Reports to `handler` with `state`, which returns `Continuation.CANCEL` to stop the call.

        Parameters:
            T: What `state` points at, inferred from it.
            state_origin: The state's origin, inferred with it.
            handler: Called with the units completed, the units in total, and `state`.

        Args:
            state: Forwarded into every report.
            steps: Reports the call makes at most; zero derives to ten.
        """
        var callback = _progress[T, handler]
        return {Pointer(to=callback).unsafe_bitcast[Int]()[], Int(state), c_size_t(steps)}

    def arguments(self) -> Progress[MutUntrackedOrigin]:
        """The handler as it crosses into C, whose call holds the origin instead."""
        return {self.callback, self.state, self.steps}


@fieldwise_init
struct CPUClass(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The CPU family dispatch picks, or a placement caps it at, `uform_cpu_class_t`."""

    var code: c_int
    """The raw `uform_cpu_class_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """Picks the newest class this machine runs."""
    comptime SERIAL = Self(1)
    """The portable floor: no SIMD assumptions."""
    comptime MONOVERSIONED = Self(2)
    """The one class of a monoversioned build."""
    comptime INTEL_HASWELL = Self(3)
    """Haswell-class x86: AVX2 and FMA."""
    comptime INTEL_SIERRA = Self(4)
    """Sierra Forest-class x86: AVX-VNNI without AVX-512."""
    comptime INTEL_SKYLAKE = Self(5)
    """Skylake-class x86: the AVX-512 foundation tier."""
    comptime INTEL_ICELAKE = Self(6)
    """Icelake-class x86: AVX-512 VNNI and VPOPCNT."""
    comptime AMD_GENOA = Self(7)
    """Genoa-class x86: native bf16 dot products over AVX-512."""
    comptime INTEL_SAPPHIRE = Self(8)
    """Sapphire Rapids-class x86: AVX-512 FP16 and the AMX-BF16 and AMX-INT8 tiles."""
    comptime INTEL_GRANITE = Self(9)
    """Granite Rapids-class x86: the Sapphire Rapids bundle plus the AMX-FP16 tiles."""
    comptime INTEL_DIAMOND = Self(10)
    """Diamond Rapids-class x86: the Granite Rapids bundle plus AVX10.2's FP8 conversions and the AMX-FP8 tiles."""
    comptime AWS_G2 = Self(12)
    """Graviton2-class Arm, the bare NEON floor."""
    comptime APPLE_M2 = Self(13)
    """Armv8.6+ NEON: dot products, bf16 and f16 fused multiplies."""
    comptime APPLE_M4 = Self(14)
    """Apple M4-class Arm: the Armv8.6 NEON bundle plus the SME outer-product tiles."""
    comptime AWS_G5 = Self(15)
    """Graviton5-class Arm, Neoverse V3."""
    comptime NVIDIA_VERA = Self(16)
    """Vera-class Arm with FP8 dot products."""
    comptime ALIBABA_C930 = Self(17)
    """Alibaba C930-class RISC-V with RVA23 vectors."""
    comptime IBM_POWER10 = Self(18)
    """IBM POWER10-class Power: VSX vectors and MMA accumulators."""
    comptime WASM32_V128 = Self(19)
    """WebAssembly every engine loads: 32-bit, single-threaded, simd128."""
    comptime WASM64_EXTENDED = Self(20)
    """WebAssembly with relaxed SIMD, shared memory, and 64-bit addressing."""
    comptime LOONGSON_3A6000 = Self(21)
    """Loongson 3A6000-class LoongArch with LSX and 256-bit LASX vectors."""


@fieldwise_init
struct GPUClass(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The GPU family dispatch picks, or a placement caps it at, `uform_gpu_class_t`."""

    var code: c_int
    """The raw `uform_gpu_class_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """Derives the devices' own class."""
    comptime NVIDIA_AMPERE = Self(1)
    """Ampere-class NVIDIA, and newer GPUs whose driver compiles its PTX."""
    comptime NVIDIA_ADA = Self(2)
    """Ada-class NVIDIA: the fp8 conversions."""
    comptime NVIDIA_HOPPER = Self(3)
    """Hopper-class NVIDIA."""
    comptime NVIDIA_BLACKWELL = Self(4)
    """Blackwell-class NVIDIA datacenter parts."""
    comptime NVIDIA_BLACKWELLRTX = Self(5)
    """Consumer Blackwell NVIDIA."""
    comptime NVIDIA_RUBIN = Self(6)
    """Rubin-class NVIDIA."""
    comptime AMD_CDNA3 = Self(7)
    """CDNA3 AMD: gfx942, FNUZ fp8."""
    comptime AMD_CDNA4 = Self(8)
    """CDNA4 AMD: gfx950, OCP fp8."""
    comptime AMD_CDNA5 = Self(9)
    """CDNA5 AMD: gfx1250."""
    comptime APPLE_METAL7 = Self(10)
    """Apple7-family GPUs and every Apple GPU without a class of its own."""
    comptime APPLE_METAL9 = Self(11)
    """Apple9-family GPUs."""
    comptime APPLE_METAL10 = Self(12)
    """Apple10-family GPUs."""


@fieldwise_init
struct GPUVendor(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The GPU vendors one binary drives at once, `uform_gpu_vendor_t`."""

    var code: c_int
    """The raw `uform_gpu_vendor_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """No vendor named."""
    comptime NVIDIA = Self(1)
    """NVIDIA, through the CUDA driver."""
    comptime AMD = Self(2)
    """AMD, through the HIP runtime."""
    comptime APPLE = Self(3)
    """Apple, through Metal."""


struct GPUDevice(Copyable, Defaultable, Movable):
    """One GPU this process can drive, `uform_gpu_device_t`, which every VRAM placement names by its position
    in `Library.gpu_devices`."""

    var vendor: GPUVendor
    """The vendor whose runtime drives the device."""
    var vendor_ordinal: UInt32
    """The device's ordinal in its vendor's runtime."""
    var gpu_class: GPUClass
    """The class whose kernels run on it."""
    var compute_units: UInt32
    """Streaming multiprocessors or compute units."""
    var memory_bytes: UInt64
    """Device memory in bytes."""
    var _name: StaticTuple[UInt8, 64]
    """The vendor's own name for the device, NUL-terminated and truncated to fit."""

    def __init__(out self):
        """An empty entry for the listing to fill."""
        self.vendor = GPUVendor.UNKNOWN
        self.vendor_ordinal = 0
        self.gpu_class = GPUClass.UNKNOWN
        self.compute_units = 0
        self.memory_bytes = 0
        self._name = StaticTuple[UInt8, 64](fill=0)

    def name(self) -> String:
        """The vendor's own name for the device."""
        return text_at(Pointer(to=self._name).unsafe_bitcast[c_char]().unsafe_origin_cast[ImmUntrackedOrigin]())


# endregion Progress and Classes

# region Executors


@fieldwise_init
struct Mood(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """What an executor does with its threads or streams once it goes idle, `uform_mood_t`."""

    var code: c_int
    """The raw `uform_mood_t` value the ABI exchanges."""
    comptime PARKED = Self(0)
    """Sleep in the kernel until the next call, freeing the cores."""
    comptime SPINNING = Self(1)
    """Keep polling, trading the cores for the lowest wake-up latency."""


@fieldwise_init
struct RAMOptions[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """The host memory domains a RAM-resident model and executor place their bytes in, one NUMA node each.

    Parameters:
        origin: The caller's node ID array, kept alive for as long as the options are used.
    """

    var memory_domains: Optional[Pointer[Int32, Self.origin]]
    """NUMA node IDs; absent places a model in one copy where its load allocates, while an executor takes
    every node the process may allocate on."""
    var memory_domains_count: Int
    """Entries in `memory_domains`; zero takes what absent does."""

    def __init__(out self):
        """Names no memory domain, which takes what absent `memory_domains` does."""
        self.memory_domains = None
        self.memory_domains_count = 0

    @staticmethod
    def on[domains_origin: ImmOrigin, //](memory_domains: Span[Int32, domains_origin]) -> RAMOptions[domains_origin]:
        """Names the NUMA nodes explicitly, pointing at the caller's array, read only during the call."""
        if len(memory_domains) == 0:
            return RAMOptions[domains_origin]()
        return RAMOptions[domains_origin](memory_domains.unsafe_ptr(), len(memory_domains))

    def arguments(self) -> RAMOptionsArguments:
        """The C layout, erased only inside a verb so the storage outlives the call."""
        var domains: Optional[Pointer[Int32, ImmUntrackedOrigin]] = None
        if case .some(named) = self.memory_domains:
            domains = named.unsafe_origin_cast[ImmUntrackedOrigin]()
        return RAMOptionsArguments(domains, c_size_t(self.memory_domains_count))


@fieldwise_init
struct VRAMOptions[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """The devices a VRAM-resident model, trainer and executor place their bytes in.

    Parameters:
        origin: The caller's array of positions, kept alive for as long as the options are used.
    """

    var devices: Optional[Pointer[Int32, Self.origin]]
    """Positions in `Library.gpu_devices`; absent gives an executor every listed device of the first
    vendor with a known class, while a model load refuses it."""
    var devices_count: Int
    """Entries in `devices`; zero takes what absent does."""

    def __init__(out self):
        """Names no devices, which an executor alone takes."""
        self.devices = None
        self.devices_count = 0

    @staticmethod
    def on[devices_origin: ImmOrigin, //](devices: Span[Int32, devices_origin]) -> VRAMOptions[devices_origin]:
        """Names the devices by their positions in `Library.gpu_devices`, pointing at the caller's array, read
        only during the call."""
        if len(devices) == 0:
            return VRAMOptions[devices_origin]()
        return VRAMOptions[devices_origin](devices.unsafe_ptr(), len(devices))

    def arguments(self) -> VRAMOptionsArguments:
        """The C layout, erased only inside a verb so the storage outlives the call."""
        var devices: Optional[Pointer[Int32, ImmUntrackedOrigin]] = None
        if case .some(named) = self.devices:
            devices = named.unsafe_origin_cast[ImmUntrackedOrigin]()
        return VRAMOptionsArguments(devices, c_size_t(self.devices_count))


struct _Spawned:
    """An executor's handle and the engine that frees it, kept together so neither outlives the other."""

    var library: Library
    """The loaded engine, held so its symbol table outlives every call made through the handle."""
    var address: Address
    """The opaque `uform_executor_t` every verb hands back to the engine; `NULL_ADDRESS` runs inline."""

    def __init__(out self, library: Library, address: Address):
        """Adopts a spawned handle, or `NULL_ADDRESS`."""
        self.library = library
        self.address = address

    def __deinit__(deinit self):
        """Drains every thread or stream, releases the scratch, and frees the executor.
        Calls `uform_executor_free`.

        The loader reference is surrendered only after the call: reading the entry point is the
        last use of `library`, so without the trailing move Mojo would `dlclose` the engine between
        the load and the branch to it.
        """
        self.library.symbols().executor_free(self.address)
        _ = self.library^


def _holds_negative_count[Arguments: AnyType, //](arguments: Arguments) -> Bool:
    """Whether a `size_t` of the structure, or of one nested in it, was a negative `Int` before its conversion."""
    comptime for position in range(reflect[Arguments].field_count()):
        comptime Field = reflect[Arguments].field_types()[position]
        ref field = reflect[Arguments].field_ref[position](arguments)
        comptime if Field == c_size_t:
            if Int(rebind[c_size_t](field)) < 0:
                return True
        elif not conforms_to(Field, TrivialRegisterPassable):  # Handles, enums and views hold no caller's count
            if _holds_negative_count(field):
                return True
    return False


def _cross[Arguments: ImplicitlyCopyable & Deinitable, //](arguments: Arguments, verb: Verb[Arguments]):
    """Materializes one argument structure in a stack slot and hands its address to `verb`, or finishes the call
    as `INVALID_ARGUMENT` for a negative count, which C would read as a huge one."""
    if _holds_negative_count(arguments):
        ref outcome = reflect[Arguments].field_ref[reflect[Arguments].field_index["outcome"]()](arguments)
        var reason = StaticString("Counts and limits must not be negative\0").unsafe_ptr().unsafe_bitcast[c_char]()
        rebind[Optional[Pointer[Outcome, MutUntrackedOrigin]]](outcome).value()[] = Outcome(
            c_int(Status.INVALID_ARGUMENT.code), reason.unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        return
    var slot = stack_allocation[1, Arguments]()
    slot[unsafe_offset=0] = arguments
    verb(slot.unsafe_origin_cast[MutAnyOrigin]())


struct Executor:
    """The threads or streams a verb runs on, freed once it and every arena, mesh and trainer made with it are gone.

    `Executor(library)` owns nothing: every verb handed it runs on the calling thread. The spawning
    constructors fix a kind that must match the residency of every model they drive. An executor
    runs one call at a time, so threads that genuinely overlap take one apiece.
    """

    var shared: ArcPointer[_Spawned]
    """The handle and its engine, refcounted so the last holder frees the executor."""

    def __init__(out self, library: Library):
        """The caller-thread executor, which every verb accepts whatever the model's residency.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
        """
        self = Self(library=library, address=NULL_ADDRESS)

    def __init__(out self, *, library: Library, address: Address):
        """Adopts a handle that is already spawned, which is how the factories hand one back."""
        self.shared = ArcPointer(_Spawned(library, address))

    def residency(self) -> Residency:
        """`VRAM` where it drives GPUs, whose arenas serve only its own calls, else `RAM`.
        Calls `uform_executor_residency`."""
        return Residency(self.shared[].library.symbols().executor_residency(self.shared[].address))

    @staticmethod
    def for_ram[
        ram_origin: ImmOrigin, //
    ](
        library: Library,
        ram: RAMOptions[ram_origin] = RAMOptions(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        threads: Int = 0,
        scratch_limit: Int = 0,
    ) raises Error -> Self:
        """Creates an executor of host threads for RAM-resident models. Calls `uform_executor_for_ram`.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            ram: The memory domains to spawn its threads near, while a load names its own; copied at creation,
                so the caller may free them once the call returns.
            cpu_class_ceiling: The newest class whose waiting instructions the threads use, while a load caps
                its own model; `UNKNOWN` sets no ceiling.
            threads: Threads to spawn; zero takes 7/8 of the cores those domains span.
            scratch_limit: Ceiling on each thread's scratch bytes, past which a call runs out of memory; zero
                lets scratch grow to the largest batch.

        Raises:
            `Error` if the domains cannot be resolved or the OS refuses the threads.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ExecutorForRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                ram.arguments(),
                cpu_class_ceiling,
                c_size_t(threads),
                c_size_t(scratch_limit),
            ),
            library.symbols().executor_for_ram,
        )
        library._check(outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], "uform_executor_for_ram")
        return Self(
            library=library,
            address=created.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0],
        )

    @staticmethod
    def for_vram[
        vram_origin: ImmOrigin, streams_origin: ImmOrigin, ram_origin: ImmOrigin, //
    ](
        library: Library,
        vram: VRAMOptions[vram_origin] = VRAMOptions(),
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        streams: Span[Address, streams_origin] = Span[Address, ImmUntrackedOrigin](),
        ram: RAMOptions[ram_origin] = RAMOptions(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        threads: Int = 0,
        scratch_limit: Int = 0,
    ) raises Error -> Self:
        """Drives every named device from the thread running the call, and spawns host threads for
        the decoding the devices cannot do. Calls `uform_executor_for_vram`.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            vram: The devices it will drive, copied at creation, so the caller may free them once the call
                returns.
            gpu_class_ceiling: The newest class training runs as, the best that all the devices load under it,
                while a load caps its own model; `UNKNOWN` sets no ceiling.
            streams: The caller's streams to adopt, one per device in `vram` order, an
                `id<MTLCommandQueue>` on Apple. The stream stays yours: the executor waits for it
                when it closes, and you destroy it after. None opens its own.
            ram: The memory domains of its host decoders, copied at creation, so the caller may free them
                once the call returns.
            cpu_class_ceiling: The newest class whose waiting instructions its host decoders use; `UNKNOWN`
                sets no ceiling.
            threads: Host decoder threads, the caller included; zero takes the default for their placement.
            scratch_limit: Ceiling on scratch bytes per device; zero lets scratch grow as batches ask.

        Raises:
            `Error` if a device cannot be selected, with `UNSUPPORTED` in a build without one, or with
            `SHAPE_MISMATCH` for any count of streams but none or one per device.
        """
        if len(streams) != 0 and len(streams) != vram.devices_count:
            raise Error(Status.SHAPE_MISMATCH, "pass no streams or one per device")
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        var stream_handles: Optional[Pointer[Address, ImmUntrackedOrigin]] = None
        if len(streams) != 0:
            stream_handles = streams.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        _cross(
            ExecutorForVRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                vram.arguments(),
                gpu_class_ceiling,
                stream_handles,
                ram.arguments(),
                cpu_class_ceiling,
                c_size_t(threads),
                c_size_t(scratch_limit),
            ),
            library.symbols().executor_for_vram,
        )
        library._check(outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], "uform_executor_for_vram")
        return Self(
            library=library,
            address=created.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0],
        )

    def drain(self, mood: Mood = Mood.PARKED) raises Error:
        """Waits until no call holds the executor, then applies `mood` until its next call.
        Calls `uform_executor_drain`.

        Raises:
            `Error` for a failure of the executor itself, such as a device fault, never one of a
            drained call, which reports through its own outcome.
        """
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ExecutorDrainArguments(self.shared[].address, outcome.unsafe_origin_cast[MutUntrackedOrigin](), mood),
            self.shared[].library.symbols().executor_drain,
        )
        self.shared[].library._check(
            outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], "uform_executor_drain"
        )


# endregion Executors

# region Arenas


@fieldwise_init
struct Residency(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Where an arena's outputs live or an executor computes, `uform_residency_t`."""

    var code: c_int
    """The raw `uform_residency_t` value the ABI exchanges."""
    comptime RAM = Self(1)
    """Host pages, page-locked for a GPU executor, which the host reads directly. For an Apple GPU they are
    storage it shares with the host, with no copy."""
    comptime VRAM = Self(2)
    """One GPU's memory, which the host reads only on an Apple GPU."""


def _on_gpu(library: Library, executor: Address) -> Address:
    """`executor` where it drives GPUs, else `NULL_ADDRESS`, as arenas and calls compare it."""
    if Residency(library.symbols().executor_residency(executor)) == Residency.VRAM:
        return executor
    return NULL_ADDRESS


def _arena_init(library: Library, executor: Address, residency: Residency) raises Error -> Address:
    """Makes an arena in `residency`, or host pages for a null executor. Calls `uform_arena_init`."""
    var created = stack_allocation[1, Address]()
    created[unsafe_offset=0] = NULL_ADDRESS
    var outcome = stack_allocation[1, Outcome]()
    outcome[unsafe_offset=0] = Outcome()
    _cross(
        ArenaInitArguments(
            created.unsafe_origin_cast[MutUntrackedOrigin](),
            executor,
            residency,
            outcome.unsafe_origin_cast[MutUntrackedOrigin](),
        ),
        library.symbols().arena_init,
    )
    library._check(outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], "uform_arena_init")
    return created.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0]


struct Arena:
    """The memory every output whose length scales with a call lands in, freed when it goes out of scope.

    Made in the residency named, or of host pages without an executor, decided once; nothing is
    allocated until a call writes into it. Every call handed it rewinds and refills it, which
    invalidates the previous call's outputs, so a steady loop allocates once. One arena serves one
    call at a time; a second concurrent use is refused by the engine as `CONTENDED`, which leaves
    the holder's results readable.

    A result refuses every read with `CONTENDED` once a later call rewinds its arena, and a
    result over CUDA or ROCm device memory refuses every host read with `DEVICE`. A device arena serves only
    calls on the executor that made it. An arena shares that executor, so a variable given another
    executor frees the old one only with its last arena. The arena must outlive every hold on its outputs.
    """

    var _executor: ArcPointer[_Spawned]
    """The executor that made it, which its last holder frees after the arena."""
    var _address: Address
    """The `uform_arena_t`, never null."""
    var _device_type: Int32
    """Arrow's device type of the outputs, read once as it never changes. Calls `uform_arena_device`."""

    def __init__(out self, library: Library) raises Error:
        """Host pages for calls on the calling thread. Calls `uform_arena_init`."""
        self = Self(Executor(library), Residency.RAM)

    def __init__(out self, executor: Executor, residency: Residency) raises Error:
        """Memory serving the calls of `executor`'s residency. Calls `uform_arena_init`.

        Args:
            executor: The executor whose calls it serves, held until the arena is freed.
            residency: `RAM` for host pages, page-locked for a GPU executor, whose calls copy their outputs into
                them, or `VRAM` to keep the outputs on the GPU, which any other executor refuses with `DEVICE`.
        """
        ref spawned = executor.shared[]
        var address = _arena_init(spawned.library, spawned.address, residency)
        self._executor = executor.shared
        self._address = address
        var device_type = stack_allocation[1, Int32]().unsafe_origin_cast[MutAnyOrigin]()
        var device_id = stack_allocation[1, Int64]().unsafe_origin_cast[MutAnyOrigin]()
        spawned.library.symbols().arena_device(address, device_type, device_id)
        self._device_type = device_type[]

    def __deinit__(deinit self):
        """Frees the arena and every output in it, then lets go of its executor. Calls `uform_arena_free`."""
        self._executor[].library.symbols().arena_free(self._address)
        _ = self._executor^

    def _refusal(self, executor: Address) -> Optional[Status]:
        """`DEVICE` where a call on `executor` may not write it: a GPU executor's arena serves only that executor's
        calls, and host pages serve none on a GPU. C leaves any other pairing undefined."""
        ref spawned = self._executor[]
        if _on_gpu(spawned.library, spawned.address) != _on_gpu(spawned.library, executor):
            return Status.DEVICE
        return None

    def residency(self) -> Residency:
        """The residency it was made with. Calls `uform_arena_residency`."""
        return Residency(self._executor[].library.symbols().arena_residency(self._address))

    def _host(self, detail: StaticString) raises Error:
        """Refuses memory the host may not read, CUDA's or ROCm's, with `DEVICE`."""
        if self._device_type == ARROW_DEVICE_CUDA or self._device_type == ARROW_DEVICE_ROCM:
            raise Error(Status.DEVICE, detail)


def _served[origin: ImmOrigin](arena: Pointer[Arena, origin]) -> Int:
    """The generation a call about to be submitted brings the arena to, so a result stamped with it reads
    current until a later call rewinds the arena."""
    return Int(arena[]._executor[].library.symbols().arena_generation(arena[]._address)) + 1


def _open_read[origin: ImmOrigin](arena: Pointer[Arena, origin], generation: Int, detail: StaticString) raises Error:
    """Holds the arena's outputs, so no call takes it until `_close_read`, after refusing a read of a result over
    memory the host may not read. An arena a later call rewound, like one a call holds, reads as `CONTENDED`."""
    var outcome = stack_allocation[1, Outcome]()
    outcome[unsafe_offset=0] = Outcome()
    _cross(
        ArenaHoldOutputsArguments(arena[]._address, outcome.unsafe_origin_cast[MutUntrackedOrigin]()),
        arena[]._executor[].library.symbols().arena_hold_outputs,
    )
    var held = Status(outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0].status)
    if held != Status.SUCCESS:
        raise Error(held, detail)
    try:
        arena[]._host(detail)
        if Int(arena[]._executor[].library.symbols().arena_generation(arena[]._address)) != generation:
            raise Error(Status.CONTENDED, detail)
    except error:
        arena[]._executor[].library.symbols().arena_release_outputs(arena[]._address)
        raise error


def _close_read[origin: ImmOrigin](arena: Pointer[Arena, origin]):
    """Releases what `_open_read` held."""
    arena[]._executor[].library.symbols().arena_release_outputs(arena[]._address)


def _readable[origin: ImmOrigin](arena: Pointer[Arena, origin], generation: Int, detail: StaticString) raises Error:
    """Refuses a read as `_open_read` does, for an accessor that copies nothing out of the arena."""
    _open_read(arena, generation, detail)
    _close_read(arena)


# endregion Arenas

# region Deferred Calls


@fieldwise_init
struct Completion(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Whether a verb returns with its final status or once submitted, `uform_completion_t`.

    The receiver picks it: the model and `model.on(executor)` pass `BLOCKING`, and
    `model.deferred(executor)` passes `DEFERRED`, so no verb takes it as an argument.
    """

    var code: c_int
    """The raw `uform_completion_t` value the ABI exchanges."""
    comptime BLOCKING = Self(0)
    """Return with the final status stored and every output readable."""
    comptime DEFERRED = Self(1)
    """Return once submitted; the status reads `DEFERRED` until final."""


def _slot[
    T: AnyType, origin: MutOrigin, //
](slot: Optional[Pointer[T, origin]]) -> Optional[Pointer[T, MutUntrackedOrigin]]:
    """The caller's output slot with its origin erased, as the C layout names it."""
    if case .some(pointer) = slot:
        return pointer.unsafe_origin_cast[MutUntrackedOrigin]()
    return None


def _array[T: AnyType, origin: ImmOrigin, //](items: Span[T, origin]) -> Optional[Pointer[T, ImmUntrackedOrigin]]:
    """The caller's host array with its origin erased, absent when empty, as the C layout names it."""
    if len(items) == 0:
        return None
    return items.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()


struct Unwritten(Defaultable, ImplicitlyCopyable):
    """The outputs of a verb that writes nothing but its outcome."""

    def __init__(out self):
        """Holds nothing."""
        pass


@fieldwise_init
struct CallSlots[Outputs: ImplicitlyCopyable & Defaultable & Deinitable](ImplicitlyCopyable):
    """The outcome and the fixed-size outputs one call writes through, at one stable address."""

    var outcome: Outcome
    var outputs: Self.Outputs

    def __init__(out self):
        """Zeroes the outcome and defaults every output."""
        self.outcome = Outcome()
        self.outputs = Self.Outputs()


trait Call(Deinitable, Movable):
    """One verb crossing into the engine: what the engine reads until final, and how its outputs become a result.

    Each receiver routes the same `Call`: the model and `model.on(executor)` block on it, and
    `model.deferred(executor)` wraps it in a `Deferred`, which is what keeps the verbs symmetric.
    """

    comptime Outputs: ImplicitlyCopyable & Defaultable & Deinitable
    """The fixed-size outputs the engine writes through, such as a description or views into the arena."""
    comptime Result: Movable & Deinitable
    """What a successful call answers."""
    comptime symbol: StaticString
    """The C entry point, kept in every error."""

    def submit(
        mut self,
        library: Library,
        handle: Address,
        executor: Address,
        completion: Completion,
        outcome: Pointer[Outcome, MutUntrackedOrigin],
        outputs: Pointer[Self.Outputs, MutUntrackedOrigin],
    ):
        """Crosses into the engine, or writes the binding's own refusal into `outcome` without crossing."""
        ...

    def served(self) -> Int:
        """Answers the generation the call brings its arena to, read before it is submitted, which stamps the
        call's result; arena-free calls keep none."""
        return 0

    def refusal(self, executor: Address) -> Optional[Status]:
        """The status the binding refuses the call with on `executor`, where C leaves the pairing undefined: an
        arena answers `_refusal`, and a trainer serves only its own executor. Most calls take any executor."""
        return None

    def conclude(deinit self, outputs: Self.Outputs, generation: Int) -> Self.Result:
        """Adopts what the final call wrote, success or not, and builds the result around its arena."""
        ...


def _refuse(outcome: Pointer[Outcome, MutUntrackedOrigin], status: Status):
    """Finishes a call the binding refused before it crossed, so every receiver reports it alike."""
    outcome.unsafe_origin_cast[MutAnyOrigin]()[] = Outcome(c_int(status.code), None)


def _block[C: Call](library: Library, var call: C, handle: Address, executor: Address) raises Error -> C.Result:
    """Runs one call to its final status, its slots on the stack, and answers its result or raises."""
    var slots = stack_allocation[1, CallSlots[C.Outputs]]()
    slots[unsafe_offset=0] = CallSlots[C.Outputs]()
    var mutable_slots = slots.unsafe_origin_cast[MutAnyOrigin]()
    var generation = call.served()
    if case .some(status) = call.refusal(executor):
        _refuse(Pointer(to=mutable_slots[unsafe_offset=0].outcome).unsafe_origin_cast[MutUntrackedOrigin](), status)
    else:
        call.submit(
            library,
            handle,
            executor,
            Completion.BLOCKING,
            Pointer(to=mutable_slots[unsafe_offset=0].outcome).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=mutable_slots[unsafe_offset=0].outputs).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    ref written = mutable_slots[unsafe_offset=0]
    var result = call^.conclude(written.outputs, generation)
    library._check(written.outcome, C.symbol)
    return result^


def _requeue(handle: AnyCoroutine):
    """Returns the suspended coroutine to the runtime while the engine works."""
    _async_execute[NoneType](handle, -1)


union _DeferredState[C: Call]:
    # take() moves the call out only after the engine has stopped reading it.
    case pending(Optional[Self.C])
    case completed(Self.C.Result)
    case failed(Error)


struct Deferred[C: Call, origin: ImmOrigin]:
    """A call submitted to an executor, which holds its outcome and outputs inline until it is final. Binding-only.

    It never moves: a receiver builds it in the caller's place and submits it there, so the engine
    writes into it directly. `status` reads `DEFERRED` until then, without blocking, and `wait`
    blocks until the call is final and answers its result or raises its failure, as many times as
    it is asked. `await` answers the same, yielding to the runtime while the call is pending. The
    result is the view a blocking call answers, into the same arena. Dropping an unfinished one
    waits, so nothing the engine still writes is ever freed under it. The origins keep the model,
    the executor, the arena and every input alive for as long as this is.

    Parameters:
        C: The verb's crossing, which names the result.
        origin: The union of everything the call points at, which the caller owns.
    """

    var library: Library
    """The loaded engine, held so the wait can still reach `uform_outcome_wait`."""
    var slots: CallSlots[Self.C.Outputs]
    """The outcome and outputs the engine writes."""
    var state: _DeferredState[Self.C]
    """The submitted call until its first wait, then the cached result or error."""
    var generation: Int
    """The stamp `served` answered before submission, so a result waited on late still reads as stale."""

    def _slots(mut self) -> Pointer[CallSlots[Self.C.Outputs], MutAnyOrigin]:
        """The slots, through the origin the engine's writes need."""
        return Pointer(to=self.slots).unsafe_origin_cast[MutAnyOrigin]()

    def __init__(out self, library: Library, var call: Self.C, handle: Address, executor: Address):
        """Submits `call` deferred, on the receiver's executor, or refuses it final at once where it refuses
        `executor`."""
        self.library = library
        self.slots = CallSlots[Self.C.Outputs]()
        self.state = .pending(call^)
        self.generation = 0
        var slots = self._slots()
        guard case .pending(ref pending) = self.state else:
            abort()
        if case .some(status) = pending.value().refusal(executor):
            _refuse(Pointer(to=slots[].outcome).unsafe_origin_cast[MutUntrackedOrigin](), status)
            return
        # Read before the submission, after which the engine's own thread may rewind the arena
        self.generation = pending.value().served()
        pending.value().submit(
            self.library,
            handle,
            executor,
            Completion.DEFERRED,
            Pointer(to=slots[].outcome).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=slots[].outputs).unsafe_origin_cast[MutUntrackedOrigin](),
        )

    def __deinit__(deinit self):
        """Waits until the call is final, then frees the inputs it kept alive for the call. Calls `uform_outcome_wait`.
        """
        var slots = self._slots()
        if case .pending(ref pending) = self.state:
            _ = self.library.symbols().outcome_wait(Pointer(to=slots[].outcome))
            _ = pending.take().conclude(slots[].outputs, self.generation)
        _ = self.library^

    def _outcome(self) -> Pointer[Outcome, MutAnyOrigin]:
        """The status word and detail shared with the engine."""
        return Pointer(to=self.slots.outcome).unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    def status(self) -> Status:
        """`DEFERRED` until the call is final, then its final status; never blocks. Calls `uform_outcome_status`."""
        if case .pending(_) = self.state:
            return Status(self.library.symbols().outcome_status(self._outcome()))
        return Status(self.slots.outcome.status)

    def _finish(mut self) raises Error -> ref[self] Self.C.Result:
        """Concludes the call once a wait or a final status has published its outputs."""
        var slots = self._slots()
        if case .pending(ref pending) = self.state:
            ref written = slots[]
            var result = pending.take().conclude(written.outputs, self.generation)
            if written.outcome.status == c_int(0):
                self.state = .completed(result^)
            else:
                self.state = .failed(self.library._error(written.outcome, Self.C.symbol))
        match self.state:
            case .completed(ref answer):
                return Pointer(to=answer).unsafe_origin_cast[origin_of(self)]()[]
            case .failed(error):
                raise error
            case .pending(_):
                abort()

    def wait(mut self) raises Error -> ref[self] Self.C.Result:
        """Blocks until the call is final, then answers its result or raises its failure, every time it
        is asked. Calls `uform_outcome_wait`.

        Returns:
            The result, owned by this `Deferred` and valid for as long as it is.

        Raises:
            `Error` carrying the call's failure, whether the engine or the binding refused it.
        """
        if case .pending(_) = self.state:
            _ = self.library.symbols().outcome_wait(self._outcome())
        return self._finish()

    @always_inline
    def __await__(mut self) raises Error -> ref[self] Self.C.Result:
        """Yields to the runtime until the call is final, then answers as `wait` does.
        Calls `uform_outcome_status`.

        Returns:
            The result, owned by this `Deferred` and valid for as long as it is.

        Raises:
            `Error` carrying the call's failure, whether the engine or the binding refused it.
        """
        while self.status() == Status.DEFERRED:
            _suspend_async(_requeue)
        return self._finish()


# endregion Deferred Calls
