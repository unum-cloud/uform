// Shared vocabulary of the UForm binding and the calls every verb crosses through.
//
// File: golang/types.go
// Author: Ash Vardanian
// Date: November 18, 2026

package uform

import (
	"fmt"
	"runtime"
	"runtime/cgo"
	"unsafe"
)

/*
#cgo CFLAGS: -I${SRCDIR}/../c
#cgo LDFLAGS: -luform_static
#cgo linux LDFLAGS: -lstdc++ -lm
#cgo darwin LDFLAGS: -lc++
#cgo windows LDFLAGS: -lstdc++

// A function is noescape when C keeps none of its Go pointers past the call, and nocallback when
// its argument structure has no callback field: an executor runs only the callbacks a call names.
#cgo noescape uform_outcome_status
#cgo nocallback uform_outcome_status
#cgo noescape uform_outcome_wait
#cgo nocallback uform_outcome_wait
#cgo noescape uform_executor_for_ram
#cgo nocallback uform_executor_for_ram
#cgo noescape uform_executor_for_vram
#cgo nocallback uform_executor_for_vram
#cgo noescape uform_executor_drain
#cgo nocallback uform_executor_drain
#cgo noescape uform_executor_close
#cgo nocallback uform_executor_close
#cgo noescape uform_arena_init
#cgo nocallback uform_arena_init
#cgo noescape uform_arena_close
#cgo nocallback uform_arena_close
#cgo noescape uform_arena_device
#cgo nocallback uform_arena_device
#cgo noescape uform_gpu_devices
#cgo nocallback uform_gpu_devices
#cgo noescape uform_status_from_name
#cgo nocallback uform_status_from_name
#cgo noescape uform_dtype_from_name
#cgo nocallback uform_dtype_from_name
#cgo noescape uform_mood_from_name
#cgo nocallback uform_mood_from_name
#cgo noescape uform_cpu_class_from_name
#cgo nocallback uform_cpu_class_from_name
#cgo noescape uform_gpu_class_from_name
#cgo nocallback uform_gpu_class_from_name
#cgo noescape uform_device_from_name
#cgo nocallback uform_device_from_name
#cgo noescape uform_go_hold_outputs
#cgo nocallback uform_go_hold_outputs
#cgo noescape uform_arena_release_outputs
#cgo nocallback uform_arena_release_outputs
#cgo noescape uform_arena_generation
#cgo nocallback uform_arena_generation

#include "shim.h"
*/
import "C"

// region: Errors

// Status names what went wrong, numbered as the C header and USearch number it, so one failure
// carries one identity across both libraries. Validation performed here before a call crosses
// reports the status the library would have reported for the same fault.
//
// A Status is an error, so errors.Is(err, uform.StatusUnsupported) matches any failure carrying it.
type Status int32

// The statuses a call ends in. Only Deferred.Status reports StatusDeferred, the one status
// that is not final.
const (
	// StatusSuccess means the call completed and carries no message.
	StatusSuccess Status = C.uform_status_success_k
	// StatusDeferred means the call was submitted deferred and is not final yet.
	StatusDeferred Status = C.uform_status_deferred_k
	// StatusOutOfMemory means device, pinned or host memory could not be allocated.
	StatusOutOfMemory Status = C.uform_status_out_of_memory_k
	// StatusShapeMismatch means item counts, a pixel shape or a batch envelope disagree.
	StatusShapeMismatch Status = C.uform_status_shape_mismatch_k
	// StatusUnsupportedLayout means a stride or packing the model cannot read.
	StatusUnsupportedLayout Status = C.uform_status_unsupported_layout_k
	// StatusUnknownKind means a dtype, modality or name this build does not know.
	StatusUnknownKind Status = C.uform_status_unknown_kind_k
	// StatusIO means a checkpoint file could not be opened, read or written.
	StatusIO Status = C.uform_status_io_k
	// StatusDevice means the driver refused or the device faulted, or the build carries no GPU.
	StatusDevice Status = C.uform_status_device_k
	// StatusMalformed means supplied bytes could not be decoded: a checkpoint, an image, a clip or a
	// recording.
	StatusMalformed Status = C.uform_status_malformed_k
	// StatusInternal means the library reported neither success nor a failure.
	StatusInternal Status = C.uform_status_internal_k
	// StatusOverflow means a count would pass the largest value its type holds.
	StatusOverflow Status = C.uform_status_overflow_k
	// StatusUninitialized means the handle the call operates on is closed or was never opened.
	StatusUninitialized Status = C.uform_status_uninitialized_k
	// StatusConfigMismatch means the request contradicts a frozen configuration.
	StatusConfigMismatch Status = C.uform_status_config_mismatch_k
	// StatusContended means the call was refused rather than waited for: another call holds its
	// executor or arena.
	StatusContended Status = C.uform_status_contended_k
	// StatusCancelled means a progress handler asked the call to stop; it unwound and published
	// nothing.
	StatusCancelled Status = C.uform_status_cancelled_k
	// StatusUnsupported means the verb is declared but this residency or model does not implement it,
	// like a modality the model was not trained on.
	StatusUnsupported Status = C.uform_status_unsupported_k
	// StatusInvalidArgument means an argument breaks the verb's contract, like a required value left
	// nil.
	StatusInvalidArgument Status = C.uform_status_invalid_argument_k
)

// String renders the status as the library spells it.
func (status Status) String() string {
	return C.GoString(C.uform_status_name(C.uform_status_t(status)))
}

// fail builds the failure this binding reports for a fault it caught before the boundary.
func fail(status Status, message string) *Error {
	return &Error{Status: status, Message: message}
}

// named turns the status a spelling lookup answers into a Go error.
func named(status C.uform_status_t) error {
	if status == C.uform_status_success_k {
		return nil
	}
	return fail(Status(status), "the spelling names no value of its enum")
}

// StatusFromName reads a status back from the spelling [Status.String] renders.
func StatusFromName(name string) (Status, error) {
	var status C.uform_status_t
	err := named(C.uform_status_from_name(view(name), &status))
	return Status(status), err
}

// Error implements the error interface, so a bare Status is an errors.Is target.
func (status Status) Error() string { return status.String() }

// Error is one failed call: a status every caller can branch on, and the detail the status
// cannot carry. Reach the status with errors.Is or errors.As.
type Error struct {
	Status  Status
	Message string
}

// Error implements the error interface.
func (failure *Error) Error() string {
	if failure.Message == "" || failure.Message == failure.Status.String() {
		return fmt.Sprintf("uform: %s", failure.Status)
	}
	return fmt.Sprintf("uform: %s: %s", failure.Status, failure.Message)
}

// Unwrap exposes the status, which is what errors.Is compares.
func (failure *Error) Unwrap() error { return failure.Status }

// check turns a final outcome into a Go error. Messages are static library storage and need no
// deallocation, so the copy is the only cost.
func check(outcome C.uform_outcome_t) error {
	if outcome.status == C.uform_status_success_k {
		return nil
	}
	return &Error{Status: Status(outcome.status), Message: C.GoString(outcome.message)}
}

// endregion: Errors

// region: DTypes

// DType names a computed or exchanged dtype by width and encoding, numbered as USearch numbers
// it, so a run of embeddings is a run USearch indexes without conversion. Sub-byte kinds pack
// several dimensions per byte, as their xN suffixes spell.
type DType int32

// The dtypes rows and tapes travel in, ordered by shrinking dynamic range. The numbering
// leaves gaps for kinds that do not exist yet.
const (
	// DTypeUnknown names no dtype: an unset field, which the library refuses.
	DTypeUnknown DType = C.uform_dtype_unknown_k
	// DTypeF64 is 64-bit double precision.
	DTypeF64 DType = C.uform_dtype_f64_k
	// DTypeF32 is 32-bit single precision.
	DTypeF32 DType = C.uform_dtype_f32_k
	// DTypeBF16 is the brain floating-point format.
	DTypeBF16 DType = C.uform_dtype_bf16_k
	// DTypeF16 is IEEE half precision.
	DTypeF16 DType = C.uform_dtype_f16_k
	// DTypeE5M2 is 8-bit floating point with five exponent bits.
	DTypeE5M2 DType = C.uform_dtype_e5m2_k
	// DTypeE4M3 is 8-bit floating point with four exponent bits.
	DTypeE4M3 DType = C.uform_dtype_e4m3_k
	// DTypeE3M2 is 6-bit floating point with three exponent bits.
	DTypeE3M2 DType = C.uform_dtype_e3m2_k
	// DTypeE2M3 is 6-bit floating point with two exponent bits.
	DTypeE2M3 DType = C.uform_dtype_e2m3_k
	// DTypeI8 is an 8-bit signed integer.
	DTypeI8 DType = C.uform_dtype_i8_k
	// DTypeI4x2 packs two 4-bit signed integers per byte.
	DTypeI4x2 DType = C.uform_dtype_i4x2_k
	// DTypeI32 is a 32-bit signed integer.
	DTypeI32 DType = C.uform_dtype_i32_k
	// DTypeU8 is an 8-bit unsigned integer, the element of UTF-8 text and of encoded files.
	DTypeU8 DType = C.uform_dtype_u8_k
	// DTypeU4x2 packs two 4-bit unsigned integers per byte.
	DTypeU4x2 DType = C.uform_dtype_u4x2_k
	// DTypeU1x8 packs eight single-bit dimensions per byte, the sign of each embedding dimension.
	DTypeU1x8 DType = C.uform_dtype_u1x8_k
)

// String renders the dtype as the library spells it.
func (dtype DType) String() string {
	return C.GoString(C.uform_dtype_name(C.uform_dtype_t(dtype)))
}

// DTypeFromName reads a dtype back from the spelling [DType.String] renders.
func DTypeFromName(name string) (DType, error) {
	var dtype C.uform_dtype_t
	err := named(C.uform_dtype_from_name(view(name), &dtype))
	return DType(dtype), err
}

// dimensionsPerValue is how many logical dimensions one stored value carries: one for the
// byte-and-wider kinds, more for the packed ones.
func (dtype DType) dimensionsPerValue() uint {
	switch dtype {
	case DTypeI4x2, DTypeU4x2:
		return 2
	case DTypeU1x8:
		return 8
	default:
		return 1
	}
}

// Storage types for the encodings Go has no builtin for. Each is a distinct defined type so
// RowValues can tell them apart, and each holds the raw bits rather than a converted value.
type (
	// BFloat16 holds the sixteen bits of a brain floating-point value.
	BFloat16 uint16
	// Float16 holds the sixteen bits of an IEEE half-precision value.
	Float16 uint16
	// E5M2Scalar holds the eight bits of a five-exponent minifloat.
	E5M2Scalar uint8
	// E4M3Scalar holds the eight bits of a four-exponent minifloat.
	E4M3Scalar uint8
	// E3M2Scalar holds the six occupied bits of a three-exponent minifloat.
	E3M2Scalar uint8
	// E2M3Scalar holds the six occupied bits of a two-exponent minifloat.
	E2M3Scalar uint8
	// I4x2Scalar holds two 4-bit signed integers.
	I4x2Scalar int8
	// U4x2Scalar holds two 4-bit unsigned integers.
	U4x2Scalar uint8
	// U1x8Scalar holds eight single-bit dimensions.
	U1x8Scalar uint8
)

// Element constrains the element types rows and tapes may hold, ordered by shrinking dynamic range.
type Element interface {
	float64 | float32 | BFloat16 | Float16 |
		E5M2Scalar | E4M3Scalar | E3M2Scalar | E2M3Scalar |
		int8 | I4x2Scalar | int32 | uint8 | U4x2Scalar | U1x8Scalar
}

// dtypeOf names the dtype of a constrained element type.
func dtypeOf[Value Element]() DType {
	var probe Value
	switch any(probe).(type) {
	case float64:
		return DTypeF64
	case float32:
		return DTypeF32
	case BFloat16:
		return DTypeBF16
	case Float16:
		return DTypeF16
	case E5M2Scalar:
		return DTypeE5M2
	case E4M3Scalar:
		return DTypeE4M3
	case E3M2Scalar:
		return DTypeE3M2
	case E2M3Scalar:
		return DTypeE2M3
	case int8:
		return DTypeI8
	case I4x2Scalar:
		return DTypeI4x2
	case int32:
		return DTypeI32
	case uint8:
		return DTypeU8
	case U4x2Scalar:
		return DTypeU4x2
	case U1x8Scalar:
		return DTypeU1x8
	default:
		return DTypeUnknown
	}
}

// endregion: DTypes

// region: Rows

// Rows is a run of rows a call wrote packed into its arena, one per item, readable until the arena
// serves another call, after which [RowValues] fails with [StatusContended]. A call into an arena
// the host may not read is refused before it runs.
//
// Mirrors uform_rows_view_t, beside the count the call was given.
type Rows struct {
	raw   C.uform_rows_view_t
	count uint
	arena arenaWrite
}

// Count reports how many rows the call wrote, zero for a surface it did not keep.
func (rows Rows) Count() uint { return rows.count }

// Columns reports the values per row, the model's dimensions or token width.
func (rows Rows) Columns() uint { return uint(rows.raw.columns) }

// Stride reports the bytes between the starts of consecutive rows.
func (rows Rows) Stride() uint { return uint(rows.raw.stride) }

// DType reports the dtype the rows were written as.
func (rows Rows) DType() DType { return DType(rows.raw.dtype) }

// RowValues views one row's values in the arena, refused with StatusInvalidArgument when Value is
// not the dtype they were written as or row is not below Count, and with StatusContended once a
// later call took the arena. The slice is valid only until that call.
func RowValues[Value Element](rows Rows, row uint) ([]Value, error) {
	if dtype := dtypeOf[Value](); dtype != rows.DType() {
		return nil, fail(StatusInvalidArgument, "rows written as "+rows.DType().String()+" cannot be read as "+dtype.String())
	}
	if row >= rows.count {
		return nil, fail(StatusInvalidArgument, "the row is past the rows the call wrote")
	}
	if err := rows.arena.hold(); err != nil {
		return nil, err
	}
	defer rows.arena.release()
	first := unsafe.Add(rows.raw.data, row*rows.Stride())
	return unsafe.Slice((*Value)(first), rows.Columns()/rows.DType().dimensionsPerValue()), nil
}

// RowsTape is a ragged run of rows a call wrote into its arena, item i spanning the rows between
// two consecutive [RowsTape.Offsets], readable until the arena serves another call.
//
// Mirrors uform_rows_tape_view_t, beside the count the call was given.
type RowsTape struct {
	raw   C.uform_rows_tape_view_t
	count uint
	arena arenaWrite
}

// Count reports how many items the call wrote rows for, zero for a surface it did not keep.
func (tape RowsTape) Count() uint { return tape.count }

// Offsets views the Count + 1 offsets into the rows, in rows, refused with [StatusContended] once a
// later call took the arena, and the slice is valid only until then.
func (tape RowsTape) Offsets() ([]uint, error) {
	if tape.raw.offsets == nil {
		return nil, nil
	}
	if err := tape.arena.hold(); err != nil {
		return nil, err
	}
	defer tape.arena.release()
	return unsafe.Slice((*uint)(unsafe.Pointer(tape.raw.offsets)), tape.count+1), nil
}

// Item views the rows of one item, refused with [StatusInvalidArgument] when item is not below
// [RowsTape.Count].
func (tape RowsTape) Item(item uint) (Rows, error) {
	if item >= tape.count {
		return Rows{}, fail(StatusInvalidArgument, "the item is past the items the call wrote")
	}
	if err := tape.arena.hold(); err != nil {
		return Rows{}, err
	}
	defer tape.arena.release()
	offsets := unsafe.Slice((*uint)(unsafe.Pointer(tape.raw.offsets)), tape.count+1)
	rows := tape.raw.rows
	rows.data = unsafe.Add(rows.data, offsets[item]*uint(rows.stride))
	return Rows{raw: rows, count: offsets[item+1] - offsets[item], arena: tape.arena}, nil
}

// endregion: Rows

// region: Tapes

// TapeView views a ragged batch as Apache Arrow lays one out: elements end to end, and one more
// offset than entries around them, entry i spanning offsets[i] up to offsets[i+1]. An element is
// a byte of UTF-8 text or of an encoded file, or a sample of a recording.
//
// A TapeView views and never owns, and the binding pins both slices until each call it crosses is
// final, so neither may change until then.
type TapeView struct {
	pointer unsafe.Pointer
	offsets []uint
	dtype   DType
}

// tapeOf views data around offsets.
func tapeOf[Value Element](data []Value, offsets []uint) TapeView {
	if len(offsets) == 0 {
		panic("uform: a tape needs one more offset than entries")
	}
	if last := offsets[len(offsets)-1]; last > uint(len(data)) {
		panic(fmt.Sprintf("uform: offsets ending at %d overrun %d elements", last, len(data)))
	}
	return TapeView{pointer: unsafe.Pointer(unsafe.SliceData(data)), offsets: offsets, dtype: dtypeOf[Value]()}
}

// TapeOf gathers separate texts or files end to end into a fresh TapeView, one entry apiece,
// copying each once.
func TapeOf[Item ~string | ~[]byte](items []Item) TapeView {
	offsets := make([]uint, len(items)+1)
	for position, item := range items {
		offsets[position+1] = offsets[position] + uint(len(item))
	}
	data := make([]byte, 0, offsets[len(items)])
	for _, item := range items {
		data = append(data, item...)
	}
	return tapeOf(data, offsets)
}

// BytesTape views bytes end to end around len(offsets) - 1 texts or files, without a copy.
//
// Panics when the offsets overrun the bytes, which names a caller's arithmetic mistake rather
// than a condition the library could report.
func BytesTape(data []byte, offsets []uint) TapeView { return tapeOf(data, offsets) }

// SamplesOf gathers separate mono recordings end to end into a fresh TapeView, one entry apiece.
func SamplesOf(recordings [][]float32) TapeView {
	offsets := make([]uint, len(recordings)+1)
	for position, recording := range recordings {
		offsets[position+1] = offsets[position] + uint(len(recording))
	}
	data := make([]float32, 0, offsets[len(recordings)])
	for _, recording := range recordings {
		data = append(data, recording...)
	}
	return tapeOf(data, offsets)
}

// SamplesTape views mono samples end to end around len(offsets) - 1 recordings, without a copy.
//
// Panics when the offsets overrun the samples.
func SamplesTape(data []float32, offsets []uint) TapeView { return tapeOf(data, offsets) }

// Entries reports how many entries the tape spans, zero for the zero TapeView.
func (tape TapeView) Entries() uint {
	if len(tape.offsets) == 0 {
		return 0
	}
	return uint(len(tape.offsets)) - 1
}

// DType reports the dtype the elements hold.
func (tape TapeView) DType() DType { return tape.dtype }

// lower pins the tape as the batch view a verb reads; the zero TapeView passes no offsets, which a
// verb's optional tapes read as none.
func (tape TapeView) lower(call *call) C.uform_tape_view_t {
	if tape.pointer != nil {
		call.pinner.Pin(tape.pointer)
	}
	return C.uform_tape_view_t{
		data:    tape.pointer,
		offsets: (*C.size_t)(call.pinSlice(unsafe.Pointer(unsafe.SliceData(tape.offsets)), len(tape.offsets))),
		dtype:   C.uform_dtype_t(tape.dtype),
	}
}

// Tape is a ragged batch a call wrote into its arena, readable until the arena serves another
// call: one probability per choice, item by item, for TextChoose.
//
// Mirrors uform_tape_view_t, beside the count the call was given.
type Tape struct {
	raw   C.uform_tape_view_t
	count uint
	arena arenaWrite
}

// Entries reports how many entries the call wrote.
func (tape Tape) Entries() uint { return tape.count }

// DType reports the dtype the elements were written as.
func (tape Tape) DType() DType { return DType(tape.raw.dtype) }

// TapeEntry views one entry's elements in the arena, refused with StatusInvalidArgument when
// Value is not the dtype they were written as or entry is not below Entries, and with
// StatusContended once a later call took the arena. The slice is valid only until that call.
func TapeEntry[Value Element](tape Tape, entry uint) ([]Value, error) {
	if dtype := dtypeOf[Value](); dtype != tape.DType() {
		return nil, fail(StatusInvalidArgument, "elements written as "+tape.DType().String()+" cannot be read as "+dtype.String())
	}
	if entry >= tape.count {
		return nil, fail(StatusInvalidArgument, "the entry is past the entries the call wrote")
	}
	if err := tape.arena.hold(); err != nil {
		return nil, err
	}
	defer tape.arena.release()
	offsets := unsafe.Slice((*uint)(unsafe.Pointer(tape.raw.offsets)), tape.count+1)
	begin, end := offsets[entry], offsets[entry+1]
	if begin == end {
		return nil, nil
	}
	var element Value
	first := unsafe.Add(tape.raw.data, begin*uint(unsafe.Sizeof(element)))
	return unsafe.Slice((*Value)(first), end-begin), nil
}

// endregion: Tapes

// region: Callbacks

// ProgressCallback is called with the units a long call finished so far and the units it finishes
// unless stopped; false stops it, and the call fails with [StatusCancelled]. It never runs on two
// threads at once, and it must not panic.
type ProgressCallback func(completed, total uint) bool

//export uformContinues
func uformContinues(completed, total C.size_t, state unsafe.Pointer) C.uform_continuation_t {
	if (*cgo.Handle)(state).Value().(ProgressCallback)(uint(completed), uint(total)) {
		return C.uform_continue_k
	}
	return C.uform_cancel_k
}

// progress lowers an optional handler and its report count as the struct a reporting verb takes.
func (call *call) progress(progress ProgressCallback, steps uint) C.uform_progress_t {
	if progress == nil {
		return C.uform_progress_t{}
	}
	// An opaque handle rather than a Go pointer, since the closure holds Go pointers the cgo rules
	// forbid handing to C.
	call.slots.progress = cgo.NewHandle(progress)
	state := unsafe.Pointer(&call.slots.progress)
	return C.uform_progress_t{callback: C.uform_go_continues(), state: state, steps: C.size_t(steps)}
}

// endregion: Callbacks

// region: Executors

// CPUClass is a CPU family UForm ships tuned variants for, numbered as USearch numbers it; a load
// may cap its model at one and an executor its threads, and the zero value sets no ceiling.
type CPUClass int32

const (
	// CPUClassUnknown sets no ceiling, so dispatch may pick any class the machine runs.
	CPUClassUnknown CPUClass = C.uform_cpu_class_unknown_k
	// CPUClassSerial is the portable floor, with no SIMD assumptions.
	CPUClassSerial CPUClass = C.uform_cpu_class_serial_k
	// CPUClassMonoversioned is the one class of a monoversioned build.
	CPUClassMonoversioned CPUClass = C.uform_cpu_class_monoversioned_k
	// CPUClassIntelHaswell is Haswell-class x86: AVX2 and FMA.
	CPUClassIntelHaswell CPUClass = C.uform_cpu_class_intel_haswell_k
	// CPUClassIntelSierra is Sierra Forest-class x86: AVX-VNNI without AVX-512.
	CPUClassIntelSierra CPUClass = C.uform_cpu_class_intel_sierra_k
	// CPUClassIntelSkylake is Skylake-class x86: the AVX-512 foundation.
	CPUClassIntelSkylake CPUClass = C.uform_cpu_class_intel_skylake_k
	// CPUClassIntelIcelake is Icelake-class x86: AVX-512 VNNI and VPOPCNT.
	CPUClassIntelIcelake CPUClass = C.uform_cpu_class_intel_icelake_k
	// CPUClassAMDGenoa is Genoa-class x86: native bf16 dot products over AVX-512.
	CPUClassAMDGenoa CPUClass = C.uform_cpu_class_amd_genoa_k
	// CPUClassIntelSapphire is Sapphire Rapids-class x86: AVX-512 FP16 and the AMX tiles.
	CPUClassIntelSapphire CPUClass = C.uform_cpu_class_intel_sapphire_k
	// CPUClassIntelGranite is Granite Rapids-class x86: the AMX-FP16 tiles.
	CPUClassIntelGranite CPUClass = C.uform_cpu_class_intel_granite_k
	// CPUClassIntelDiamond is Diamond Rapids-class x86: AVX10.2 FP8 conversions and AMX-FP8 tiles.
	CPUClassIntelDiamond CPUClass = C.uform_cpu_class_intel_diamond_k
	// CPUClassAWSG2 is Graviton2-class Arm: the bare NEON floor.
	CPUClassAWSG2 CPUClass = C.uform_cpu_class_aws_g2_k
	// CPUClassAppleM2 is Armv8.6 NEON with dot products and bf16.
	CPUClassAppleM2 CPUClass = C.uform_cpu_class_apple_m2_k
	// CPUClassAppleM4 is Apple M4-class Arm: the SME outer-product tiles.
	CPUClassAppleM4 CPUClass = C.uform_cpu_class_apple_m4_k
	// CPUClassAWSG5 is Graviton5-class Arm: Armv9.2.
	CPUClassAWSG5 CPUClass = C.uform_cpu_class_aws_g5_k
	// CPUClassNVIDIAVera is Vera-class Arm: FP8 dot products.
	CPUClassNVIDIAVera CPUClass = C.uform_cpu_class_nvidia_vera_k
	// CPUClassAlibabaC930 is Alibaba C930-class RISC-V: RVA23 vectors.
	CPUClassAlibabaC930 CPUClass = C.uform_cpu_class_alibaba_c930_k
	// CPUClassIBMPower10 is IBM POWER10-class Power: VSX vectors and MMA accumulators.
	CPUClassIBMPower10 CPUClass = C.uform_cpu_class_ibm_power10_k
	// CPUClassWASM32V128 is WebAssembly with fixed-width simd128.
	CPUClassWASM32V128 CPUClass = C.uform_cpu_class_wasm32_v128_k
	// CPUClassWASM64Extended is WebAssembly with relaxed SIMD, threads and 64-bit addressing.
	CPUClassWASM64Extended CPUClass = C.uform_cpu_class_wasm64_extended_k
	// CPUClassLoongson3A6000 is Loongson 3A6000-class LoongArch: LSX and 256-bit LASX vectors.
	CPUClassLoongson3A6000 CPUClass = C.uform_cpu_class_loongson_3a6000_k
)

// String renders the class as the library spells it.
func (class CPUClass) String() string {
	return C.GoString(C.uform_cpu_class_name(C.uform_cpu_class_t(class)))
}

// CPUClassFromName reads a CPU class back from the spelling [CPUClass.String] renders.
func CPUClassFromName(name string) (CPUClass, error) {
	var class C.uform_cpu_class_t
	err := named(C.uform_cpu_class_from_name(view(name), &class))
	return CPUClass(class), err
}

// GPUClass is a GPU family UForm ships tuned variants for, numbered as USearch numbers it; a load
// may cap its model at one and an executor its training, and the zero value sets no ceiling.
type GPUClass int32

const (
	// GPUClassUnknown sets no ceiling, so dispatch may pick any class every named device loads.
	GPUClassUnknown GPUClass = C.uform_gpu_class_unknown_k
	// GPUClassNVIDIAAmpere is Ampere-class NVIDIA, and every newer GPU whose driver compiles its PTX.
	GPUClassNVIDIAAmpere GPUClass = C.uform_gpu_class_nvidia_ampere_k
	// GPUClassNVIDIAAda is Ada-class NVIDIA: the fp8 conversions.
	GPUClassNVIDIAAda GPUClass = C.uform_gpu_class_nvidia_ada_k
	// GPUClassNVIDIAHopper is Hopper-class NVIDIA.
	GPUClassNVIDIAHopper GPUClass = C.uform_gpu_class_nvidia_hopper_k
	// GPUClassNVIDIABlackwell is Blackwell-class NVIDIA.
	GPUClassNVIDIABlackwell GPUClass = C.uform_gpu_class_nvidia_blackwell_k
	// GPUClassNVIDIABlackwellRTX is Consumer Blackwell NVIDIA.
	GPUClassNVIDIABlackwellRTX GPUClass = C.uform_gpu_class_nvidia_blackwellrtx_k
	// GPUClassNVIDIARubin is Rubin-class NVIDIA.
	GPUClassNVIDIARubin GPUClass = C.uform_gpu_class_nvidia_rubin_k
	// GPUClassAMDCDNA3 is CDNA3 AMD: gfx942.
	GPUClassAMDCDNA3 GPUClass = C.uform_gpu_class_amd_cdna3_k
	// GPUClassAMDCDNA4 is CDNA4 AMD: gfx950.
	GPUClassAMDCDNA4 GPUClass = C.uform_gpu_class_amd_cdna4_k
	// GPUClassAMDCDNA5 is CDNA5 AMD: gfx1250.
	GPUClassAMDCDNA5 GPUClass = C.uform_gpu_class_amd_cdna5_k
	// GPUClassAppleMetal7 is Apple7-family GPUs, and every Apple GPU without a class of its own.
	GPUClassAppleMetal7 GPUClass = C.uform_gpu_class_apple_metal7_k
	// GPUClassAppleMetal9 is Apple9-family GPUs.
	GPUClassAppleMetal9 GPUClass = C.uform_gpu_class_apple_metal9_k
	// GPUClassAppleMetal10 is Apple10-family GPUs.
	GPUClassAppleMetal10 GPUClass = C.uform_gpu_class_apple_metal10_k
)

// String renders the class as the library spells it.
func (class GPUClass) String() string {
	return C.GoString(C.uform_gpu_class_name(C.uform_gpu_class_t(class)))
}

// GPUClassFromName reads a GPU class back from the spelling [GPUClass.String] renders.
func GPUClassFromName(name string) (GPUClass, error) {
	var class C.uform_gpu_class_t
	err := named(C.uform_gpu_class_from_name(view(name), &class))
	return GPUClass(class), err
}

// GPUVendor is the runtime that drives a GPU.
type GPUVendor int32

const (
	// GPUVendorUnknown names no vendor.
	GPUVendorUnknown GPUVendor = C.uform_gpu_vendor_unknown_k
	// GPUVendorNVIDIA drives the device through the CUDA driver.
	GPUVendorNVIDIA GPUVendor = C.uform_gpu_vendor_nvidia_k
	// GPUVendorAMD drives the device through the HIP runtime.
	GPUVendorAMD GPUVendor = C.uform_gpu_vendor_amd_k
	// GPUVendorApple drives the device through Metal.
	GPUVendorApple GPUVendor = C.uform_gpu_vendor_apple_k
)

// String renders the vendor as the library spells it.
func (vendor GPUVendor) String() string {
	return C.GoString(C.uform_gpu_vendor_name(C.uform_gpu_vendor_t(vendor)))
}

// GPUDevice is one GPU, which every VRAM call names by its position in what GPUDevices fills.
//
// Mirrors uform_gpu_device_t field for field, so the library writes it in place.
type GPUDevice struct {
	// Vendor is the runtime that drives the device.
	Vendor GPUVendor
	// VendorOrdinal is the device's ordinal in its vendor's runtime.
	VendorOrdinal uint32
	// GPUClass is the newest class whose code runs on it, or GPUClassUnknown where none does.
	GPUClass GPUClass
	// ComputeUnits counts streaming multiprocessors or compute units.
	ComputeUnits uint32
	// MemoryBytes is the device memory.
	MemoryBytes uint64
	name        [64]byte
}

// Name reports the vendor's own name for the device.
func (device GPUDevice) Name() string {
	length := 0
	for length < len(device.name) && device.name[length] != 0 {
		length++
	}
	return string(device.name[:length])
}

// Every struct the library writes in place matches its C twin byte for byte.
var (
	_ = [1]byte{}[unsafe.Sizeof(GPUDevice{})-C.sizeof_uform_gpu_device_t]
)

// GPUDevices fills devices with the GPUs this process can drive, NVIDIA first, then AMD, then
// Apple, and reports how many there are, which may exceed len(devices). Filling in the list opens
// every GPU in it, while naming one, such as "cuda:1", in DeviceFromName and making an executor for
// it opens that one alone.
func GPUDevices(devices []GPUDevice) (uint, error) {
	var call callWithResult[uint]
	arguments := open[C.uform_gpu_devices_t](&call)
	*arguments = C.uform_gpu_devices_t{
		outcome:          call.outcome(),
		devices:          (*C.uform_gpu_device_t)(call.pinSlice(unsafe.Pointer(unsafe.SliceData(devices)), len(devices))),
		devices_capacity: C.size_t(len(devices)),
		devices_count:    (*C.size_t)(unsafe.Pointer(call.result)),
	}
	C.uform_gpu_devices(arguments)
	return block(&call, nil)
}

// DeviceFromName reads a GPU's position in what GPUDevices fills from its vendor's name for it:
// "cuda:N", "rocm:N" or "metal:N", where N is its ordinal in that vendor's runtime. Any other
// spelling fails with StatusInvalidArgument, and a device this process cannot drive with
// StatusDevice.
func DeviceFromName(name string) (int32, error) {
	var device C.int32_t
	status := C.uform_device_from_name(view(name), &device)
	if status != C.uform_status_success_k {
		return -1, fail(Status(status), "the name spells no GPU this process drives")
	}
	return int32(device), nil
}

// Mood is what an executor's threads do between a drain and its next call.
type Mood int32

const (
	// MoodParked sleeps in the kernel until the next call, freeing the cores.
	MoodParked Mood = C.uform_mood_parked_k
	// MoodSpinning keeps polling, trading the cores for the lowest wake-up latency.
	MoodSpinning Mood = C.uform_mood_spinning_k
)

// String renders the mood as the library spells it.
func (mood Mood) String() string {
	return C.GoString(C.uform_mood_name(C.uform_mood_t(mood)))
}

// MoodFromName reads a mood back from the spelling [Mood.String] renders.
func MoodFromName(name string) (Mood, error) {
	var mood C.uform_mood_t
	err := named(C.uform_mood_from_name(view(name), &mood))
	return Mood(mood), err
}

// Executor owns the host threads or device streams a call runs on, the activation scratch, and the
// pinned buffers staging passes through, apart from any model.
//
// One executor serves any number of models of its residency, while a model owns only its weights,
// which is what lets one pool serve several models and keeps the cost of spawning visible at the
// line that spawns it. Its kind is fixed by the constructor that produced it.
//
// A nil *Executor is the null executor: it owns nothing, and every call handed it runs on the
// calling goroutine. One call holds an executor at a time; a second call finding it held finishes
// StatusContended, and nothing queues.
type Executor struct {
	handle C.uform_executor_t
	// A Go pointer keeps it out of the runtime's batched tiny objects, whose finalizers may never run.
	_ *byte
}

// ExecutorForRAMConfig is how ExecutorForRAM places and limits its threads; nil derives every
// field.
//
// Mirrors uform_executor_for_ram_t.
type ExecutorForRAMConfig struct {
	// MemoryDomains are the NUMA nodes to run near: the threads spawn near the one named, or
	// interleaved across the machine for none or several. Models name their own when they load.
	MemoryDomains []int32
	// CPUClassCeiling is the newest class the threads wait as, which caps no model loaded on them;
	// zero sets no ceiling.
	CPUClassCeiling CPUClass
	// Threads is how many threads to spawn; zero takes seven eighths of the cores the domains carry.
	Threads uint
	// ScratchLimit is the scratch bytes each thread may hold, past which a call fails with
	// StatusOutOfMemory; zero lets scratch grow to the largest batch.
	ScratchLimit uint64
}

// executorOf wraps the handle an executor factory wrote.
func executorOf(handle C.uform_executor_t, err error) (*Executor, error) {
	if err != nil {
		return nil, err
	}
	executor := &Executor{handle: handle}
	runtime.SetFinalizer(executor, (*Executor).free)
	return executor, nil
}

// ExecutorForRAM spawns host threads for RAM-resident models.
//
// Calls uform_executor_for_ram.
func ExecutorForRAM(config *ExecutorForRAMConfig) (*Executor, error) {
	options := configOf(config)
	var call callWithResult[C.uform_executor_t]
	arguments := open[C.uform_executor_for_ram_t](&call)
	*arguments = C.uform_executor_for_ram_t{
		executor:          call.result,
		outcome:           call.outcome(),
		ram:               call.ram(options.MemoryDomains),
		cpu_class_ceiling: C.uform_cpu_class_t(options.CPUClassCeiling),
		threads:           C.size_t(options.Threads),
		scratch_limit:     C.size_t(options.ScratchLimit),
	}
	C.uform_executor_for_ram(arguments)
	return executorOf(block(&call, nil))
}

// ExecutorForVRAMConfig is which devices ExecutorForVRAM drives, and how it places the host threads
// decoding beside them; nil derives every field.
//
// Mirrors uform_executor_for_vram_t.
type ExecutorForVRAMConfig struct {
	// Devices are positions in what GPUDevices lists; empty drives every listed device of the first
	// vendor with a known class.
	Devices []int32
	// GPUClassCeiling is the newest class training runs as, refusing devices that load none under
	// it; it caps no model loaded on them, and zero sets no ceiling.
	GPUClassCeiling GPUClass
	// Streams holds one stream per device in Devices order, a CUDA or HIP stream or a Metal command
	// queue, or is empty to open new ones. The stream stays yours: the executor waits for it when it
	// closes, and you destroy it after.
	Streams []unsafe.Pointer
	// MemoryDomains names the NUMA node the host decoders run near; empty derives it.
	MemoryDomains []int32
	// CPUClassCeiling is the newest class the host decoders wait as; zero sets no ceiling.
	CPUClassCeiling CPUClass
	// Threads is how many threads decode on the host, the caller included; zero takes the default.
	Threads uint
	// ScratchLimit is the scratch bytes each device may hold; zero lets scratch grow as batches ask.
	ScratchLimit uint64
}

// ExecutorForVRAM opens one submission stream on every named device, or adopts the caller's, all
// driven by the one host thread that calls the verbs, beside host threads for the decoding the
// devices leave to the host.
//
// Calls uform_executor_for_vram.
func ExecutorForVRAM(config *ExecutorForVRAMConfig) (*Executor, error) {
	options := configOf(config)
	// The library reads one stream per device from any non-nil pointer, so only this side sees a
	// short list.
	if len(options.Streams) != 0 && len(options.Streams) != len(options.Devices) {
		return nil, fail(StatusShapeMismatch, "pass no streams or one per device")
	}
	var call callWithResult[C.uform_executor_t]
	arguments := open[C.uform_executor_for_vram_t](&call)
	*arguments = C.uform_executor_for_vram_t{
		executor:          call.result,
		outcome:           call.outcome(),
		vram:              call.vram(options.Devices),
		gpu_class_ceiling: C.uform_gpu_class_t(options.GPUClassCeiling),
		streams:           (*unsafe.Pointer)(call.pinSlice(unsafe.Pointer(unsafe.SliceData(options.Streams)), len(options.Streams))),
		ram:               call.ram(options.MemoryDomains),
		cpu_class_ceiling: C.uform_cpu_class_t(options.CPUClassCeiling),
		threads:           C.size_t(options.Threads),
		scratch_limit:     C.size_t(options.ScratchLimit),
	}
	C.uform_executor_for_vram(arguments)
	return executorOf(block(&call, nil))
}

// Residency reports where the executor's calls compute: ResidencyVRAM when it drives GPUs, else
// ResidencyRAM, as for a nil executor; it also answers once the executor is closed.
//
// Calls uform_executor_residency.
func (executor *Executor) Residency() Residency {
	if executor == nil {
		return ResidencyRAM
	}
	defer runtime.KeepAlive(executor)
	return Residency(C.uform_executor_residency(executor.handle))
}

// Drain waits until no call holds this executor, then adopts mood until the next call; it only
// waits and never runs a call itself. A failure is the executor's own, such as a lost device,
// never one of a drained call.
func (executor *Executor) Drain(mood Mood) error {
	var call callWithResult[struct{}]
	handle, err := executor.lower(&call.kept)
	if err != nil {
		return err
	}
	arguments := open[C.uform_executor_drain_t](&call)
	*arguments = C.uform_executor_drain_t{executor: handle, outcome: call.outcome(), mood: C.uform_mood_t(mood)}
	C.uform_executor_drain(arguments)
	_, err = block(&call, nil)
	return err
}

// free frees what Close left; the finalizer calls it after those of the arenas, meshes and
// trainers holding the executor.
func (executor *Executor) free() {
	C.uform_executor_free(executor.handle)
}

// endregion: Executors

// region: Arenas

// Residency is where an arena's outputs live, or where an executor's calls compute.
type Residency int32

const (
	// ResidencyRAM is host pages, which Go code reads directly, page-locked on a GPU executor. For
	// an Apple GPU they are storage it shares with the host, with no copy.
	ResidencyRAM Residency = C.uform_residency_ram_k
	// ResidencyVRAM is one GPU's memory, which Go code reads only on an Apple GPU.
	ResidencyVRAM Residency = C.uform_residency_vram_k
)

// String renders the residency as the library spells it, "ram" or "vram".
func (residency Residency) String() string {
	return C.GoString(C.uform_residency_name(C.uform_residency_t(residency)))
}

// Arena is memory the library writes every output whose length scales with a call into, pooled
// embeddings, per-token states and their offsets alike, reused so a steady loop allocates once.
//
// Every call given an arena rewinds and refills it, so the views of its previous call and every
// slice they handed out end there, as they do once it is closed; to keep one call's views past
// the next, give that call another arena. An arena serves one call at a time, and a second
// overlapping it fails with StatusContended. Deferred verbs hold it as blocking ones do, since
// Close waits for every deferred call naming it. A verb given an arena in CUDA or ROCm device
// memory fails with StatusDevice before it runs, since no Go code may read its views.
type Arena struct {
	handle C.uform_arena_t
	// executor is the one that made the arena, held past Close, as the arena's free still uses it.
	executor *Executor
}

// NewArena makes an empty arena in residency, decided once; a nil executor makes host pages for
// calls on the calling goroutine. On a GPU executor ResidencyRAM is page-locked host pages, which
// each call copies its outputs into before it is final, and ResidencyVRAM is the GPU's own memory.
// Any other executor makes host pages and fails ResidencyVRAM with StatusDevice. Nothing is
// allocated until a call writes into it. The arena holds the executor that made it, which is freed
// only after the arena, whatever order they close in; one made with a nil executor lives until it
// is closed. An arena of a GPU executor serves only its calls.
func NewArena(executor *Executor, residency Residency) (*Arena, error) {
	var call callWithResult[C.uform_arena_t]
	handle, err := executor.lower(&call.kept)
	if err != nil {
		return nil, err
	}
	arguments := open[C.uform_arena_init_t](&call)
	*arguments = C.uform_arena_init_t{
		arena:     call.result,
		executor:  handle,
		residency: C.uform_residency_t(residency),
		outcome:   call.outcome(),
	}
	C.uform_arena_init(arguments)
	arena, err := block(&call, nil)
	if err != nil {
		return nil, err
	}
	made := &Arena{handle: arena, executor: executor}
	runtime.SetFinalizer(made, (*Arena).free)
	return made, nil
}

// Residency reports the residency the arena was made with, or zero for a nil arena.
func (arena *Arena) Residency() Residency {
	if arena == nil {
		return 0
	}
	defer runtime.KeepAlive(arena)
	return Residency(C.uform_arena_residency(arena.handle))
}

// host refuses outputs in memory Go code may not read with StatusDevice.
func (arena *Arena) host() error {
	defer runtime.KeepAlive(arena)
	var deviceType C.int32_t
	var deviceID C.int64_t
	C.uform_arena_device(arena.handle, &deviceType, &deviceID)
	if deviceType == C.ARROW_DEVICE_CUDA || deviceType == C.ARROW_DEVICE_ROCM {
		return fail(StatusDevice, "the outputs are memory the host may not read")
	}
	return nil
}

// serving is lower for a call on executor, refusing outputs in memory Go code may not read, and a
// GPU executor's arena given to any other or any other's given to it, which C leaves undefined.
func (arena *Arena) serving(executor C.uform_executor_t) (C.uform_arena_t, error) {
	defer runtime.KeepAlive(arena)
	handle, err := arena.lower()
	if err != nil || arena == nil {
		return handle, err
	}
	var madeOn C.uform_executor_t
	if arena.executor != nil {
		madeOn = arena.executor.handle
	}
	if madeOn == executor || (C.uform_executor_residency(madeOn) != C.uform_residency_vram_k &&
		C.uform_executor_residency(executor) != C.uform_residency_vram_k) {
		return handle, arena.host()
	}
	switch Status(C.uform_go_hold_outputs(handle)) {
	case StatusUninitialized:
		return nil, fail(StatusUninitialized, "the arena is closed")
	case StatusSuccess:
		C.uform_arena_release_outputs(handle)
	}
	return nil, fail(StatusDevice, "the arena serves another executor's calls")
}

// free frees what Close left; the finalizer calls it before the one of the arena's executor.
func (arena *Arena) free() {
	C.uform_arena_free(arena.handle)
}

// arenaWrite is the arena a result reads, and the generation the call that wrote it brought the
// arena to.
type arenaWrite struct {
	arena      *Arena
	generation uint64
}

// stamp names the arena a call about to take it writes into, at the generation the call brings it
// to. The call pins the arena with its other pointers, since its frame holds the result.
func (call *call) stamp(arena *Arena, handle C.uform_arena_t) arenaWrite {
	if arena != nil {
		call.pinner.Pin(arena)
	}
	return arenaWrite{arena: arena, generation: uint64(C.uform_arena_generation(handle)) + 1}
}

// hold keeps every call off the arena until release, after refusing a closed arena and with
// [StatusContended] a result a later call overwrote or a call holds the arena for.
func (write arenaWrite) hold() error {
	defer runtime.KeepAlive(write.arena)
	handle, err := write.arena.lower()
	if err != nil {
		return err
	}
	if status := Status(C.uform_go_hold_outputs(handle)); status != StatusSuccess {
		return fail(status, "a call holds the arena or it was closed")
	}
	if uint64(C.uform_arena_generation(handle)) != write.generation {
		C.uform_arena_release_outputs(handle)
		return fail(StatusContended, "a later call took the arena since this result was written")
	}
	return nil
}

// release ends what hold took.
func (write arenaWrite) release() {
	C.uform_arena_release_outputs(write.arena.handle)
	runtime.KeepAlive(write.arena)
}

// endregion: Arenas

// slots is what the library reads and writes for every verb: the outcome, and the handle its
// progress handler reaches Go through.
type slots struct {
	outcome  C.uform_outcome_t
	progress cgo.Handle
}

// deleteHandles ends the handle its progress handler reached Go through, once the call is final.
func (slots *slots) deleteHandles() {
	if slots.progress != 0 {
		slots.progress.Delete()
		slots.progress = 0
	}
}

// region: Frames

// frame is one call's slots, argument structure and result in a single pinned allocation, whose
// only Go pointers are those the arguments hold, every one of them pinned until the call settles.
type frame[Arguments, Result any] struct {
	slots
	arguments Arguments
	result    Result
}

// call is one verb crossing into the library: the pins that keep every Go pointer its argument
// structure carries in place until the call is final, and the slots it reports through. cgo lets C
// keep a Go pointer only while it is pinned, and pinning is also what keeps every pointee on the
// heap, which the noescape promises rely on.
type call struct {
	pinner runtime.Pinner
	slots  *slots
	// arguments is the frame's argument structure, cleared once the call is final, so a settled
	// frame holds no Go pointer and its outcome may still cross to C unpinned.
	arguments []byte
	kept      kept
}

// kept is what a call names and keeps reachable until it settles, so no finalizer frees a handle
// under it: the receiver's handle field, pointing into its object, and the executor.
type kept struct {
	handle   unsafe.Pointer
	executor *Executor
}

// callWithResult is a call and the slot its result lands in, which the library writes in place.
type callWithResult[Result any] struct {
	call
	result *Result
	// answer is the result once settled, kept outside the frame so a settled frame holds no Go
	// pointer.
	answer Result
}

// settle settles the call, then moves its result out of the frame, where a Go pointer would
// outlive the pin that covers it.
func (request *callWithResult[Result]) settle() error {
	err := request.call.settle()
	if request.result != nil {
		request.answer = *request.result
		var none Result
		*request.result = none
		request.result = nil
	}
	return err
}

// open pins a fresh frame and hands back its argument structure, which a verb fills and passes to
// C; verbs refuse before opening, so a refusal pins and allocates nothing. The arguments live in
// the frame because cgo moves to the heap whatever a C function that may call back into Go reaches.
func open[Arguments, Result any](opened *callWithResult[Result]) *Arguments {
	frame := new(frame[Arguments, Result])
	opened.pinner.Pin(frame)
	opened.slots, opened.result = &frame.slots, &frame.result
	opened.arguments = unsafe.Slice((*byte)(unsafe.Pointer(&frame.arguments)), unsafe.Sizeof(frame.arguments))
	return &frame.arguments
}

// outcome is where the library reports the call's status.
func (call *call) outcome() *C.uform_outcome_t { return &call.slots.outcome }

// status reads the outcome word without waiting.
func (call *call) status() Status {
	return Status(C.uform_outcome_status(call.outcome()))
}

// settle waits until the call is final, releases everything it pinned, and reports its failure, the
// same every time it is asked.
func (call *call) settle() error {
	if call.status() == StatusDeferred {
		C.uform_outcome_wait(call.outcome())
	}
	call.slots.deleteHandles()
	clear(call.arguments)
	call.pinner.Unpin()
	call.kept = kept{}
	return check(call.slots.outcome)
}

// block settles the call a verb opened and hands back its result, or the verb's refusal.
func block[Result any](call *callWithResult[Result], refusal error) (Result, error) {
	var none Result
	if refusal != nil {
		return none, refusal
	}
	if err := call.settle(); err != nil {
		return none, err
	}
	return call.answer, nil
}

// endregion: Frames

// region: Calls

// configOf reads a nil config as the zero one, by value, so generic verbs allocate nothing for it.
func configOf[Config any](config *Config) Config {
	var options Config
	if config != nil {
		options = *config
	}
	return options
}

// pin keeps a Go object in place until the call is final and hands back its address. It takes no
// type parameter, since a generic call inlined into a generic verb reaches its callee through a
// dictionary, and escape analysis then moves the verb's call to the heap.
func (call *call) pin(pointer unsafe.Pointer) unsafe.Pointer {
	call.pinner.Pin(pointer)
	return pointer
}

// pinSlice pins the backing array of a slice of length elements at data until the call is final,
// and answers nil for an empty slice.
func (call *call) pinSlice(data unsafe.Pointer, length int) unsafe.Pointer {
	if length == 0 {
		return nil
	}
	return call.pin(data)
}

// view passes a string to a call that only reads it before returning.
func view(text string) C.uform_bytes_view_t {
	view := C.uform_bytes_view_t{data: (*C.uform_byte_t)(unsafe.Pointer(unsafe.StringData(text)))}
	// cgo names the length's typedef apart from size_t, though the two are as wide.
	*(*C.size_t)(unsafe.Pointer(&view.length)) = C.size_t(len(text))
	return view
}

// Deferred is a submitted call, which holds its outcome and inputs until it is final, owned by the
// one goroutine that polls or waits on it, so no two may call its methods at once. Status polls
// without blocking, Wait blocks until the call is final and hands back its result, and Close waits
// the same way and drops it. A Deferred dropped without Wait or Close is released by the collector
// once the call is final, never blocking on it: until then every later collection checks it again.
type Deferred[Result any] struct {
	call    callWithResult[Result]
	cleanup runtime.Cleanup
}

// submitted hands the call a verb opened to its caller, who waits on it or closes it, or drops it
// to the collector; a verb's refusal comes back instead, with nothing submitted.
func submitted[Result any](deferred *Deferred[Result], refusal error) (*Deferred[Result], error) {
	if refusal != nil {
		return nil, refusal
	}
	deferred.cleanup = runtime.AddCleanup(deferred, release, deferred.call.call)
	return deferred, nil
}

// release settles a dropped call once it is final, and otherwise arms itself again for the next
// collection, since the collector's goroutine must not block.
func release(call call) {
	if call.status() == StatusDeferred {
		runtime.AddCleanup(&call, release, call)
		return
	}
	_ = call.settle()
}

// Status reports StatusDeferred until the call is final, then its final status, without blocking.
func (deferred *Deferred[Result]) Status() Status {
	status := deferred.call.status()
	runtime.KeepAlive(deferred)
	return status
}

// endregion: Calls

// region: Waits

// Wait blocks until the call is final, releases its pins, then hands back its result, the same
// every time it is asked.
func (deferred *Deferred[Result]) Wait() (Result, error) {
	deferred.cleanup.Stop()
	return block(&deferred.call, nil)
}

// Close blocks until the call is final, releases its pins, and reports the call's failure. It is
// idempotent, safe on nil and after Wait.
func (deferred *Deferred[Result]) Close() error {
	if deferred == nil || deferred.call.slots == nil {
		return nil
	}
	deferred.cleanup.Stop()
	return deferred.call.settle()
}

// endregion: Waits

// region: Receivers

// receiver is a handle's field, so a Close is seen, and the executor its verbs run on.
type receiver[Handle comparable] struct {
	handle   *Handle
	executor *Executor
}

// lower reports the handles a verb hands across, refusing a closed handle before C dereferences it,
// and has the call keep them until it settles.
func (receiver receiver[Handle]) lower(kept *kept) (Handle, C.uform_executor_t, error) {
	var none Handle
	if receiver.handle == nil || *receiver.handle == none {
		return none, nil, fail(StatusUninitialized, "the handle is closed or was never initialized")
	}
	kept.handle = unsafe.Pointer(receiver.handle)
	executor, err := receiver.executor.lower(kept)
	return *receiver.handle, executor, err
}

// lower reports the handle a verb hands across: nil for the null executor, and a refusal for one
// never spawned rather than a silent fall back to the calling goroutine, while the library refuses
// a closed one. The call keeps the executor until it settles.
func (executor *Executor) lower(kept *kept) (C.uform_executor_t, error) {
	if executor == nil {
		return nil, nil
	}
	if executor.handle == nil {
		return nil, fail(StatusUninitialized, "the executor was never spawned")
	}
	kept.executor = executor
	return executor.handle, nil
}

// Close closes the executor, so every later call naming it fails with StatusUninitialized, waits
// out the call holding it, and releases all it holds at once, while the arenas made with it keep
// their outputs. It fails with StatusDevice, the executor closed all the same, when a device could
// not finish its work, as the memory that device may still write stays allocated. Closing again
// does nothing; the finalizer frees the shell. Calls uform_executor_close.
// Never call it from a callback of the call it holds: the thread serving that call gets
// StatusContended and keeps the executor open, and any other waits forever.
func (executor *Executor) Close() error {
	if executor == nil {
		return nil
	}
	defer runtime.KeepAlive(executor)
	var call callWithResult[struct{}]
	arguments := open[C.uform_executor_close_t](&call)
	*arguments = C.uform_executor_close_t{executor: executor.handle, outcome: call.outcome()}
	C.uform_executor_close(arguments)
	return call.settle()
}

// lower reports the handle a verb hands across: nil for a nil arena, which the call refuses as it
// does a closed one.
func (arena *Arena) lower() (C.uform_arena_t, error) {
	if arena == nil {
		return nil, nil
	}
	if arena.handle == nil {
		return nil, fail(StatusUninitialized, "the arena was never made")
	}
	return arena.handle, nil
}

// Close closes the arena, so every later call naming it fails with StatusUninitialized, waits out
// the calls naming it, and frees its memory, which invalidates every view over it. While its
// outputs are held, as another goroutine reading them does, it fails with StatusContended and
// leaves the arena usable. It fails with StatusDevice, the arena closed all the same, when some of
// its memory could not be freed; closing again does nothing. The finalizer frees the shell, which
// keeps the executor that made it reachable until then. Never call it from a callback of a call
// naming the arena. Calls uform_arena_close.
func (arena *Arena) Close() error {
	if arena == nil {
		return nil
	}
	defer runtime.KeepAlive(arena)
	var call callWithResult[struct{}]
	arguments := open[C.uform_arena_close_t](&call)
	*arguments = C.uform_arena_close_t{arena: arena.handle, outcome: call.outcome()}
	C.uform_arena_close(arguments)
	return call.settle()
}

// endregion: Receivers

// region: Lowering

// lowerInto is lower for a verb writing into arena, refusing one its executor cannot fill too.
func (receiver receiver[Handle]) lowerInto(kept *kept, arena *Arena) (Handle, C.uform_executor_t, C.uform_arena_t, error) {
	handle, executor, err := receiver.lower(kept)
	if err != nil {
		return handle, executor, nil, err
	}
	defer runtime.KeepAlive(receiver.executor)
	outputs, err := arena.serving(executor)
	return handle, executor, outputs, err
}

// optional pins a caller's report until the call is final, and passes a nil one as nil.
func (call *call) optional(report unsafe.Pointer) unsafe.Pointer {
	if report == nil {
		return nil
	}
	return call.pin(report)
}

// ints pins a slice of IDs until the call is final.
func (call *call) ints(values []int32) (*C.int32_t, C.size_t) {
	return (*C.int32_t)(call.pinSlice(unsafe.Pointer(unsafe.SliceData(values)), len(values))), C.size_t(len(values))
}

// ram pins the memory domains of a RAM placement or executor.
func (call *call) ram(memoryDomains []int32) C.uform_ram_options_t {
	domains, count := call.ints(memoryDomains)
	return C.uform_ram_options_t{memory_domains: domains, memory_domains_count: count}
}

// vram pins the devices of a VRAM placement or executor.
func (call *call) vram(devices []int32) C.uform_vram_options_t {
	ordinals, count := call.ints(devices)
	return C.uform_vram_options_t{devices: ordinals, devices_count: count}
}

// bytes pins a byte slice as the view the C interface reads, with no terminator and no copy.
func (call *call) bytes(bytes []byte) C.uform_bytes_view_t {
	return C.uform_bytes_view_t{
		data:   (*C.uform_byte_t)(call.pinSlice(unsafe.Pointer(unsafe.SliceData(bytes)), len(bytes))),
		length: C.size_t(len(bytes)),
	}
}

// text views a Go string as the pointer-and-length pair every path argument takes. The string is
// never terminated, by contract, so nothing is copied and nothing is freed.
func (call *call) text(text string) C.uform_bytes_view_t {
	if len(text) == 0 {
		return C.uform_bytes_view_t{}
	}
	return C.uform_bytes_view_t{
		data:   (*C.uform_byte_t)(call.pin(unsafe.Pointer(unsafe.StringData(text)))),
		length: C.size_t(len(text)),
	}
}

// uint32s pins a slice of per-item counts or tags as the C array a verb reads.
func (call *call) uint32s(values []uint32) *C.uint32_t {
	return (*C.uint32_t)(call.pinSlice(unsafe.Pointer(unsafe.SliceData(values)), len(values)))
}

// endregion: Lowering

// region: Introspection

// Version reports the version of the linked library.
func Version() string { return C.GoString(C.uform_version_name()) }

// readNames returns the list that read writes, in a buffer grown until it fits.
func readNames(read func(names *C.char, capacity C.size_t) C.size_t) string {
	for names := make([]byte, 64); ; names = make([]byte, 2*len(names)) {
		length := int(read((*C.char)(unsafe.Pointer(&names[0])), C.size_t(len(names))))
		if length+1 < len(names) {
			return string(names[:length])
		}
	}
}

// CapabilitiesCompiled lists the hardware capabilities the linked binary was compiled with,
// comma separated.
func CapabilitiesCompiled() string {
	return readNames(func(names *C.char, capacity C.size_t) C.size_t {
		return C.uform_capabilities_compiled(names, capacity)
	})
}

// EncoderDTypesCompiled is the mask of block-product dtypes the linked encoder compiles, bit n
// standing for the DType valued n.
func EncoderDTypesCompiled() uint64 { return uint64(C.uform_encoder_dtypes_compiled()) }

// TrainingCompiled reports whether the linked library was built with training.
func TrainingCompiled() bool { return C.uform_training_compiled() != 0 }

// CapabilitiesAvailable lists the hardware capabilities the current machine offers at
// runtime, comma separated.
func CapabilitiesAvailable() string {
	return readNames(func(names *C.char, capacity C.size_t) C.size_t {
		return C.uform_capabilities_available(names, capacity)
	})
}

// endregion: Introspection
