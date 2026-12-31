// The model lifecycle: loading an encoder into RAM or VRAM, and its receivers.
//
// File: golang/model.go
// Author: Ash Vardanian
// Date: November 18, 2026

package uform

import (
	"runtime"
	"unsafe"
)

/*
// The loads report through a progress handler, so they claim only that they retain no pointer.
#cgo noescape uform_model_load_ram
#cgo noescape uform_model_load_ram_buffer
#cgo noescape uform_model_load_vram
#cgo noescape uform_model_load_vram_buffer
#cgo noescape uform_model_describe
#cgo nocallback uform_model_describe
#cgo noescape uform_model_close
#cgo nocallback uform_model_close

#include "uform/model.h"
*/
import "C"

// region: Configs

// ModelDescription is what a loaded model reports about itself.
//
// Mirrors uform_model_description_t field for field, so the library writes it in place.
type ModelDescription struct {
	// Dimensions is the scalars per embedding row; Matryoshka prefixes of it are embeddings too.
	Dimensions uint
	// Context is the tokens one item may span before it is truncated: bytes of text, patches of an
	// image, tubes of a clip, frames of a recording.
	Context uint
	// Quantization is the dtype the transformer blocks run in.
	Quantization DType
	// MemoryUsage is the bytes the model holds; activations are the executor's.
	MemoryUsage uint
	// CPUClass is the class a RAM model's tower was packed for, CPUClassUnknown for a VRAM model.
	CPUClass CPUClass
	// GPUClass is the class every replica of a VRAM model runs as, GPUClassUnknown for a RAM model.
	GPUClass GPUClass
	// TokenWidth is the scalars per token vector, zero when the checkpoint carries no token head.
	TokenWidth uint
	// ChoiceTemperatureGroups counts the question types the choice temperatures were calibrated
	// over: zero without the byte decoder, one when uncalibrated.
	ChoiceTemperatureGroups uint
}

// ModelLoadRAMConfig is how ModelLoadRAM and ModelLoadRAMBuffer copy a checkpoint into host
// memory; nil derives every field.
//
// Mirrors uform_model_load_ram_t and uform_model_load_ram_buffer_t beside their path or buffer.
type ModelLoadRAMConfig struct {
	// Executor is the one the load runs on; nil loads on the calling goroutine.
	Executor *Executor
	// MemoryDomains are the NUMA nodes to place a replica of the block weights on apiece; empty
	// places a single one where the load allocates.
	MemoryDomains []int32
	// CPUClassCeiling is the newest class to pack and dispatch as; zero sets no ceiling.
	CPUClassCeiling CPUClass
	// Quantization is the dtype the transformer blocks run in: DTypeBF16 as the checkpoint
	// stores it, or DTypeE4M3 quantized at load; zero keeps DTypeBF16.
	Quantization DType
	// Progress hears once of the one model placed and may stop the load, which then creates none.
	Progress ProgressCallback
	// ProgressSteps is the reports the load makes at most; zero derives ten.
	ProgressSteps uint
}

// ModelLoadVRAMConfig is how ModelLoadVRAM and ModelLoadVRAMBuffer copy a checkpoint onto GPUs;
// nil derives every field.
//
// Mirrors uform_model_load_vram_t and uform_model_load_vram_buffer_t beside their path or buffer
// and their devices.
type ModelLoadVRAMConfig struct {
	// Executor is the one the upload runs on, one stream per device; nil uploads on
	// each device's null legacy stream.
	Executor *Executor
	// GPUClassCeiling is the newest class every device dispatches as; zero sets no ceiling.
	GPUClassCeiling GPUClass
	// Quantization is the dtype the transformer blocks run in, as for ModelLoadRAMConfig.
	Quantization DType
	// Progress hears the GPUs loaded and may stop the load, which then creates no model.
	Progress ProgressCallback
	// ProgressSteps is the reports the load makes at most; zero derives ten.
	ProgressSteps uint
}

// Every struct the library writes in place matches its C twin byte for byte.
var _ = [1]byte{}[unsafe.Sizeof(ModelDescription{})-C.sizeof_uform_model_description_t]

// blocks is the dtype a load runs its blocks in: the one asked for, or the checkpoint's own.
func blocks(quantization DType) C.uform_dtype_t {
	if quantization == DTypeUnknown {
		return C.uform_dtype_bf16_k
	}
	return C.uform_dtype_t(quantization)
}

// endregion: Configs

// region: Model

// Model is a loaded encoder: its weights, their packed copies, and on a GPU the session its
// attention runs on, shared by every executor of its residency. Its embedded ModelOn runs every
// verb on the calling goroutine.
//
// Mirrors uform_model_t; Close calls uform_model_close, and the collector's finalizer calls
// uform_model_free.
type Model struct {
	ModelOn
	held *modelHandle
}

// modelHandle holds the handle every receiver of a Model points at, apart from the Model, whose
// receiver pointing back into it would keep a finalizer on it from ever running.
type modelHandle struct {
	handle C.uform_model_t
	// A Go pointer keeps it out of the runtime's batched tiny objects, whose finalizers may never run.
	_ *byte
}

// modelOf wraps the handle a load wrote.
func modelOf(handle C.uform_model_t, err error) (*Model, error) {
	if err != nil {
		return nil, err
	}
	held := &modelHandle{handle: handle}
	runtime.SetFinalizer(held, func(held *modelHandle) { C.uform_model_free(held.handle) })
	return &Model{ModelOn{modelReceiver{receiver[C.uform_model_t]{handle: &held.handle}}}, held}, nil
}

// ModelLoadRAM copies a safetensors checkpoint file into host memory and packs it for the CPU.
// The checkpoint carries the model's geometry.
//
// Calls uform_model_load_ram, blocking.
func ModelLoadRAM(path string, config *ModelLoadRAMConfig) (*Model, error) {
	options := configOf(config)
	var call callWithResult[C.uform_model_t]
	executor, err := options.Executor.lower(&call.kept)
	if err != nil {
		return nil, err
	}
	arguments := open[C.uform_model_load_ram_t](&call)
	*arguments = C.uform_model_load_ram_t{
		model:             call.result,
		executor:          executor,
		outcome:           call.outcome(),
		path:              call.text(path),
		ram:               call.ram(options.MemoryDomains),
		cpu_class_ceiling: C.uform_cpu_class_t(options.CPUClassCeiling),
		quantization:      blocks(options.Quantization),
		progress:          call.progress(options.Progress, options.ProgressSteps),
	}
	C.uform_model_load_ram(arguments)
	return modelOf(block(&call, nil))
}

// ModelLoadRAMBuffer copies a checkpoint held in memory into host memory and packs it for the CPU;
// nothing of buffer is kept.
//
// Calls uform_model_load_ram_buffer, blocking.
func ModelLoadRAMBuffer(buffer []byte, config *ModelLoadRAMConfig) (*Model, error) {
	options := configOf(config)
	var call callWithResult[C.uform_model_t]
	executor, err := options.Executor.lower(&call.kept)
	if err != nil {
		return nil, err
	}
	arguments := open[C.uform_model_load_ram_buffer_t](&call)
	*arguments = C.uform_model_load_ram_buffer_t{
		model:             call.result,
		executor:          executor,
		outcome:           call.outcome(),
		buffer:            call.bytes(buffer),
		ram:               call.ram(options.MemoryDomains),
		cpu_class_ceiling: C.uform_cpu_class_t(options.CPUClassCeiling),
		quantization:      blocks(options.Quantization),
		progress:          call.progress(options.Progress, options.ProgressSteps),
	}
	C.uform_model_load_ram_buffer(arguments)
	return modelOf(block(&call, nil))
}

// ModelLoadVRAM copies a checkpoint file onto the GPUs at devices, their positions in what
// GPUDevices lists, and packs it there, replicated on each, since a model is small next to the
// activations it serves. Naming none fails with StatusInvalidArgument.
//
// Calls uform_model_load_vram, blocking.
func ModelLoadVRAM(path string, devices []int32, config *ModelLoadVRAMConfig) (*Model, error) {
	options := configOf(config)
	var call callWithResult[C.uform_model_t]
	executor, err := options.Executor.lower(&call.kept)
	if err != nil {
		return nil, err
	}
	arguments := open[C.uform_model_load_vram_t](&call)
	*arguments = C.uform_model_load_vram_t{
		model:             call.result,
		executor:          executor,
		outcome:           call.outcome(),
		path:              call.text(path),
		vram:              call.vram(devices),
		gpu_class_ceiling: C.uform_gpu_class_t(options.GPUClassCeiling),
		quantization:      blocks(options.Quantization),
		progress:          call.progress(options.Progress, options.ProgressSteps),
	}
	C.uform_model_load_vram(arguments)
	return modelOf(block(&call, nil))
}

// ModelLoadVRAMBuffer copies a checkpoint held in memory onto the GPUs at devices, as ModelLoadVRAM
// does a file.
//
// Calls uform_model_load_vram_buffer, blocking.
func ModelLoadVRAMBuffer(buffer []byte, devices []int32, config *ModelLoadVRAMConfig) (*Model, error) {
	options := configOf(config)
	var call callWithResult[C.uform_model_t]
	executor, err := options.Executor.lower(&call.kept)
	if err != nil {
		return nil, err
	}
	arguments := open[C.uform_model_load_vram_buffer_t](&call)
	*arguments = C.uform_model_load_vram_buffer_t{
		model:             call.result,
		executor:          executor,
		outcome:           call.outcome(),
		buffer:            call.bytes(buffer),
		vram:              call.vram(devices),
		gpu_class_ceiling: C.uform_gpu_class_t(options.GPUClassCeiling),
		quantization:      blocks(options.Quantization),
		progress:          call.progress(options.Progress, options.ProgressSteps),
	}
	C.uform_model_load_vram_buffer(arguments)
	return modelOf(block(&call, nil))
}

// Close waits for every call already naming the model, then releases its weights at once; every
// later verb refuses with StatusUninitialized, and the collector frees what remains. It is
// idempotent and never fails.
func (model *Model) Close() error {
	if model == nil || model.held == nil {
		return nil
	}
	defer runtime.KeepAlive(model)
	var call callWithResult[struct{}]
	arguments := open[C.uform_model_close_t](&call)
	*arguments = C.uform_model_close_t{model: model.held.handle, outcome: call.outcome()}
	C.uform_model_close(arguments)
	return call.settle()
}

// endregion: Model

// region: Receivers

// modelReceiver is a model and the executor its verbs run on, nil for the calling goroutine.
type modelReceiver struct {
	receiver[C.uform_model_t]
}

// ModelOn is the receiver whose verbs block until their call is final: on the calling goroutine
// when embedded in a Model, and on an executor when Model.On makes it. Binding-only.
type ModelOn struct {
	modelReceiver
}

// ModelDeferredOn is the receiver whose verbs submit their calls to an executor and answer a
// Deferred, offering every verb of ModelOn with the same arguments. Binding-only.
//
// The library reads a deferred call's inputs until the call is final, so the tapes and slices a
// verb is handed must not change until then; its arena stays in use until then, as with a blocking
// verb.
type ModelDeferredOn struct {
	modelReceiver
}

// On is the receiver whose verbs block on executor, failing StatusContended while another call
// holds it. Binding-only.
func (on ModelOn) On(executor *Executor) ModelOn {
	on.executor = executor
	return on
}

// Deferred is the receiver whose verbs submit their calls to executor, each answering a Deferred
// from the same arguments. Binding-only.
func (on ModelOn) Deferred(executor *Executor) ModelDeferredOn {
	on.executor = executor
	return ModelDeferredOn{on.modelReceiver}
}

// Describe reports the model's geometry, placement, classes and heads in one call.
//
// Calls uform_model_describe.
func (on ModelOn) Describe() (ModelDescription, error) {
	var call callWithResult[ModelDescription]
	return block(&call, on.describe(&call, C.uform_completion_blocking_k))
}

// Describe submits ModelOn.Describe.
func (on ModelDeferredOn) Describe() (*Deferred[ModelDescription], error) {
	deferred := new(Deferred[ModelDescription])
	return submitted(deferred, on.describe(&deferred.call, C.uform_completion_deferred_k))
}

func (receiver modelReceiver) describe(call *callWithResult[ModelDescription], completion C.uform_completion_t) error {
	model, executor, err := receiver.lower(&call.kept)
	if err != nil {
		return err
	}
	arguments := open[C.uform_model_describe_t](call)
	*arguments = C.uform_model_describe_t{
		model:       model,
		executor:    executor,
		outcome:     call.outcome(),
		completion:  completion,
		description: (*C.uform_model_description_t)(unsafe.Pointer(call.result)),
	}
	C.uform_model_describe(arguments)
	return nil
}

// endregion: Receivers
