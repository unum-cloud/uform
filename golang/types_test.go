// Tests of the shared vocabulary and of the calls every verb crosses through.
//
// File: golang/types_test.go
// Author: Ash Vardanian
// Date: November 18, 2026

package uform_test

import (
	"errors"
	"runtime"
	"testing"

	uform "github.com/unum-cloud/uform/golang"
)

func TestStatusesAreErrors(t *testing.T) {
	var err error = &uform.Error{Status: uform.StatusShapeMismatch, Message: "the counts disagree"}
	if !errors.Is(err, uform.StatusShapeMismatch) || errors.Is(err, uform.StatusIO) {
		t.Fatalf("errors.Is misreads %v", err)
	}
	var failure *uform.Error
	if !errors.As(err, &failure) || failure.Status != uform.StatusShapeMismatch {
		t.Fatalf("errors.As misreads %v", err)
	}
	if err = (&uform.Error{Status: uform.StatusIO, Message: uform.StatusIO.String()}); err.Error() != "uform: io" {
		t.Fatalf("a message that only repeats the status printed %q", err)
	}
	if uform.StatusShapeMismatch.String() != "shape-mismatch" || uform.DTypeBF16.String() != "bf16" {
		t.Fatalf("names are the library's: %s, %s", uform.StatusShapeMismatch, uform.DTypeBF16)
	}
}

func TestNamesRoundTrip(t *testing.T) {
	status, err := uform.StatusFromName(uform.StatusShapeMismatch.String())
	if err != nil || status != uform.StatusShapeMismatch {
		t.Fatalf("read back %v, %v", status, err)
	}
	dtype, err := uform.DTypeFromName("bf16")
	if err != nil || dtype != uform.DTypeBF16 {
		t.Fatalf("read back %v, %v", dtype, err)
	}
	modality, err := uform.ModalityFromName(uform.ModalityImage.String())
	if err != nil || modality != uform.ModalityImage {
		t.Fatalf("read back %v, %v", modality, err)
	}
	if _, err := uform.MoodFromName("sleepy"); !errors.Is(err, uform.StatusInvalidArgument) {
		t.Fatalf("an unknown spelling answered %v", err)
	}
}

func TestTapes(t *testing.T) {
	tape := uform.TapeOf([]string{"a cat", "", "a dog"})
	if tape.Entries() != 3 || tape.DType() != uform.DTypeU8 {
		t.Fatalf("gathered %d entries of %s", tape.Entries(), tape.DType())
	}
	if (uform.TapeView{}).Entries() != 0 {
		t.Fatal("the zero tape holds no entries")
	}
}

// keeps tells whether this build's UFORM_ENCODER_DTYPES keeps dtype, so a model loads in it.
func keeps(dtype uform.DType) bool { return uform.EncoderDTypesCompiled()>>uint(dtype)&1 == 1 }

// newFixture makes an executor, an arena on it, and a model of [uform.CheckpointBytes], closing all
// three when the test ends.
func newFixture(t *testing.T) (*uform.Executor, *uform.Arena, *uform.Model) {
	t.Helper()
	if !keeps(uform.DTypeBF16) {
		t.Skip("needs bf16 in UFORM_ENCODER_DTYPES")
	}
	executor, err := uform.ExecutorForRAM(&uform.ExecutorForRAMConfig{Threads: 2})
	if err != nil {
		t.Fatal(err)
	}
	arena, err := uform.NewArena(executor, uform.ResidencyRAM)
	if err != nil {
		t.Fatal(err)
	}
	model, err := uform.ModelLoadRAMBuffer(uform.CheckpointBytes(t), &uform.ModelLoadRAMConfig{Executor: executor})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		model.Close()
		arena.Close()
		executor.Close()
	})
	return executor, arena, model
}

func TestProgress(t *testing.T) {
	executor, arena, model := newFixture(t)
	reports := uint(0)
	config := &uform.EncodeConfig{ProgressSteps: 2, Progress: func(completed, total uint) bool {
		reports++
		if err := executor.Close(); !errors.Is(err, uform.StatusContended) {
			t.Errorf("a handler closed the executor running it with %v", err)
		}
		return true
	}}
	if _, err := model.On(executor).TextEncode(uform.TapeOf([]string{"a", "b", "c"}), uform.OutputsEmbeddings, uform.DTypeF32, arena, config); err != nil {
		t.Fatal(err)
	}
	if reports == 0 {
		t.Fatal("the handler heard nothing")
	}
	stop := &uform.EncodeConfig{ProgressSteps: 1, Progress: func(completed, total uint) bool { return false }}
	if _, err := model.On(executor).TextEncode(uform.TapeOf([]string{"a"}), uform.OutputsEmbeddings, uform.DTypeF32, arena, stop); !errors.Is(err, uform.StatusCancelled) {
		t.Fatalf("a stopping handler answers %v", err)
	}
}

func TestExecutorsAndArenas(t *testing.T) {
	executor, arena, _ := newFixture(t)
	if err := executor.Drain(uform.MoodSpinning); err != nil {
		t.Fatal(err)
	}
	var none *uform.Arena
	if arena.Residency() != uform.ResidencyRAM || none.Residency() != 0 {
		t.Fatalf("a host arena reads %s, and none %s", arena.Residency(), none.Residency())
	}
	devices := make([]uform.GPUDevice, 4)
	listed, err := uform.GPUDevices(devices)
	if err != nil {
		t.Fatal(err)
	}
	gpus, err := uform.ExecutorForVRAM(nil)
	if (err == nil) != (listed != 0) {
		t.Fatalf("an executor over %d GPUs answers %v", listed, err)
	}
	gpus.Close()
	if _, err := uform.NewArena(executor, uform.ResidencyVRAM); !errors.Is(err, uform.StatusDevice) {
		t.Fatalf("a device arena on a host executor answers %v", err)
	}
	if _, err := uform.NewArena(executor, uform.Residency(0)); !errors.Is(err, uform.StatusInvalidArgument) {
		t.Fatalf("an arena naming no residency answers %v", err)
	}
	if _, err := uform.DeviceFromName("cuda"); !errors.Is(err, uform.StatusInvalidArgument) {
		t.Fatalf("a name without its number answers %v", err)
	}
	if _, err := uform.DeviceFromName("cuda:4096"); !errors.Is(err, uform.StatusDevice) {
		t.Fatalf("a GPU this machine lacks answers %v", err)
	}

	// An executor closed before the arena it made refuses later calls, and the arena still closes.
	closed, err := uform.ExecutorForRAM(&uform.ExecutorForRAMConfig{Threads: 1})
	if err != nil {
		t.Fatal(err)
	}
	kept, err := uform.NewArena(closed, uform.ResidencyRAM)
	if err != nil {
		t.Fatal(err)
	}
	closed.Close()
	closed.Close()
	var calling *uform.Executor
	if closed.Residency() != uform.ResidencyRAM || calling.Residency() != uform.ResidencyRAM {
		t.Fatalf("a closed executor computes in %s, and none in %s", closed.Residency(), calling.Residency())
	}
	if err := closed.Drain(uform.MoodParked); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("a closed executor answers %v", err)
	}
	if _, err := uform.NewArena(closed, uform.ResidencyRAM); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("an arena on a closed executor answers %v", err)
	}
	if err := kept.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestCallsAllocateOnlyTheirFrames(t *testing.T) {
	executor, arena, model := newFixture(t)
	texts := uform.TapeOf([]string{"a cat on a mat", "a sunrise over the bay"})
	pixels := uform.BytesTape(make([]byte, 12), []uint{0, 12})
	heights := []uint32{2}
	on, deferred := model.On(executor), model.Deferred(executor)

	for name, verb := range map[string]func(){
		"blocking describe": func() { _, _ = on.Describe() },
		"blocking encode":   func() { _, _ = on.TextEncode(texts, uform.OutputsEmbeddings, uform.DTypeF32, arena, nil) },
		"refused encode": func() {
			_, _ = on.ImageEncodePixels(pixels, heights, nil, uform.OutputsEmbeddings, uform.DTypeF32, arena, nil)
		},
	} {
		allocations := testing.AllocsPerRun(100, verb)
		t.Logf("a %s allocates %v times", name, allocations)
		if allocations != 1 {
			t.Errorf("a %s allocated %v times", name, allocations)
		}
	}
	// The holder stands for the Deferred, whose cleanup the runtime registers the same way.
	cleanup := testing.AllocsPerRun(100, func() { runtime.AddCleanup(new([2]uintptr), func(uint) {}, 0) })
	for name, verb := range map[string]func(){
		"deferred describe": func() {
			call, _ := deferred.Describe()
			_, _ = call.Wait()
		},
		"deferred encode": func() {
			call, _ := deferred.TextEncode(texts, uform.OutputsEmbeddings, uform.DTypeF32, arena, nil)
			_, _ = call.Wait()
		},
	} {
		allocations := testing.AllocsPerRun(100, verb)
		t.Logf("a %s and its Wait allocate %v times, %v of them registering its cleanup", name, allocations, cleanup)
		if allocations != 1+cleanup {
			t.Errorf("a %s allocated %v times, %v of them registering its cleanup", name, allocations, cleanup)
		}
	}
}
