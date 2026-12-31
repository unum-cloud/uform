// Tests of the model lifecycle and its receivers, against the stub library.
//
// File: golang/model_test.go
// Author: Ash Vardanian
// Date: November 18, 2026

package uform_test

import (
	"errors"
	"io"
	"testing"

	uform "github.com/unum-cloud/uform/golang"
)

func TestModelLoads(t *testing.T) {
	if !keeps(uform.DTypeBF16) {
		t.Skip("needs bf16 in UFORM_ENCODER_DTYPES")
	}
	if _, err := uform.ModelLoadRAM("/nonexistent/uform.safetensors", nil); !errors.Is(err, uform.StatusIO) {
		t.Fatalf("a missing checkpoint answers %v", err)
	}
	if _, err := uform.ModelLoadRAMBuffer([]byte("uform"), &uform.ModelLoadRAMConfig{Quantization: uform.DTypeF32}); !errors.Is(err, uform.StatusUnsupported) {
		t.Fatalf("f32 blocks answer %v", err)
	}
	if _, err := uform.ModelLoadVRAMBuffer([]byte("uform"), nil, nil); !errors.Is(err, uform.StatusInvalidArgument) {
		t.Fatalf("a load naming no GPU answers %v", err)
	}
	model, err := uform.ModelLoadRAMBuffer(uform.CheckpointBytes(t), nil)
	if err != nil {
		t.Fatal(err)
	}
	description, err := model.Describe()
	if err != nil || description.Dimensions == 0 || description.Quantization != uform.DTypeBF16 {
		t.Fatalf("a loaded model reads %+v, %v", description, err)
	}
	model.Close()
	model.Close()
	if _, err := model.Describe(); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("a closed model answers %v", err)
	}
}

func TestModelLoadsRefuseLeftOutDTypes(t *testing.T) {
	leftOut := 0
	for _, dtype := range []uform.DType{uform.DTypeBF16, uform.DTypeE4M3} {
		if keeps(dtype) {
			continue
		}
		leftOut++
		if _, err := uform.ModelLoadRAMBuffer([]byte("uform"), &uform.ModelLoadRAMConfig{Quantization: dtype}); !errors.Is(err, uform.StatusUnsupported) {
			t.Fatalf("a left-out %v answers %v", dtype, err)
		}
	}
	if leftOut == 0 {
		t.Skip("needs a dtype UFORM_ENCODER_DTYPES leaves out")
	}
}

func TestModelReceivers(t *testing.T) {
	executor, _, model := newFixture(t)
	blocking, err := model.On(executor).Describe()
	if err != nil {
		t.Fatal(err)
	}
	call, err := model.Deferred(executor).Describe()
	if err != nil {
		t.Fatal(err)
	}
	if status := call.Status(); status != uform.StatusDeferred && status != uform.StatusSuccess {
		t.Fatalf("a submitted call polls %v", status)
	}
	deferred, err := call.Wait()
	if err != nil || deferred != blocking {
		t.Fatalf("a deferred describe reads %+v, %v", deferred, err)
	}
	again, err := call.Wait()
	if err != nil || again != deferred {
		t.Fatal("waiting again must answer the same")
	}
	if err := call.Close(); err != nil {
		t.Fatal(err)
	}
}

// A deferred close reaches the nil a refused constructor or verb answers, and handles never opened.
func TestClosingNothingDoesNothing(t *testing.T) {
	for _, nothing := range []io.Closer{
		(*uform.Executor)(nil), (*uform.Arena)(nil), (*uform.Model)(nil), (*uform.Mesh)(nil), (*uform.Trainer)(nil),
		(*uform.Deferred[uform.ModelDescription])(nil),
		new(uform.Executor), new(uform.Arena), new(uform.Model), new(uform.Mesh), new(uform.Trainer),
		new(uform.Deferred[uform.ModelDescription]),
	} {
		if err := nothing.Close(); err != nil {
			t.Errorf("closing a missing %T answers %v", nothing, err)
		}
	}
}
