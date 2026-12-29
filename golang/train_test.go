// Tests of the training verbs: refusals on the stub library & a deferred step on a GPU.
//
// File: golang/train_test.go
// Author: Ash Vardanian
// Date: November 18, 2026

package uform_test

import (
	"errors"
	"testing"

	uform "github.com/unum-cloud/uform/golang"
)

func TestTrainingRefusals(t *testing.T) {
	executor, _, _ := newFixture(t)
	trainingRefusal := uform.StatusUnsupported
	if uform.TrainingCompiled() {
		trainingRefusal = uform.StatusDevice
	}
	if _, err := uform.MeshBootstrap(executor, nil); !errors.Is(err, trainingRefusal) {
		t.Fatalf("a mesh over a RAM executor answers %v", err)
	}
	schedule := uform.ScheduleDefaults()
	schedule.Steps = 1
	if _, err := uform.TrainerInitVram(executor, &uform.TrainerInitVramConfig{Depth: 2, Hidden: 256, Schedule: schedule}); !errors.Is(err, trainingRefusal) {
		t.Fatalf("a trainer over a RAM executor answers %v", err)
	}
	unjoined := &uform.TrainerInitVramConfig{Depth: 2, Hidden: 256, Schedule: schedule, Mesh: new(uform.Mesh)}
	if _, err := uform.TrainerInitVram(executor, unjoined); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("a trainer over a closed mesh answers %v", err)
	}
	if _, err := (*uform.Mesh)(nil).Describe(); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("a missing mesh answers %v", err)
	}

	trainer := new(uform.Trainer)
	contents := uform.TapeOf([]string{"hi", "there"})
	modalities := []uform.Modality{uform.ModalityText, uform.ModalityText}
	if _, err := trainer.On(executor).Step(modalities, contents, nil); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("a closed trainer answers %v", err)
	}
	// A closed handle refuses before the binding reads the shapes, as every binding orders it.
	if _, err := trainer.On(executor).Step(modalities[:1], contents, nil); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("unpaired modalities on a closed trainer answer %v", err)
	}
	unweighted := &uform.TrainerStepConfig{Relations: uform.Relations{Attract: uform.Edges{Offsets: []uint{0, 1, 2}, IDs: []uint32{1, 0}, Weights: []float32{1}}}}
	if _, err := trainer.Deferred(executor).Step(modalities, contents, unweighted); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("unpaired weights on a closed trainer answer %v", err)
	}
	if err := trainer.On(executor).Save("checkpoint.safetensors", nil); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("saving a closed trainer answers %v", err)
	}
	if uform.ModalityImage.String() != "image" || uform.ObjectiveJoint.String() != "joint" || uform.PairLossFormRanked.String() != "ranked" {
		t.Fatal("names are the library's")
	}
}

// The defaults are the library's own, those of the contrastive loss following its form.
func TestTrainingDefaultsAreTheLibrarys(t *testing.T) {
	sigmoid, balanced := uform.ContrastiveDefaults(uform.PairLossFormDerived), uform.ContrastiveDefaults(uform.PairLossFormBalanced)
	if sigmoid.InverseTemperature != 10 || sigmoid.Bias != -10 || balanced.InverseTemperature != 1 || balanced.Bias != 0 {
		t.Fatalf("the contrastive defaults are %+v and %+v", sigmoid, balanced)
	}
	masking, late, choices, schedule := uform.MaskingDefaults(), uform.LateInteractionDefaults(), uform.ChoicesDefaults(), uform.ScheduleDefaults()
	if masking.AudioWeight != 1 || late.InverseTemperature != 1 || choices.BrierWeight != 0.5 || schedule.LearningRate != 5e-4 {
		t.Fatalf("the defaults are %+v, %+v, %+v and %+v", masking, late, choices, schedule)
	}
}

// A deferred step returns before its GPU ends, and the next one's report counts it.
func TestADeferredStepReturnsBeforeItsGPUEnds(t *testing.T) {
	gpu, err := uform.ExecutorForVram(&uform.ExecutorForVramConfig{Devices: []int32{0}})
	if err != nil || !uform.TrainingCompiled() {
		t.Skip("needs training and a GPU")
	}
	defer gpu.Close()
	schedule := uform.ScheduleDefaults()
	schedule.Steps = 2
	trainer, err := uform.TrainerInitVram(gpu, &uform.TrainerInitVramConfig{
		Depth:     4,
		Hidden:    512,
		Batch:     uform.BatchShape{MaxRowsPerDevice: 32, MaxSegmentsPerDevice: 64, MaxColumnsPerRow: 1024},
		Objective: uform.ObjectiveMasked,
		Masking:   uform.MaskingDefaults(),
		Schedule:  schedule,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer trainer.Close()
	modalities, contents := []uform.Modality{uform.ModalityText}, uform.TapeOf([]string{"a caption"})
	call, err := trainer.Deferred(gpu).Step(modalities, contents, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer call.Close()
	if status := call.Status(); status != uform.StatusDeferred {
		t.Fatalf("a step its GPU still runs polls %v", status)
	}
	if _, err := call.Wait(); err != nil {
		t.Fatal(err)
	}
	stats := new(uform.TrainerStepStats)
	if _, err := trainer.On(gpu).Step(modalities, contents, &uform.TrainerStepConfig{Stats: stats}); err != nil || stats.Step != 2 {
		t.Fatalf("the second step reports step %d, %v", stats.Step, err)
	}
}
