// Tests of what the binding keeps private: the arena writes views read, and the handles calls keep.
//
// File: golang/views_test.go
// Author: Ash Vardanian
// Date: December 28, 2026

package uform

import (
	"errors"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// encodedOn keeps the states of one text encoded on the receiver.
func encodedOn(t *testing.T, on ModelOn, arena *Arena, config *EncodeConfig) Encoded {
	t.Helper()
	encoded, err := on.TextEncode(TapeOf([]string{"a cat"}), OutputsStates, ScalarF32, arena, config)
	if err != nil {
		t.Fatal(err)
	}
	return encoded
}

// CheckpointBytes reads the checkpoint UFORM_TEST_CHECKPOINT names, or else makes arbitrary bytes,
// which only the stub loads.
func CheckpointBytes(t *testing.T) []byte {
	t.Helper()
	path := os.Getenv("UFORM_TEST_CHECKPOINT")
	if path == "" {
		return []byte("uform")
	}
	bytes, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return bytes
}

// loaded makes a model of [CheckpointBytes] and an arena for it.
func loaded(t *testing.T) (*Model, *Arena) {
	t.Helper()
	if EncoderDTypesCompiled()>>uint(ScalarBF16)&1 == 0 {
		t.Skip("needs bf16 in UFORM_ENCODER_DTYPES")
	}
	model, err := ModelLoadRamBuffer(CheckpointBytes(t), nil)
	if err != nil {
		t.Fatal(err)
	}
	arena, err := NewArena(nil, ResidencyRam)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = arena.Close() })
	return model, arena
}

// The stub scores no choices, so the tape here reads the states of an encode.
func TestTapesRefuseALaterCallAndAClose(t *testing.T) {
	model, arena := loaded(t)
	defer model.Close()
	tapeOver := func(states RowsTape) Tape {
		tape := Tape{count: states.count, arena: states.arena}
		tape.raw.data, tape.raw.offsets, tape.raw.scalar = states.raw.rows.data, states.raw.offsets, states.raw.rows.scalar
		return tape
	}
	first := tapeOver(encodedOn(t, model.ModelOn, arena, nil).States)
	if _, err := TapeEntry[float32](first, 0); err != nil {
		t.Fatalf("a fresh tape answers %v", err)
	}
	second := tapeOver(encodedOn(t, model.ModelOn, arena, nil).States)
	if _, err := TapeEntry[float32](first, 0); !errors.Is(err, StatusContended) {
		t.Fatalf("a tape read after a later call answers %v", err)
	}
	if err := arena.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := TapeEntry[float32](second, 0); !errors.Is(err, StatusUninitialized) {
		t.Fatalf("a tape of a closed arena answers %v", err)
	}
}

func TestAnOpenViewKeepsItsArenaUsable(t *testing.T) {
	model, arena := loaded(t)
	defer model.Close()
	states := encodedOn(t, model.ModelOn, arena, nil).States
	if err := states.arena.open(); err != nil {
		t.Fatal(err)
	}
	if err := arena.Close(); !errors.Is(err, StatusContended) {
		t.Errorf("an arena closed under a view with %v", err)
	}
	states.arena.close()
	if _, err := states.Offsets(); err != nil {
		t.Errorf("a refused close ended the views: %v", err)
	}
	encodedOn(t, model.ModelOn, arena, nil)
	if err := arena.Close(); err != nil {
		t.Errorf("the arena must close once its view is: %v", err)
	}
}

// Two closers race two drains, which -race watches.
func TestExecutorsCloseFromAnyGoroutine(t *testing.T) {
	executor, err := ExecutorForRam(&ExecutorForRamConfig{Threads: 1})
	if err != nil {
		t.Fatalf("the executor must spawn: %v", err)
	}
	var racing sync.WaitGroup
	for range 2 {
		racing.Add(2)
		go func() { defer racing.Done(); _ = executor.Drain(MoodParked) }()
		go func() { defer racing.Done(); _ = executor.Close() }()
	}
	racing.Wait()
	if err := executor.Drain(MoodParked); !errors.Is(err, StatusUninitialized) {
		t.Fatalf("a closed executor drained with %v", err)
	}
}

// Nothing but the call names the model and the executor while its handler runs the collector.
func TestCallsKeepTheirHandles(t *testing.T) {
	texts := TapeOf([]string{"a cat"})
	for name, encode := range map[string]func(ModelOn, *Arena, *EncodeConfig) error{
		"blocking": func(on ModelOn, arena *Arena, config *EncodeConfig) error {
			_, err := on.TextEncode(texts, OutputsStates, ScalarF32, arena, config)
			return err
		},
		"dropped": func(on ModelOn, arena *Arena, config *EncodeConfig) error {
			_, err := on.Deferred(on.executor).TextEncode(texts, OutputsStates, ScalarF32, arena, config)
			return err
		},
	} {
		t.Run(name, func(t *testing.T) {
			var dropped atomic.Uint32
			early := make(chan uint32, 1)
			config := &EncodeConfig{ProgressSteps: 1, Progress: func(completed, total uint) bool {
				for range 10 {
					runtime.GC()
					runtime.Gosched()
				}
				select {
				case early <- dropped.Load():
				default:
				}
				return true
			}}
			// Its own frame, so no stack slot here names the handles afterwards.
			func() {
				on, arena := droppable(t, &dropped)
				if err := encode(on, arena, config); err != nil {
					t.Fatal(err)
				}
			}()
			select {
			case count := <-early:
				if count != 0 {
					t.Fatalf("%d of the call's handles were dropped under it", count)
				}
			case <-time.After(time.Minute):
				t.Fatal("the call reported no progress")
			}
			for range 1000 {
				if dropped.Load() == 2 {
					return
				}
				runtime.GC()
				time.Sleep(time.Millisecond)
			}
			t.Fatalf("a settled call still keeps %d of its handles", 2-dropped.Load())
		})
	}
}

// droppable makes a receiver whose model and executor nothing else names, counting each finalized
// before it is freed, as a free waits for the calls naming it.
func droppable(t *testing.T, dropped *atomic.Uint32) (ModelOn, *Arena) {
	t.Helper()
	model, arena := loaded(t)
	executor, err := ExecutorForRam(&ExecutorForRamConfig{Threads: 2})
	if err != nil {
		t.Fatal(err)
	}
	runtime.SetFinalizer(model.held, nil)
	runtime.SetFinalizer(model.held, func(held *modelHandle) {
		dropped.Add(1)
		_ = (&Model{held: held}).Close()
	})
	runtime.SetFinalizer(executor, nil)
	runtime.SetFinalizer(executor, func(executor *Executor) {
		dropped.Add(1)
		executor.free()
	})
	return model.On(executor), arena
}
