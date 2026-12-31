// Tests of the forward passes: surfaces, views, refusals and deferred calls.
//
// File: golang/encode_test.go
// Author: Ash Vardanian
// Date: November 18, 2026

package uform_test

import (
	"bytes"
	"errors"
	"image"
	"image/png"
	"math"
	"os"
	"runtime"
	"testing"

	uform "github.com/unum-cloud/uform/golang"
)

func TestTextEncodeSurfaces(t *testing.T) {
	executor, arena, model := newFixture(t)
	description, err := model.Describe()
	if err != nil {
		t.Fatal(err)
	}
	stats := new(uform.EncodeStats)
	encoded, err := model.On(executor).TextEncode(uform.TapeOf([]string{"a cat on a mat", "a sunrise", "a dog"}),
		uform.OutputsEmbeddings|uform.OutputsStates, uform.DTypeF32, arena, &uform.EncodeConfig{Stats: stats})
	if err != nil {
		t.Fatal(err)
	}
	if encoded.Embeddings.Count() != 3 || encoded.Embeddings.Columns() != description.Dimensions {
		t.Fatalf("embeddings read %d rows of %d", encoded.Embeddings.Count(), encoded.Embeddings.Columns())
	}
	row, err := uform.RowValues[float32](encoded.Embeddings, 2)
	if err != nil || uint(len(row)) != description.Dimensions {
		t.Fatalf("a row reads %d values, %v", len(row), err)
	}
	if _, err := uform.RowValues[float64](encoded.Embeddings, 0); !errors.Is(err, uform.StatusInvalidArgument) {
		t.Fatalf("reading f32 rows as f64 answers %v", err)
	}
	if _, err := uform.RowValues[float32](encoded.Embeddings, 3); !errors.Is(err, uform.StatusInvalidArgument) {
		t.Fatalf("reading past the rows answers %v", err)
	}
	offsets, err := encoded.States.Offsets()
	if err != nil || len(offsets) != 4 || offsets[3] != stats.Tokens {
		t.Fatalf("state offsets %v disagree with %d tokens, %v", offsets, stats.Tokens, err)
	}
	item, err := encoded.States.Item(1)
	if err != nil || item.Count() != offsets[2]-offsets[1] {
		t.Fatalf("item 1 reads %d rows, %v", item.Count(), err)
	}
	if none, err := encoded.TokenVectors.Offsets(); encoded.TokenVectors.Count() != 0 || none != nil || err != nil {
		t.Fatalf("a surface left out stays empty, yet reads %v, %v", none, err)
	}
	if _, err := model.On(executor).TextEncode(uform.TapeOf([]string{"a"}), uform.OutputsEmbeddings,
		uform.DTypeF32, arena, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := uform.RowValues[float32](encoded.Embeddings, 0); !errors.Is(err, uform.StatusContended) {
		t.Fatalf("a result read after a later call answers %v", err)
	}
	if _, err := encoded.States.Offsets(); !errors.Is(err, uform.StatusContended) {
		t.Fatalf("offsets read after a later call answer %v", err)
	}
}

// A GPU's rows match the host's in an arena in RAM, and a verb refuses one in memory Go can't read.
func TestEncodeOnAGPU(t *testing.T) {
	gpu, err := uform.ExecutorForVRAM(&uform.ExecutorForVRAMConfig{Devices: []int32{0}})
	if err != nil {
		t.Skip("needs a GPU")
	}
	defer gpu.Close()
	checkpoint := os.Getenv("UFORM_TEST_CHECKPOINT")
	if checkpoint == "" || !keeps(uform.DTypeBF16) {
		t.Skip("needs UFORM_TEST_CHECKPOINT and bf16 in UFORM_ENCODER_DTYPES")
	}
	listed := make([]uform.GPUDevice, 1)
	if _, err := uform.GPUDevices(listed); err != nil {
		t.Fatal(err)
	}
	host, err := uform.ModelLoadRAM(checkpoint, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	if gpu.Residency() != uform.ResidencyVRAM {
		t.Fatalf("a GPU executor computes in %s", gpu.Residency())
	}
	model, err := uform.ModelLoadVRAM(checkpoint, []int32{0}, &uform.ModelLoadVRAMConfig{Executor: gpu})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	texts := uform.TapeOf([]string{"a cat on a mat", "a sunrise"})
	pages, err := uform.NewArena(nil, uform.ResidencyRAM)
	if err != nil {
		t.Fatal(err)
	}
	defer pages.Close()
	expected, err := host.TextEncode(texts, uform.OutputsEmbeddings, uform.DTypeF32, pages, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := model.On(gpu).TextEncode(texts, uform.OutputsEmbeddings, uform.DTypeF32, pages, nil); !errors.Is(err, uform.StatusDevice) {
		t.Fatalf("host pages serving a GPU's call answer %v", err)
	}
	for _, residency := range []uform.Residency{uform.ResidencyRAM, uform.ResidencyVRAM} {
		arena, err := uform.NewArena(gpu, residency)
		if err != nil || arena.Residency() != residency {
			t.Fatalf("an arena in %s reads %v", residency, err)
		}
		encoded, err := model.On(gpu).TextEncode(texts, uform.OutputsEmbeddings, uform.DTypeF32, arena, nil)
		if residency == uform.ResidencyVRAM && listed[0].Vendor != uform.GPUVendorApple {
			if !errors.Is(err, uform.StatusDevice) {
				t.Fatalf("an arena Go can't read answers %v", err)
			}
			if err := arena.Close(); err != nil {
				t.Fatal(err)
			}
			if _, err := model.TextEncode(texts, uform.OutputsEmbeddings, uform.DTypeF32, arena, nil); !errors.Is(err, uform.StatusUninitialized) {
				t.Fatalf("a closed arena answers %v", err)
			}
			continue
		}
		if err != nil || encoded.Embeddings.Count() != 2 {
			t.Fatalf("%d rows land in %s, %v", encoded.Embeddings.Count(), residency, err)
		}
		for item := range uint(2) {
			landed, _ := uform.RowValues[float32](encoded.Embeddings, item)
			row, _ := uform.RowValues[float32](expected.Embeddings, item)
			var difference, norm float64
			for column := range row {
				difference += math.Pow(float64(landed[column]-row[column]), 2)
				norm += math.Pow(float64(row[column]), 2)
			}
			if !(math.Sqrt(difference/norm) <= 0.05) {
				t.Fatalf("row %d differs from the host's by %g", item, math.Sqrt(difference/norm))
			}
		}
		if err := arena.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// A deferred choice its GPU finishes scores each item's choices as the host does.
func TestADeferredChoiceOnAGPU(t *testing.T) {
	gpu, err := uform.ExecutorForVRAM(&uform.ExecutorForVRAMConfig{Devices: []int32{0}})
	if err != nil {
		t.Skip("needs a GPU")
	}
	defer gpu.Close()
	checkpoint := os.Getenv("UFORM_TEST_CHECKPOINT")
	if checkpoint == "" || !keeps(uform.DTypeBF16) {
		t.Skip("needs UFORM_TEST_CHECKPOINT and bf16 in UFORM_ENCODER_DTYPES")
	}
	host, err := uform.ModelLoadRAM(checkpoint, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	if description, err := host.Describe(); err != nil || description.ChoiceTemperatureGroups == 0 {
		t.Skip("needs a checkpoint with a byte decoder")
	}
	model, err := uform.ModelLoadVRAM(checkpoint, []int32{0}, &uform.ModelLoadVRAMConfig{Executor: gpu})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	pages, err := uform.NewArena(nil, uform.ResidencyRAM)
	if err != nil {
		t.Fatal(err)
	}
	defer pages.Close()
	arena, err := uform.NewArena(gpu, uform.ResidencyRAM)
	if err != nil {
		t.Fatal(err)
	}
	defer arena.Close()
	texts := uform.TapeOf([]string{"keep this candidate?", "expand which neighbour?"})
	choices := uform.TapeOf([]string{"yn", "ABCD"})
	expected, err := host.TextChoose(texts, choices, pages, nil)
	if err != nil {
		t.Fatal(err)
	}
	stats := new(uform.EncodeStats)
	call, err := model.Deferred(gpu).TextChoose(texts, choices, arena, &uform.TextChooseConfig{Stats: stats})
	if err != nil {
		t.Fatal(err)
	}
	scored, err := call.Wait()
	if err != nil || scored.Entries() != 2 || stats.Tokens == 0 {
		t.Fatalf("a deferred choice scores %d items of %d tokens, %v", scored.Entries(), stats.Tokens, err)
	}
	for item := range uint(2) {
		landed, err := uform.TapeEntry[float32](scored, item)
		if err != nil {
			t.Fatal(err)
		}
		reference, err := uform.TapeEntry[float32](expected, item)
		if err != nil {
			t.Fatal(err)
		}
		if len(landed) != len(reference) {
			t.Fatalf("item %d scores %d choices of %d", item, len(landed), len(reference))
		}
		for choice := range reference {
			if !(math.Abs(float64(landed[choice]-reference[choice])) <= 0.02) {
				t.Fatalf("item %d scores %v, and the host %v", item, landed, reference)
			}
		}
	}
}

func TestEncodeRefusals(t *testing.T) {
	executor, arena, model := newFixture(t)
	on := model.On(executor)
	pixels := uform.BytesTape(make([]byte, 12), []uint{0, 12})
	if _, err := on.ImageEncodePixels(pixels, []uint32{2}, []uint32{2, 2}, uform.OutputsEmbeddings, uform.DTypeF32, arena, nil); !errors.Is(err, uform.StatusShapeMismatch) {
		t.Fatalf("unpaired shapes answer %v", err)
	}
	if _, err := model.Deferred(executor).ImageEncodePixels(pixels, nil, nil, uform.OutputsEmbeddings, uform.DTypeF32, arena, nil); !errors.Is(err, uform.StatusShapeMismatch) {
		t.Fatalf("a deferred refusal answers %v before anything is submitted", err)
	}
	texts := uform.TapeOf([]string{"one", "two"})
	if _, err := on.TextChoose(texts, uform.TapeOf([]string{"yn"}), arena, nil); !errors.Is(err, uform.StatusShapeMismatch) {
		t.Fatalf("unpaired choices answer %v", err)
	}
	description, err := model.Describe()
	if err != nil {
		t.Fatal(err)
	}
	scored, err := on.TextChoose(texts, uform.TapeOf([]string{"yn", "ABCD"}), arena, nil)
	if description.ChoiceTemperatureGroups == 0 {
		if !errors.Is(err, uform.StatusUnsupported) {
			t.Fatalf("a model without the byte decoder answers %v", err)
		}
	} else if choices, read := uform.TapeEntry[float32](scored, 1); err != nil || read != nil || len(choices) != 4 {
		t.Fatalf("four choices score %v, %v, %v", choices, err, read)
	}
	if _, err := on.TextEncode(texts, uform.OutputsEmbeddings, uform.DTypeF32, nil, nil); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("a nil arena answers %v", err)
	}
	closed, err := uform.NewArena(executor, uform.ResidencyRAM)
	if err != nil {
		t.Fatal(err)
	}
	closed.Close()
	if _, err := on.TextEncode(texts, uform.OutputsEmbeddings, uform.DTypeF32, closed, nil); !errors.Is(err, uform.StatusUninitialized) {
		t.Fatalf("a closed arena answers %v", err)
	}
}

func TestOtherForms(t *testing.T) {
	executor, arena, model := newFixture(t)
	on := model.On(executor)
	stats := new(uform.EncodeStats)
	config := &uform.EncodeConfig{Stats: stats}
	files := uform.TapeOf([][]byte{make([]byte, 40), make([]byte, 90)})
	// The stub encodes arbitrary bytes, while a loaded checkpoint's decoders need real files.
	decodes := os.Getenv("UFORM_TEST_CHECKPOINT") != ""
	if decodes {
		var photo bytes.Buffer
		if err := png.Encode(&photo, image.NewRGBA(image.Rect(0, 0, 32, 32))); err != nil {
			t.Fatal(err)
		}
		files = uform.TapeOf([][]byte{photo.Bytes(), photo.Bytes()})
	}
	for name, encode := range map[string]func() (uform.Encoded, error){
		"image": func() (uform.Encoded, error) {
			return on.ImageEncode(files, uform.OutputsEmbeddings, uform.DTypeF32, arena, config)
		},
		"video": func() (uform.Encoded, error) {
			return on.VideoEncode(files, uform.OutputsEmbeddings, uform.DTypeF32, arena, config)
		},
		"audio": func() (uform.Encoded, error) {
			return on.AudioEncode(files, uform.OutputsEmbeddings, uform.DTypeF32, arena, config)
		},
		"pixels": func() (uform.Encoded, error) {
			return on.ImageEncodePixels(uform.BytesTape(make([]byte, 12), []uint{0, 12}), []uint32{2}, []uint32{2},
				uform.OutputsEmbeddings, uform.DTypeF32, arena, config)
		},
		"samples": func() (uform.Encoded, error) {
			return on.AudioEncodeSamples(uform.SamplesOf([][]float32{make([]float32, 512)}), 16000,
				uform.OutputsEmbeddings, uform.DTypeF32, arena, config)
		},
	} {
		if decodes && (name == "video" || name == "audio") {
			continue
		}
		encoded, err := encode()
		if err != nil || encoded.Embeddings.Count() == 0 || stats.Tokens == 0 {
			t.Fatalf("%s encodes %d rows of %d tokens, %v", name, encoded.Embeddings.Count(), stats.Tokens, err)
		}
		stats.Tokens = 0
	}
}

func TestADroppedCallSettlesAfterItsArenaClosed(t *testing.T) {
	executor, arena, model := newFixture(t)
	if _, err := model.Deferred(executor).TextEncode(uform.TapeOf([]string{"a fox"}), uform.OutputsEmbeddings, uform.DTypeF32, arena, nil); err != nil {
		t.Fatal(err)
	}
	if err := arena.Close(); err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	runtime.GC()
}

func TestDeferredEncode(t *testing.T) {
	executor, arena, model := newFixture(t)
	call, err := model.Deferred(executor).TextEncode(uform.TapeOf([]string{"a cat", "a dog"}), uform.OutputsEmbeddings, uform.DTypeF32, arena, nil)
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := call.Wait()
	if err != nil || encoded.Embeddings.Count() != 2 {
		t.Fatalf("a deferred encode reads %d rows, %v", encoded.Embeddings.Count(), err)
	}

	// Collecting a dropped call is safe while it runs, and its arena serves the next call once final.
	if _, err := model.Deferred(executor).TextEncode(uform.TapeOf([]string{"a fox"}), uform.OutputsEmbeddings, uform.DTypeF32, arena, nil); err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	if err := executor.Drain(uform.MoodParked); err != nil {
		t.Fatal(err)
	}
	if _, err := model.On(executor).TextEncode(uform.TapeOf([]string{"a hen"}), uform.OutputsEmbeddings, uform.DTypeF32, arena, nil); err != nil {
		t.Fatal(err)
	}
}
