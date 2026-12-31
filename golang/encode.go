// The forward passes: text, images, video and audio in, embeddings, states and token vectors out.
//
// File: golang/encode.go
// Author: Ash Vardanian
// Date: November 18, 2026

package uform

import "unsafe"

/*
// Every forward reports through a progress handler, so each claims only that it retains no pointer.
#cgo noescape uform_text_encode
#cgo noescape uform_text_choose
#cgo noescape uform_image_encode
#cgo noescape uform_image_encode_pixels
#cgo noescape uform_video_encode
#cgo noescape uform_audio_encode
#cgo noescape uform_audio_encode_samples

#include "uform/encode.h"
*/
import "C"

// region: Outputs

// Outputs names the surfaces an encode verb keeps from its one forward, after the C fields they
// fill; | joins them, and a surface left out costs nothing past the final norm. Binding-only.
type Outputs uint32

const (
	// OutputsEmbeddings keeps one pooled embedding per item, past the attention pool and the
	// projection head.
	OutputsEmbeddings Outputs = 1 << iota
	// OutputsStates keeps one final-norm state per token left after truncation.
	OutputsStates
	// OutputsTokenVectors keeps one unit vector of the token head per token left after
	// truncation; a model without the head fails the call with StatusUnsupported.
	OutputsTokenVectors
)

// Encoded is what an encode verb wrote into the arena it was given: the surfaces its Outputs
// named, each with a zero Count when left out, and none normalized. Binding-only.
type Encoded struct {
	// Embeddings holds one pooled embedding of the model's dimensions per item.
	Embeddings Rows
	// States holds one final-norm state per token left after truncation, item by item.
	States RowsTape
	// TokenVectors holds one unit vector of the model's token width per token left after
	// truncation, item by item.
	TokenVectors RowsTape
}

// surfaces points the ones outputs names into encoded, sized for count items, and nil for the
// rest.
func surfaces(outputs Outputs, encoded *Encoded, count uint, write arenaWrite) (*C.uform_rows_view_t, *C.uform_rows_tape_view_t, *C.uform_rows_tape_view_t) {
	var embeddings *C.uform_rows_view_t
	var states, tokenVectors *C.uform_rows_tape_view_t
	if outputs&OutputsEmbeddings != 0 {
		embeddings, encoded.Embeddings.count, encoded.Embeddings.arena = &encoded.Embeddings.raw, count, write
	}
	if outputs&OutputsStates != 0 {
		states, encoded.States.count, encoded.States.arena = &encoded.States.raw, count, write
	}
	if outputs&OutputsTokenVectors != 0 {
		tokenVectors, encoded.TokenVectors.count, encoded.TokenVectors.arena = &encoded.TokenVectors.raw, count, write
	}
	return embeddings, states, tokenVectors
}

// endregion: Outputs

// region: Configs

// EncodeStats is what a call of any modality reports beside its outputs, overwritten by the call.
//
// Mirrors uform_encode_stats_t.
type EncodeStats struct {
	// Truncated counts the items cut at the model's context.
	Truncated uint
	// Tokens counts the tokens the call encoded, after truncation: bytes, patches, tubes or frames.
	Tokens uint
}

// The report the library writes in place matches its C twin byte for byte.
var _ = [1]byte{}[unsafe.Sizeof(EncodeStats{})-C.sizeof_uform_encode_stats_t]

// EncodeConfig holds the knobs of every encode verb; nil derives every field.
//
// Mirrors the knobs the uform_*_encode_t structures share.
type EncodeConfig struct {
	// Progress hears the items encoded and may stop the call.
	Progress ProgressCallback
	// ProgressSteps is the reports the call makes at most; zero derives ten.
	ProgressSteps uint
	// Stats is the report the call overwrites, kept by the caller until it is final; nil skips it.
	Stats *EncodeStats
}

// TextChooseConfig holds the knobs of TextChoose; nil derives every field.
//
// Mirrors the knobs of uform_text_choose_t.
type TextChooseConfig struct {
	// TemperatureGroups holds the question type of each item, below the model's
	// ChoiceTemperatureGroups; empty puts every item in group zero.
	TemperatureGroups []uint32
	// Progress hears the items scored and may stop the call.
	Progress ProgressCallback
	// ProgressSteps is the reports the call makes at most; zero derives ten.
	ProgressSteps uint
	// Stats is the report the call overwrites, kept by the caller until it is final; nil skips it.
	Stats *EncodeStats
}

// endregion: Configs

// region: Verbs

// TextEncode encodes UTF-8 texts through one forward, a token per byte, since models are
// tokenizer-free, keeping the surfaces outputs names as outputsDType in arena.
//
// Calls uform_text_encode.
func (on ModelOn) TextEncode(texts TapeView, outputs Outputs, outputsDType DType, arena *Arena,
	config *EncodeConfig) (Encoded, error) {
	var call callWithResult[Encoded]
	return block(&call, on.textEncode(&call, C.uform_completion_blocking_k, texts, outputs, outputsDType, arena, config))
}

// TextEncode submits ModelOn.TextEncode.
func (on ModelDeferredOn) TextEncode(texts TapeView, outputs Outputs, outputsDType DType, arena *Arena,
	config *EncodeConfig) (*Deferred[Encoded], error) {
	deferred := new(Deferred[Encoded])
	return submitted(deferred, on.textEncode(&deferred.call, C.uform_completion_deferred_k, texts, outputs, outputsDType, arena, config))
}

// TextChoose scores each item's legal choices, one byte each, after its UTF-8 state in texts,
// through one forward, answering one DTypeF32 probability per choice in arena, a softmax over the
// item's choices alone. A model without the byte decoder fails it with StatusUnsupported.
//
// Calls uform_text_choose.
func (on ModelOn) TextChoose(texts, choices TapeView, arena *Arena, config *TextChooseConfig) (Tape, error) {
	var call callWithResult[Tape]
	return block(&call, on.textChoose(&call, C.uform_completion_blocking_k, texts, choices, arena, config))
}

// TextChoose submits ModelOn.TextChoose.
func (on ModelDeferredOn) TextChoose(texts, choices TapeView, arena *Arena, config *TextChooseConfig) (*Deferred[Tape], error) {
	deferred := new(Deferred[Tape])
	return submitted(deferred, on.textChoose(&deferred.call, C.uform_completion_deferred_k, texts, choices, arena, config))
}

// ImageEncode decodes and encodes JPEG, PNG or WebP files; an undecodable file fails the call with
// StatusMalformed.
//
// Calls uform_image_encode.
func (on ModelOn) ImageEncode(images TapeView, outputs Outputs, outputsDType DType, arena *Arena,
	config *EncodeConfig) (Encoded, error) {
	var call callWithResult[Encoded]
	return block(&call, on.imageEncode(&call, C.uform_completion_blocking_k, images, outputs, outputsDType, arena, config))
}

// ImageEncode submits ModelOn.ImageEncode.
func (on ModelDeferredOn) ImageEncode(images TapeView, outputs Outputs, outputsDType DType, arena *Arena,
	config *EncodeConfig) (*Deferred[Encoded], error) {
	deferred := new(Deferred[Encoded])
	return submitted(deferred, on.imageEncode(&deferred.call, C.uform_completion_deferred_k, images, outputs, outputsDType, arena, config))
}

// ImageEncodePixels encodes decoded images of interleaved 8-bit RGB, item i holding heights[i] rows
// of widths[i] pixels; an item of another length fails with StatusShapeMismatch.
//
// Calls uform_image_encode_pixels.
func (on ModelOn) ImageEncodePixels(pixels TapeView, heights, widths []uint32, outputs Outputs,
	outputsDType DType, arena *Arena, config *EncodeConfig) (Encoded, error) {
	var call callWithResult[Encoded]
	return block(&call, on.imageEncodePixels(&call, C.uform_completion_blocking_k, pixels, heights, widths, outputs, outputsDType, arena, config))
}

// ImageEncodePixels submits ModelOn.ImageEncodePixels.
func (on ModelDeferredOn) ImageEncodePixels(pixels TapeView, heights, widths []uint32, outputs Outputs,
	outputsDType DType, arena *Arena, config *EncodeConfig) (*Deferred[Encoded], error) {
	deferred := new(Deferred[Encoded])
	return submitted(deferred, on.imageEncodePixels(&deferred.call, C.uform_completion_deferred_k, pixels, heights, widths, outputs, outputsDType, arena, config))
}

// VideoEncode decodes and encodes MP4 or WebM clips.
//
// Calls uform_video_encode.
func (on ModelOn) VideoEncode(videos TapeView, outputs Outputs, outputsDType DType, arena *Arena,
	config *EncodeConfig) (Encoded, error) {
	var call callWithResult[Encoded]
	return block(&call, on.videoEncode(&call, C.uform_completion_blocking_k, videos, outputs, outputsDType, arena, config))
}

// VideoEncode submits ModelOn.VideoEncode.
func (on ModelDeferredOn) VideoEncode(videos TapeView, outputs Outputs, outputsDType DType, arena *Arena,
	config *EncodeConfig) (*Deferred[Encoded], error) {
	deferred := new(Deferred[Encoded])
	return submitted(deferred, on.videoEncode(&deferred.call, C.uform_completion_deferred_k, videos, outputs, outputsDType, arena, config))
}

// AudioEncode decodes and encodes WAV, FLAC, MP3 or Opus recordings, resampled to mono.
//
// Calls uform_audio_encode.
func (on ModelOn) AudioEncode(recordings TapeView, outputs Outputs, outputsDType DType, arena *Arena,
	config *EncodeConfig) (Encoded, error) {
	var call callWithResult[Encoded]
	return block(&call, on.audioEncode(&call, C.uform_completion_blocking_k, recordings, outputs, outputsDType, arena, config))
}

// AudioEncode submits ModelOn.AudioEncode.
func (on ModelDeferredOn) AudioEncode(recordings TapeView, outputs Outputs, outputsDType DType, arena *Arena,
	config *EncodeConfig) (*Deferred[Encoded], error) {
	deferred := new(Deferred[Encoded])
	return submitted(deferred, on.audioEncode(&deferred.call, C.uform_completion_deferred_k, recordings, outputs, outputsDType, arena, config))
}

// AudioEncodeSamples encodes decoded mono DTypeF32 recordings sharing one sampleRate, resampled
// to the model's rate where it differs.
//
// Calls uform_audio_encode_samples.
func (on ModelOn) AudioEncodeSamples(samples TapeView, sampleRate uint32, outputs Outputs, outputsDType DType,
	arena *Arena, config *EncodeConfig) (Encoded, error) {
	var call callWithResult[Encoded]
	return block(&call, on.audioEncodeSamples(&call, C.uform_completion_blocking_k, samples, sampleRate, outputs, outputsDType, arena, config))
}

// AudioEncodeSamples submits ModelOn.AudioEncodeSamples.
func (on ModelDeferredOn) AudioEncodeSamples(samples TapeView, sampleRate uint32, outputs Outputs,
	outputsDType DType, arena *Arena, config *EncodeConfig) (*Deferred[Encoded], error) {
	deferred := new(Deferred[Encoded])
	return submitted(deferred, on.audioEncodeSamples(&deferred.call, C.uform_completion_deferred_k, samples, sampleRate, outputs, outputsDType, arena, config))
}

// endregion: Verbs

// region: Calls

func (receiver modelReceiver) textEncode(request *callWithResult[Encoded], completion C.uform_completion_t, texts TapeView,
	outputs Outputs, outputsDType DType, arena *Arena, config *EncodeConfig) error {
	options := configOf(config)
	model, executor, outputsArena, err := receiver.lowerInto(&request.kept, arena)
	if err != nil {
		return err
	}
	arguments := open[C.uform_text_encode_t](request)
	embeddings, states, tokenVectors := surfaces(outputs, request.result, texts.Entries(), request.stamp(arena, outputsArena))
	*arguments = C.uform_text_encode_t{
		model:         model,
		executor:      executor,
		outcome:       request.outcome(),
		completion:    completion,
		count:         C.size_t(texts.Entries()),
		texts:         texts.lower(&request.call),
		embeddings:    embeddings,
		states:        states,
		token_vectors: tokenVectors,
		arena:         outputsArena,
		outputs_dtype: C.uform_dtype_t(outputsDType),
		progress:      request.progress(options.Progress, options.ProgressSteps),
		stats:         (*C.uform_encode_stats_t)(request.optional(unsafe.Pointer(options.Stats))),
	}
	C.uform_text_encode(arguments)
	return nil
}

func (receiver modelReceiver) textChoose(request *callWithResult[Tape], completion C.uform_completion_t, texts, choices TapeView,
	arena *Arena, config *TextChooseConfig) error {
	options := configOf(config)
	model, executor, outputsArena, err := receiver.lowerInto(&request.kept, arena)
	if err != nil {
		return err
	}
	// The call has one count, so only this side sees the texts, the choices and the groups disagree.
	if choices.Entries() != texts.Entries() ||
		(len(options.TemperatureGroups) != 0 && uint(len(options.TemperatureGroups)) != texts.Entries()) {
		return fail(StatusShapeMismatch, "every item needs its choices and, if any, one group")
	}
	arguments := open[C.uform_text_choose_t](request)
	request.result.count, request.result.arena = texts.Entries(), request.stamp(arena, outputsArena)
	*arguments = C.uform_text_choose_t{
		model:              model,
		executor:           executor,
		outcome:            request.outcome(),
		completion:         completion,
		count:              C.size_t(texts.Entries()),
		texts:              texts.lower(&request.call),
		choices:            choices.lower(&request.call),
		temperature_groups: request.uint32s(options.TemperatureGroups),
		probabilities:      &request.result.raw,
		arena:              outputsArena,
		progress:           request.progress(options.Progress, options.ProgressSteps),
		stats:              (*C.uform_encode_stats_t)(request.optional(unsafe.Pointer(options.Stats))),
	}
	C.uform_text_choose(arguments)
	return nil
}

func (receiver modelReceiver) imageEncode(request *callWithResult[Encoded], completion C.uform_completion_t, images TapeView,
	outputs Outputs, outputsDType DType, arena *Arena, config *EncodeConfig) error {
	options := configOf(config)
	model, executor, outputsArena, err := receiver.lowerInto(&request.kept, arena)
	if err != nil {
		return err
	}
	arguments := open[C.uform_image_encode_t](request)
	embeddings, states, tokenVectors := surfaces(outputs, request.result, images.Entries(), request.stamp(arena, outputsArena))
	*arguments = C.uform_image_encode_t{
		model:         model,
		executor:      executor,
		outcome:       request.outcome(),
		completion:    completion,
		count:         C.size_t(images.Entries()),
		images:        images.lower(&request.call),
		embeddings:    embeddings,
		states:        states,
		token_vectors: tokenVectors,
		arena:         outputsArena,
		outputs_dtype: C.uform_dtype_t(outputsDType),
		progress:      request.progress(options.Progress, options.ProgressSteps),
		stats:         (*C.uform_encode_stats_t)(request.optional(unsafe.Pointer(options.Stats))),
	}
	C.uform_image_encode(arguments)
	return nil
}

func (receiver modelReceiver) imageEncodePixels(request *callWithResult[Encoded], completion C.uform_completion_t, pixels TapeView,
	heights, widths []uint32, outputs Outputs, outputsDType DType, arena *Arena, config *EncodeConfig) error {
	options := configOf(config)
	model, executor, outputsArena, err := receiver.lowerInto(&request.kept, arena)
	if err != nil {
		return err
	}
	// The call has one count, so only this side sees the pixels and their shapes disagree.
	if uint(len(heights)) != pixels.Entries() || uint(len(widths)) != pixels.Entries() {
		return fail(StatusShapeMismatch, "every item needs one height and one width")
	}
	arguments := open[C.uform_image_encode_pixels_t](request)
	embeddings, states, tokenVectors := surfaces(outputs, request.result, pixels.Entries(), request.stamp(arena, outputsArena))
	*arguments = C.uform_image_encode_pixels_t{
		model:         model,
		executor:      executor,
		outcome:       request.outcome(),
		completion:    completion,
		count:         C.size_t(pixels.Entries()),
		pixels:        pixels.lower(&request.call),
		heights:       request.uint32s(heights),
		widths:        request.uint32s(widths),
		embeddings:    embeddings,
		states:        states,
		token_vectors: tokenVectors,
		arena:         outputsArena,
		outputs_dtype: C.uform_dtype_t(outputsDType),
		progress:      request.progress(options.Progress, options.ProgressSteps),
		stats:         (*C.uform_encode_stats_t)(request.optional(unsafe.Pointer(options.Stats))),
	}
	C.uform_image_encode_pixels(arguments)
	return nil
}

func (receiver modelReceiver) videoEncode(request *callWithResult[Encoded], completion C.uform_completion_t, videos TapeView,
	outputs Outputs, outputsDType DType, arena *Arena, config *EncodeConfig) error {
	options := configOf(config)
	model, executor, outputsArena, err := receiver.lowerInto(&request.kept, arena)
	if err != nil {
		return err
	}
	arguments := open[C.uform_video_encode_t](request)
	embeddings, states, tokenVectors := surfaces(outputs, request.result, videos.Entries(), request.stamp(arena, outputsArena))
	*arguments = C.uform_video_encode_t{
		model:         model,
		executor:      executor,
		outcome:       request.outcome(),
		completion:    completion,
		count:         C.size_t(videos.Entries()),
		videos:        videos.lower(&request.call),
		embeddings:    embeddings,
		states:        states,
		token_vectors: tokenVectors,
		arena:         outputsArena,
		outputs_dtype: C.uform_dtype_t(outputsDType),
		progress:      request.progress(options.Progress, options.ProgressSteps),
		stats:         (*C.uform_encode_stats_t)(request.optional(unsafe.Pointer(options.Stats))),
	}
	C.uform_video_encode(arguments)
	return nil
}

func (receiver modelReceiver) audioEncode(request *callWithResult[Encoded], completion C.uform_completion_t, recordings TapeView,
	outputs Outputs, outputsDType DType, arena *Arena, config *EncodeConfig) error {
	options := configOf(config)
	model, executor, outputsArena, err := receiver.lowerInto(&request.kept, arena)
	if err != nil {
		return err
	}
	arguments := open[C.uform_audio_encode_t](request)
	embeddings, states, tokenVectors := surfaces(outputs, request.result, recordings.Entries(), request.stamp(arena, outputsArena))
	*arguments = C.uform_audio_encode_t{
		model:         model,
		executor:      executor,
		outcome:       request.outcome(),
		completion:    completion,
		count:         C.size_t(recordings.Entries()),
		recordings:    recordings.lower(&request.call),
		embeddings:    embeddings,
		states:        states,
		token_vectors: tokenVectors,
		arena:         outputsArena,
		outputs_dtype: C.uform_dtype_t(outputsDType),
		progress:      request.progress(options.Progress, options.ProgressSteps),
		stats:         (*C.uform_encode_stats_t)(request.optional(unsafe.Pointer(options.Stats))),
	}
	C.uform_audio_encode(arguments)
	return nil
}

func (receiver modelReceiver) audioEncodeSamples(request *callWithResult[Encoded], completion C.uform_completion_t, samples TapeView,
	sampleRate uint32, outputs Outputs, outputsDType DType, arena *Arena, config *EncodeConfig) error {
	options := configOf(config)
	model, executor, outputsArena, err := receiver.lowerInto(&request.kept, arena)
	if err != nil {
		return err
	}
	arguments := open[C.uform_audio_encode_samples_t](request)
	embeddings, states, tokenVectors := surfaces(outputs, request.result, samples.Entries(), request.stamp(arena, outputsArena))
	*arguments = C.uform_audio_encode_samples_t{
		model:         model,
		executor:      executor,
		outcome:       request.outcome(),
		completion:    completion,
		count:         C.size_t(samples.Entries()),
		samples:       samples.lower(&request.call),
		sample_rate:   C.uint32_t(sampleRate),
		embeddings:    embeddings,
		states:        states,
		token_vectors: tokenVectors,
		arena:         outputsArena,
		outputs_dtype: C.uform_dtype_t(outputsDType),
		progress:      request.progress(options.Progress, options.ProgressSteps),
		stats:         (*C.uform_encode_stats_t)(request.optional(unsafe.Pointer(options.Stats))),
	}
	C.uform_audio_encode_samples(arguments)
	return nil
}

// endregion: Calls
