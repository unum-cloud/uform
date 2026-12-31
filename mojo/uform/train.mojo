"""Training on the GPU: the mesh joining a run's processes, and the trainer stepping one model across them.

A `Mesh` is one process's place among the processes of a run, made once and shared by every
trainer over the same executor. A `Trainer` owns the replicas, gradients, optimizer moments, heads
and temperatures on its executor's devices. Both are made over a VRAM executor, and a build without
the NVIDIA trainer answers every training verb with `UNSUPPORTED`.

The trainer's verbs follow the model's: `trainer.on(executor)` blocks on an executor and
`trainer.deferred(executor)` answers a `Deferred`. The trainer has no calling-thread receiver,
since every one of its verbs runs on the devices of the executor it was made over.

File: mojo/uform/train.mojo
Author: Ash Vardanian
Date: November 8, 2026
"""

from std.ffi import c_int, c_size_t
from std.memory import ArcPointer, stack_allocation

from uform.library import Library
from uform.types import (
    Address,
    Arena,
    BytesView,
    BytesViewArguments,
    Call,
    Completion,
    Deferred,
    Error,
    Executor,
    GPUClass,
    NULL_ADDRESS,
    Outcome,
    Progress,
    Rows,
    RowsViewArguments,
    ScalarKind,
    Status,
    TapeView,
    TapeViewArguments,
    Unwritten,
    Verb,
    _Spawned,
    _anchor,
    _array,
    _block,
    _cross,
    _refuse,
    _served,
    _slot,
)

# region Vocabulary


@fieldwise_init
struct Modality(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """What the bytes of one training item hold, `uform_modality_t`."""

    var code: c_int
    """The raw `uform_modality_t` value the ABI exchanges."""
    comptime TEXT = Self(0)
    """UTF-8 text, a byte per token."""
    comptime IMAGE = Self(1)
    """A JPEG, PNG or WebP file."""
    comptime VIDEO = Self(2)
    """An MP4 or WebM file."""
    comptime AUDIO = Self(3)
    """A WAV, FLAC, MP3 or Opus file."""


@fieldwise_init
struct Objective(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Which losses a step relaxes, `uform_objective_t`."""

    var code: c_int
    """The raw `uform_objective_t` value the ABI exchanges."""
    comptime MASKED = Self(0)
    """Masked reconstruction alone."""
    comptime CONTRASTIVE = Self(1)
    """The pairwise contrastive loss alone."""
    comptime JOINT = Self(2)
    """Both, joined at the final-norm states."""


@fieldwise_init
struct Negatives(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Which pairs the contrastive loss pushes apart, `uform_negatives_t`."""

    var code: c_int
    """The raw `uform_negatives_t` value the ABI exchanges."""
    comptime AMBIENT = Self(0)
    """Repel edges, and every pair no edge names at the ambient weight."""
    comptime NAMED = Self(1)
    """Repel edges alone."""


@fieldwise_init
struct PairLossForm(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How a contrastive term turns a row of scores into forces, `uform_pair_loss_form_t`."""

    var code: c_int
    """The raw `uform_pair_loss_form_t` value the ABI exchanges."""
    comptime DERIVED = Self(0)
    """The term's own form: sigmoid for pooled vertices, ranked for token vectors."""
    comptime BALANCED = Self(1)
    """The sigmoid cross-entropy of every cell, its attract and repel halves normalized apart."""
    comptime RANKED = Self(2)
    """The sigmoid cross-entropy of every positive's score over every negative's."""
    comptime SIGMOID = Self(3)
    """SigLIP's sigmoid cross-entropy of every cell, each repel weighed like an attract."""


@fieldwise_init
struct LateInteractionSide(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Which side of a late-interaction score an item takes, `uform_late_interaction_side_t`."""

    var code: c_int
    """The raw `uform_late_interaction_side_t` value the ABI exchanges."""
    comptime NONE = Self(0)
    """The item takes no part in late interaction."""
    comptime QUERY = Self(1)
    """The item's tokens score the documents it attracts and repels."""
    comptime DOCUMENT = Self(2)
    """The item's tokens are scored by the queries naming it."""
    comptime QUERY_AND_DOCUMENT = Self(3)
    """The item plays both sides."""


@fieldwise_init
struct MultimemTier(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How a mesh's NVLink domains reduce, `uform_multimem_tier_t`."""

    var code: c_int
    """The raw `uform_multimem_tier_t` value the ABI exchanges."""
    comptime SWITCH_REDUCED = Self(0)
    """The NVLink switch reduces through multicast memory."""
    comptime PEER_READ = Self(1)
    """Every member reads its peers in a fixed order, where multicast is absent."""


# endregion Vocabulary

# region Geometry


@fieldwise_init
struct ImageShape(ImplicitlyCopyable):
    """The image slice of a batch envelope, `uform_image_shape_t`; a zero `patch_side` leaves images out."""

    var patch_side: c_size_t
    """The square patch side images tile into, in pixels."""
    var channels: c_size_t
    """Channels every pixel has; zero derives four."""

    def __init__(out self, *, patch_side: Int = 0, channels: Int = 0):
        """Names only the fields that differ from the derived ones."""
        self.patch_side = c_size_t(patch_side)
        self.channels = c_size_t(channels)


@fieldwise_init
struct VideoShape(ImplicitlyCopyable):
    """The video slice of a batch envelope, `uform_video_shape_t`; a zero `patch_side` leaves video out."""

    var patch_side: c_size_t
    """The square patch side one tube tiles into, in pixels."""
    var tube_frames: c_size_t
    """Frames one tube folds ahead of its patch; zero derives two."""
    var frame_stride: c_size_t
    """Source frames between sampled ones; zero spreads them over the whole clip."""
    var channels: c_size_t
    """Channels every pixel has; zero derives three."""

    def __init__(out self, *, patch_side: Int = 0, tube_frames: Int = 0, frame_stride: Int = 0, channels: Int = 0):
        """Names only the fields that differ from the derived ones."""
        self.patch_side = c_size_t(patch_side)
        self.tube_frames = c_size_t(tube_frames)
        self.frame_stride = c_size_t(frame_stride)
        self.channels = c_size_t(channels)


@fieldwise_init
struct AudioShape(ImplicitlyCopyable):
    """The audio slice of a batch envelope, `uform_audio_shape_t`; a zero `chunk_samples` leaves audio out."""

    var chunk_samples: c_size_t
    """Raw samples per frame, the fan-in of the learned frontend."""
    var sample_rate: c_size_t
    """The mono rate every recording is resampled to; zero derives 16000."""

    def __init__(out self, *, chunk_samples: Int = 0, sample_rate: Int = 0):
        """Names only the fields that differ from the derived ones."""
        self.chunk_samples = c_size_t(chunk_samples)
        self.sample_rate = c_size_t(sample_rate)


@fieldwise_init
struct BatchShape(ImplicitlyCopyable):
    """What one device's step holds at most, whatever the modality mix, `uform_batch_shape_t`."""

    var max_rows_per_device: c_size_t
    """Rows one device's step packs."""
    var max_segments_per_device: c_size_t
    """Items one device's step holds across all its rows, which is also its pooling axis."""
    var max_columns_per_row: c_size_t
    """Positions one row spans, the sequence length."""
    var max_cliques_per_device: c_size_t
    """Cliques one device's step holds; zero keeps every item its own routing unit."""
    var max_choices_per_item: c_size_t
    """Legal bytes one item offers to choose from at most; zero makes no choices."""
    var image: ImageShape
    """The image geometry."""
    var video: VideoShape
    """The video geometry."""
    var audio: AudioShape
    """The audio geometry."""

    def __init__(
        out self,
        *,
        max_rows_per_device: Int = 0,
        max_segments_per_device: Int = 0,
        max_columns_per_row: Int = 0,
        max_cliques_per_device: Int = 0,
        max_choices_per_item: Int = 0,
        image: ImageShape = ImageShape(),
        video: VideoShape = VideoShape(),
        audio: AudioShape = AudioShape(),
    ):
        """Names only the fields that differ from the derived ones."""
        self.max_rows_per_device = c_size_t(max_rows_per_device)
        self.max_segments_per_device = c_size_t(max_segments_per_device)
        self.max_columns_per_row = c_size_t(max_columns_per_row)
        self.max_cliques_per_device = c_size_t(max_cliques_per_device)
        self.max_choices_per_item = c_size_t(max_choices_per_item)
        self.image = image
        self.video = video
        self.audio = audio


# endregion Geometry

# region Losses


@fieldwise_init
struct Masking(Defaultable, ImplicitlyCopyable):
    """How the masked objective corrupts a batch and weighs its heads, `uform_masking_t`; start from
    `Library.masking_defaults`, as zero is a value."""

    var token_mask_probability: Float32
    """Fraction of text positions covered by spans; 0.15. Zero is refused beside a text weight."""
    var token_mean_span: Float32
    """Mean geometric span length in bytes; 16. Zero is refused."""
    var replace_fraction: Float32
    """Of covered positions, the share shown as MASK; 0.8."""
    var random_fraction: Float32
    """Of covered positions, the share replaced by a random byte; 0.1."""
    var image_mask_ratio: Float32
    """Fraction of image patches masked; 0.75. Zero is refused beside an image weight."""
    var video_mask_ratio: Float32
    """Fraction of video tubes masked; 0.75. Zero is refused beside a video weight."""
    var audio_mask_ratio: Float32
    """Fraction of audio frames masked; 0.75. Zero is refused beside an audio weight."""
    var text_weight: Float32
    """The weight of the text head; 1. Zero switches it off."""
    var image_weight: Float32
    """The weight of the image head; 1. Zero switches it off."""
    var video_weight: Float32
    """The weight of the video head; 1. Zero switches it off."""
    var audio_weight: Float32
    """The weight of the audio head; 1. Zero switches it off."""

    def __init__(out self):
        """Zeroes every field, which switches every head off."""
        self = Self(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)


@fieldwise_init
struct LateInteraction(Defaultable, ImplicitlyCopyable):
    """How the late-interaction loss scores per-token vectors, `uform_late_interaction_t`; start from
    `Library.late_interaction_defaults`, while every size left at zero derives."""

    var weight: Float32
    """The loss weight; zero trains no token head."""
    var width: c_size_t
    """The token vectors' width, a multiple of 8; 128."""
    var inverse_temperature: Float32
    """The starting inverse temperature of every contrastive group; 1. Zero is refused beside a weight."""
    var bias: Float32
    """The starting logit bias of every contrastive group; zero."""
    var max_query_span: c_size_t
    """Tokens one query segment contributes at most; 64."""
    var max_query_tokens_per_device: c_size_t
    """Query token rows one device's step holds at most."""
    var max_documents_per_device: c_size_t
    """Document segments one device's step holds at most."""
    var max_document_tokens_per_device: c_size_t
    """Document token rows one device's step holds at most."""
    var pair_loss: PairLossForm
    """The pair loss over each query's row of hard MaxSim scores; ranked."""

    def __init__(out self):
        """Zeroes every field, which trains no token head."""
        self = Self(0, 0, 0, 0, 0, 0, 0, 0, PairLossForm.DERIVED)


@fieldwise_init
struct Choices(Defaultable, ImplicitlyCopyable):
    """The calibrated choices over the byte decoder, `uform_choices_t`; start from
    `Library.choices_defaults`."""

    var weight: Float32
    """The loss weight; zero trains no choices."""
    var brier_weight: Float32
    """The Brier term's weight beside the soft cross-entropy; 0.5. Zero leaves the cross-entropy alone."""

    def __init__(out self):
        """Zeroes every field, which trains no choices."""
        self = Self(0, 0)


@fieldwise_init
struct Schedule(Defaultable, ImplicitlyCopyable):
    """The learning-rate schedule, a linear warmup then a cosine decay, `uform_schedule_t`; start from
    `Library.schedule_defaults`."""

    var learning_rate: Float32
    """The peak learning rate; 5e-4. Zero is refused."""
    var min_learning_rate: Float32
    """The floor the cosine settles at; 1e-5. Zero decays the rate to nothing."""
    var warmup_steps: c_size_t
    """Steps from zero to the peak; zero derives a tenth of `steps`, at most 400."""
    var steps: c_size_t
    """Steps the run takes across resumes, which the cosine spans; zero is refused."""

    def __init__(out self):
        """Zeroes every field, which a run is refused with."""
        self = Self(0, 0, 0, 0)


# endregion Losses

# region Reports


@fieldwise_init
struct TrainerStepStats(Defaultable, ImplicitlyCopyable):
    """What a step reports, every loss its world mean, `uform_trainer_step_stats_t`."""

    var step: c_size_t
    """The optimizer step the call applied, counted from one across resumes."""
    var learning_rate: Float32
    """The learning rate it applied."""
    var loss: Float32
    """The total loss the step minimized."""
    var contrastive_loss: Float32
    """The contrastive term; zero when the objective is masked alone."""
    var masked_text_loss: Float32
    """The text reconstruction term, before its weight."""
    var masked_image_loss: Float32
    """The image reconstruction term, before its weight."""
    var masked_video_loss: Float32
    """The video reconstruction term, before its weight."""
    var masked_audio_loss: Float32
    """The audio reconstruction term, before its weight."""
    var late_interaction_loss: Float32
    """The late-interaction term, weighted."""
    var choices_loss: Float32
    """The choices term over the items that made a choice, before its weight."""
    var truncated: c_size_t
    """Items cut at a row's width."""
    var dropped: c_size_t
    """Segments dropped whole for lack of room, since the last step that read its stats."""

    def __init__(out self):
        """Zeroes every field, which is what a failed step leaves."""
        self = Self(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)


@fieldwise_init
struct MeshDescription(Defaultable, ImplicitlyCopyable):
    """What a mesh reports about itself, `uform_mesh_description_t`."""

    var gpus_per_host_domain: c_size_t
    """GPUs one process drives."""
    var gpus_per_multimem_domain: c_size_t
    """GPUs one NVLink domain spans."""
    var gpus_per_colocated_domain: c_size_t
    """GPUs in the whole run."""
    var host_domain_index: c_size_t
    """This process's index among the run's processes."""
    var first_gpu_index: c_size_t
    """The run-wide index of this process's first GPU, where its share of a sharded dataset begins."""
    var multimem_tier: MultimemTier
    """How its NVLink domains reduce."""
    var gpu_class: GPUClass
    """The class every GPU of the run dispatches as."""

    def __init__(out self):
        """Zeroes every field, which is what a failed report leaves."""
        self = Self(0, 0, 0, 0, 0, MultimemTier.SWITCH_REDUCED, GPUClass.UNKNOWN)


# endregion Reports

# region Configs


@fieldwise_init
struct ContrastiveArguments(ImplicitlyCopyable):
    """`uform_contrastive_t`, laid out as the ABI declares it."""

    var matryoshka_dimensions: Optional[Pointer[c_size_t, ImmUntrackedOrigin]]
    var matryoshka_dimensions_count: c_size_t
    var temperature_groups: c_size_t
    var inverse_temperature: Float32
    var bias: Float32
    var negatives: Negatives
    var ambient_repulsion_weight: Float32
    var max_edges_per_device: c_size_t
    var pair_loss: PairLossForm


@fieldwise_init
struct Contrastive(Copyable, Defaultable, Movable):
    """How the contrastive loss scores the pooled embeddings, `uform_contrastive_t`; start from
    `Library.contrastive_defaults`."""

    var matryoshka_dimensions: List[c_size_t]
    """Matryoshka prefix widths, strictly ascending, each a multiple of 8, at most 8; empty scores the
    full width alone."""
    var temperature_groups: Int
    """Learnable inverse temperature and bias pairs, one per group a step's items select; one."""
    var inverse_temperature: Float32
    """The starting inverse temperature of every group; 10 under the sigmoid form, else 1. Zero is refused."""
    var bias: Float32
    """The starting logit bias of every group; -10 under the sigmoid form, else zero."""
    var negatives: Negatives
    """Which pairs repel."""
    var ambient_repulsion_weight: Float32
    """The weight of every pair no edge names, under `Negatives.AMBIENT`; 1. Zero is refused there."""
    var max_edges_per_device: Int
    """Edges one device's step names per edge set at most; zero derives it."""
    var pair_loss: PairLossForm
    """The pair loss over each anchor's row; sigmoid."""

    def __init__(out self):
        """Zeroes every field, which a run that contrasts is refused with."""
        self = Self(List[c_size_t](), 0, 0, 0, Negatives.AMBIENT, 0, 0, PairLossForm.DERIVED)

    def _arguments(self) -> ContrastiveArguments:
        """The C layout, pointing at `matryoshka_dimensions`, read only during the call."""
        return ContrastiveArguments(
            _array(Span(self.matryoshka_dimensions)),
            c_size_t(len(self.matryoshka_dimensions)),
            c_size_t(self.temperature_groups),
            self.inverse_temperature,
            self.bias,
            self.negatives,
            self.ambient_repulsion_weight,
            c_size_t(self.max_edges_per_device),
            self.pair_loss,
        )


@fieldwise_init
struct MeshOptionsArguments(ImplicitlyCopyable):
    """`uform_mesh_options_t`, laid out as the ABI declares it."""

    var host_domain_index: c_size_t
    var host_domain_count: c_size_t
    var gpus_per_multimem_domain: c_size_t
    var directory: BytesViewArguments
    var job: BytesViewArguments
    var timeout_seconds: Float64


@fieldwise_init
struct MeshOptions(Copyable, Defaultable, Movable):
    """Where this process sits among the processes training one model, and how they meet,
    `uform_mesh_options_t`."""

    var host_domain_index: Int
    """This process's index among `host_domain_count`."""
    var host_domain_count: Int
    """Processes in the run, one per host; zero derives one, a run with no peers."""
    var gpus_per_multimem_domain: Int
    """GPUs one NVLink multicast domain spans; zero derives the host."""
    var directory: String
    """The directory every host sees, where processes exchange their facts; required with peers."""
    var job: String
    """The run's unique name inside `directory`; required with peers."""
    var timeout_seconds: Float64
    """Seconds any wait for a peer lasts before the call fails; zero derives 120."""

    def __init__(out self):
        """A run with no peers."""
        self = Self(0, 0, 0, String(), String(), 0)


@fieldwise_init
struct TrainerInitVRAMConfig[progress_origin: MutOrigin = MutUntrackedOrigin](Copyable, Defaultable, Movable):
    """The geometry, objective and starting point of a run, `uform_trainer_init_vram_t`.

    Parameters:
        progress_origin: The origin of the progress handler's state.
    """

    var resume: String
    """The checkpoint path to continue from, at its saved step; empty starts from `seed`."""
    var depth: Int
    """Transformer blocks stacked."""
    var hidden: Int
    """Embedding width, a multiple of 128."""
    var batch: BatchShape
    """What one device's step holds at most."""
    var objective: Objective
    """Which losses a step relaxes."""
    var masking: Masking
    """The masked objective's corruption and weights, read unless the objective is contrastive alone."""
    var contrastive: Contrastive
    """The contrastive loss's scoring, read unless the objective is masked alone."""
    var late_interaction: LateInteraction
    """The late-interaction loss beside the pooled one, read when its weight is positive."""
    var choices: Choices
    """The calibrated choices, read when its weight is positive."""
    var schedule: Schedule
    """The learning-rate schedule."""
    var mesh: Optional[Mesh]
    """The mesh made over the same executor, which the trainer then shares; absent runs this process alone."""
    var seed: UInt64
    """The base of every keyed draw: initialization, corruption and the shuffle."""
    var progress: Progress[Self.progress_origin]
    """Reports the tensors placed on a resume, and stops the call where it says to."""

    def __init__(out self):
        """Zeroes every field, so a run starts each loss and the schedule from the `Library`'s defaults."""
        self = Self(
            String(),
            0,
            0,
            BatchShape(),
            Objective.MASKED,
            Masking(),
            Contrastive(),
            LateInteraction(),
            Choices(),
            Schedule(),
            None,
            0,
            Progress[Self.progress_origin](),
        )


@fieldwise_init
struct EdgesViewArguments(ImplicitlyCopyable):
    """`uform_edges_view_t`, laid out as the ABI declares it."""

    var offsets: Optional[Pointer[c_size_t, ImmUntrackedOrigin]]
    var ids: Optional[Pointer[UInt32, ImmUntrackedOrigin]]
    var weights: Optional[Pointer[Float32, ImmUntrackedOrigin]]


@fieldwise_init
struct RelationsViewArguments(ImplicitlyCopyable):
    """`uform_relations_view_t`, laid out as the ABI declares it."""

    var attract: EdgesViewArguments
    var repel: EdgesViewArguments
    var ignore: EdgesViewArguments


@fieldwise_init
struct Edges[origin: ImmOrigin = ImmUntrackedOrigin](Defaultable, ImplicitlyCopyable):
    """One edge set over a step's items as compressed sparse rows; empty offsets name no edges.

    Parameters:
        origin: The caller's offsets, IDs and weights, kept alive for as long as the edges are used.
    """

    var offsets: Span[c_size_t, Self.origin]
    """The step's count plus one non-decreasing offsets into `ids`."""
    var ids: Span[UInt32, Self.origin]
    """Item `i` links to items `ids[offsets[i]]` up to `ids[offsets[i + 1]]`, ascending within each run."""
    var weights: Span[Float32, Self.origin]
    """The weight of each edge, paired with `ids`; empty weighs every edge one."""

    def __init__(out self):
        """Names no edges."""
        self = Self(Span[c_size_t, Self.origin](), Span[UInt32, Self.origin](), Span[Float32, Self.origin]())

    @staticmethod
    def of[
        offsets_origin: ImmOrigin, ids_origin: ImmOrigin, weights_origin: ImmOrigin, //
    ](
        offsets: Span[c_size_t, offsets_origin], ids: Span[UInt32, ids_origin], weights: Span[Float32, weights_origin]
    ) -> Edges[ImmOrigin(origin_of(_anchor[offsets_origin](), _anchor[ids_origin](), _anchor[weights_origin]()))]:
        """Points at the caller's three arrays of one edge set; an empty `weights` weighs every edge one."""
        comptime combined = ImmOrigin(
            origin_of(_anchor[offsets_origin](), _anchor[ids_origin](), _anchor[weights_origin]())
        )
        return Edges[combined](offsets, ids, weights)

    def _arguments(self) -> EdgesViewArguments:
        """The C layout, erased inside the verb that reads it."""
        return EdgesViewArguments(_array(self.offsets), _array(self.ids), _array(self.weights))


@fieldwise_init
struct Relations[origin: ImmOrigin = ImmUntrackedOrigin](Defaultable, ImplicitlyCopyable):
    """The contrastive targets of one step, resolved per pair in this order: a pair `ignore` names is
    skipped, one `attract` names pulls together, one `repel` names pushes apart, and every other pair
    follows the run's negatives. An item with no attract edge pushes its repels apart under
    `PairLossForm.BALANCED` alone, as the other forms weigh them against its attracts.

    Parameters:
        origin: The caller's edge sets, kept alive for as long as the relations are used.
    """

    var attract: Edges[Self.origin]
    """Pairs pulled together."""
    var repel: Edges[Self.origin]
    """Pairs pushed apart."""
    var ignore: Edges[Self.origin]
    """Pairs skipped, like known false negatives; their weights are not read."""

    def __init__(out self):
        """Names no pairs."""
        self = Self(Edges[Self.origin](), Edges[Self.origin](), Edges[Self.origin]())

    @staticmethod
    def of[
        attract_origin: ImmOrigin, repel_origin: ImmOrigin, ignore_origin: ImmOrigin, //
    ](
        attract: Edges[attract_origin],
        repel: Edges[repel_origin] = Edges(),
        ignore: Edges[ignore_origin] = Edges(),
    ) -> Relations[ImmOrigin(origin_of(_anchor[attract_origin](), _anchor[repel_origin](), _anchor[ignore_origin]()))]:
        """Gathers the three edge sets of one step."""
        comptime combined = ImmOrigin(
            origin_of(_anchor[attract_origin](), _anchor[repel_origin](), _anchor[ignore_origin]())
        )
        return Relations[combined](
            Edges[combined](attract.offsets, attract.ids, attract.weights),
            Edges[combined](repel.offsets, repel.ids, repel.weights),
            Edges[combined](ignore.offsets, ignore.ids, ignore.weights),
        )

    def _arguments(self) -> RelationsViewArguments:
        """The C layout, erased inside the verb that reads it."""
        return RelationsViewArguments(self.attract._arguments(), self.repel._arguments(), self.ignore._arguments())


struct TrainerStepConfig[
    cliques_origin: ImmOrigin = ImmUntrackedOrigin,
    groups_origin: ImmOrigin = ImmUntrackedOrigin,
    sides_origin: ImmOrigin = ImmUntrackedOrigin,
    choices_origin: ImmOrigin = ImmUntrackedOrigin,
    targets_origin: ImmOrigin = ImmUntrackedOrigin,
    relations_origin: ImmOrigin = ImmUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
](ImplicitlyCopyable):
    """The routing, targets and report slot of a training step, `uform_trainer_step_t`; every array is
    optional and, when given, holds one entry per item."""

    var cliques: Span[UInt32, Self.cliques_origin]
    """The clique of each item, items sharing a clique landing on one device; empty keeps every item its own."""
    var temperature_groups: Span[UInt32, Self.groups_origin]
    """The temperature group of each item; empty puts every item in group zero."""
    var sides: Span[LateInteractionSide, Self.sides_origin]
    """The late-interaction side of each item; empty makes every item `LateInteractionSide.NONE`."""
    var choices: Optional[TapeView[Self.choices_origin]]
    """Each item's legal choices, one byte each, as `text_choose` reads them; absent makes no choices."""
    var choice_targets: Optional[TapeView[Self.targets_origin]]
    """The target probability of each choice, `F32`, as `text_choose` answers them; read with `choices`."""
    var relations: Relations[Self.relations_origin]
    """The contrastive targets, read unless the objective is masked alone."""
    var outputs_dtype: ScalarKind
    """The dtype the pooled embeddings land as, read only with an arena."""
    var stats: Optional[Pointer[TrainerStepStats, Self.stats_origin]]
    """Receives the losses, overwritten by the call; absent skips their readback too."""

    def __init__(
        out self,
        *,
        cliques: Span[UInt32, Self.cliques_origin] = Span[UInt32, Self.cliques_origin](),
        temperature_groups: Span[UInt32, Self.groups_origin] = Span[UInt32, Self.groups_origin](),
        sides: Span[LateInteractionSide, Self.sides_origin] = Span[LateInteractionSide, Self.sides_origin](),
        choices: Optional[TapeView[Self.choices_origin]] = Optional[TapeView[Self.choices_origin]](),
        choice_targets: Optional[TapeView[Self.targets_origin]] = Optional[TapeView[Self.targets_origin]](),
        relations: Relations[Self.relations_origin] = Relations[Self.relations_origin](),
        outputs_dtype: ScalarKind = ScalarKind.F32,
        stats: Optional[Pointer[TrainerStepStats, Self.stats_origin]] = Optional[
            Pointer[TrainerStepStats, Self.stats_origin]
        ](),
    ):
        """Names only the arrays and knobs a step uses."""
        self.cliques = cliques
        self.temperature_groups = temperature_groups
        self.sides = sides
        self.choices = choices
        self.choice_targets = choice_targets
        self.relations = relations
        self.outputs_dtype = outputs_dtype
        self.stats = stats


# endregion Configs

# region Arguments


@fieldwise_init
struct MeshBootstrapArguments(ImplicitlyCopyable):
    """`uform_mesh_bootstrap_t`."""

    var mesh: Optional[Pointer[Address, MutUntrackedOrigin]]
    var executor: Address
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var completion: Completion
    var options: MeshOptionsArguments


@fieldwise_init
struct MeshDescribeArguments(ImplicitlyCopyable):
    """`uform_mesh_describe_t`."""

    var mesh: Address
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var description: Optional[Pointer[MeshDescription, MutUntrackedOrigin]]


@fieldwise_init
struct MeshCloseArguments(ImplicitlyCopyable):
    """`uform_mesh_close_t`."""

    var mesh: Address
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]


@fieldwise_init
struct TrainerInitVRAMArguments(ImplicitlyCopyable):
    """`uform_trainer_init_vram_t`."""

    var trainer: Optional[Pointer[Address, MutUntrackedOrigin]]
    var executor: Address
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var completion: Completion
    var resume: BytesViewArguments
    var depth: c_size_t
    var hidden: c_size_t
    var batch: BatchShape
    var objective: Objective
    var masking: Masking
    var contrastive: ContrastiveArguments
    var late_interaction: LateInteraction
    var choices: Choices
    var schedule: Schedule
    var mesh: Address
    var seed: UInt64
    var progress: Progress[MutUntrackedOrigin]


@fieldwise_init
struct TrainerStepArguments(ImplicitlyCopyable):
    """`uform_trainer_step_t`."""

    var trainer: Address
    var executor: Address
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var completion: Completion
    var count: c_size_t
    var modalities: Optional[Pointer[Modality, ImmUntrackedOrigin]]
    var contents: TapeViewArguments
    var cliques: Optional[Pointer[UInt32, ImmUntrackedOrigin]]
    var temperature_groups: Optional[Pointer[UInt32, ImmUntrackedOrigin]]
    var sides: Optional[Pointer[LateInteractionSide, ImmUntrackedOrigin]]
    var choices: TapeViewArguments
    var choice_targets: TapeViewArguments
    var relations: RelationsViewArguments
    var embeddings: Optional[Pointer[RowsViewArguments, MutUntrackedOrigin]]
    var arena: Address
    var outputs_dtype: ScalarKind
    var stats: Optional[Pointer[TrainerStepStats, MutUntrackedOrigin]]


@fieldwise_init
struct TrainerSaveArguments(ImplicitlyCopyable):
    """`uform_trainer_save_t`."""

    var trainer: Address
    var executor: Address
    var outcome: Optional[Pointer[Outcome, MutUntrackedOrigin]]
    var completion: Completion
    var path: BytesViewArguments
    var progress: Progress[MutUntrackedOrigin]


comptime MeshBootstrap = Verb[MeshBootstrapArguments]
"""`uform_mesh_bootstrap`."""
comptime MeshDescribe = Verb[MeshDescribeArguments]
"""`uform_mesh_describe`."""
comptime MeshClose = Verb[MeshCloseArguments]
"""`uform_mesh_close`."""
comptime TrainerInitVRAM = Verb[TrainerInitVRAMArguments]
"""`uform_trainer_init_vram`."""
comptime TrainerStep = Verb[TrainerStepArguments]
"""`uform_trainer_step`."""
comptime TrainerSave = Verb[TrainerSaveArguments]
"""`uform_trainer_save`."""

# endregion Arguments

# region Calls


@fieldwise_init
struct _TrainerStepCall[origin: ImmOrigin](Call):
    """The crossing of `uform_trainer_step`, the caller's inputs erased by the verb that built it and
    kept alive by that verb, or by its `Deferred`."""

    comptime Outputs = RowsViewArguments
    comptime Result = Optional[Rows[Self.origin]]
    comptime symbol: StaticString = "uform_trainer_step"
    var count: Int
    var refused: Bool
    var made_on: Address
    """The executor the trainer was made on, which a deferred call must run on; `NULL_ADDRESS` where the blocking
    receiver compared it before it built the call."""
    var modalities: Optional[Pointer[Modality, ImmUntrackedOrigin]]
    var contents: TapeViewArguments
    var cliques: Optional[Pointer[UInt32, ImmUntrackedOrigin]]
    var temperature_groups: Optional[Pointer[UInt32, ImmUntrackedOrigin]]
    var sides: Optional[Pointer[LateInteractionSide, ImmUntrackedOrigin]]
    var choices: TapeViewArguments
    var choice_targets: TapeViewArguments
    var relations: RelationsViewArguments
    var arena: Optional[Pointer[Arena, Self.origin]]
    var outputs_dtype: ScalarKind
    var stats: Optional[Pointer[TrainerStepStats, MutUntrackedOrigin]]

    def submit(
        mut self,
        library: Library,
        handle: Address,
        executor: Address,
        completion: Completion,
        outcome: Pointer[Outcome, MutUntrackedOrigin],
        outputs: Pointer[RowsViewArguments, MutUntrackedOrigin],
    ):
        if self.refused:
            return _refuse(outcome, Status.SHAPE_MISMATCH)
        var embeddings: Optional[Pointer[RowsViewArguments, MutUntrackedOrigin]] = None
        var arena = NULL_ADDRESS
        if case .some(arena_pointer) = self.arena:
            embeddings = outputs
            arena = arena_pointer[]._address
        _cross(
            TrainerStepArguments(
                handle,
                executor,
                outcome,
                completion,
                c_size_t(self.count),
                self.modalities,
                self.contents,
                self.cliques,
                self.temperature_groups,
                self.sides,
                self.choices,
                self.choice_targets,
                self.relations,
                embeddings,
                arena,
                self.outputs_dtype,
                self.stats,
            ),
            library.symbols().trainer_step,
        )

    def served(self) -> Int:
        if case .some(arena_pointer) = self.arena:
            return _served(arena_pointer)
        return 0

    def refusal(self, executor: Address) -> Optional[Status]:
        if self.made_on != NULL_ADDRESS and executor != self.made_on:
            return Status.INVALID_ARGUMENT
        if case .some(arena_pointer) = self.arena:
            return arena_pointer[]._refusal(executor)
        return None

    def conclude(deinit self, outputs: RowsViewArguments, generation: Int) -> Self.Result:
        if case .some(arena_pointer) = self.arena:
            return Rows[Self.origin](arena_pointer, generation, outputs, self.count)
        return None


def _step_call[
    origin: ImmOrigin,
    modalities_origin: ImmOrigin,
    contents_origin: ImmOrigin,
    cliques_origin: ImmOrigin,
    groups_origin: ImmOrigin,
    sides_origin: ImmOrigin,
    choices_origin: ImmOrigin,
    targets_origin: ImmOrigin,
    relations_origin: ImmOrigin,
    stats_origin: MutOrigin,
](
    modalities: Span[Modality, modalities_origin],
    contents: TapeView[contents_origin],
    arena: Optional[Pointer[Arena, origin]],
    config: TrainerStepConfig[
        cliques_origin, groups_origin, sides_origin, choices_origin, targets_origin, relations_origin, stats_origin
    ],
    made_on: Address = NULL_ADDRESS,
) -> _TrainerStepCall[origin]:
    """Lowers the caller's step inputs into its crossing, inside the verb that keeps them alive."""
    var count = contents.count

    def optional_length(length: Int) {var count} -> Bool:
        return length == 0 or length == count

    def optional_entries[o: ImmOrigin, //](view: Optional[TapeView[o]]) {var count} -> Bool:
        if case .some(tape) = view:
            return tape.count == count
        return True

    def optional_edges[o: ImmOrigin, //](edges: Edges[o]) {var count} -> Bool:
        if len(edges.offsets) == 0:
            return True
        return (
            len(edges.offsets) == count + 1
            and Int(edges.offsets[count]) <= len(edges.ids)
            and (len(edges.weights) == 0 or len(edges.weights) == len(edges.ids))
        )

    var refused = len(modalities) != count or not (
        optional_length(len(config.cliques))
        and optional_length(len(config.temperature_groups))
        and optional_length(len(config.sides))
        and optional_entries(config.choices)
        and optional_entries(config.choice_targets)
        and optional_edges(config.relations.attract)
        and optional_edges(config.relations.repel)
        and optional_edges(config.relations.ignore)
    )

    def optional_tape[o: ImmOrigin, //](view: Optional[TapeView[o]]) -> TapeViewArguments:
        if case .some(tape) = view:
            return tape.arguments()
        return TapeViewArguments()

    return _TrainerStepCall[origin](
        count,
        refused,
        made_on,
        _array(modalities),
        contents.arguments(),
        _array(config.cliques),
        _array(config.temperature_groups),
        _array(config.sides),
        optional_tape(config.choices),
        optional_tape(config.choice_targets),
        config.relations._arguments(),
        arena,
        config.outputs_dtype,
        _slot(config.stats),
    )


@fieldwise_init
struct _TrainerSaveCall(Call):
    """The crossing of `uform_trainer_save`, its path erased by the verb that built it."""

    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "uform_trainer_save"
    var path: BytesViewArguments
    var progress: Progress[MutUntrackedOrigin]
    var made_on: Address
    """The executor the trainer was made on, as `_TrainerStepCall.made_on` holds it."""

    def refusal(self, executor: Address) -> Optional[Status]:
        if self.made_on != NULL_ADDRESS and executor != self.made_on:
            return Status.INVALID_ARGUMENT
        return None

    def submit(
        mut self,
        library: Library,
        handle: Address,
        executor: Address,
        completion: Completion,
        outcome: Pointer[Outcome, MutUntrackedOrigin],
        outputs: Pointer[Unwritten, MutUntrackedOrigin],
    ):
        _cross(
            TrainerSaveArguments(handle, executor, outcome, completion, self.path, self.progress),
            library.symbols().trainer_save,
        )

    def conclude(deinit self, outputs: Unwritten, generation: Int) -> NoneType:
        return None


# endregion Calls

# region Mesh


struct _Joined:
    """A mesh's handle and the executor it was made over, kept together so the mesh is freed first."""

    var address: Address
    """The opaque `uform_mesh_t`."""
    var executor: ArcPointer[_Spawned]
    """The executor it was made over, which its last holder frees after the mesh."""

    def __init__(out self, address: Address, executor: Executor):
        """Adopts a handle the engine just created."""
        self.address = address
        self.executor = executor.shared

    def __deinit__(deinit self):
        """Frees the mesh, then lets go of its executor. Calls `uform_mesh_free`."""
        self.executor[].library.symbols().mesh_free(self.address)
        _ = self.executor^


struct Mesh(ImplicitlyCopyable):
    """One process's place among the processes of a run, shared by every trainer over the same executor;
    released once it and every trainer made over it are gone, and before that executor.
    """

    var shared: ArcPointer[_Joined]
    """The handle and its executor, refcounted so the last holder frees the mesh."""

    def __init__(out self, *, address: Address, executor: Executor):
        """Adopts a handle the engine just created over `executor`."""
        self.shared = ArcPointer(_Joined(address, executor))

    @staticmethod
    def bootstrap(executor: Executor, options: MeshOptions = MeshOptions()) raises Error -> Mesh:
        """Joins this process to the run's mesh, waiting for every peer. Calls `uform_mesh_bootstrap`.

        Args:
            executor: A device executor whose devices are this process's members of the mesh.
            options: Where this process sits and how the processes meet.

        Raises:
            `Error` with `CONFIG_MISMATCH` when peers disagree, or `UNSUPPORTED` in a build without
            the trainer.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            MeshBootstrapArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                executor.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.BLOCKING,
                MeshOptionsArguments(
                    c_size_t(options.host_domain_index),
                    c_size_t(options.host_domain_count),
                    c_size_t(options.gpus_per_multimem_domain),
                    BytesView.of(options.directory).arguments(),
                    BytesView.of(options.job).arguments(),
                    options.timeout_seconds,
                ),
            ),
            executor.shared[].library.symbols().mesh_bootstrap,
        )
        executor.shared[].library._check(
            outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], "uform_mesh_bootstrap"
        )
        return Mesh(address=created.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], executor=executor)

    def describe(self) raises Error -> MeshDescription:
        """Reports the mesh's shape and this process's place in it. Calls `uform_mesh_describe`."""
        ref library = self.shared[].executor[].library
        var description = stack_allocation[1, MeshDescription]()
        description[unsafe_offset=0] = MeshDescription()
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            MeshDescribeArguments(
                self.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                description.unsafe_origin_cast[MutUntrackedOrigin](),
            ),
            library.symbols().mesh_describe,
        )
        library._check(outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], "uform_mesh_describe")
        return description.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0]

    def close(self) raises Error:
        """Refuses later calls on the mesh, through any copy of it, with `UNINITIALIZED` and waits out those
        running, while a trainer already made over it keeps stepping; a second close does nothing.
        Calls `uform_mesh_close`."""
        ref library = self.shared[].executor[].library
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            MeshCloseArguments(self.shared[].address, outcome.unsafe_origin_cast[MutUntrackedOrigin]()),
            library.symbols().mesh_close,
        )
        library._check(outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], "uform_mesh_close")


# endregion Mesh

# region Trainer


struct Trainer(Movable):
    """A training run on a device executor's devices, released when it goes out of scope.

    Its verbs run only on an executor: `trainer.on(executor)` blocks there, and
    `trainer.deferred(executor)` submits there and answers a `Deferred`.
    """

    var address: Address
    """The opaque `uform_trainer_t`."""
    var mesh: Optional[Mesh]
    """The mesh the run was made over, which its last holder frees after the trainer."""
    var executor: ArcPointer[_Spawned]
    """The executor the run was made on, the only one its verbs may name, freed after the trainer."""

    def __init__(
        out self,
        *,
        address: Address,
        mesh: Optional[Mesh],
        executor: Executor,
    ):
        """Adopts a handle the engine just created."""
        self.address = address
        self.mesh = mesh.copy()
        self.executor = executor.shared

    @staticmethod
    def init_vram[
        progress_origin: MutOrigin, //
    ](executor: Executor, config: TrainerInitVRAMConfig[progress_origin]) raises Error -> Trainer:
        """Builds one replica per device and starts or resumes the run; every process of the run calls it
        with the same geometry, objective and seed. Calls `uform_trainer_init_vram`.

        Raises:
            `Error` with `CONFIG_MISMATCH` for a checkpoint of another geometry, `UNINITIALIZED` for a mesh
            closed or holding no handle, or `UNSUPPORTED` in a build without the trainer.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        var mesh = NULL_ADDRESS
        if case .some(ref named) = config.mesh:
            if named.shared[].executor[].address != executor.shared[].address:
                raise Error(Status.INVALID_ARGUMENT, "the mesh was made over another executor")
            mesh = named.shared[].address
            if mesh == NULL_ADDRESS:
                raise Error(Status.UNINITIALIZED, "the mesh holds no handle")
        _cross(
            TrainerInitVRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                executor.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.BLOCKING,
                BytesView.of(config.resume).arguments(),
                c_size_t(config.depth),
                c_size_t(config.hidden),
                config.batch,
                config.objective,
                config.masking,
                config.contrastive._arguments(),
                config.late_interaction,
                config.choices,
                config.schedule,
                mesh,
                config.seed,
                config.progress.arguments(),
            ),
            executor.shared[].library.symbols().trainer_init_vram,
        )
        executor.shared[].library._check(
            outcome.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], "uform_trainer_init_vram"
        )
        return Trainer(
            address=created.unsafe_origin_cast[MutAnyOrigin]()[unsafe_offset=0], mesh=config.mesh, executor=executor
        )

    def __deinit__(deinit self):
        """Frees the trainer, then lets go of its mesh and executor; every call using it must be final.
        Calls `uform_trainer_free`."""
        self.executor[].library.symbols().trainer_free(self.address)
        _ = self.mesh^
        _ = self.executor^

    def on(ref self, ref executor: Executor) -> TrainerOn[ImmOrigin(origin_of(self, executor))]:
        """The trainer's verbs, blocking on `executor`, the one it was made over. Binding-only."""
        comptime combined = ImmOrigin(origin_of(self, executor))
        return TrainerOn[combined](Pointer[Trainer, combined](to=self), executor.shared)

    def deferred(ref self, ref executor: Executor) -> TrainerDeferredOn[ImmOrigin(origin_of(self, executor))]:
        """The trainer's verbs, each submitted to `executor` and answering a `Deferred` at once. Binding-only."""
        comptime combined = ImmOrigin(origin_of(self, executor))
        return TrainerDeferredOn[combined](Pointer[Trainer, combined](to=self), executor.shared)


trait TrainVerbs:
    """The verbs every blocking trainer receiver offers, each written once over the receiver's `_route`."""

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` to its final status on this receiver's executor and answers its result."""
        ...

    def step[
        modalities_origin: ImmOrigin,
        contents_origin: ImmOrigin,
        cliques_origin: ImmOrigin,
        groups_origin: ImmOrigin,
        sides_origin: ImmOrigin,
        choices_origin: ImmOrigin,
        targets_origin: ImmOrigin,
        relations_origin: ImmOrigin,
        stats_origin: MutOrigin,
        //,
    ](
        self,
        modalities: Span[Modality, modalities_origin],
        contents: TapeView[contents_origin],
        config: TrainerStepConfig[
            cliques_origin, groups_origin, sides_origin, choices_origin, targets_origin, relations_origin, stats_origin
        ] = TrainerStepConfig(),
    ) raises Error:
        """Applies one optimizer step over this process's items and every peer's; every process of the run
        calls it once per step. Calls `uform_trainer_step`.

        Args:
            modalities: The modality of each item.
            contents: Each item's bytes, UTF-8 text or an encoded file as `modalities` tags it.
            config: The routing, the targets and the report slot.

        Raises:
            `Error` with `SHAPE_MISMATCH` when the per-item arrays disagree with `contents`.
        """
        _ = self._route(
            _step_call[ImmUntrackedOrigin](modalities, contents, Optional[Pointer[Arena, ImmUntrackedOrigin]](), config)
        )

    def step[
        modalities_origin: ImmOrigin,
        contents_origin: ImmOrigin,
        cliques_origin: ImmOrigin,
        groups_origin: ImmOrigin,
        sides_origin: ImmOrigin,
        choices_origin: ImmOrigin,
        targets_origin: ImmOrigin,
        relations_origin: ImmOrigin,
        stats_origin: MutOrigin,
        //,
    ](
        self,
        modalities: Span[Modality, modalities_origin],
        contents: TapeView[contents_origin],
        mut arena: Arena,
        config: TrainerStepConfig[
            cliques_origin, groups_origin, sides_origin, choices_origin, targets_origin, relations_origin, stats_origin
        ] = TrainerStepConfig(),
    ) raises Error -> Rows[ImmOrigin(origin_of(arena))]:
        """The same step, also landing the pooled embedding of every item in `arena`, as the contrastive
        loss scored it before the update. Calls `uform_trainer_step`."""
        return self._route(
            _step_call[ImmOrigin(origin_of(arena))](modalities, contents, Optional(Pointer(to=arena)), config)
        ).value()

    def save[
        path_origin: ImmOrigin, progress_origin: MutOrigin, //
    ](self, path: StringSpan[path_origin], progress: Progress[progress_origin] = Progress()) raises Error:
        """Writes the weights and the step, which the model loads serve and `init_vram` resumes; only the
        process of index zero writes. Calls `uform_trainer_save`."""
        _ = self._route(_TrainerSaveCall(BytesView.of(path).arguments(), progress.arguments(), NULL_ADDRESS))


struct TrainerOn[origin: ImmOrigin](ImplicitlyCopyable, TrainVerbs):
    """A trainer bound to the executor its verbs block on, as `trainer.on(executor)` answers it. Binding-only.

    Parameters:
        origin: The trainer and the executor, which the caller owns and this receiver points at.
    """

    var trainer: Pointer[Trainer, Self.origin]
    """The trainer every verb addresses."""
    var executor: ArcPointer[_Spawned]
    """The `uform_executor_t` every verb runs on, freed only after the receiver."""

    def __init__(out self, trainer: Pointer[Trainer, Self.origin], executor: ArcPointer[_Spawned]):
        """Binds a trainer to an executor."""
        self.trainer = trainer
        self.executor = executor

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` on the bound executor, raising `CONTENDED` while another call holds it."""
        if self.executor[].address != self.trainer[].executor[].address:
            raise Error(Status.INVALID_ARGUMENT, "the trainer runs on its own executor")
        return _block(self.trainer[].executor[].library, call^, self.trainer[].address, self.executor[].address)


struct TrainerDeferredOn[origin: ImmOrigin](ImplicitlyCopyable):
    """A trainer bound to the executor its verbs are submitted to: every verb answers a `Deferred` at once.
    Binding-only.

    Parameters:
        origin: The trainer and the executor, which the caller owns and this receiver points at.
    """

    var trainer: Pointer[Trainer, Self.origin]
    """The trainer every verb addresses."""
    var executor: ArcPointer[_Spawned]
    """The `uform_executor_t` every verb is submitted to, freed only after the receiver."""

    def __init__(out self, trainer: Pointer[Trainer, Self.origin], executor: ArcPointer[_Spawned]):
        """Binds a trainer to an executor."""
        self.trainer = trainer
        self.executor = executor

    def step[
        modalities_origin: ImmOrigin,
        contents_origin: ImmOrigin,
        cliques_origin: ImmOrigin,
        groups_origin: ImmOrigin,
        sides_origin: ImmOrigin,
        choices_origin: ImmOrigin,
        targets_origin: ImmOrigin,
        relations_origin: ImmOrigin,
        stats_origin: MutOrigin,
        //,
    ](
        self,
        modalities: Span[Modality, modalities_origin],
        contents: TapeView[contents_origin],
        mut arena: Arena,
        config: TrainerStepConfig[
            cliques_origin, groups_origin, sides_origin, choices_origin, targets_origin, relations_origin, stats_origin
        ] = TrainerStepConfig(),
    ) -> Deferred[
        _TrainerStepCall[ImmOrigin(origin_of(arena))],
        ImmOrigin(
            origin_of(
                _anchor[Self.origin](),
                _anchor[modalities_origin](),
                _anchor[contents_origin](),
                _anchor[cliques_origin](),
                _anchor[groups_origin](),
                _anchor[sides_origin](),
                _anchor[choices_origin](),
                _anchor[targets_origin](),
                _anchor[relations_origin](),
                _anchor[stats_origin](),
            )
        ),
    ]:
        """Submits `TrainVerbs.step` with its embeddings; every input must stay allocated and unchanged
        until the call is final. Calls `uform_trainer_step`."""
        return {
            self.trainer[].executor[].library,
            _step_call[ImmOrigin(origin_of(arena))](
                modalities, contents, Optional(Pointer(to=arena)), config, self.trainer[].executor[].address
            ),
            self.trainer[].address,
            self.executor[].address,
        }

    def step[
        modalities_origin: ImmOrigin,
        contents_origin: ImmOrigin,
        cliques_origin: ImmOrigin,
        groups_origin: ImmOrigin,
        sides_origin: ImmOrigin,
        choices_origin: ImmOrigin,
        targets_origin: ImmOrigin,
        relations_origin: ImmOrigin,
        stats_origin: MutOrigin,
        //,
    ](
        self,
        modalities: Span[Modality, modalities_origin],
        contents: TapeView[contents_origin],
        config: TrainerStepConfig[
            cliques_origin, groups_origin, sides_origin, choices_origin, targets_origin, relations_origin, stats_origin
        ] = TrainerStepConfig(),
    ) -> Deferred[
        _TrainerStepCall[ImmUntrackedOrigin],
        ImmOrigin(
            origin_of(
                _anchor[Self.origin](),
                _anchor[modalities_origin](),
                _anchor[contents_origin](),
                _anchor[cliques_origin](),
                _anchor[groups_origin](),
                _anchor[sides_origin](),
                _anchor[choices_origin](),
                _anchor[targets_origin](),
                _anchor[relations_origin](),
                _anchor[stats_origin](),
            )
        ),
    ]:
        """Submits `TrainVerbs.step`; every input must stay allocated and unchanged until the call is final.
        Calls `uform_trainer_step`."""
        return {
            self.trainer[].executor[].library,
            _step_call[ImmUntrackedOrigin](
                modalities,
                contents,
                Optional[Pointer[Arena, ImmUntrackedOrigin]](),
                config,
                self.trainer[].executor[].address,
            ),
            self.trainer[].address,
            self.executor[].address,
        }

    def save[
        path_origin: ImmOrigin, progress_origin: MutOrigin, //
    ](self, path: StringSpan[path_origin], progress: Progress[progress_origin] = Progress()) -> Deferred[
        _TrainerSaveCall,
        ImmOrigin(origin_of(_anchor[Self.origin](), _anchor[path_origin](), _anchor[progress_origin]())),
    ]:
        """Submits `TrainVerbs.save`; the path must stay allocated and unchanged until the call is final.
        Calls `uform_trainer_save`."""
        return {
            self.trainer[].executor[].library,
            _TrainerSaveCall(BytesView.of(path).arguments(), progress.arguments(), self.trainer[].executor[].address),
            self.trainer[].address,
            self.executor[].address,
        }


# endregion Trainer
