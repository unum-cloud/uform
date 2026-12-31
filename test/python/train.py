"""Training: the keyword-built configuration structures, the mesh, the trainer and its step report.

Training constructors refuse a RAM executor, and the exception depends on whether training was compiled.

Run:
    uv run pytest test/python/train.py

File: test/python/train.py
Author: Ash Vardanian
Date: October 18, 2026
"""

from array import array
from pathlib import Path

import pytest

import uform


def test_structures_default_as_c_does():
    """A size left out is zero, which the library derives, and a rate, span or weight takes the C default."""
    batch = uform.BatchShape(max_rows_per_device=64)
    assert batch.max_rows_per_device == 64
    assert batch.max_columns_per_row == 0
    assert batch.image is None
    assert (uform.Masking().token_mean_span, uform.Masking(text_weight=0).text_weight) == (16.0, 0.0)
    assert uform.Contrastive().negatives is uform.Negatives.AMBIENT
    assert uform.Contrastive().pair_loss is uform.PairLossForm.DERIVED
    assert (uform.Contrastive().inverse_temperature, uform.Contrastive().bias) == (10.0, -10.0)
    balanced = uform.Contrastive(pair_loss=uform.PairLossForm.BALANCED)
    assert (balanced.inverse_temperature, balanced.bias) == (1.0, 0.0)
    assert uform.LateInteraction(weight=0.5).pair_loss is uform.PairLossForm.DERIVED
    assert (uform.Choices().weight, uform.Choices().brier_weight) == (0.0, 0.5)
    assert uform.Choices(brier_weight=0).brier_weight == 0.0
    assert uform.Schedule().learning_rate == pytest.approx(5e-4)
    assert batch.max_choices_per_item == 0
    assert uform.MeshOptions().directory is None


def test_nested_structures_take_tuples():
    """A nested structure takes its own type or a tuple of its fields in order."""
    batch = uform.BatchShape(image=(16,), video=uform.VideoShape(patch_side=16, tube_frames=2), audio=(400, 16000))
    assert batch.image.patch_side == 16
    assert batch.image.channels == 0
    assert batch.video.tube_frames == 2
    assert (batch.audio.chunk_samples, batch.audio.sample_rate) == (400, 16000)
    assert repr(batch.image) == "ImageShape(patch_side=16, channels=0)"


def test_structures_refuse_what_their_fields_cannot_hold():
    """Unknown names, positional values, negative sizes and strangers in nested or enum fields are refused."""
    with pytest.raises(TypeError):
        uform.Schedule(stepz=10)
    with pytest.raises(TypeError):
        uform.Schedule(10)
    with pytest.raises(uform.InvalidArgumentError):
        uform.Schedule(steps=-1)
    with pytest.raises(TypeError):
        uform.BatchShape(image=uform.AudioShape())
    with pytest.raises(TypeError):
        uform.BatchShape(image=(1, 2, 3))
    with pytest.raises(TypeError):
        uform.Masking(text_weight="1.0")
    with pytest.raises(TypeError):
        uform.Contrastive(negatives="named")


def test_relations_take_edges_or_tuples():
    """Each edge set takes an `Edges` or an (offsets, ids[, weights]) tuple of buffers, kept as given."""
    offsets, ids = array("Q", [0, 1, 2]), array("I", [1, 0])
    relations = uform.Relations(attract=(offsets, ids), repel=uform.Edges(offsets=offsets, ids=ids))
    assert isinstance(relations.attract, uform.Edges)
    assert relations.attract.ids is ids
    assert relations.repel.weights is None
    assert relations.ignore is None


def test_mesh_job_is_a_name(executor: uform.Executor, tmp_path: Path):
    """The job is a name, a `str`, refused as bytes or a path before the library is reached."""
    for job in (b"run-17", tmp_path):
        with pytest.raises(TypeError):
            uform.Mesh.bootstrap(executor, uform.MeshOptions(directory=tmp_path, job=job))


def test_step_report_starts_empty():
    """A fresh report has counted nothing."""
    stats = uform.TrainerStepStats()
    assert (stats.step, stats.loss, stats.truncated, stats.dropped) == (0, 0.0, 0, 0)
    assert (stats.late_interaction_loss, stats.choices_loss) == (0.0, 0.0)
    with pytest.raises(TypeError):
        uform.TrainerStepStats(1)


def test_training_enums_spell_the_header():
    """The training enums mirror the C values and names."""
    assert [member.name for member in uform.Modality] == ["TEXT", "IMAGE", "VIDEO", "AUDIO"]
    assert [member.name for member in uform.Objective] == ["MASKED", "CONTRASTIVE", "JOINT"]
    assert [member.name for member in uform.Negatives] == ["AMBIENT", "NAMED"]
    assert [member.name for member in uform.MultimemTier] == ["SWITCH_REDUCED", "PEER_READ"]
    assert [member.name for member in uform.PairLossForm] == ["DERIVED", "BALANCED", "RANKED", "SIGMOID"]
    assert [member.name for member in uform.LateInteractionSide] == ["NONE", "QUERY", "DOCUMENT", "QUERY_AND_DOCUMENT"]


def test_mesh_and_trainer_need_a_gpu(executor: uform.Executor, tmp_path: Path, wait_limit: int, seed: int):
    """A build with training raises DeviceError for RAM, and a build without it raises UnsupportedError."""
    training_refusal = uform.DeviceError if uform.training_compiled else uform.UnsupportedError
    # A path crosses as the OS's bytes, so one that is not UTF-8 reaches the library too.
    for directory in (tmp_path, bytes(tmp_path) + b"/\xff"):
        options = uform.MeshOptions(host_domain_count=1, directory=directory, job="run-17", timeout_seconds=wait_limit)
        with pytest.raises(training_refusal):
            uform.Mesh.bootstrap(executor, options)
    with pytest.raises(training_refusal):
        uform.Trainer.init_vram(
            executor,
            depth=2,
            hidden=128,
            objective=uform.Objective.JOINT,
            batch=uform.BatchShape(
                max_rows_per_device=4, max_segments_per_device=8, max_columns_per_row=64, max_choices_per_item=4
            ),
            contrastive=uform.Contrastive(matryoshka_dimensions=[64, 128], pair_loss=uform.PairLossForm.BALANCED),
            late_interaction=uform.LateInteraction(weight=0.5, width=32),
            choices=uform.Choices(weight=1.0),
            schedule=uform.Schedule(steps=10),
            seed=seed,
        )


@pytest.mark.skipif(not uform.training_compiled or not uform.gpu_devices, reason="needs training and a GPU")
def test_trainers_take_only_their_executor_and_its_arenas(seed: int, residency: uform.Residency):
    """Another executor, or an arena of another, is refused here, as C leaves either undefined."""
    batch = uform.BatchShape(
        max_rows_per_device=4, max_segments_per_device=8, max_columns_per_row=64, max_choices_per_item=4
    )
    contrastive = uform.Contrastive(matryoshka_dimensions=[64, 128], pair_loss=uform.PairLossForm.BALANCED)
    texts = [uform.Modality.TEXT, uform.Modality.TEXT], ["a caption", "another one"]
    with uform.Executor.for_vram(devices=[0]) as gpu, uform.Executor.for_vram(devices=[0]) as second:
        with uform.Trainer.init_vram(
            gpu,
            depth=2,
            hidden=128,
            objective=uform.Objective.JOINT,
            batch=batch,
            contrastive=contrastive,
            schedule=uform.Schedule(steps=10),
            seed=seed,
        ) as trainer:
            with pytest.raises(uform.InvalidArgumentError):
                trainer.on(second).step(*texts)
            for receiver, arena in [
                (trainer, uform.Arena()),
                (trainer, uform.Arena(second, residency=residency)),
                (trainer.on(gpu), uform.Arena()),
            ]:
                with pytest.raises(uform.DeviceError):
                    receiver.step(*texts, arena=arena)
            attract = uform.Relations(attract=(array("Q", [0, 1, 2]), array("I", [1, 0])))
            descending = uform.Relations(ignore=(array("Q", [0, 2, 1]), array("I", [1, 0])))
            with pytest.raises(uform.InvalidArgumentError):
                trainer.step(*texts, relations=descending)
            trainer.step(*texts, uform.Arena(gpu, residency=residency), relations=attract)
            # A deferred step its stream finishes counts in the next one's report
            assert trainer.deferred(gpu).step(*texts, relations=attract).wait() is None
            stats = uform.TrainerStepStats()
            trainer.step(*texts, relations=attract, stats=stats)
            assert stats.step == 3


@pytest.mark.skipif(not uform.training_compiled or not uform.gpu_devices, reason="needs training and a GPU")
def test_a_closed_mesh_refuses_calls_and_new_trainers():
    """A mesh closes on leaving its `with` block and again without harm, refusing later calls that name it."""
    with uform.Executor.for_vram(devices=[0]) as gpu:
        with uform.Mesh.bootstrap(gpu, uform.MeshOptions()) as mesh:
            assert mesh.describe().gpus_per_colocated_domain == 1
        mesh.close()
        with pytest.raises(uform.UninitializedError):
            mesh.describe()
        with pytest.raises(uform.UninitializedError):
            uform.Trainer.init_vram(gpu, mesh=mesh)


def test_trainer_arguments_are_checked(executor: uform.Executor):
    """Arguments of the wrong type are refused before the library is reached."""
    with pytest.raises(TypeError):
        uform.Trainer.init_vram(executor, batch=uform.Schedule())
    with pytest.raises(TypeError):
        uform.Trainer.init_vram(executor, mesh=executor)
    with pytest.raises(TypeError):
        uform.Trainer.init_vram(executor, contrastive=uform.Contrastive(matryoshka_dimensions=8))
    with pytest.raises(TypeError):
        uform.Trainer.init_vram(executor, choices=uform.LateInteraction())
    with pytest.raises(TypeError):
        uform.Trainer()
    with pytest.raises(TypeError):
        uform.Mesh.bootstrap(executor, uform.Schedule())
