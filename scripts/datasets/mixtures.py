"""Thin, cuDF-free reader over the per-mixture training JSONs (one flat `scripts/mixtures/<mixture>.json`).

A mixture JSON is the language-neutral recipe both Python acquisition and C++ training read: a weighted
list of datasets, each carrying its shard `glob` and the parquet column names it exposes (`text` for the
MLM blends; `positive_anchor` / `positive_target` / `negative_target` / `media` for the paired blends; a `choices`
object of them for the choice questions). It describes the data only — objective, sequence length, and other
trainer knobs live in the training config, not here. A mixture file is told apart from a plain catalog
`<name>.json` by the presence of a top-level `"mixture"` key; everything without it is skipped.

Two views sit on top of the parsed JSONs. The mixture view (`mixtures`, `resolve_mixture`) is what the
loaders read: `resolve_mixture` yields the exact `(resolved_glob, weight, text_field)` tuple the deleted
`TextMaskLoader` and the C++ loader consume — that shape is a hard contract, do not widen it. The dataset
view (`dataset_spec`, `dataset_glob`, `dataset_columns`, `dataset_media_column`) aggregates a dataset
across every mixture it appears in, asserting the declared column fields agree, and supplies the column
contract the `acquire` assert and `acquire_manifest` read. Stdlib `json` + `glob`
only, so importing it stays cheap enough that those tools read it instead of re-inlining glob strings.

File: scripts/datasets/mixtures.py
Author: Ash Vardanian
Date: July 5, 2026
"""

# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///

import json
import re
from functools import cache
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
"""The repo root a relative `glob` anchors under, and the `scripts/mixtures/` directory holding
the mixture JSONs."""
mixtures_dir = project_root / "scripts" / "mixtures"

column_fields = ("text", "positive_anchor", "negative_anchor", "shared", "positive_target", "negative_target", "media")
"""The dataset-entry keys whose VALUES are actual parquet column names; their union is a dataset's
column contract. `text` is the MLM document column; the others are the contrastive relation columns,
of which `positive_anchor`, `negative_anchor` and `shared` may name several, each taking one element of a list
where its name ends in `[k]`."""

_per_mixture_dataset_keys = ("weight", "epochs")
"""Per-mixture (not per-dataset) keys, excluded from the cross-mixture agreement check in
`dataset_spec`: the draw share, and the optional `epochs` cap, the most times a run shows each of
the dataset's rows on average, which the mixture's own `epochs` sets where an entry does not. The
trainer spreads a capped dataset over the run and gives what it leaves to the rest of its modality."""


_published_glob = re.compile(r"data/([^/]+)/([v*][^/]*)/train/")
"""How a glob over a published set starts, `data/<dataset>/<release>/train/`, a release being `v` and a number."""


def _resolve_glob(glob: str) -> str:
    """Absolute path-glob, anchoring a repo-relative mixture `glob` under the project root."""
    return glob if Path(glob).is_absolute() else str(project_root / glob)


def check_release(glob: str, root: Path = project_root) -> None:
    """Raise unless a published set's `glob` names one release, which the set's card lists as `checked`.

    The card is `data/<dataset>/README.md` under `root`. Where the release's folder is missing too, or the card is one
    that a downloader fetched, there is nothing to compare.
    """
    published = _published_glob.match(glob)
    if not published:
        return
    dataset, release = published.groups()
    if re.search(r"[*?\[]", release):
        raise ValueError(f"{glob!r} reads every release that matches {release!r}; name one")
    card = root / "data" / dataset / "README.md"
    front = card.read_text().split("\n---")[0] if card.exists() else ""
    checked = re.search(r"^checked: \[(.*)\]$", front, re.MULTILINE)
    if not checked and not card.with_name(release).exists():
        return
    releases = checked[1].split(", ") if checked else []
    if release not in releases:
        raise ValueError(f"{glob!r} reads {release}, but the card of {dataset!r} lists {releases} as checked")


@cache
def mixtures() -> dict[str, dict]:
    """The `mixture_name -> parsed-mixture` mapping over every `scripts/mixtures/*.json` with a `"mixture"` key."""
    parsed: dict[str, dict] = {}
    for path in sorted(mixtures_dir.glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "mixture" in data:  # a plain catalog row has `name`, not `mixture`
            parsed[data["mixture"]] = data
    return parsed


def resolve_mixture(name: str) -> list[tuple[str, float, str | None]]:
    """Map one mixture's datasets to `[(resolved_glob, weight, text_field)]`, the mask/loader tuple shape.

    `text_field` is the dataset's MLM `text` column, or its `positive_target` column when the mixture is
    contrastive; `None` only if a dataset declares neither, as a `choices` entry. This exact three-tuple is a
    hard contract with `data_unigram_floor.py` and the C++ loader — do not add or reorder fields. Raises where
    `check_release` refuses a dataset's glob.
    """
    if name not in mixtures():
        raise KeyError(f"unknown mixture {name!r}; known: {sorted(mixtures())}")
    resolved: list[tuple[str, float, str | None]] = []
    for dataset in mixtures()[name]["datasets"]:
        check_release(dataset["glob"])
        text_field = dataset.get("text") or dataset.get("positive_target")
        resolved.append((_resolve_glob(dataset["glob"]), float(dataset["weight"]), text_field))
    return resolved


@cache
def _dataset_names() -> frozenset[str]:
    """Every dataset name declared by any mixture (used to make `dataset_columns` tolerant of non-members)."""
    return frozenset(dataset["name"] for mixture in mixtures().values() for dataset in mixture["datasets"])


@cache
def dataset_spec(name: str) -> dict:
    """The one dataset's spec, aggregated across every mixture it appears in.

    A dataset may appear in several mixtures (with different `weight`s); every other field must agree, so
    this unions the per-mixture entries and raises on any conflicting non-`weight` value. The returned dict
    carries `name`, `glob`, and whichever column fields (`text` / `positive_anchor` / `positive_target` / `negative_target` /
    `media`) and prefixes the entries declared — `weight` is dropped, being per-mixture.
    """
    entries = [dataset for mixture in mixtures().values() for dataset in mixture["datasets"] if dataset["name"] == name]
    if not entries:
        raise KeyError(f"unknown dataset {name!r}; declared by no mixture. known: {sorted(_dataset_names())}")
    merged: dict = {}
    for entry in entries:
        for key, value in entry.items():
            if key in _per_mixture_dataset_keys:
                continue
            if key in merged and merged[key] != value:
                raise ValueError(
                    f"dataset {name!r}: conflicting {key!r} across mixtures ({merged[key]!r} vs {value!r}); "
                    "a dataset's non-weight fields must agree in every mixture that references it"
                )
            merged[key] = value
    return merged


def dataset_glob(name: str) -> str:
    """The resolved (absolute) shard glob for a dataset, aggregated across its mixtures."""
    return _resolve_glob(dataset_spec(name)["glob"])


def entry_columns(entry: dict) -> set[str]:
    """The parquet column names one entry's `column_fields` declare, without any `[k]`."""
    columns: set[str] = set()
    for field in column_fields:
        named = entry.get(field) or ()
        columns.update(re.sub(r"\[\d+\]$", "", column) for column in ([named] if isinstance(named, str) else named))
    return columns


def dataset_columns(name: str) -> set[str]:
    """The set of parquet column names a dataset's downloader must write — its column contract.

    The union of the `column_fields` VALUES. A dataset referenced by no mixture (e.g. an eval-only probe)
    returns the empty set rather than raising, so the `acquire` column assert over it is vacuous. So does a
    published one, whose shards hold captions that no downloader writes.
    """
    if name not in _dataset_names():
        return set()
    spec = dataset_spec(name)
    return set() if _published_glob.match(spec["glob"]) else entry_columns(spec)


def dataset_media_column(name: str) -> str | None:
    """The dataset's `media` column, or `None` when it declares none (a text-only or index dataset)."""
    return dataset_spec(name).get("media")


@cache
def datasets() -> dict[str, dict]:
    """The flat `dataset_name -> aggregated-spec` view unioned across every mixture.

    The dataset-centric counterpart to `mixtures()`: one entry per distinct dataset name, its value the
    cross-mixture-agreed `dataset_spec` (its `glob`, column fields, and prefixes, `weight` dropped). Tools
    that want a single corpus registry rather than the per-mixture blends read this in place of the deleted
    catalog's `catalog()` map.
    """
    return {name: dataset_spec(name) for name in sorted(_dataset_names())}
