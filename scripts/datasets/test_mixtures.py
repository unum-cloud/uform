"""Catalog validator for the training mixture JSONs — stdlib only, no cuDF / pyarrow.

The mixture JSONs (`scripts/mixtures/{text_masked,text_contrastive,text_choices,omni_contrastive}.json`)
are the language-neutral column contract both the Python acquisition and the C++ trainer read. This module
checks that contract holds without touching any GPU or parquet dependency: it asserts the files parse, that
every dataset entry carries the fields the loaders need, that a dataset's columns agree across the mixtures
that reference it (`mixtures.dataset_spec`, which raises on conflict), that `mixtures.resolve_mixture`
yields the hard-contract `(glob, weight, text_field)` triples with positive weights, and that every dataset
name is acquirable — by a thin `download_<stem>.py` or by the generic `text_pairs.py`.

Weights are RELATIVE shares (UFormTrain treats each mixture's weights as unnormalized sampling shares, not
a probability simplex — the per-mixture sums land near 1.0 but are not pinned to it), so this asserts every
weight is > 0 rather than that a mixture sums to exactly 1.0.

Run as a script for a PASS summary:
    uv run scripts/datasets/test_mixtures.py
Or under pytest (every `test_*` function below is an independent case):
    python -m pytest scripts/datasets/test_mixtures.py

File: scripts/datasets/test_mixtures.py
Author: Ash Vardanian
Date: July 5, 2026
"""

# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///

import json
import re
import tempfile
from pathlib import Path

import mixtures

#: `scripts/datasets/` holds the `download_*.py` scripts; the mixture JSONs sit beside
#: it in `scripts/mixtures/`.
pkg_dir = Path(__file__).resolve().parent

expected_mixtures = (
    "text_masked",
    "text_contrastive",
    "text_choices",
    "omni_contrastive",
)
"""The mixtures whose JSONs form the column contract; the file basename is `<name>.json`."""

column_fields = ("text", "positive_anchor", "negative_anchor", "shared", "positive_target", "negative_target", "media")
"""The dataset-entry keys whose values are actual parquet column names (mirrors `mixtures.column_fields`)."""

entry_keys = {
    *("name", "glob", "weight", "epochs", "balance", "query", "choices", "anchor_prefix", "target_prefix"),
    *("positives_per_caption", "min_epochs", *column_fields),
}
"""The keys that `read_entry_` of `src/train/datasets.cu` accepts."""

readme_names = {
    "S2ORC": "s2orc",
    "arXiv Abstracts": "arxiv-abstracts",
    "CC-News": "cc-news",
    "XNLI": "xnli",
    "PIQA": "piqa",
    "MS MARCO": "msmarco",
    "mMARCO": "mmarco",
    "Mr. TyDi": "mr-tydi",
    "Natural Questions": "natural-questions",
    "HotpotQA": "hotpotqa",
    "GooAQ": "gooaq",
    "PAQ": "paq",
    "AllNLI": "all-nli",
    "Quora": "quora-duplicates",
    "WikiAnswers": "wikianswers-duplicates",
    "StackExchange": "stackexchange",
    "HackerNews": "hackernews",
    "The Vault": "the-vault",
    "XLCoST": "xlcost",
    "C4\\_200M": "c4-200m",
    "Google Text Normalization": "google-text-norm",
    "GitHub Typo Corpus": "github-typo",
    "COCO Captions": "coco-captions",
    "Conceptual 12M": "cc12m",
    "LAION-CC3M": "laion-cc3m",
    "DataComp-small": "datacomp-small",
    "RSICD": "rsicd",
    "DocLayNet": "doclaynet",
    "Visual Genome": "visual-genome",
    "Fashion-IQ": "fashion-iq",
    "MSR-VTT": "msr-vtt",
    "DiDeMo": "didemo",
    "DiDeMo moments": "didemo",
    "ActivityNet Captions": "activitynet-captions",
    "MSVD": "msvd",
    "TVPReid": "tvpreid",
    "UCF-Crime": "ucf-crime",
    "AVA": "ava",
    "Charades": "charades",
    "PE-Video": "pe-video",
    "LoVR": "lovr",
    "FineVideo": "finevideo",
    "AudioCaps": "audiocaps",
    "Clotho v2": "clotho",
    "Freesound": "freesound",
}
"""The entry of `omni_contrastive` that a corpus of `README.md` is; the README may describe others."""

#: Relative tolerance when reporting how far a mixture's weights sum from 1.0
#: (informational, not asserted).
weight_sum_tolerance = 0.1


def _mixture_path(name: str) -> Path:
    """The on-disk JSON path for one mixture."""
    return mixtures.mixtures_dir / f"{name}.json"


def _load_mixture(name: str) -> dict:
    """Parse one mixture JSON straight off disk (independent of `mixtures`' `"mixture"`-key filter)."""
    return json.loads(_mixture_path(name).read_text())


def _named(entry: dict, field: str) -> list[str]:
    """The columns one entry's `field` names, be it a string or an array of them."""
    named = entry.get(field, [])
    return [named] if isinstance(named, str) else named


def _has_downloader(name: str) -> bool:
    """Whether a thin per-dataset `download_<stem>.py` script exists for this dataset name, a `-` being a `_` there."""
    return (pkg_dir / f"download_{name.replace('-', '_')}.py").exists()


def _glob_data_dir(glob: str) -> str | None:
    """The first path component under `data/` in a mixture glob — the acquisition output subdirectory.

    `data/all-nli/pair/train-*.parquet` -> `all-nli`; the value is matched against the generic
    `text_pairs.py` source directories to decide whether that script acquires the dataset.
    """
    parts = Path(glob).parts
    if "data" in parts:
        index = parts.index("data")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def _text_pairs_dirs() -> set[str]:
    """The `data/<dir>` names the generic `download_text_pairs.py` acquires, read from its `SOURCES` map.

    Parsed textually (the module imports `huggingface_hub` at top level, so it cannot be imported here):
    every `"<dir>": ("<repo>", ...)` entry in `SOURCES` is a directory `text_pairs.py` stages.
    """
    text = (pkg_dir / "download_text_pairs.py").read_text()
    return set(re.findall(r'"([\w\-]+)"\s*:\s*\(\s*"', text))


def _acquired_via_text_pairs(glob: str) -> bool:
    """Whether the generic `text_pairs.py` acquires the corpus this glob points at (by its `data/<dir>`)."""
    data_subdir = _glob_data_dir(glob)
    return data_subdir is not None and data_subdir in _text_pairs_dirs()


# Checks: each is an independent pytest case, and each is also called by `main` for
# the PASS summary.


def test_mixture_files_load() -> None:
    """Every mixture JSON parses and carries a `mixture` name and a non-empty `datasets` list."""
    for name in expected_mixtures:
        path = _mixture_path(name)
        assert path.exists(), f"missing mixture JSON: {path}"
        spec = _load_mixture(name)
        assert isinstance(spec, dict), f"{name}: top-level JSON is not an object"
        assert spec.get("mixture") == name, f"{name}: 'mixture' key is {spec.get('mixture')!r}, expected {name!r}"
        datasets = spec.get("datasets")
        assert isinstance(datasets, list), f"{name}: 'datasets' is not a list"
        assert datasets, f"{name}: 'datasets' is empty"


def test_dataset_entry_fields() -> None:
    """Every entry has a `name`, a `glob`, a `weight` in (0, 1] and the columns of one kind, as `read_entry_` wants."""
    for name in expected_mixtures:
        for entry in _load_mixture(name)["datasets"]:
            label = f"{name}:{entry.get('name')!r}"
            assert isinstance(entry.get("name"), str), f"{label}: missing 'name'"
            assert entry["name"], f"{label}: empty 'name'"
            weight = entry.get("weight")
            assert isinstance(weight, (int, float)), f"{label}: 'weight' not a number"
            assert not isinstance(weight, bool), f"{label}: 'weight' is a bool"
            assert 0.0 < float(weight) <= 1.0, f"{label}: 'weight' {weight} not in (0, 1]"
            assert isinstance(entry.get("glob"), str), f"{label}: missing 'glob'"
            assert entry["glob"], f"{label}: empty 'glob'"
            assert entry.keys() <= entry_keys, f"{label}: unknown keys {sorted(entry.keys() - entry_keys)}"
            kinds = [kind for kind in ("text", "positive_anchor", "choices") if entry.get(kind)]
            assert len(kinds) == 1, f"{label}: needs one of 'text', 'positive_anchor' or 'choices', has {kinds}"
            if kinds == ["positive_anchor"]:
                assert entry.get("positive_target"), f"{label}: no 'positive_target'"
            if kinds == ["choices"]:
                columns, needed = entry["choices"], {"state", "choices", "targets"}
                assert isinstance(columns, dict), f"{label}: 'choices' is not an object"
                assert needed <= columns.keys() <= needed | {"group"}, f"{label}: 'choices' has {sorted(columns)}"
                assert "balance" not in entry, f"{label}: 'balance' beside 'choices'"
            assert entry.get("media") in (None, entry.get("positive_target")), f"{label}: 'media' is no positive"
            assert entry.get("balance") in (None, "square_root"), f"{label}: 'balance' is not 'square_root'"
            captions = _named(entry, "positive_anchor") + _named(entry, "negative_anchor")
            assert set(_named(entry, "shared")) <= set(captions), f"{label}: 'shared' names no caption column"
            epochs = entry.get("epochs", 1)
            assert isinstance(epochs, (int, float)), f"{label}: 'epochs' {epochs!r} not a number"
            assert not isinstance(epochs, bool), f"{label}: 'epochs' is a bool"
            assert epochs > 0, f"{label}: 'epochs' {epochs} not positive"


def test_readme_epochs_match_mixture() -> None:
    """The `Epochs` column of `README.md` holds the caps of `omni_contrastive`, and a dash for the corpora it lacks."""
    mixture = _load_mixture("omni_contrastive")
    default_epochs = mixture.get("epochs", 3)
    caps = {entry["name"]: entry.get("epochs", default_epochs) for entry in mixture["datasets"]}
    row = re.compile(r"^\| (?:✔|🔜) \[(.+?)\].*\| +([\d.]+|—) \|$", re.MULTILINE)
    written = dict(row.findall((pkg_dir.parent / "README.md").read_text()))
    for corpus, epochs in written.items():
        cap = f"{caps[readme_names[corpus]]:g}" if corpus in readme_names else "—"
        assert epochs == cap, f"README.md caps {corpus} at {epochs} epochs, the mixture at {cap}"
    assert readme_names.keys() <= written.keys(), f"README.md lacks {sorted(readme_names.keys() - written.keys())}"


def test_column_consistency() -> None:
    """`mixtures.dataset_spec` unions each dataset across its mixtures and must not raise on a conflict."""
    names = sorted({entry["name"] for name in expected_mixtures for entry in _load_mixture(name)["datasets"]})
    for dataset_name in names:
        # Raises `ValueError` if a non-weight field disagrees across mixtures; a clean return is the check.
        mixtures.dataset_spec(dataset_name)


def test_entry_columns_flatten_captions() -> None:
    """An entry's caption arrays join its other columns, each `[k]` naming the list it picks from."""
    entry = {
        "positive_anchor": ["caption", "label"],
        "negative_anchor": ["wrong[1]"],
        "shared": "label",
        "positive_target": "jpg",
        "media": "jpg",
    }
    assert mixtures.entry_columns(entry) == {"caption", "label", "wrong", "jpg"}


def test_resolve_mixture_triples() -> None:
    """`resolve_mixture` yields one `(glob, weight, text_field)` per dataset, every weight strictly > 0."""
    for name in expected_mixtures:
        entries = _load_mixture(name)["datasets"]
        resolved = mixtures.resolve_mixture(name)
        assert len(resolved) == len(entries), f"{name}: resolve_mixture dropped/added rows"
        for resolved_glob, weight, text_field in resolved:
            assert isinstance(resolved_glob, str), f"{name}: resolved glob {resolved_glob!r} is not a string"
            assert resolved_glob, f"{name}: empty resolved glob"
            assert isinstance(weight, float), f"{name}: weight {weight!r} is not a float"
            assert weight > 0.0, f"{name}: non-positive weight {weight}"
            assert text_field is None or isinstance(text_field, str), f"{name}: bad text_field {text_field!r}"


def test_unchecked_releases_raise() -> None:
    """A glob over every release raises, as does one of a release that no card lists as checked."""
    with tempfile.TemporaryDirectory() as root:
        card = Path(root) / "data" / "pairs" / "README.md"
        card.parent.mkdir(parents=True)
        card.write_text("---\ndataset: pairs\nchecked: [v1, v3]\n---\n")
        (Path(root) / "data" / "bare" / "v1").mkdir(parents=True)
        mixtures.check_release("data/pairs/v3/train/*.parquet", Path(root))
        for glob in ("data/pairs/v*/train/*.parquet", "data/pairs/v2/train/*.parquet", "data/bare/v1/train/*"):
            try:
                mixtures.check_release(glob, Path(root))
            except ValueError:
                continue
            raise AssertionError(f"check_release accepted {glob}")


def test_translations_are_read() -> None:
    """Every translation that a release's card lists is read by an entry of that release.

    The card lists a translation's languages beside it, as `nllb3b_languages` for `nllb3b_captions`. A column without
    such a neighbor, as `other_moment_captions`, may stay unread, and a set without a card is not compared.
    """
    read: dict[tuple[str, str], set[str]] = {}
    for name in expected_mixtures:
        for entry in _load_mixture(name)["datasets"]:
            if published := re.match(r"data/([^/]+)/([^/]+)/train/", entry["glob"]):
                read.setdefault(published.groups(), set()).update(mixtures.entry_columns(entry))
    for (dataset, release), columns in read.items():
        card = mixtures.project_root / "data" / dataset / "README.md"
        listed = re.findall(r"^Columns(?: of `(.+)`)?: (.+)$", card.read_text() if card.exists() else "", re.MULTILINE)
        for columns_of, line in listed:
            held = set(re.findall(r"`(\w+)`", line)) if columns_of in ("", release) else set()
            translated = {column for column in held if column.replace("_captions", "_languages") in held - {column}}
            assert translated <= columns, f"no entry of {dataset}/{release} reads {sorted(translated - columns)}"


def test_unknown_mixture_raises() -> None:
    """`resolve_mixture` on an unregistered name is a hard `KeyError`, not a silent empty list."""
    try:
        mixtures.resolve_mixture("no_such_mixture")
    except KeyError:
        return
    raise AssertionError("resolve_mixture accepted an unknown mixture name")


def unacquired_datasets() -> list[tuple[str, str]]:
    """Every `(mixture, dataset)` acquired by neither a `download_<stem>.py` nor the generic `text_pairs.py`.

    Reported, not asserted: some corpora are staged by other means (kept-full multi-repo pulls, earlier
    tiers, manual index drops), so a non-empty list is a curation note rather than a validator failure.
    """
    missing: list[tuple[str, str]] = []
    for name in expected_mixtures:
        for entry in _load_mixture(name)["datasets"]:
            dataset_name, glob = entry["name"], entry["glob"]
            if not _has_downloader(dataset_name) and not _acquired_via_text_pairs(glob):
                missing.append((name, dataset_name))
    return missing


def test_download_coverage_reported() -> None:
    """Surface datasets acquired by neither path; informational, so it prints but never fails the suite."""
    missing = unacquired_datasets()
    if missing:
        rows = ", ".join(f"{mixture}:{dataset}" for mixture, dataset in missing)
        print(f"WARN acquired by neither download_<stem>.py nor text_pairs.py (staged elsewhere): {rows}")


def main() -> int:
    """Run every check, print a PASS summary, and return a process exit code."""
    checks = (
        test_mixture_files_load,
        test_dataset_entry_fields,
        test_readme_epochs_match_mixture,
        test_column_consistency,
        test_entry_columns_flatten_captions,
        test_resolve_mixture_triples,
        test_unchecked_releases_raise,
        test_translations_are_read,
        test_unknown_mixture_raises,
        test_download_coverage_reported,
    )
    for check in checks:
        check()
        print(f"  ok   {check.__name__}")

    entries = [(name, entry) for name in expected_mixtures for entry in _load_mixture(name)["datasets"]]
    unique_datasets = {entry["name"] for _mixture, entry in entries}
    missing = unacquired_datasets()

    print()
    print(f"mixtures checked      : {len(expected_mixtures)} ({', '.join(expected_mixtures)})")
    print(f"dataset entries       : {len(entries)} across mixtures, {len(unique_datasets)} unique names")
    for name in expected_mixtures:
        resolved = mixtures.resolve_mixture(name)
        weight_sum = sum(weight for _glob, weight, _field in resolved)
        drift = "" if abs(weight_sum - 1.0) <= weight_sum_tolerance else "  (relative shares)"
        print(f"  {name:18} {len(resolved):>2} datasets, weight-sum {weight_sum:.3f}{drift}")
    print(f"text_pairs dirs       : {len(_text_pairs_dirs())} generic-source directories")
    covered = len(unique_datasets) - len({d for _m, d in missing})
    print(f"acquisition coverage  : {covered}/{len(unique_datasets)} datasets via download_<stem>.py / text_pairs.py")
    if missing:
        print(f"  staged elsewhere ({len(missing)}): {', '.join(d for _m, d in missing)}")
    print()
    print("PASS — all mixture-catalog checks green")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
