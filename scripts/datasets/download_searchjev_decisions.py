"""Download SearchDecision-Bench and convert its questions into choice rows.

Every `choice` question and every `noul` proposition becomes one row: the state, the question and
its options lettered `A`, `B`, ... as text, the option letters as the choice bytes, and one
little-endian Float32 target probability per letter. A `noul` is a two-option choice between true
and false. `score` questions, masked questions and questions with more options than letters are
left out.

Each split lands as Parquet shards in the layout of the bucket, with `item` naming a row by its text
and `source` by its state, which the questions about one state share:

    v4/train/all-00000.parquet     # the train split, for the choices loader
    v4/test/val-00000.parquet      # the val split, held out
    v4/test/test-00000.parquet     # the test split, held out

The held-out splits also land as JSON lines under `heldout/` for `uform_eval --calibrate`. `group` is
the question type: 0 for a choice, 1 for a proposition. The subset is `all`, as most English states
come with Chinese questions, and the release only guesses each state's language from its script.
Naming the rows needs `cargo`, CMake and a C++ compiler.

Usage:
    uv run scripts/datasets/download_searchjev_decisions.py [--data-root data]

File: scripts/datasets/download_searchjev_decisions.py
Author: Ash Vardanian
Date: October 27, 2026
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub",
#     "pyarrow>=21.0.0",
# ]
# ///

import argparse
import json
import struct
from collections.abc import Iterable, Iterator
from itertools import batched
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet
from huggingface_hub import snapshot_download
from sharding import atomic_write, name_rows

#: The release and the revision every conversion reads.
repo_id = "SearchJev/search_jev_unified_v2_release_20260928"
revision = "ce677ef8db3dbddce4608d8182bfeb93b62edf81"

#: The option letters, one choice byte each; a question with more options is left out.
option_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

#: The calibration group of each kept question type.
group_of_type = {"choice": 0, "noul": 1}

#: The state, the choices, the targets, the group and the text of the state alone.
type ChoiceRow = tuple[str, bytes, list[float], int, str]

#: Rows per Parquet shard and per row group, the unit the choices loader draws.
rows_per_shard = 65_536
rows_per_group = 4_096


def _state_text(state: object) -> str:
    """The state as text: a string as is, an object as `key: value` lines, a list one item per line."""
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        return "\n".join(f"{key}: {_value_text(value)}" for key, value in state.items())
    if isinstance(state, list):
        return "\n".join(_value_text(value) for value in state)
    return _value_text(state)


def _value_text(value: object) -> str:
    """A string as is, anything else as compact JSON."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _options(question: dict, answer: dict) -> tuple[list[tuple[str, str]], list[float]] | None:
    """The question's `(name, description)` options and their target probabilities, or `None` to skip it."""
    if question["type"] == "noul":
        criteria = question.get("criteria") or {}
        probability = float(answer["noul"])
        options = [("true", criteria.get("true", "")), ("false", criteria.get("false", ""))]
        return options, [probability, 1.0 - probability]
    criteria = question.get("criteria") or {}
    if not isinstance(criteria, dict) or not 2 <= len(criteria) <= len(option_letters):
        return None
    options = [(str(name), _value_text(description)) for name, description in criteria.items()]
    probabilities = answer.get("probabilities") or {answer.get("choice"): 1.0}
    targets = [max(float(probabilities.get(name, 0.0)), 0.0) for name, _ in options]
    total = sum(targets)
    if total <= 0.0:
        return None
    return options, [target / total for target in targets]


def _rows(data_path: Path, index_path: Path) -> Iterator[ChoiceRow]:
    """Yield a row for every kept question of one split."""
    with data_path.open(encoding="utf-8") as data_file, index_path.open(encoding="utf-8") as index_file:
        for line, index_line in zip(data_file, index_file, strict=True):
            row, index = json.loads(line), json.loads(index_line)
            masked = index.get("masked_questions") or {}
            state = _state_text(row["state"])
            for question_id, question in row["questions"].items():
                group = group_of_type.get(question["type"])
                answer = row["answers"].get(question_id)
                if group is None or answer is None or question_id in masked:
                    continue
                kept = _options(question, answer)
                if kept is None:
                    continue
                options, targets = kept
                letters = option_letters[: len(options)]
                lines = [state, "", question.get("instructions", "")]
                for letter, (name, description) in zip(letters, options, strict=True):
                    lines.append(f"{letter}) {name}: {description}" if description else f"{letter}) {name}")
                lines.append("Answer: ")
                yield "\n".join(lines), letters.encode("ascii"), targets, group, state


def _write_shards(rows: Iterable[ChoiceRow], directory: Path, subset: str) -> int:
    """Write @p rows as the named Parquet shards `<subset>-00000.parquet`, ... of @p directory."""
    # Named as a translated passage and its original, which relate as a question and its state.
    schema = pa.schema(
        [
            ("positive", pa.string()),
            ("choices", pa.binary()),
            ("targets", pa.binary()),
            ("group", pa.uint32()),
            ("source_positive", pa.string()),
        ]
    )
    written = 0
    for shard, batch in enumerate(batched(rows, rows_per_shard)):
        states, offered, targets, groups, originals = zip(*batch, strict=True)
        probabilities = [struct.pack(f"<{len(row)}f", *row) for row in targets]
        path = directory / f"{subset}-{shard:05d}.parquet"
        with atomic_write(path) as temporary:
            parquet.write_table(pa.table([states, offered, probabilities, groups, originals], schema=schema), temporary)
            name_rows(temporary)
            named = parquet.read_table(temporary).rename_columns({"positive": "state"})
            parquet.write_table(named, temporary, compression="zstd", row_group_size=rows_per_group)
        written += len(batch)
    return written


def _write_heldout(rows: Iterable[ChoiceRow], path: Path) -> int:
    """Write @p rows as the `{"state", "choices", "targets", "group"}` JSON lines `uform_eval` reads."""
    written = 0
    with atomic_write(path) as temporary, temporary.open("w", encoding="utf-8") as file:
        for state, choices, targets, group, _ in rows:
            line = {"state": state, "choices": choices.decode("ascii"), "targets": targets, "group": group}
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
            written += 1
    return written


def main() -> int:
    """Fetch the pinned release, then convert its train, val and test splits."""
    parser = argparse.ArgumentParser(description="Download SearchDecision-Bench and convert it to choice rows.")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    arguments = parser.parse_args()
    root = arguments.data_root / "searchjev-decisions"
    raw = root / "raw"
    snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=raw,
        allow_patterns=["*.jsonl", "*.json", "*.md"],
    )
    trained = _write_shards(_rows(raw / "train.jsonl", raw / "train_index.jsonl"), root / "v4" / "train", "all")
    print(f"searchjev-decisions: {trained} training questions")
    for split in ("val", "test"):
        rows = list(_rows(raw / f"{split}.jsonl", raw / f"{split}_index.jsonl"))
        kept = _write_shards(rows, root / "v4" / "test", split)
        _write_heldout(rows, root / "heldout" / f"{split}.jsonl")
        print(f"searchjev-decisions: {kept} held-out {split} questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
