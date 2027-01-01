"""Write the choice columns of the passage and sentence-pair sets, as lists for `rewrite_bucket_shards write --new-columns`.

A passage row becomes a question with four lettered passages: its positive and three negatives drawn from its own
list, the positive's letter drawn too, and a one-hot target. A sentence-pair row becomes a true-or-false question
about its anchor and either its positive or its negative. The draws follow `seed` and the row's `item`, so a list
made again is the same list.

Each state is the layout of SearchDecision-Bench: `key: value` lines, a blank line, one English instruction, the
options after their letters, and `Answer: `. Passages lose their tails until the state fits `state_bytes`, and a
row whose question alone does not fit gets no choice. A row with a text of SearchDecision-Bench's held-out states
gets none either, since those states calibrate and measure the choice head.

    msmarco, webfaq-negatives      the row's own `negatives`
    mmarco, miracl, mr-tydi        the `negative` of every row of its question, or the publisher's full list
    all-nli                        "Does the second follow from the first?"
    quora-duplicates               "Do both ask the same?"

With `--negatives`, the publishers' lists of mmarco, miracl and mr-tydi are read from the folder that
`fetch_downloads_by_ranges hub <repository> --revision <revision>` fetched them into, at the revisions of
`negative_sources`: `sentence-transformers--miracl/<language>-triplet-100/`,
`castorini--mr-tydi/mrtydi-v1.1-<language>/train.jsonl.gz` and `unicamp-dl--mmarco/data/`, with the triples and
the English training questions. An mMARCO collection is read only for its subset, so each can be fetched before
its list and deleted after it. A row is joined by its question and its positive, and keeps the negatives of its
question where the join finds nothing.

A drawn negative may be a passage of a test, so the shards are compared with the tests once the columns are written
to a copy, and `--lists` with `--leave-out` and that comparison's lists copies the lists without the rows they
name, which then get no choice. With `--held-out` too, it also leaves out the rows whose state shows a held-out
text.

Each list is a Parquet file of `shard`, `row`, `row_sha256`, `state`, `choices`, `targets` and `group`, one for
each set, or for each subset with `--subsets`.

Usage:
    held_out='bucket/searchjev-decisions/v4/test/*.parquet'
    uv run scripts/datasets/choice_columns.py msmarco --root bucket --held-out "$held_out" --output lists
    cargo run --release --bin fetch_downloads_by_ranges -- --rate 500M hub castorini/mr-tydi \
        --revision 1d43c80218d06d0ef80f5b172ccabd848b948bc1 --patterns 'mrtydi-v1.1-*/train.jsonl.gz' --output negatives
    uv run scripts/datasets/choice_columns.py mr-tydi --root bucket --negatives negatives --held-out "$held_out" --output lists
    cargo run --release --bin fetch_downloads_by_ranges -- --rate 500M hub unicamp-dl/mmarco \
        --revision 6d039c4638c0ba3e46a9cb7b498b145e7edc6230 --patterns 'data/google/collections/german_collection.tsv' --output negatives
    uv run scripts/datasets/choice_columns.py mmarco --root bucket --negatives negatives --subsets de --held-out "$held_out" --output lists
    uv run scripts/datasets/choice_columns.py mmarco --lists lists/mmarco-*.parquet --leave-out matches/mmarco.tsv --output clean

File: scripts/datasets/choice_columns.py
Author: Ash Vardanian
Date: January 1, 2027
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "pyarrow>=21.0.0",
# ]
# ///

import argparse
import csv
import glob
import gzip
import hashlib
import html
import json
import re
import struct
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as compute
import pyarrow.csv as arrow_csv
import pyarrow.parquet as parquet

state_bytes = 4095
"""The longest state in bytes: a row of 4,096 columns, less the mask byte the decoder answers at."""
seed = 20270101
"""The seed that, with a row's `item`, fixes which negatives it offers and at which letters."""
rows_per_group = 4096
"""Rows per row group, as the choices of SearchDecision-Bench have them."""
shortest_cut = 64
"""The fewest bytes a cut passage keeps; a state that would cut deeper is not made."""
shortest_compared = 10
"""The fewest letters of a held-out text that a training text is compared by."""

mmarco_languages = {
    "ar": "arabic", "de": "german", "en": "english", "es": "spanish", "fr": "french", "hi": "hindi",
    "id": "indonesian", "it": "italian", "ja": "japanese", "nl": "dutch", "pt": "portuguese",
    "ru": "russian", "vi": "vietnamese", "zh": "chinese",
}  # fmt: skip
"""The mMARCO language of each subset that its Google translation covers."""

negative_sources = {
    "sentence-transformers/miracl": ("07e2b629250bf4185f4c87f640fac15949b8aa73", "*-triplet-100/*.parquet"),
    "castorini/mr-tydi": (
        "1d43c80218d06d0ef80f5b172ccabd848b948bc1",
        "mrtydi-v1.1-*/train.jsonl.gz,!mrtydi-v1.1-combined/*",
    ),
    "unicamp-dl/mmarco": (
        "6d039c4638c0ba3e46a9cb7b498b145e7edc6230",
        "data/triples.train.ids.small.tsv,data/google/queries/train/english_queries.train.tsv",
    ),
}
"""The repositories of the publishers' negatives, the revision fetched and the files taken; an mMARCO collection,
`data/google/collections/<language>_collection.tsv`, is fetched for its subset alone."""

list_schema = pa.schema(
    [
        ("shard", pa.string()),
        ("row", pa.int64()),
        ("row_sha256", pa.string()),
        ("state", pa.string()),
        ("choices", pa.binary()),
        ("targets", pa.binary()),
        ("group", pa.uint32()),
    ]
)

type Choice = tuple[int, str, bytes, bytes, int]
"""A made choice: the row's place in its shard, the state, the letters, their targets and the group."""

mask64 = (1 << 64) - 1


def splitmix64(value: int) -> int:
    """The SplitMix64 finalizer of @p value , the mixer of every key."""
    value = (value + 0x9E3779B97F4A7C15) & mask64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask64
    return value ^ (value >> 31)


def keys_of(name: bytes) -> Iterator[int]:
    """An endless stream of 64-bit keys from `seed` and the first 8 bytes of @p name ."""
    key = splitmix64(seed ^ int.from_bytes(name[:8].ljust(8, b"\0"), "little"))
    while True:
        yield key
        key = splitmix64(key)


def one_line(text: str) -> str:
    """The text with its line breaks as spaces, so each option keeps one line."""
    return re.sub(r"\s*[\r\n]+\s*", " ", text).strip()


def fold(text: str) -> str:
    """Letters and digits alone, case-folded, the form held-out texts are compared in."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def cut(text: str, limit: int) -> str:
    """The longest head of @p text within @p limit UTF-8 bytes, ending on a whole character."""
    encoded = text.encode()
    return text if len(encoded) <= limit else encoded[:limit].decode("utf-8", "ignore").rstrip()


def fit(passages: list[str], budget: int) -> list[str] | None:
    """Cut the longest @p passages to one share until they fit @p budget bytes, or `None` below `shortest_cut`."""
    sizes = [len(passage.encode()) for passage in passages]
    if sum(sizes) <= budget:
        return passages
    left, share = budget, 0
    for place, at in enumerate(sorted(range(len(sizes)), key=sizes.__getitem__)):
        share = left // (len(sizes) - place)
        if sizes[at] > share:
            break
        left -= sizes[at]
    if share < shortest_cut:
        return None
    return [cut(passage, share) for passage in passages]


def state_of(context: list[tuple[str, str]], instruction: str, options: list[str]) -> str:
    """The `key: value` lines, a blank line, the instruction, the lettered options and `Answer: `."""
    lines = [f"{key}: {value}" for key, value in context]
    lines += ["", instruction]
    lines += [f"{chr(ord('A') + at)}) {option}" for at, option in enumerate(options)]
    lines.append("Answer: ")
    return "\n".join(lines)


def context_state(context: list[tuple[str, str]], instruction: str, options: list[str]) -> str | None:
    """The state whose @p context values lose their tails to fit, with @p options whole."""
    keys, values = [key for key, _ in context], [one_line(value) for _, value in context]
    blank = state_of([(key, "") for key in keys], instruction, options)
    fitted = fit(values, state_bytes - len(blank.encode()))
    return None if fitted is None else state_of(list(zip(keys, fitted)), instruction, options)


def passage_state(query: str, passages: list[str]) -> str | None:
    """A query and four lettered passages, the passages cut to fit."""
    instruction = "Which passage answers the query?"
    passages = [one_line(passage) for passage in passages]
    blank = state_of([("query", one_line(query))], instruction, ["" for _ in passages])
    fitted = fit(passages, state_bytes - len(blank.encode()))
    return None if fitted is None else state_of([("query", one_line(query))], instruction, fitted)


def pair_state(first: str, second: str, instruction: str) -> str | None:
    """Two sentences and the options `true` and `false`, the sentences cut to fit."""
    return context_state([("first", first), ("second", second)], instruction, ["true", "false"])


def binary_columns(schema: pa.Schema) -> set[str]:
    """The columns that hold bytes, in lists or structs too, which a fingerprint leaves out even where null."""

    def holds_binary(kind: pa.DataType) -> bool:
        if pa.types.is_binary(kind) or pa.types.is_large_binary(kind) or pa.types.is_fixed_size_binary(kind):
            return True
        if pa.types.is_list(kind) or pa.types.is_large_list(kind):
            return holds_binary(kind.value_type)
        return pa.types.is_struct(kind) and any(holds_binary(field.type) for field in kind)

    return {field.name for field in schema if holds_binary(field.type)}


def fingerprint(row: dict, binary: set[str]) -> str:
    """The row's `row_sha256`, as `rewrite_bucket_shards` reads it.

    It is the first 16 hex digits of the SHA-256 of what Python prints for the row's sorted columns without the
    @p binary ones.
    """
    printed = str(sorted((name, value) for name, value in row.items() if name not in binary))
    return hashlib.sha256(printed.encode()).hexdigest()[:16]


def draw[element_type](candidates: list[element_type], count: int, keys: Iterator[int]) -> list[element_type]:
    """@p count of @p candidates without repeats, by a partial Fisher-Yates shuffle over the keys."""
    pool = list(candidates)
    for at in range(count):
        other = at + next(keys) % (len(pool) - at)
        pool[at], pool[other] = pool[other], pool[at]
    return pool[:count]


def passage_choices(
    rows: list[dict], negatives_of: Callable[[dict], list[str]], held_out: set[str], counted: Counter[str]
) -> list[Choice]:
    """For each row with three negatives, its state with the positive at a drawn letter, and its one-hot targets.

    @p counted gains the rows left without a choice, by why, and the states whose passages were cut.
    """
    made = []
    for place, row in enumerate(rows):
        negatives = [text for text in dict.fromkeys(negatives_of(row)) if text and text != row["positive"]]
        if not row["query"] or not row["positive"]:
            counted["no text"] += 1
            continue
        if len(negatives) < 3:
            counted["fewer than three negatives"] += 1
            continue
        keys = keys_of(row["item"])
        chosen = draw(negatives, 3, keys)
        right = next(keys) % 4
        passages = chosen[:right] + [row["positive"]] + chosen[right:]
        if any(fold(text) in held_out for text in [row["query"], *passages]):
            counted["held out"] += 1
            continue
        state = passage_state(row["query"], passages)
        if state is None:
            counted["no room"] += 1
            continue
        counted["cut"] += any(one_line(passage) not in state for passage in passages)
        targets = struct.pack("<4f", *[float(at == right) for at in range(4)])
        made.append((place, state, b"ABCD", targets, 0))
    return made


def pair_choices(rows: list[dict], instruction: str, held_out: set[str], counted: Counter[str]) -> list[Choice]:
    """For each row, its anchor with its positive or its negative, chosen by the lowest bit of its key.

    @p counted gains the rows left without a choice, by why.
    """
    made = []
    for place, row in enumerate(rows):
        follows = next(keys_of(row["item"])) & 1 == 0
        second = row["positive"] if follows else row["negative"]
        if not row["anchor"] or not second:
            counted["no text"] += 1
            continue
        if any(fold(text) in held_out for text in (row["anchor"], second)):
            counted["held out"] += 1
            continue
        state = pair_state(row["anchor"], second, instruction)
        if state is None:
            counted["no room"] += 1
            continue
        counted["true" if follows else "false"] += 1
        targets = struct.pack("<2f", *([1.0, 0.0] if follows else [0.0, 1.0]))
        made.append((place, state, b"AB", targets, 1))
    return made


def read_held_out(pattern: str) -> set[str]:
    """The folded texts of the held-out states.

    A state is text, `key: value` lines or the items of a list, one to a line, before its instruction. Each line is
    kept whole, with the value after its key, and each string inside a value that is JSON.
    """
    texts: set[str] = set()

    def keep(text: str) -> None:
        folded = fold(text)
        if len(folded) >= shortest_compared:
            texts.add(folded)

    paths = [path for path in sorted(glob.glob(pattern)) if "excluded" not in Path(path).name]
    if not paths:
        raise SystemExit(f"no held-out shard matches {pattern}")
    for path in paths:
        for state in parquet.read_table(path, columns=["state"])["state"].to_pylist():
            for line in state.rsplit("\n\n", 1)[0].split("\n"):
                keep(line)
                value = line.partition(": ")[2]
                try:
                    parsed = json.loads(value)
                except ValueError:
                    parsed = value
                if isinstance(parsed, dict):
                    parsed = [text for text in parsed.values() if isinstance(text, str)]
                if isinstance(parsed, list):
                    for element in parsed:
                        keep(element.get("text", "") if isinstance(element, dict) else str(element))
                else:
                    keep(str(parsed))
    return texts


def read_found(path: Path) -> Iterator[dict[str, str]]:
    """The lines of a list that `check_shards_against_tests text` wrote, by the names in its header."""
    with path.open(encoding="utf-8") as lines:
        yield from csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)


def subset_of(shard: Path) -> str:
    """The subset a shard belongs to, the part of its name before the shard number."""
    return shard.name.rsplit("-", 1)[0]


def pooled_negatives(shards: list[Path]) -> dict[tuple[str, str], list[str]]:
    """The `negative` of every row of each question, by subset and question, less any of the question's positives."""
    negatives: dict[tuple[str, str], list[str]] = {}
    positives: dict[tuple[str, str], set[str]] = {}
    for shard in shards:
        table = parquet.read_table(shard, columns=["query", "positive", "negative"])
        for query, positive, negative in zip(*(table[name].to_pylist() for name in ("query", "positive", "negative"))):
            negatives.setdefault((subset_of(shard), query), []).append(negative)
            positives.setdefault((subset_of(shard), query), set()).add(positive)
    return {key: [text for text in texts if text not in positives[key]] for key, texts in negatives.items()}


def read_tsv(path: Path, column_types: dict[str, pa.DataType]) -> pa.Table:
    """A headerless, unquoted TSV as the named typed columns, skipping rows with a stray tab."""
    return arrow_csv.read_csv(
        path,
        read_options=arrow_csv.ReadOptions(column_names=list(column_types)),
        parse_options=arrow_csv.ParseOptions(delimiter="\t", quote_char=False, invalid_row_handler=lambda row: "skip"),
        convert_options=arrow_csv.ConvertOptions(column_types=column_types),
    )


def miracl_negatives(folder: Path, subset: str) -> dict[tuple[str, str], list[str]]:
    """The 100 negatives of each question and positive of MIRACL's `<subset>-triplet-100`."""
    joined: dict[tuple[str, str], list[str]] = {}
    for path in sorted((folder / "sentence-transformers--miracl" / f"{subset}-triplet-100").glob("*.parquet")):
        table = parquet.read_table(path)
        names = [name for name in table.column_names if name.startswith("negative_")]
        columns = [table[name].to_pylist() for name in ["anchor", "positive", *names]]
        for query, positive, *negatives in zip(*columns):
            joined.setdefault((html.unescape(query), html.unescape(positive)), []).extend(
                html.unescape(text) for text in negatives if text
            )
    return joined


def mr_tydi_negatives(folder: Path, subset: str) -> dict[tuple[str, str], list[str]]:
    """The negative passages of each question and positive passage of Mr. TyDi's training file."""
    joined: dict[tuple[str, str], list[str]] = {}
    with gzip.open(folder / "castorini--mr-tydi" / f"mrtydi-v1.1-{subset}" / "train.jsonl.gz", "rt") as lines:
        for line in lines:
            record = json.loads(line)
            negatives = [html.unescape(passage["text"]) for passage in record["negative_passages"]]
            for positive in record["positive_passages"]:
                joined[(html.unescape(record["query"]), html.unescape(positive["text"]))] = negatives
    return joined


def mmarco_negatives(folder: Path, subset: str, rows: list[dict]) -> dict[tuple[str, str], list[str]]:
    """The negatives that mMARCO's training triples give each of @p rows , in the subset's Google translation.

    A row's question is found by its English `source_query`, and its positive must be the translation of one of
    that question's positives. Only the passages a row may draw are kept from the collection.
    """
    data = folder / "unicamp-dl--mmarco" / "data"
    language = mmarco_languages.get(subset)
    if language is None:
        return {}
    text_columns = {"id": pa.int64(), "text": pa.large_string()}
    queries = read_tsv(data / "google" / "queries" / "train" / "english_queries.train.tsv", text_columns)
    question_of = dict(zip(compute.utf8_trim_whitespace(queries["text"]).to_pylist(), queries["id"].to_pylist()))
    triples = read_tsv(
        data / "triples.train.ids.small.tsv", {"qid": pa.int64(), "positive": pa.int64(), "negative": pa.int64()}
    )
    questions = triples["qid"].to_numpy()
    order = np.argsort(questions, kind="stable")
    questions, positives, negatives = (
        questions[order],
        triples["positive"].to_numpy()[order],
        triples["negative"].to_numpy()[order],
    )
    starts = {int(question): int(start) for question, start in zip(*np.unique(questions, return_index=True))}
    ends = {question: int(np.searchsorted(questions, question, side="right")) for question in starts}

    wanted: dict[int, tuple[list[int], list[int]]] = {}
    for row in rows:
        question = question_of.get(row["source_query"].strip())
        if question is not None and question in starts and question not in wanted:
            span = slice(starts[question], ends[question])
            kept = set(positives[span].tolist())
            wanted[question] = (
                sorted(kept),
                [int(n) for n in dict.fromkeys(negatives[span].tolist()) if n not in kept],
            )
    needed = pa.array(sorted({passage for pair in wanted.values() for ids in pair for passage in ids}), pa.int64())
    passages = read_tsv(data / "google" / "collections" / f"{language}_collection.tsv", text_columns)
    passages = passages.filter(compute.is_in(passages["id"], value_set=needed))
    text_of = dict(zip(passages["id"].to_pylist(), compute.utf8_trim_whitespace(passages["text"]).to_pylist()))
    del passages

    joined: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        question = question_of.get(row["source_query"].strip())
        if question not in wanted:
            continue
        kept, offered = wanted[question]
        if row["positive"] not in {html.unescape(text_of.get(passage, "")) for passage in kept}:
            continue
        joined[(row["query"], row["positive"])] = [html.unescape(text_of[n]) for n in offered if n in text_of]
    return joined


def texts_of_state(state: str) -> Iterator[str]:
    """The texts a made state shows: the values of its `key: value` lines and its options, cut ones as cut."""
    context, _, options = state.partition("\n\n")
    yield from (line.partition(": ")[2] for line in context.split("\n"))
    yield from (line[3:] for line in options.split("\n")[1:-1])


def copy_lists_without(lists: list[Path], left_out: set[tuple[str, int]], held_out: set[str], output: Path) -> None:
    """Copy @p lists into @p output without the rows that @p left_out names or whose state shows a @p held_out text."""
    output.mkdir(parents=True, exist_ok=True)
    for path in lists:
        table = parquet.read_table(path)
        named = zip(table["shard"].to_pylist(), table["row"].to_pylist(), table["state"].to_pylist(), strict=True)
        keep = [
            (shard, row) not in left_out and not any(fold(text) in held_out for text in texts_of_state(state))
            for shard, row, state in named
        ]
        kept = table.filter(pa.array(keep))
        parquet.write_table(kept, output / path.name, compression="zstd")
        print(f"{path.name}: {kept.num_rows} of {table.num_rows} rows kept")


def main() -> int:
    """Write the list of one set, or one list for each of `--subsets`, or copy lists without the rows left out."""
    parser = argparse.ArgumentParser(
        description="Write the choice columns of a passage or sentence-pair set as a list."
    )
    parser.add_argument(
        "set", choices=["msmarco", "webfaq-negatives", "mmarco", "miracl", "mr-tydi", "all-nli", "quora-duplicates"]
    )
    parser.add_argument("--root", type=Path, help="a copy of the bucket, laid out as it is")
    parser.add_argument("--held-out", help="glob of SearchDecision-Bench's held-out shards")
    parser.add_argument(
        "--lists", nargs="+", type=Path, help="lists to copy without the rows of `--leave-out` and of `--held-out`"
    )
    parser.add_argument("--negatives", type=Path, help="the fetched publisher lists of mmarco, miracl and mr-tydi")
    parser.add_argument("--subsets", nargs="+", help="only these subsets, one list each")
    parser.add_argument(
        "--leave-out",
        nargs="+",
        default=[],
        type=Path,
        help="lists of `check_shards_against_tests text`, whose rows get no choice",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    left_out = {(line["shard"], int(line["row"])) for path in arguments.leave_out for line in read_found(path)}
    if arguments.lists:
        held_out = read_held_out(arguments.held_out) if arguments.held_out else set()
        copy_lists_without(arguments.lists, left_out, held_out, arguments.output)
        return 0
    if arguments.root is None or arguments.held_out is None:
        parser.error("making a list needs --root and --held-out")
    held_out = read_held_out(arguments.held_out)
    shards = sorted((arguments.root / arguments.set / "v4" / "train").glob("*.parquet"))
    pooled = pooled_negatives(shards) if arguments.set in ("mmarco", "miracl", "mr-tydi") else {}
    subsets = arguments.subsets or [None]
    for wanted in subsets:
        chosen = [shard for shard in shards if wanted is None or subset_of(shard) == wanted]
        rows_of = {shard: parquet.read_table(shard).to_pylist() for shard in chosen}
        binary_of = {shard: binary_columns(parquet.read_schema(shard)) for shard in chosen}
        joined: dict[str, dict[tuple[str, str], list[str]]] = {}
        if arguments.negatives is not None:
            for subset in sorted({subset_of(shard) for shard in chosen}):
                if arguments.set == "miracl":
                    joined[subset] = miracl_negatives(arguments.negatives, subset)
                elif arguments.set == "mr-tydi":
                    joined[subset] = mr_tydi_negatives(arguments.negatives, subset)
                elif arguments.set == "mmarco":
                    rows = [row for shard in chosen if subset_of(shard) == subset for row in rows_of[shard]]
                    joined[subset] = mmarco_negatives(arguments.negatives, subset, rows)
        columns: list[list] = [[] for _ in list_schema]
        counted: Counter[str] = Counter()
        for shard in chosen:
            rows, subset = rows_of[shard], subset_of(shard)
            counted["rows"] += len(rows)

            def negatives_of(row: dict) -> list[str]:
                fetched = joined.get(subset, {}).get((row["query"], row["positive"]))
                counted["joined to the publisher's list"] += fetched is not None
                return (
                    fetched if fetched is not None else row.get("negatives") or pooled.get((subset, row["query"]), [])
                )

            if arguments.set == "all-nli":
                made = pair_choices(rows, "Does the second follow from the first?", held_out, counted)
            elif arguments.set == "quora-duplicates":
                made = pair_choices(rows, "Do both ask the same?", held_out, counted)
            else:
                made = passage_choices(rows, negatives_of, held_out, counted)
            key = f"{arguments.set}/v4/train/{shard.name}"
            for place, state, letters, targets, group in made:
                if (key, place) in left_out:
                    counted["near a test"] += 1
                    continue
                for column, value in zip(
                    columns, (key, place, fingerprint(rows[place], binary_of[shard]), state, letters, targets, group)
                ):
                    column.append(value)
        name = arguments.set if wanted is None else f"{arguments.set}-{wanted}"
        arguments.output.mkdir(parents=True, exist_ok=True)
        parquet.write_table(
            pa.table(columns, schema=list_schema), arguments.output / f"{name}.parquet", compression="zstd"
        )
        reasons = ", ".join(f"{count} {reason}" for reason, count in sorted(counted.items()) if reason != "rows")
        print(f"{name}: {len(columns[0])} of {counted['rows']} rows get a choice; {reasons}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
