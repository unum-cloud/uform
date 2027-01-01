"""Shape XNLI, ARC, CommonsenseQA and PIQA into choice rows that also serve a pair entry.

Each set is fetched first, at the revision below, by `fetch_downloads_by_ranges hub <repository> --revision
<revision> --output <sources>`, which lands it in `<sources>/<owner>--<name>`. Every row becomes a state in the
layout of SearchDecision-Bench, read by the choices loader from `state`, `choices`, `targets` and `group`, beside
the columns its pair entry reads:

    xnli             premise, entailment, neutral, contradiction   one row per premise, lists of its hypotheses
    arc              question, answer, wrong_answers               subsets `challenge` and `easy`
    commonsense-qa   question, answer, wrong_answers
    piqa             question, answer, wrong_answers               the goal, its solution and the other one

An XNLI row asks about one of its premise's hypotheses, drawn by `seed`, the language and the premise, with the
options in SearchDecision-Bench's order. XNLI's training text is machine-translated and split into tokens, so it
is joined again: no spaces between Thai letters or between Chinese characters, punctuation against its word, an
apostrophe against the word it ends or starts, and French elisions whole. Its validation and test parts were
translated by people and stay as they are.

Each split lands as Parquet shards in the layout of the bucket, with `item` naming a row by its state and `source`
by its English premise or its question:

    <set>/v4/train/<subset>-00000.parquet                       for the choices loader and the pair entry
    <set>/v4/test/{val,test}-<subset>-00000.parquet             the source's validation and test parts
    <set>/v4/test/excluded-overlap-<subset>-00000.parquet       training rows with a text of those parts

CommonsenseQA and PIQA publish no answers to their test parts, whose rows have no targets. Naming the rows needs
`cargo`, CMake and a C++ compiler.

Usage:
    uv run scripts/datasets/download_choice_sets.py --sources downloads --output corpus

File: scripts/datasets/download_choice_sets.py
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
import re
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet
from choice_columns import context_state, fold, keys_of, one_line, rows_per_group, state_bytes, state_of
from sharding import atomic_write, name_rows

revisions = {
    "facebook/xnli": "b8dd5d7af51114dbda02c0e3f6133f332186418e",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "tau/commonsense_qa": "94630fe30dad47192a8546eb75f094926d47e155",
    # The hub's Parquet conversion of the set, whose main branch holds only a loading script.
    "ybisk/piqa": "142c51238b3ca2bc61e9a075913871b8b600e8e1",
}
"""The repositories and the revisions every conversion reads."""

xnli_languages = "ar bg de el en es fr hi ru sw th tr ur vi zh".split()
xnli_labels = ["entailment", "neutral", "contradiction"]
"""XNLI's labels by their number."""
xnli_options = ["entailment", "contradiction", "neutral"]
"""The options of an XNLI state, in SearchDecision-Bench's order."""
shortest_compared = 12
"""The fewest letters of a test text that a training text is compared by."""
longest_common_option = 30
"""The fewest letters of a test's option that a training text is compared by, as the frozen-test check's pieces."""

thai_letters = "\u0e00-\u0e7f"
chinese_characters = "\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
closing_marks = r".,;:!?%)\]}»、。，！？；：।॥؟،۔"
opening_marks = r"(\[{«"


def detokenize(text: str, language: str) -> str:
    """Join the tokens of XNLI's machine-translated training text again."""
    if language == "th":
        text = re.sub(f"(?<=[{thai_letters}]) +(?=[{thai_letters}])", "", text)
    if language == "zh":
        text = re.sub(f"(?<=[{chinese_characters}]) +(?=[{chinese_characters}])", "", text)
        text = re.sub(
            f"(?<=[{chinese_characters}]) +(?=[{closing_marks}])|(?<=[{closing_marks}]) +(?=[{chinese_characters}])",
            "",
            text,
        )
    text = re.sub(f" +(?=[{closing_marks}])", "", text)
    text = re.sub(f"(?<=[{opening_marks}]) +", "", text)
    text = re.sub(r"(?<=\w) +'(?=\w)", "'", text)
    if language == "fr":
        text = re.sub(r"(?<=\w') +(?=\w)", "", text)
    return text.strip()


xnli_schema = pa.schema(
    [
        ("premise", pa.string()),
        ("entailment", pa.list_(pa.string())),
        ("neutral", pa.list_(pa.string())),
        ("contradiction", pa.list_(pa.string())),
        ("positive", pa.string()),
        ("choices", pa.binary()),
        ("targets", pa.binary()),
        ("group", pa.uint32()),
        ("source_positive", pa.string()),
    ]
)
xnli_test_schema = pa.schema(
    [
        ("premise", pa.string()),
        ("hypothesis", pa.string()),
        ("label", pa.string()),
        ("positive", pa.string()),
        ("choices", pa.binary()),
        ("targets", pa.binary()),
        ("group", pa.uint32()),
        ("source_positive", pa.string()),
    ]
)
question_schema = pa.schema(
    [
        ("question", pa.string()),
        ("answer", pa.string()),
        ("wrong_answers", pa.list_(pa.string())),
        ("positive", pa.string()),
        ("choices", pa.binary()),
        ("targets", pa.binary()),
        ("group", pa.uint32()),
        ("source_positive", pa.string()),
    ]
)


def choice(state: str, right: int | None, count: int) -> dict:
    """The choice columns of a state whose right letter is @p right , or none where the source has no answer."""
    targets = None if right is None else struct.pack(f"<{count}f", *[float(at == right) for at in range(count)])
    return {"positive": state, "choices": "ABCDEFGH"[:count].encode(), "targets": targets, "group": 0}


def nli_state(premise: str, hypothesis: str) -> str | None:
    """A premise, a hypothesis and the three relations as options, the two sentences cut to fit."""
    instruction = "What is the relation of the hypothesis to the premise?"
    return context_state([("premise", premise), ("hypothesis", hypothesis)], instruction, xnli_options)


def question_state(key: str, question: str, instruction: str, options: list[str]) -> str | None:
    """A question and its options, all whole, or `None` where they do not fit."""
    state = state_of([(key, one_line(question))], instruction, [one_line(option) for option in options])
    return state if len(state.encode()) <= state_bytes else None


def write_named(rows: list[dict], path: Path, schema: pa.Schema) -> None:
    """Write @p rows and name them by `positive` and `source_positive`, then call the state `state`."""
    with atomic_write(path) as temporary:
        parquet.write_table(pa.Table.from_pylist(rows, schema=schema), temporary)
        name_rows(temporary)
        named = parquet.read_table(temporary)
        named = named.rename_columns(["state" if name == "positive" else name for name in named.column_names])
        parquet.write_table(named, temporary, compression="zstd", row_group_size=rows_per_group)


def write_withheld(rows: list[dict], path: Path, schema: pa.Schema) -> None:
    """Write @p rows without names, as the shards of excluded rows beside a set's tests are."""
    table = pa.Table.from_pylist(rows, schema=schema).drop_columns(["source_positive"])
    table = table.rename_columns(["state" if name == "positive" else name for name in table.column_names])
    with atomic_write(path) as temporary:
        parquet.write_table(table, temporary, compression="zstd", row_group_size=rows_per_group)


def texts_of(rows: list[dict], names: list[str]) -> set[str]:
    """The folded texts of @p rows in the columns @p names , lists included, long enough to compare."""
    texts = set()
    for row in rows:
        for name in names:
            for text in row[name] if isinstance(row[name], list) else [row[name]]:
                if text and len(folded := fold(text)) >= shortest_compared:
                    texts.add(folded)
    return texts


def split_off_tests(rows: list[dict], tests: set[str], names: list[str]) -> tuple[list[dict], list[dict]]:
    """The rows with no text of @p tests , and the rows with one."""
    kept, withheld = [], []
    for row in rows:
        (withheld if texts_of([row], names) & tests else kept).append(row)
    return kept, withheld


def shape_xnli(sources: Path, output: Path) -> None:
    """Write XNLI's training premises and its validation and test pairs, language by language."""
    root = sources / "facebook--xnli"
    english = parquet.read_table(root / "en" / "train-00000-of-00001.parquet").to_pylist()
    # An English test premise is a test text in every language, however it was translated.
    english_tests = [
        row
        for split in ("validation", "test")
        for row in parquet.read_table(root / "en" / f"{split}-00000-of-00001.parquet").to_pylist()
    ]
    english_tested = texts_of(english_tests, ["premise", "hypothesis"])
    # A premise is one row in every language, found by its English text, which translations follow.
    places_of: dict[str, list[int]] = {}
    for place, row in enumerate(english):
        places_of.setdefault(row["premise"], []).append(place)
    for language in xnli_languages:
        tests, tested = {}, []
        for split, name in (("validation", "val"), ("test", "test")):
            rows = parquet.read_table(root / language / f"{split}-00000-of-00001.parquet").to_pylist()
            originals = parquet.read_table(root / "en" / f"{split}-00000-of-00001.parquet")["premise"].to_pylist()
            tests[name] = []
            for row, original in zip(rows, originals, strict=True):
                state = nli_state(row["premise"], row["hypothesis"])
                if state is None:
                    continue
                right = xnli_options.index(xnli_labels[row["label"]])
                label = {"premise": row["premise"], "hypothesis": row["hypothesis"], "label": xnli_labels[row["label"]]}
                tests[name].append({**label, **choice(state, right, 3), "source_positive": original})
            tested += tests[name]
        rows = parquet.read_table(root / language / "train-00000-of-00001.parquet").to_pylist()
        if len(rows) != len(english) or any(row["label"] != original["label"] for row, original in zip(rows, english)):
            raise SystemExit(f"xnli: the {language} training rows do not follow the English ones")
        shaped = []
        for index, (original, places) in enumerate(places_of.items()):
            premise = detokenize(rows[places[0]]["premise"], language)
            hypotheses = [(detokenize(rows[place]["hypothesis"], language), rows[place]["label"]) for place in places]
            hypotheses = [(text, label) for text, label in hypotheses if text]
            if not premise or not hypotheses:
                continue
            hypothesis, label = hypotheses[next(keys_of(f"{language}{index}".encode())) % len(hypotheses)]
            state = nli_state(premise, hypothesis)
            if state is None:
                continue
            by_label = {
                name: [text for text, other in hypotheses if other == at] for at, name in enumerate(xnli_labels)
            }
            right = xnli_options.index(xnli_labels[label])
            shaped.append({"premise": premise, **by_label, **choice(state, right, 3), "source_positive": original})
        compared = ["premise", *xnli_labels, "source_positive"]
        test_texts = texts_of(tested, ["premise", "hypothesis"]) | english_tested
        kept, withheld = split_off_tests(shaped, test_texts, compared)
        folder = output / "xnli" / "v4"
        # `all-nli` holds the English pairs, and the paired loader skips a shard with no negatives.
        schema = xnli_schema
        if language == "en":
            schema = pa.schema([field for field in xnli_schema if field.name not in xnli_labels])
        write_named(kept, folder / "train" / f"{language}-00000.parquet", schema)
        if withheld:
            write_withheld(withheld, folder / "test" / f"excluded-overlap-{language}-00000.parquet", schema)
        for name, rows in tests.items():
            write_named(rows, folder / "test" / f"{name}-{language}-00000.parquet", xnli_test_schema)
        print(
            f"xnli {language}: {len(kept)} training premises, {len(withheld)} withheld, {len(tests['val'])} val, {len(tests['test'])} test"
        )


def question_rows(rows: list[dict], key: str, instruction: str) -> list[dict]:
    """Rows of `question`, `options` and `right`, the place of the right option or `None`, as choice rows."""
    shaped = []
    for row in rows:
        state = question_state(key, row["question"], instruction, row["options"])
        if state is None:
            continue
        right, options = row["right"], row["options"]
        shaped.append(
            {
                "question": row["question"],
                "answer": None if right is None else options[right],
                "wrong_answers": [option for at, option in enumerate(options) if at != right],
                **choice(state, right, len(options)),
                "source_positive": row["question"],
            }
        )
    return shaped


def arc_rows(path: Path) -> list[dict]:
    """ARC and CommonsenseQA rows, whose options are lettered or numbered by the source."""
    rows = []
    for row in parquet.read_table(path).to_pylist():
        labels = row["choices"]["label"]
        right = labels.index(row["answerKey"]) if row["answerKey"] in labels else None
        rows.append({"question": row["question"], "options": row["choices"]["text"], "right": right})
    return rows


def piqa_rows(path: Path) -> list[dict]:
    """PIQA rows, whose label is the place of the solution that works, or -1 where the source hides it."""
    rows = []
    for row in parquet.read_table(path).to_pylist():
        right = row["label"] if row["label"] in (0, 1) else None
        rows.append({"question": row["goal"], "options": [row["sol1"], row["sol2"]], "right": right})
    return rows


def tests_of(parts: list[dict[str, list[dict]]]) -> set[str]:
    """The folded questions of the validation and test parts of every subset of a set, and their long options.

    An option shorter than `longest_common_option` letters, as "carbon dioxide", is in many questions and tells
    nothing of a leak.
    """
    rows = [row for subset in parts for part in ("val", "test") for row in subset[part]]
    options = {text for text in texts_of(rows, ["options"]) if len(text) >= longest_common_option}
    return texts_of(rows, ["question"]) | options


def shape_questions(
    name: str, subset: str, parts: dict[str, list[dict]], tests: set[str], key: str, instruction: str, output: Path
) -> None:
    """Write the train, val and test parts of one subset, the training rows with a text of @p tests withheld."""
    shaped = {part: question_rows(rows, key, instruction) for part, rows in parts.items()}
    compared = ["question", "answer", "wrong_answers"]
    kept, withheld = split_off_tests(shaped["train"], tests, compared)
    folder = output / name / "v4"
    write_named(kept, folder / "train" / f"{subset}-00000.parquet", question_schema)
    if withheld:
        write_withheld(withheld, folder / "test" / f"excluded-overlap-{subset}-00000.parquet", question_schema)
    for part in ("val", "test"):
        write_named(shaped[part], folder / "test" / f"{part}-{subset}-00000.parquet", question_schema)
    counts = ", ".join(f"{len(shaped[part])} {part}" for part in ("val", "test"))
    print(f"{name} {subset}: {len(kept)} training questions, {len(withheld)} withheld, {counts}")


def main() -> int:
    """Shape every set from the fetched sources."""
    parser = argparse.ArgumentParser(description="Shape XNLI, ARC, CommonsenseQA and PIQA into choice rows.")
    parser.add_argument(
        "--sources", type=Path, required=True, help="the folder `fetch_downloads_by_ranges hub` fetched into"
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    sources, output = arguments.sources, arguments.output
    splits = {"train": "train", "val": "validation", "test": "test"}
    arc = {
        subset: {
            part: arc_rows(sources / "allenai--ai2_arc" / folder / f"{split}-00000-of-00001.parquet")
            for part, split in splits.items()
        }
        for subset, folder in (("challenge", "ARC-Challenge"), ("easy", "ARC-Easy"))
    }
    for subset, parts in arc.items():
        shape_questions(
            "arc", subset, parts, tests_of(list(arc.values())), "question", "Which answer is right?", output
        )
    parts = {
        part: arc_rows(sources / "tau--commonsense_qa" / "data" / f"{split}-00000-of-00001.parquet")
        for part, split in splits.items()
    }
    shape_questions("commonsense-qa", "en", parts, tests_of([parts]), "question", "Which answer is right?", output)
    parts = {
        part: piqa_rows(sources / "ybisk--piqa" / "plain_text" / split / "0000.parquet")
        for part, split in splits.items()
    }
    shape_questions("piqa", "en", parts, tests_of([parts]), "goal", "Which solution reaches the goal?", output)
    shape_xnli(sources, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
