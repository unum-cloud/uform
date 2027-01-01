"""Unit checks for the choice states: their length, XNLI's joined tokens and the held-out texts.

Run:
    uv run scripts/datasets/test_choice_sets.py
    python -m pytest scripts/datasets/test_choice_sets.py

File: scripts/datasets/test_choice_sets.py
Author: Ash Vardanian
Date: January 1, 2027
"""

# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pyarrow>=21.0.0", "pytest>=8"]
# ///

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet
import pytest
from choice_columns import fold, one_line, passage_state, read_held_out, state_bytes
from download_choice_sets import detokenize


def test_state_fits_and_cuts_whole_characters() -> None:
    """Passages of three-byte characters are cut to fit the state, each to a head of its whole characters."""
    passages = ["中" * 3000, "文" * 2000, "short passage", "字" * 1000]
    state = passage_state("哪一段回答了问题？", passages)
    assert state is not None
    assert len(state.encode()) <= state_bytes
    options = state.split("\n")[3:-1]
    for option, passage in zip(options, passages, strict=True):
        assert passage.startswith(option[3:])
    assert options[2] == "C) short passage"


def test_detokenize_joins_thai_and_french() -> None:
    """Thai loses the spaces between its letters, French its spaces before punctuation and inside elisions."""
    assert detokenize("ฉัน ไม่ รู้ ว่า พวกเขา ได้ ตั๋ว มา เพื่อ อะไร", "th") == "ฉันไม่รู้ว่าพวกเขาได้ตั๋วมาเพื่ออะไร"
    assert detokenize("ดี , ฉัน ไม่ ได้ คิด .", "th") == "ดี, ฉันไม่ได้คิด."
    assert detokenize("Qu' est-ce que tu en sais ?", "fr") == "Qu'est-ce que tu en sais?"
    assert detokenize("Quand j' ai vu sa photo , mon coeur ( vraiment ) a battu .", "fr") == (
        "Quand j'ai vu sa photo, mon coeur (vraiment) a battu."
    )


def test_held_out_keeps_plain_text_states(tmp_path: Path) -> None:
    """A state that is plain text, with no `key: value` lines, gives its lines as held-out texts."""
    state = "物流很快，提前两天到了，合身\n\n麻烦判断一下，这条评论的情感是否为正面。\nA) true\nB) false\nAnswer: "
    parquet.write_table(pa.table({"state": [state]}), tmp_path / "test-00000.parquet")
    held_out = read_held_out(str(tmp_path / "*.parquet"))
    assert fold(one_line("物流很快，提前两天到了，合身")) in held_out
    assert fold("麻烦判断一下，这条评论的情感是否为正面。") not in held_out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
