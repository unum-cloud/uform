"""Download WebInstructFull: 11M mined instruction-response pairs; native (question, answer) parquet.

The upstream `TIGER-Lab/WebInstructFull` ships flat `data/train-*.parquet` already carrying the
`question` / `answer` columns the `webinstruct` mixture entry declares, so the `hf_snapshot` source
kind reads it. Its text column `source` becomes `corpus`, since `source` holds a row's name elsewhere.

File: scripts/datasets/download_webinstruct.py
Author: Ash Vardanian
Date: July 5, 2026
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub",
#     "pyarrow>=21.0.0",
# ]
# ///

import pyarrow as pa
from acquire import acquire


def _transform(table: pa.Table) -> pa.Table:
    return table.rename_columns({"source": "corpus"})


if __name__ == "__main__":
    raise SystemExit(
        acquire(
            "webinstruct",
            repo_id="TIGER-Lab/WebInstructFull",
            shard_suffix=(".parquet",),
            source_kind="hf_snapshot",
            out_name="webinstruct",
            transform=_transform,
        )
    )
