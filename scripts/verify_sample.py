"""
verify_sample.py — Step 1 of the project plan.

Generates a small 5-row sample (one JSONL file under samples/) and strictly
verifies the logic before we ever scale up:

    * every row validates against the schema invariants
    * correct_state != stale_state on every row
    * every complexity level is exercised

Run from the project root:
    python scripts/verify_sample.py
"""

from __future__ import annotations

import json
import os
import sys

# Make the project root importable when run as `python scripts/verify_sample.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from staleness.schema import Record  # noqa: E402
from staleness.writer import write_jsonl  # noqa: E402
from build_dataset import build  # noqa: E402

SAMPLE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "samples",
    "sample_5.jsonl",
)


def main() -> None:
    # 5 rows: 2 x L1, 2 x L2, 1 x L3 so all three levels appear.
    records = build(n=5, split=[2, 2, 1], seed=0)
    written = write_jsonl(records, SAMPLE_PATH)

    # Re-read from disk and strictly re-validate — proves the file is clean.
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    assert written == 5 and len(rows) == 5, "expected exactly 5 rows"
    levels_seen = set()
    for i, row in enumerate(rows):
        Record(**row).validate()  # raises if any invariant is broken
        assert row["correct_state"] != row["stale_state"], f"row {i}: states equal!"
        levels_seen.add(row["complexity_level"])
    assert levels_seen == {1, 2, 3}, f"missing levels: {levels_seen}"

    print(f"OK — 5-row sample verified and written to {SAMPLE_PATH}")
    print("-" * 70)
    for row in rows:
        preview = row["prompt"].replace("\n", " / ")
        if len(preview) > 90:
            preview = preview[:87] + "..."
        print(f"L{row['complexity_level']} | "
              f"{row['stale_state']} -> {row['correct_state']} | {preview}")


if __name__ == "__main__":
    main()
