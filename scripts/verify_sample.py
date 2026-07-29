"""
verify_sample.py — Step 1 of the project plan.

Generates a small sample (one JSONL file under samples/) and strictly verifies
the logic before we ever scale up:

    * every row validates against the schema invariants
    * correct_state != stale_state on every row
    * both states are still literally present in the prompt, i.e. compression
      never destroyed the answer
    * every complexity level is exercised
    * both entity pools (objects AND agents) are exercised
    * every compression mode / distractor position / distractor role is exercised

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
from staleness.config.controls import (  # noqa: E402
    CompressionMode,
    DistractorPosition,
    DistractorRole,
    EntityType,
    GenConfig,
)
from build_dataset import build, _even_split  # noqa: E402

SAMPLE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "samples",
    "sample_60.jsonl",
)

# Every axis on "mixed" so a single small sample covers the whole design space.
SAMPLE_CONFIG = GenConfig(
    entity_type="mixed",
    compression="mixed",
    distractor_position="mixed",
    distractor_role="mixed",
    distractor_count=(1, 3),
)

N = 60  # enough draws to hit every cell of the mixed design at least once


def main() -> None:
    records = build(n=N, split=_even_split(N), seed=0, config=SAMPLE_CONFIG)
    written = write_jsonl(records, SAMPLE_PATH)

    # Re-read from disk and strictly re-validate — proves the file is clean.
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    assert written == N and len(rows) == N, f"expected exactly {N} rows"

    seen = {"level": set(), "entity_type": set(), "compression": set(),
            "position": set(), "role": set()}
    for i, row in enumerate(rows):
        Record(**row).validate()  # raises if any invariant is broken
        assert row["correct_state"] != row["stale_state"], f"row {i}: states equal!"
        assert row["correct_state"] in row["prompt"], f"row {i}: answer not in prompt!"
        assert row["stale_state"] in row["prompt"], f"row {i}: stale anchor missing!"
        seen["level"].add(row["complexity_level"])
        seen["entity_type"].add(row["entity_type"])
        seen["compression"].add(row["compression"])
        seen["position"].add(row["distractor_position"])
        seen["role"].add(row["distractor_role"])

    assert seen["level"] == {1, 2, 3}, f"missing levels: {seen['level']}"
    assert seen["entity_type"] == {e.value for e in EntityType}, "missing an entity pool"
    assert seen["compression"] == {c.value for c in CompressionMode}, "missing a compression mode"
    assert seen["role"] == {r.value for r in DistractorRole}, "missing a distractor role"
    # 'none' shows up whenever a mixed draw lands on zero distractors.
    expected_positions = {p.value for p in DistractorPosition} - {"none"}
    assert expected_positions <= seen["position"], "missing a distractor position"

    print(f"OK — {N}-row sample verified and written to {SAMPLE_PATH}")
    print("Coverage:")
    for key, values in seen.items():
        print(f"  {key:12} {sorted(map(str, values))}")
    print("-" * 100)
    for row in rows[:12]:
        preview = row["prompt"].replace("\n", " / ")
        if len(preview) > 60:
            preview = preview[:57] + "..."
        print(
            f"L{row['complexity_level']} | {row['entity_type']:6} | "
            f"cmp={row['compression']:10} | pos={row['distractor_position']:12} | "
            f"role={row['distractor_role']:9} | n={row['n_distractors']} | "
            f"{row['stale_state']} -> {row['correct_state']} | {preview}"
        )
    print(f"  ... ({len(rows) - 12} more rows)")


if __name__ == "__main__":
    main()
