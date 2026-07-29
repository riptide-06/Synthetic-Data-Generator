"""
build_dataset.py — main CLI orchestrator for the stale-state dataset.

Generates N records split across complexity levels 1/2/3 and writes them to a
.jsonl file. Fully deterministic given --seed, so teammates can regenerate the
exact dataset instead of shipping large files.

The four experimental axes (entity type, compression, distractor position,
distractor role) are all exposed as flags. Every one of them also accepts
`mixed`, which samples that axis per record from the seeded RNG — that is how
you build a stratified dataset in a single run.

Usage
-----
    # 5,000 rows, evenly split across levels, deterministic:
    python build_dataset.py --n 5000 --out data/staleness_5k.jsonl --seed 42

    # custom split (must sum to --n) and a specific level mix:
    python build_dataset.py --n 6000 --split 2000 2000 2000 --out data/mix.jsonl

    # fully stratified sweep across every control axis:
    python build_dataset.py --n 5000 --entity-type mixed --compression mixed \
        --distractor-position mixed --distractor-role mixed --distractors 2 5 \
        --out data/sweep.jsonl

    # one targeted ablation: system-role distractors placed after the update,
    # with the pre-update history aggressively summarized
    python build_dataset.py --n 1000 --distractor-position post_update \
        --distractor-role system --compression aggressive --out data/ablation.jsonl
"""

from __future__ import annotations

import argparse
import random
from typing import List

from staleness.config.controls import (
    CompressionMode,
    DistractorPosition,
    DistractorRole,
    EntityType,
    GenConfig,
    choices_for,
    validate_count_range,
)
from staleness.schema import Record
from staleness.writer import write_jsonl
from staleness.generators import level1, level2, level3

LEVEL_GENERATORS = {1: level1, 2: level2, 3: level3}


def _even_split(n: int) -> List[int]:
    """Split n as evenly as possible across the 3 levels (remainder to earlier levels)."""
    base, rem = divmod(n, 3)
    return [base + (1 if i < rem else 0) for i in range(3)]


def build(
    n: int, split: List[int], seed: int, config: GenConfig | None = None
) -> List[Record]:
    """Generate `split[i]` records for level i+1 using one seeded RNG."""
    if sum(split) != n:
        raise ValueError(f"--split {split} sums to {sum(split)}, expected --n {n}")

    config = config or GenConfig()
    rng = random.Random(seed)  # single seeded source => reproducible
    records: List[Record] = []
    for level, count in zip((1, 2, 3), split):
        records.extend(LEVEL_GENERATORS[level].generate_batch(rng, count, config))
    return records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate the stale-state dataset (.jsonl).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n", type=int, default=5000, help="Total rows to generate.")
    p.add_argument(
        "--split",
        type=int,
        nargs=3,
        metavar=("L1", "L2", "L3"),
        default=None,
        help="Per-level counts; must sum to --n. Default: even split.",
    )
    p.add_argument("--out", type=str, default="data/staleness.jsonl", help="Output .jsonl path.")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility.")

    # --- experimental control axes -------------------------------------------
    ctrl = p.add_argument_group(
        "experimental controls",
        "Every axis also accepts 'mixed', which samples it per record from --seed.",
    )
    ctrl.add_argument(
        "--entity-type",
        choices=choices_for(EntityType),
        default="mixed",
        help="Pool the tracked subject is drawn from (objects vs. agents).",
    )
    ctrl.add_argument(
        "--compression",
        choices=choices_for(CompressionMode),
        default=CompressionMode.NONE.value,
        help="How much pre-update context is summarized away.",
    )
    ctrl.add_argument(
        "--distractor-position",
        choices=choices_for(DistractorPosition),
        default=DistractorPosition.MIDDLE.value,
        help="Where distractor text is injected relative to the setup/update.",
    )
    ctrl.add_argument(
        "--distractor-role",
        choices=choices_for(DistractorRole),
        default=DistractorRole.AUTO.value,
        help="Speaker the distractor is attributed to ('auto' matches the host format).",
    )
    ctrl.add_argument(
        "--distractors",
        type=int,
        nargs="+",
        metavar="N",
        default=None,
        help=(
            "Distractor count: one value for exact, two for an inclusive range. "
            "Applies to ALL levels. Default: per-level (L1/L2 = 0, L3 = 3-4)."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    split = args.split if args.split is not None else _even_split(args.n)

    config = GenConfig(
        entity_type=args.entity_type,
        compression=args.compression,
        distractor_position=args.distractor_position,
        distractor_role=args.distractor_role,
        distractor_count=(
            validate_count_range(args.distractors) if args.distractors else None
        ),
    )

    records = build(args.n, split, args.seed, config)
    written = write_jsonl(records, args.out)

    print(f"Wrote {written} rows -> {args.out}")
    print(f"  seed={args.seed}  split (L1/L2/L3)={split}")
    print(
        f"  entity_type={config.entity_type}  compression={config.compression}\n"
        f"  distractor_position={config.distractor_position}  "
        f"distractor_role={config.distractor_role}  "
        f"count={config.distractor_count or 'per-level default'}"
    )


if __name__ == "__main__":
    main()
