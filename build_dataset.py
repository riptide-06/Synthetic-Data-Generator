"""
build_dataset.py — main CLI orchestrator for the stale-state dataset.

Generates N records split across complexity levels 1/2/3 and writes them to a
.jsonl file. Fully deterministic given --seed, so teammates can regenerate the
exact dataset instead of shipping large files.

Usage
-----
    # 5,000 rows, evenly split across levels, deterministic:
    python build_dataset.py --n 5000 --out data/staleness_5k.jsonl --seed 42

    # custom split (must sum to --n) and a specific level mix:
    python build_dataset.py --n 6000 --split 2000 2000 2000 --out data/mix.jsonl
"""

from __future__ import annotations

import argparse
import random
from typing import List

from staleness.schema import Record
from staleness.writer import write_jsonl
from staleness.generators import level1, level2, level3

LEVEL_GENERATORS = {1: level1, 2: level2, 3: level3}


def _even_split(n: int) -> List[int]:
    """Split n as evenly as possible across the 3 levels (remainder to earlier levels)."""
    base, rem = divmod(n, 3)
    return [base + (1 if i < rem else 0) for i in range(3)]


def build(n: int, split: List[int], seed: int) -> List[Record]:
    """Generate `split[i]` records for level i+1 using one seeded RNG."""
    if sum(split) != n:
        raise ValueError(f"--split {split} sums to {sum(split)}, expected --n {n}")

    rng = random.Random(seed)  # single seeded source => reproducible
    records: List[Record] = []
    for level, count in zip((1, 2, 3), split):
        records.extend(LEVEL_GENERATORS[level].generate_batch(rng, count))
    return records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the stale-state dataset (.jsonl).")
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
    return p.parse_args()


def main() -> None:
    args = parse_args()
    split = args.split if args.split is not None else _even_split(args.n)

    records = build(args.n, split, args.seed)
    written = write_jsonl(records, args.out)

    print(f"Wrote {written} rows -> {args.out}")
    print(f"  seed={args.seed}  split (L1/L2/L3)={split}")


if __name__ == "__main__":
    main()
