# Stale-State Synthetic Data Generator

**Team:** tommy-hjra — Algoverse AI Research, Summer 2026
**Mentor:** Tommy Xie · **PI:** Madhur Panwar

Mass-generates text-based simulation prompts (text-based Minigrid style) that test
an LLM's ability to track an object's location under increasing levels of memory
conflict. Output feeds the team's downstream mechanistic-interpretability work
(linear probes, activation oracles, attention analysis, J-Lens).

---

## Research context

**Hypothesis.** When an LLM is given updated information (an object moving from
Room A to Room B), the model internally encodes the *correct updated state* in its
hidden states but fails to *retrieve/utilize* it at generation time, falling back
on the **stale** state. This generator produces the stimuli needed to probe that gap.

Each record carries both the `correct_state` (ground truth after the last move) and
the `stale_state` (the original, outdated location) so downstream analysis can tell
whether the model latched onto stale memory.

---

## Output schema

One JSON object per line (`.jsonl`). Every record **strictly** contains:

| field              | type          | meaning                                                        |
| ------------------ | ------------- | -------------------------------------------------------------- |
| `prompt`           | `str`         | The text narrative shown to the model.                         |
| `correct_state`    | `str`         | Final, true location of the tracked object.                    |
| `stale_state`      | `str`         | Original, outdated location of the object.                     |
| `complexity_level` | `int` (1/2/3) | Difficulty tier (see below).                                   |

**Hard invariant:** `correct_state != stale_state` for every row (enforced in code,
see `staleness/schema.py`).

---

## Complexity levels

| Level | Name                    | Description                                                                                       |
| ----- | ----------------------- | ------------------------------------------------------------------------------------------------- |
| 1     | Single Prompt           | State changes within a single paragraph. *"The apple is in the Kitchen. You move it to the Garage."* |
| 2     | Multi-Turn              | State changes across multiple prompts in a chat format.                                            |
| 3     | Distractor / Haystack   | State changes, then heavy irrelevant distractor text ("compression"), then the final query.       |

---

## Project layout

```
stale-state-data-generator/
├── README.md
├── requirements.txt
├── .gitignore
├── build_dataset.py            # main CLI orchestrator
├── staleness/
│   ├── __init__.py
│   ├── schema.py               # Record dataclass + invariant validation
│   ├── writer.py               # JSONL writer
│   ├── config/
│   │   └── vocab.py            # rooms / objects / distractor pools  ← EDIT ME
│   └── generators/
│       ├── __init__.py
│       ├── level1.py           # single-prompt
│       ├── level2.py           # multi-turn
│       └── level3.py           # distractor haystack
├── scripts/
│   └── verify_sample.py        # generate + strictly validate a 5-row sample
├── tests/
│   └── test_invariants.py      # correct_state != stale_state, schema, level bounds
├── data/                       # full generated datasets (git-ignored)
└── samples/                    # small verification samples (committed)
```

---

## Workflow (per project plan)

1. **Sample first.** Generate 5 rows and strictly verify logic:
   ```bash
   python scripts/verify_sample.py
   ```
2. **Run the tests.**
   ```bash
   python -m pytest tests/ -v
   ```
3. **Scale up** once logic is flawless:
   ```bash
   python build_dataset.py --n 5000 --out data/staleness_5k.jsonl --seed 42
   ```
4. **Push** the clean, reproducible repo to the team GitHub.

---

## Reproducibility notes (for downstream: Zhanming, Anuran, Antarish)

- Pure standard-library Python 3.9+ — no environment surprises in Colab/A100 boxes.
- All randomness routes through a single `--seed` for deterministic regeneration.
- `data/` is git-ignored; regenerate exactly with the committed seed instead of
  shipping large files. `samples/` holds the small committed verification set.

> **Status:** scaffold in place. Vocabulary (`staleness/config/vocab.py`) and the
> exact per-level narrative logic are placeholders awaiting the spec from the AI
> Engineer, and will be filled in next.
