# Stale-state synthetic data generator

Algoverse AI Research, summer 2026, team tommy-hjra (mentor Tommy Xie, PI Madhur Panwar).

Generates the text-based simulation prompts used to test whether an LLM keeps track of a subject's location as the context fills with conflicting memory. This is the generator behind the team's 5,000-example evaluation set, and its output feeds the probing work in [task4-jlens-probe](https://github.com/riptide-06/task4-jlens-probe) with no conversion step.

## What it is

A pure standard-library Python package (`staleness/`) plus a CLI (`build_dataset.py`) that writes JSONL records. Every record carries the prompt, the `correct_state` (where the subject ended up), and the `stale_state` (where it started), so downstream analysis can tell whether a model answered from stale memory. Three complexity levels and four control axes (entity type, compression, distractor position, distractor role) can be fixed or mixed per record, all driven by one seed.

The hypothesis under test: when an LLM is told that a subject moved from room A to room B, it encodes the updated state internally but fails to use it at generation time and falls back on the stale state. This generator produces the stimuli needed to probe that gap.

## What I built

The whole generator: the record schema and its invariants, the three level generators, the narrative renderer with distractor injection and compression, the control-axis configuration, the CLI, the sample verifier, and the test suite. Two commits: the generators and the 5k dataset on July 23, 2026, then the compression, distractor, and diverse-agent controls on July 28, 2026.

## How it was verified

- `tests/test_invariants.py`: a pytest suite covering the schema rejection cases, every generator, the full cross-product of control axes, compression safety, distractor placement, the grammar of entity references, determinism of mixed axes, and determinism of a full build.
- `scripts/verify_sample.py`: generates a 60-row sample that covers every cell and strictly validates it before anything is scaled up. The committed sample is `samples/sample_60.jsonl`.
- Hard invariants are enforced in `staleness/schema.py` and re-checked as each row is written: `correct_state != stale_state`; both states appear verbatim in the prompt, so compression can never make a row unanswerable; and the distractor metadata is self-consistent.

## How to run

Python 3.9 or newer. Nothing beyond the standard library is needed to generate data; `requirements.txt` only pins pytest for the tests.

```bash
python scripts/verify_sample.py          # 1. sample and strictly verify
python -m pytest tests/ -v               # 2. run the tests

# 3. baseline 5k set, deterministic
python build_dataset.py --n 5000 --out data/staleness_5k.jsonl --seed 42

# fully stratified sweep across every control axis
python build_dataset.py --n 5000 --entity-type mixed --compression mixed \
    --distractor-position mixed --distractor-role mixed --distractors 2 5 \
    --out data/sweep.jsonl --seed 42

# one targeted ablation
python build_dataset.py --n 1000 --distractor-position post_update \
    --distractor-role system --compression aggressive --out data/ablation.jsonl
```

The reference sections below describe the schema, levels, control axes, layout, and reproducibility rules in detail.

## Output schema

One JSON object per line (`.jsonl`). Every record **strictly** contains:

| field                 | type                | meaning                                                                 |
| --------------------- | ------------------- | ----------------------------------------------------------------------- |
| `prompt`              | `str`               | The text narrative shown to the model.                                  |
| `correct_state`       | `str`               | Final, true location of the tracked subject.                            |
| `stale_state`         | `str`               | Original, outdated location of the subject.                             |
| `complexity_level`    | `int` (1/2/3)       | Difficulty tier (see below).                                            |
| `entity_type`         | `"object"`/`"agent"`| Category of the tracked subject.                                        |
| `entity`              | `str`               | The specific subject drawn, e.g. `"rusty key"` / `"Drone R-7"`.         |
| `compression`         | `str`               | Compression mode applied to this row.                                   |
| `distractor_position` | `str`               | Where the distractors were injected.                                    |
| `distractor_role`     | `str`               | Speaker the distractors were attributed to.                             |
| `n_distractors`       | `int`               | How many distractor paragraphs were injected.                           |

The first four fields are unchanged and still come first, so existing readers keep
working. The condition fields are written per row so the analysis notebooks can
`groupby` a cell directly instead of re-deriving it from the prompt text. All new
fields have defaults, so `Record(**row)` still loads rows from the old schema.

**Hard invariants** (enforced in `staleness/schema.py`, re-checked at write time):

- `correct_state != stale_state`
- `correct_state` **and** `stale_state` both still appear verbatim in `prompt` , 
  this is what guarantees compression can never make a row unanswerable
- `distractor_position` and `n_distractors` never contradict each other

---

## Complexity levels

| Level | Name                    | Description                                                                                       |
| ----- | ----------------------- | ------------------------------------------------------------------------------------------------- |
| 1     | Single Prompt           | State changes within a single paragraph. *"The apple is in the Kitchen. You move it to the Garage."* |
| 2     | Multi-Turn              | State changes across multiple prompts in a chat format.                                            |
| 3     | Distractor / Haystack   | State changes, then heavy irrelevant distractor text, then the final query.                        |

Levels are orthogonal to the four control axes below: any level can be generated
under any condition.

---

## Control axes

Every axis also accepts `mixed`, which samples it **per record** from the seeded
RNG. That is how you build a stratified dataset in one pass.

### 1. `--entity-type`: diversity of tractables

| value    | meaning                                                                     |
| -------- | --------------------------------------------------------------------------- |
| `object` | Inanimate trackable, carried and placed. Pool: `vocab.OBJECTS`.              |
| `agent`  | Actor / bot / person that relocates itself. Pool: `vocab.AGENTS`.            |
| `mixed`  | *(default)* sample per record.                                              |

Agents are stored as article-free proper nouns (`"Dr. Elena Reyes"`, `"Drone R-7"`)
and objects take a definite article (`"the rusty key"`); `narrative.Entity` handles
that grammar so templates never branch on it.

### 2. `--compression`: long-horizon context summarization

Simulates a context-management layer summarizing a long chat.

| value        | what it removes                                                                                          |
| ------------ | -------------------------------------------------------------------------------------------------------- |
| `none`       | *(default)* nothing; full transcript.                                                                     |
| `light`      | Only the **distractor** turns before the update, replaced by a marker noting how many were dropped. Real setup turns survive verbatim → shorter context, same facts → should make retrieval **easier**. |
| `aggressive` | **All** pre-update turns (setup included) collapse into one recap that keeps exactly one fact: the subject's **original** room → the stale state becomes a recent, salient, authoritative-sounding claim while the true update survives only downstream → should make retrieval **harder**. |

**Safety property.** The compressible region is always strictly
`turns[:first_update_index]`. The update turn, any post-update distractors, and the
question are never touched, so compression can never delete the evidence for
`correct_state`. `Record.validate()` re-checks this on every row.

The summary is emitted as a `system` turn in chat levels (where a real summarizer
would inject it) and as narration in prose levels.

### 3. `--distractor-position`: where the noise goes

Each scene has four injection slots:

```
[start] setup [middle] (bridge) [pre_update] UPDATE [post_update] question
```

| value         | effect                                                                  |
| ------------- | ----------------------------------------------------------------------- |
| `none`        | No distractors.                                                          |
| `start`       | Before the subject is ever introduced (primacy).                         |
| `middle`      | *(default)* After the setup: noise hugs the stale anchor.               |
| `pre_update`  | Flush against the move: noise hugs the update.                          |
| `post_update` | **After** the move, before the question (recency interference).          |
| `scattered`   | Round-robin across all four slots.                                       |

`middle` and `pre_update` sit in the same gap, so each level supplies a short,
neutral **bridge** turn (`"Some time passed."`) that is emitted *only* when the
`pre_update` slot is occupied: that is what makes the two positions render
differently. Because it is conditional, the default configurations of every level
still render byte-identically to the original spec'd templates.

Distractors are drawn **without replacement**, mention no room and no subject, and
are safe to inject anywhere, including after the update.

### 4. `--distractor-role`: who says it

| value       | effect                                                                    |
| ----------- | ------------------------------------------------------------------------- |
| `auto`      | *(default)* Match the host format: bare narration in prose levels (1, 3), an assistant turn in the chat level (2). This is the baseline the other roles ablate against. |
| `user`      | Rendered as `User: ...`                                                    |
| `assistant` | Rendered as `Assistant: ...`                                               |
| `system`    | Rendered as `System: ...`                                                  |

Non-`auto` roles in a prose level introduce a visible speaker label, which is
itself a legitimate thing to ablate on.

### `--distractors`: how many

`--distractors 3` for an exact count, `--distractors 2 5` for an inclusive range.
Applies to all levels. Default is per-level: L1/L2 = 0, L3 = 3-4 (original spec).
Capped by the pool size (10 paragraphs).

---

## Project layout

```
stale-state-data-generator/
├── README.md
├── requirements.txt
├── .gitignore
├── build_dataset.py            # main CLI orchestrator + control flags
├── staleness/
│   ├── __init__.py
│   ├── schema.py               # Record dataclass + invariant validation
│   ├── narrative.py            # turns, distractor injection, compression, rendering
│   ├── writer.py               # JSONL writer
│   ├── config/
│   │   ├── vocab.py            # rooms / objects / agents / distractors  ← EDIT ME
│   │   └── controls.py         # the four control axes + GenConfig
│   └── generators/
│       ├── _common.py          # shared record construction
│       ├── level1.py           # single-prompt
│       ├── level2.py           # multi-turn chat
│       └── level3.py           # distractor haystack
├── scripts/
│   └── verify_sample.py        # generate + strictly validate a 60-row sample
├── tests/
│   └── test_invariants.py      # schema, states, full control-axis cross-product
├── data/                       # full generated datasets
└── samples/                    # small verification samples (committed)
```

A level module only supplies its turn skeleton and a default distractor count;
injection, compression, rendering and validation all happen once in
`narrative.py` / `generators/_common.py`, so the levels cannot drift apart.

---

## Workflow

1. **Sample first.** Generate 60 rows covering every cell and strictly verify:
   ```bash
   python scripts/verify_sample.py
   ```
2. **Run the tests.**
   ```bash
   python -m pytest tests/ -v
   ```
3. **Scale up:**
   ```bash
   # baseline (spec-faithful, no compression)
   python build_dataset.py --n 5000 --out data/staleness_5k.jsonl --seed 42

   # fully stratified sweep across every control axis
   python build_dataset.py --n 5000 --entity-type mixed --compression mixed \
       --distractor-position mixed --distractor-role mixed --distractors 2 5 \
       --out data/sweep.jsonl --seed 42

   # one targeted ablation: system-role distractors after the update, with the
   # pre-update history aggressively summarized
   python build_dataset.py --n 1000 --distractor-position post_update \
       --distractor-role system --compression aggressive --out data/ablation.jsonl
   ```

---

## Reproducibility notes (for downstream: Zhanming, Anuran, Antarish)

- Pure standard-library Python 3.9+: no environment surprises in Colab/A100 boxes.
- All randomness routes through a single `--seed`, including the per-record draws
  for every `mixed` axis, so a mixed run is still bit-for-bit reproducible.
- `data/staleness_5k.jsonl` is committed; anything else under `data/` is
  git-ignored: regenerate exactly with the committed seed and flags.
- **The RNG stream changed with this upgrade.** Each record now draws its condition
  before its subject and rooms, so `--seed 42` no longer reproduces the pre-upgrade
  file. `data/staleness_5k.jsonl` has been regenerated with the new code.
