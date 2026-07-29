"""
Shared record-construction logic for all three complexity levels.

A level module only has to answer two questions:

    DEFAULT_DISTRACTORS : (min, max)  how much noise this level carries by default
    build_skeleton(...)  -> Skeleton  the level's turns, for an object OR an agent

Everything downstream of that — resolving the experimental condition, drawing the
subject and the two rooms, injecting distractors, applying compression, rendering
and validating — happens once, here, so the levels can never drift apart.
"""

from __future__ import annotations

import random
from typing import Callable, List, Tuple

from ..config import vocab
from ..config.controls import GenConfig
from ..narrative import Entity, Skeleton, build_prompt, pick_entity
from ..schema import Record

SkeletonBuilder = Callable[[Entity, str, str], Skeleton]


def generate_record(
    rng: random.Random,
    config: GenConfig,
    level: int,
    build_skeleton: SkeletonBuilder,
    default_distractors: Tuple[int, int],
) -> Record:
    """Build and validate one record for `level` under `config`."""
    # 1. Collapse any "mixed" axes into the concrete condition for THIS row.
    cfg = config.resolve(rng, default_distractors)

    # 2. Draw the subject from the pool its entity_type selects, and two
    #    DISTINCT rooms — sample(..., 2) is what guarantees stale != correct.
    entity = pick_entity(rng, cfg.entity_type)
    room_a, room_b = rng.sample(vocab.ROOMS, 2)

    # 3. Level-specific narrative, then the shared injection/compression pass.
    skeleton = build_skeleton(entity, room_a, room_b)
    prompt = build_prompt(rng, skeleton, cfg, entity, room_a)

    return Record(
        prompt=prompt,
        correct_state=room_b,   # final true location
        stale_state=room_a,     # original outdated location
        complexity_level=level,
        entity_type=cfg.entity_type.value,
        entity=entity.name,
        compression=cfg.compression.value,
        distractor_position=cfg.distractor_position.value,
        distractor_role=cfg.distractor_role.value,
        n_distractors=cfg.n_distractors,
    ).validate()


def generate_batch_for(
    rng: random.Random,
    n: int,
    config: GenConfig,
    level: int,
    build_skeleton: SkeletonBuilder,
    default_distractors: Tuple[int, int],
) -> List[Record]:
    """`n` records for one level, all drawn from the same seeded RNG stream."""
    return [
        generate_record(rng, config, level, build_skeleton, default_distractors)
        for _ in range(n)
    ]
