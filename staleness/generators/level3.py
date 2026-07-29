"""
Level 3 — Distractor Haystack.

Structure: introduce the subject in Room A, bury the narrative under irrelevant
paragraphs, move the subject to Room B, ask where it is. Tests whether the
correct updated state survives being buried under noise.

Object template (original AI Engineer spec, unchanged at the default settings
`--distractor-position middle --distractor-role auto`):
    "You entered the {Room A} carrying the {Object}. You placed the {Object}
     down in the {Room A} and left. \n\n{Distractor 1} \n\n{Distractor 2}
     \n\n{Distractor 3} \n\nSuddenly, you remembered the {Object}. You went
     back, picked it up, and relocated it to the {Room B}. \n\nQuestion: What
     room is the {Object} currently in?"

correct_state = Room B (final true location)
stale_state   = Room A (original outdated location)

This is the level that carries distractors by default (3-4 paragraphs, matching
the original spec). WHERE those paragraphs go and WHO says them is now
controlled by `--distractor-position` / `--distractor-role`; the injection
mechanics live in `staleness/narrative.py`.
"""

from __future__ import annotations

import random
from typing import List

from ..config.controls import EntityType, GenConfig
from ..narrative import Entity, Role, Skeleton, Turn, TurnKind
from ..schema import Record
from ._common import generate_batch_for, generate_record

LEVEL = 3

# Number of distractor paragraphs injected by default, inclusive. Selected
# WITHOUT replacement per record, so a paragraph never repeats within a row.
# Override for any level with `--distractors N` or `--distractors MIN MAX`.
DEFAULT_DISTRACTORS = (3, 4)


def build_skeleton(entity: Entity, room_a: str, room_b: str) -> Skeleton:
    """Prose narrative, same shape as level 1 — the noise is injected around it."""
    if entity.type is EntityType.OBJECT:
        setup = (
            f"You entered the {room_a} carrying {entity.ref}. "
            f"You placed {entity.ref} down in the {room_a} and left."
        )
        update = (
            f"Suddenly, you remembered {entity.ref}. You went back, picked it up, "
            f"and relocated it to the {room_b}."
        )
    else:
        setup = (
            f"You left {entity.ref} waiting in the {room_a} and walked away."
        )
        update = (
            f"Suddenly, you remembered {entity.ref}. You went back and escorted "
            f"{entity.ref} to the {room_b}."
        )

    question = f"Question: What room is {entity.ref} currently in?"

    return Skeleton(
        setup=[Turn(Role.NARRATION, setup, TurnKind.SETUP)],
        update=[Turn(Role.NARRATION, update, TurnKind.UPDATE)],
        question=[Turn(Role.NARRATION, question, TurnKind.QUESTION)],
        chat_format=False,
        # Emitted only when distractors occupy the BEFORE_UPDATE slot, so the
        # default `--distractor-position middle` haystack stays spec-faithful.
        bridge=[Turn(Role.NARRATION, "Some time passed.", TurnKind.BRIDGE)],
    )


def generate(rng: random.Random, config: GenConfig | None = None) -> Record:
    """Build one Level-3 (haystack) record using the provided seeded RNG."""
    return generate_record(
        rng, config or GenConfig(), LEVEL, build_skeleton, DEFAULT_DISTRACTORS
    )


def generate_batch(
    rng: random.Random, n: int, config: GenConfig | None = None
) -> List[Record]:
    return generate_batch_for(
        rng, n, config or GenConfig(), LEVEL, build_skeleton, DEFAULT_DISTRACTORS
    )
