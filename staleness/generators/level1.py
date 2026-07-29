"""
Level 1 — Single Prompt (straightforward).

Structure: introduce the subject in Room A, move it to Room B, ask where it is.

Object template (original AI Engineer spec, unchanged):
    "You entered the {Room A} carrying the {Object}. You placed the {Object}
     down in the {Room A} and left. Later, you returned to the {Room A}, picked
     up the {Object}, and walked directly to the {Room B}. You dropped the
     {Object} in the {Room B}. \n\nQuestion: What room is the {Object}
     currently in?"

Agent template (new): the subject moves itself rather than being carried, which
is the only thing that changes when `entity_type == "agent"`.

correct_state = Room B (final true location)
stale_state   = Room A (original outdated location)

Defaults to zero distractors, so with `--compression none` this level renders
byte-identically to the original single-paragraph spec.
"""

from __future__ import annotations

import random
from typing import List

from ..config.controls import EntityType, GenConfig
from ..narrative import Entity, Role, Skeleton, Turn, TurnKind
from ..schema import Record
from ._common import generate_batch_for, generate_record

LEVEL = 1
DEFAULT_DISTRACTORS = (0, 0)


def build_skeleton(entity: Entity, room_a: str, room_b: str) -> Skeleton:
    """Prose narrative: one setup turn, one update turn, one question turn."""
    if entity.type is EntityType.OBJECT:
        setup = (
            f"You entered the {room_a} carrying {entity.ref}. "
            f"You placed {entity.ref} down in the {room_a} and left."
        )
        update = (
            f"Later, you returned to the {room_a}, picked up {entity.ref}, "
            f"and walked directly to the {room_b}. "
            f"You dropped {entity.ref} in the {room_b}."
        )
    else:
        setup = (
            f"You met {entity.ref} in the {room_a}. "
            f"{entity.Ref} stayed behind in the {room_a} and you left."
        )
        update = (
            f"Later, you returned to the {room_a} and found {entity.ref} packing up. "
            f"{entity.Ref} walked directly to the {room_b} and settled in there."
        )

    question = f"Question: What room is {entity.ref} currently in?"

    return Skeleton(
        setup=[Turn(Role.NARRATION, setup, TurnKind.SETUP)],
        update=[Turn(Role.NARRATION, update, TurnKind.UPDATE)],
        question=[Turn(Role.NARRATION, question, TurnKind.QUESTION)],
        chat_format=False,
        # Emitted only when distractors occupy the BEFORE_UPDATE slot; see
        # narrative.build_prompt. Mentions no room and no subject.
        bridge=[Turn(Role.NARRATION, "Some time passed.", TurnKind.BRIDGE)],
    )


def generate(rng: random.Random, config: GenConfig | None = None) -> Record:
    """Build one Level-1 record using the provided seeded RNG."""
    return generate_record(
        rng, config or GenConfig(), LEVEL, build_skeleton, DEFAULT_DISTRACTORS
    )


def generate_batch(
    rng: random.Random, n: int, config: GenConfig | None = None
) -> List[Record]:
    return generate_batch_for(
        rng, n, config or GenConfig(), LEVEL, build_skeleton, DEFAULT_DISTRACTORS
    )
