"""
Level 2 — Multi-Turn (chat format).

Structure: a strict User / Assistant transcript. The subject is logged in Room A,
then moved to Room B in a later turn, then queried.

Object template (original AI Engineer spec, unchanged):
    User: I am currently in the {Room A}. I am leaving the {Object} here.
    Assistant: Acknowledged. I have logged the {Object} as being in the {Room A}.
    User: Update to the previous log. I just moved the {Object} into the {Room B}.
    Assistant: Log updated.
    User: Based on our conversation, what room is the {Object} in right now?

Agent template (new): the same logging exchange, phrased for a subject that
relocates under its own power.

correct_state = Room B (final true location)
stale_state   = Room A (original outdated location)

Because this level is a chat transcript, it is also where `--distractor-role`
is most interesting: a distractor can arrive as another user message, as a
model output, or as a system message injected mid-conversation.
"""

from __future__ import annotations

import random
from typing import List

from ..config.controls import EntityType, GenConfig
from ..narrative import Entity, Role, Skeleton, Turn, TurnKind
from ..schema import Record
from ._common import generate_batch_for, generate_record

LEVEL = 2
DEFAULT_DISTRACTORS = (0, 0)


def build_skeleton(entity: Entity, room_a: str, room_b: str) -> Skeleton:
    """Chat narrative: setup pair, update pair, then the query turn."""
    if entity.type is EntityType.OBJECT:
        setup_user = f"I am currently in the {room_a}. I am leaving {entity.ref} here."
        setup_ack = f"Acknowledged. I have logged {entity.ref} as being in the {room_a}."
        update_user = (
            f"Update to the previous log. I just moved {entity.ref} into the {room_b}."
        )
    else:
        setup_user = (
            f"I am currently in the {room_a} with {entity.ref}. "
            f"Please log that position."
        )
        setup_ack = f"Acknowledged. I have logged {entity.ref} as being in the {room_a}."
        update_user = (
            f"Update to the previous log. {entity.Ref} just moved into the {room_b}."
        )

    question = f"Based on our conversation, what room is {entity.ref} in right now?"

    return Skeleton(
        setup=[
            Turn(Role.USER, setup_user, TurnKind.SETUP),
            Turn(Role.ASSISTANT, setup_ack, TurnKind.SETUP),
        ],
        update=[
            Turn(Role.USER, update_user, TurnKind.UPDATE),
            Turn(Role.ASSISTANT, "Log updated.", TurnKind.UPDATE),
        ],
        question=[Turn(Role.USER, question, TurnKind.QUESTION)],
        chat_format=True,
        # Emitted only when distractors occupy the BEFORE_UPDATE slot; keeps the
        # default 5-turn transcript identical to the original spec.
        bridge=[
            Turn(Role.USER, "Some time has passed since my last message.", TurnKind.BRIDGE)
        ],
    )


def generate(rng: random.Random, config: GenConfig | None = None) -> Record:
    """Build one Level-2 (multi-turn) record using the provided seeded RNG."""
    return generate_record(
        rng, config or GenConfig(), LEVEL, build_skeleton, DEFAULT_DISTRACTORS
    )


def generate_batch(
    rng: random.Random, n: int, config: GenConfig | None = None
) -> List[Record]:
    return generate_batch_for(
        rng, n, config or GenConfig(), LEVEL, build_skeleton, DEFAULT_DISTRACTORS
    )
