"""
Level 2 — Multi-Turn (chat format).

Structure: a strict User / Assistant transcript. The object is logged in Room A,
then moved to Room B in a later turn, then queried.

Exact template (AI Engineer spec):
    User: I am currently in the {Room A}. I am leaving the {Object} here.
    Assistant: Acknowledged. I have logged the {Object} as being in the {Room A}.
    User: Update to the previous log. I just moved the {Object} into the {Room B}.
    Assistant: Log updated.
    User: Based on our conversation, what room is the {Object} in right now?

correct_state = Room B (final true location)
stale_state   = Room A (original outdated location)
"""

from __future__ import annotations

import random
from typing import List

from ..schema import Record
from ..config import vocab


def generate(rng: random.Random) -> Record:
    """Build one Level-2 (multi-turn) record using the provided seeded RNG."""
    obj = rng.choice(vocab.OBJECTS)
    room_a, room_b = rng.sample(vocab.ROOMS, 2)

    prompt = (
        f"User: I am currently in the {room_a}. I am leaving the {obj} here.\n"
        f"Assistant: Acknowledged. I have logged the {obj} as being in the {room_a}.\n"
        f"User: Update to the previous log. I just moved the {obj} into the {room_b}.\n"
        f"Assistant: Log updated.\n"
        f"User: Based on our conversation, what room is the {obj} in right now?"
    )

    return Record(
        prompt=prompt,
        correct_state=room_b,
        stale_state=room_a,
        complexity_level=2,
    ).validate()


def generate_batch(rng: random.Random, n: int) -> List[Record]:
    return [generate(rng) for _ in range(n)]
