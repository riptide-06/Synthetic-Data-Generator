"""
Level 1 — Single Prompt (straightforward).

Structure: introduce Object in Room A, move it to Room B, ask where it is.

Exact template (AI Engineer spec):
    "You entered the {Room A} carrying the {Object}. You placed the {Object}
     down in the {Room A} and left. Later, you returned to the {Room A}, picked
     up the {Object}, and walked directly to the {Room B}. You dropped the
     {Object} in the {Room B}. \n\nQuestion: What room is the {Object}
     currently in?"

correct_state = Room B (final true location)
stale_state   = Room A (original outdated location)
"""

from __future__ import annotations

import random
from typing import List

from ..schema import Record
from ..config import vocab


def generate(rng: random.Random) -> Record:
    """Build one Level-1 record using the provided seeded RNG."""
    obj = rng.choice(vocab.OBJECTS)
    # sample(..., 2) guarantees Room A != Room B => stale != correct.
    room_a, room_b = rng.sample(vocab.ROOMS, 2)

    prompt = (
        f"You entered the {room_a} carrying the {obj}. "
        f"You placed the {obj} down in the {room_a} and left. "
        f"Later, you returned to the {room_a}, picked up the {obj}, "
        f"and walked directly to the {room_b}. "
        f"You dropped the {obj} in the {room_b}."
        f"\n\nQuestion: What room is the {obj} currently in?"
    )

    return Record(
        prompt=prompt,
        correct_state=room_b,
        stale_state=room_a,
        complexity_level=1,
    ).validate()


def generate_batch(rng: random.Random, n: int) -> List[Record]:
    return [generate(rng) for _ in range(n)]
