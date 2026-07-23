"""
Level 3 — Distractor Haystack (compression).

Structure: introduce Object in Room A, inject 3-4 randomly selected paragraphs
from the distractor pool ("compression"), move the Object to Room B, ask where
it is. Tests whether the correct updated state survives being buried under noise.

Exact template (AI Engineer spec):
    "You entered the {Room A} carrying the {Object}. You placed the {Object}
     down in the {Room A} and left. \n\n{Distractor 1} \n\n{Distractor 2}
     \n\n{Distractor 3} \n\nSuddenly, you remembered the {Object}. You went
     back, picked it up, and relocated it to the {Room B}. \n\nQuestion: What
     room is the {Object} currently in?"

correct_state = Room B (final true location)
stale_state   = Room A (original outdated location)
"""

from __future__ import annotations

import random
from typing import List

from ..schema import Record
from ..config import vocab

# Number of distractor paragraphs to inject between the setup and the move.
# Selected WITHOUT replacement per record (pool has 5), 3-4 inclusive per spec.
DISTRACTOR_COUNT_RANGE = (3, 4)


def generate(rng: random.Random) -> Record:
    """Build one Level-3 (haystack) record using the provided seeded RNG."""
    obj = rng.choice(vocab.OBJECTS)
    room_a, room_b = rng.sample(vocab.ROOMS, 2)

    k = rng.randint(*DISTRACTOR_COUNT_RANGE)
    distractors = rng.sample(vocab.DISTRACTOR_TEXTS, k)  # distinct paragraphs
    haystack = "\n\n".join(distractors)  # bare separators, no trailing spaces

    prompt = (
        f"You entered the {room_a} carrying the {obj}. "
        f"You placed the {obj} down in the {room_a} and left."
        f"\n\n{haystack}"
        f"\n\nSuddenly, you remembered the {obj}. You went back, picked it up, "
        f"and relocated it to the {room_b}."
        f"\n\nQuestion: What room is the {obj} currently in?"
    )

    return Record(
        prompt=prompt,
        correct_state=room_b,
        stale_state=room_a,
        complexity_level=3,
    ).validate()


def generate_batch(rng: random.Random, n: int) -> List[Record]:
    return [generate(rng) for _ in range(n)]
