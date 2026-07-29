"""
Experimental control axes for the stale-state generator.

Everything the PI asked to vary is declared here as an explicit enum so that a
single `GenConfig` object fully describes "what kind of stimulus is this row".
The four axes:

    1. entity_type          object vs. agent  (which pool the subject is drawn from)
    2. compression          how aggressively earlier context is summarized away
    3. distractor_position  WHERE distractor text is injected into the narrative
    4. distractor_role      WHICH speaker the distractor is attributed to

Every axis also accepts the literal string ``"mixed"``, which means "sample this
axis uniformly per record from the seeded RNG". That is how you build a
stratified dataset in one pass: `--compression mixed --distractor-position mixed`
gives you balanced cells to slice on downstream.

The resolved (concrete) value for each row is written into the JSONL, so the
analysis notebooks can group by condition without re-deriving anything.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple, Type, TypeVar

MIXED = "mixed"


class EntityType(str, Enum):
    """Which pool the tracked subject comes from."""

    OBJECT = "object"  # inanimate, gets carried/placed ("the encrypted laptop")
    AGENT = "agent"    # actor/bot/person, moves itself ("Dr. Elena Reyes")


class CompressionMode(str, Enum):
    """
    How much of the pre-update history is replaced by a summary.

    Mechanics are implemented in `staleness/narrative.py::apply_compression`;
    see that module for the full explanation of what each mode removes.
    """

    NONE = "none"              # full transcript, nothing summarized
    LIGHT = "light"            # filler/distractors collapsed; real turns survive verbatim
    AGGRESSIVE = "aggressive"  # ALL pre-update turns collapsed into one recap line


class DistractorPosition(str, Enum):
    """Where distractor text is injected, relative to the setup/update anchors."""

    NONE = "none"                # no distractors at all
    START = "start"              # before the object/agent is ever introduced
    MIDDLE = "middle"            # after the setup, in the gap before the move
    PRE_UPDATE = "pre_update"    # flush against the move (last thing before the update)
    POST_UPDATE = "post_update"  # AFTER the move, just before the question (recency interference)
    SCATTERED = "scattered"      # round-robin across all four slots above


class DistractorRole(str, Enum):
    """Which speaker the distractor is attributed to."""

    AUTO = "auto"            # match the host format: narration in prose, assistant in chat
    USER = "user"            # injected as a user turn
    ASSISTANT = "assistant"  # injected as an assistant turn
    SYSTEM = "system"        # injected as a system message


# Values sampled from when an axis is set to "mixed". AUTO/NONE are deliberately
# included/excluded here so a mixed run produces useful, non-degenerate cells.
_MIXED_CHOICES = {
    EntityType: [EntityType.OBJECT, EntityType.AGENT],
    CompressionMode: [CompressionMode.NONE, CompressionMode.LIGHT, CompressionMode.AGGRESSIVE],
    DistractorPosition: [
        DistractorPosition.START,
        DistractorPosition.MIDDLE,
        DistractorPosition.PRE_UPDATE,
        DistractorPosition.POST_UPDATE,
        DistractorPosition.SCATTERED,
    ],
    DistractorRole: [
        DistractorRole.AUTO,
        DistractorRole.USER,
        DistractorRole.ASSISTANT,
        DistractorRole.SYSTEM,
    ],
}

E = TypeVar("E", bound=Enum)


def resolve_axis(value: str, enum_cls: Type[E], rng: random.Random) -> E:
    """
    Turn a CLI string into a concrete enum member.

    ``"mixed"`` draws uniformly from `_MIXED_CHOICES[enum_cls]` using the shared
    seeded RNG, so a mixed run is still bit-for-bit reproducible from --seed.
    """
    if value == MIXED:
        return rng.choice(_MIXED_CHOICES[enum_cls])  # type: ignore[return-value]
    return enum_cls(value)


@dataclass(frozen=True)
class GenConfig:
    """
    Raw (possibly "mixed") experimental settings, straight from the CLI.

    `distractor_count` is a (min, max) inclusive range. ``None`` means "use the
    level's own default" — level 3 buries the update under 3-4 paragraphs, while
    levels 1 and 2 default to none, matching the original spec.
    """

    entity_type: str = MIXED
    compression: str = CompressionMode.NONE.value
    distractor_position: str = DistractorPosition.MIDDLE.value
    distractor_role: str = DistractorRole.AUTO.value
    distractor_count: Optional[Tuple[int, int]] = None

    def resolve(self, rng: random.Random, default_count: Tuple[int, int]) -> "ResolvedConfig":
        """
        Collapse every "mixed" axis into a concrete condition for ONE record.

        Draw order is fixed so the RNG stream stays deterministic across runs.
        """
        entity_type = resolve_axis(self.entity_type, EntityType, rng)
        compression = resolve_axis(self.compression, CompressionMode, rng)
        position = resolve_axis(self.distractor_position, DistractorPosition, rng)
        role = resolve_axis(self.distractor_role, DistractorRole, rng)

        lo, hi = self.distractor_count if self.distractor_count is not None else default_count
        n = rng.randint(lo, hi) if hi > lo else lo

        # A position of NONE and a count of 0 are the same state; normalize both
        # directions so the metadata written to the JSONL is never contradictory.
        if position is DistractorPosition.NONE or n == 0:
            position, n = DistractorPosition.NONE, 0

        return ResolvedConfig(
            entity_type=entity_type,
            compression=compression,
            distractor_position=position,
            distractor_role=role,
            n_distractors=n,
        )


@dataclass(frozen=True)
class ResolvedConfig:
    """The concrete condition applied to a single record (no "mixed" left)."""

    entity_type: EntityType
    compression: CompressionMode
    distractor_position: DistractorPosition
    distractor_role: DistractorRole
    n_distractors: int


def choices_for(enum_cls: Type[Enum]) -> List[str]:
    """CLI-friendly list of accepted strings for an axis, including "mixed"."""
    return [m.value for m in enum_cls] + [MIXED]


def validate_count_range(values: Sequence[int]) -> Tuple[int, int]:
    """Parse --distractors as either `N` (exact) or `MIN MAX` (inclusive range)."""
    if len(values) == 1:
        lo = hi = values[0]
    elif len(values) == 2:
        lo, hi = values
    else:
        raise ValueError("--distractors takes 1 value (exact) or 2 values (min max)")
    if lo < 0 or hi < lo:
        raise ValueError(f"--distractors range must satisfy 0 <= min <= max, got {values}")
    return lo, hi
