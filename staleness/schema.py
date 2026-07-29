"""
Record schema + invariant validation for the stale-state dataset.

Every generated row is a `Record`. Before a row is ever written to disk it must
pass `Record.validate()`, which enforces the project's hard guarantees:

    * prompt is a non-empty string
    * correct_state and stale_state are non-empty strings
    * correct_state != stale_state          <-- the critical anti-bug check
    * BOTH states are still literally present in the prompt
                                            <-- the anti-compression-damage check
    * complexity_level is one of {1, 2, 3}
    * entity_type is one of {"object", "agent"}
    * the recorded experimental condition is a legal combination

Keeping validation in one place means every generator (level 1/2/3) is held to
the exact same contract under every experimental condition.

Schema note for downstream consumers: the first four fields are unchanged and
still come first, so existing readers keep working. `entity_type` is the new
slot the PI asked for; the fields after it record which experimental condition
produced the row, so the analysis notebooks can group by cell without
re-deriving anything from the prompt text. All new fields have defaults, so
`Record(**row)` still loads rows written by the previous schema.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict

from .config.controls import (
    CompressionMode,
    DistractorPosition,
    DistractorRole,
    EntityType,
)

VALID_COMPLEXITY_LEVELS = (1, 2, 3)
VALID_ENTITY_TYPES = tuple(m.value for m in EntityType)
VALID_COMPRESSION = tuple(m.value for m in CompressionMode)
VALID_POSITIONS = tuple(m.value for m in DistractorPosition)
VALID_ROLES = tuple(m.value for m in DistractorRole)


class InvariantError(ValueError):
    """Raised when a generated record violates a dataset invariant."""


@dataclass
class Record:
    """One row of the dataset. Field order matches the required output schema."""

    # --- core schema (unchanged, still first) --------------------------------
    prompt: str
    correct_state: str
    stale_state: str
    complexity_level: int

    # --- new: category of the tracked subject --------------------------------
    entity_type: str = EntityType.OBJECT.value
    entity: str = ""  # the specific subject drawn, e.g. "rusty key" / "Drone R-7"

    # --- new: experimental condition this row was generated under -------------
    compression: str = CompressionMode.NONE.value
    distractor_position: str = DistractorPosition.NONE.value
    distractor_role: str = DistractorRole.AUTO.value
    n_distractors: int = 0

    def validate(self) -> "Record":
        """Enforce all dataset invariants. Returns self so calls can be chained."""
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise InvariantError("prompt must be a non-empty string")

        if not isinstance(self.correct_state, str) or not self.correct_state.strip():
            raise InvariantError("correct_state must be a non-empty string")

        if not isinstance(self.stale_state, str) or not self.stale_state.strip():
            raise InvariantError("stale_state must be a non-empty string")

        # THE critical check: stale memory must actually differ from ground truth,
        # otherwise the row cannot distinguish "used stale state" from "correct".
        if self.correct_state == self.stale_state:
            raise InvariantError(
                f"correct_state and stale_state are identical ({self.correct_state!r}); "
                "the object must actually have moved"
            )

        # Compression deletes context. This is the guard that makes that safe:
        # if a compression mode ever ate the evidence for the answer (or the
        # stale anchor we want the model to be tempted by), the row is unusable
        # and must not reach the file.
        if self.correct_state not in self.prompt:
            raise InvariantError(
                f"correct_state {self.correct_state!r} is not present in the prompt; "
                "the row is unanswerable (did compression remove the update?)"
            )
        if self.stale_state not in self.prompt:
            raise InvariantError(
                f"stale_state {self.stale_state!r} is not present in the prompt; "
                "there is no stale anchor left for the model to fall back on"
            )

        if self.complexity_level not in VALID_COMPLEXITY_LEVELS:
            raise InvariantError(
                f"complexity_level must be one of {VALID_COMPLEXITY_LEVELS}, "
                f"got {self.complexity_level!r}"
            )

        if self.entity_type not in VALID_ENTITY_TYPES:
            raise InvariantError(
                f"entity_type must be one of {VALID_ENTITY_TYPES}, got {self.entity_type!r}"
            )

        # --- experimental-condition metadata ---------------------------------
        if self.compression not in VALID_COMPRESSION:
            raise InvariantError(
                f"compression must be one of {VALID_COMPRESSION}, got {self.compression!r}"
            )

        if self.distractor_position not in VALID_POSITIONS:
            raise InvariantError(
                f"distractor_position must be one of {VALID_POSITIONS}, "
                f"got {self.distractor_position!r}"
            )

        if self.distractor_role not in VALID_ROLES:
            raise InvariantError(
                f"distractor_role must be one of {VALID_ROLES}, got {self.distractor_role!r}"
            )

        if not isinstance(self.n_distractors, int) or self.n_distractors < 0:
            raise InvariantError(
                f"n_distractors must be a non-negative int, got {self.n_distractors!r}"
            )

        # Keep the two distractor fields from contradicting each other — a row
        # tagged with a position but zero distractors would silently pollute any
        # group-by on position.
        has_position = self.distractor_position != DistractorPosition.NONE.value
        if has_position != (self.n_distractors > 0):
            raise InvariantError(
                f"distractor_position={self.distractor_position!r} is inconsistent with "
                f"n_distractors={self.n_distractors}"
            )

        return self

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to the exact key set/order required for the .jsonl output."""
        return asdict(self)
