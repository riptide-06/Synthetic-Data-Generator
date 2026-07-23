"""
Record schema + invariant validation for the stale-state dataset.

Every generated row is a `Record`. Before a row is ever written to disk it must
pass `Record.validate()`, which enforces the project's hard guarantees:

    * prompt is a non-empty string
    * correct_state and stale_state are non-empty strings
    * correct_state != stale_state          <-- the critical anti-bug check
    * complexity_level is one of {1, 2, 3}

Keeping validation in one place means every generator (level 1/2/3) is held to
the exact same contract, and the "correct and stale accidentally equal" bug the
AI Engineer flagged can never reach the .jsonl file.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict

VALID_COMPLEXITY_LEVELS = (1, 2, 3)


class InvariantError(ValueError):
    """Raised when a generated record violates a dataset invariant."""


@dataclass
class Record:
    """One row of the dataset. Field order matches the required output schema."""

    prompt: str
    correct_state: str
    stale_state: str
    complexity_level: int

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

        if self.complexity_level not in VALID_COMPLEXITY_LEVELS:
            raise InvariantError(
                f"complexity_level must be one of {VALID_COMPLEXITY_LEVELS}, "
                f"got {self.complexity_level!r}"
            )

        return self

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to the exact key set/order required for the .jsonl output."""
        return asdict(self)
