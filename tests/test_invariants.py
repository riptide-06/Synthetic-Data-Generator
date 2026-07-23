"""
Invariant tests for the stale-state generator.

Run:  python -m pytest tests/ -v
"""

from __future__ import annotations

import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from staleness.schema import Record, InvariantError  # noqa: E402
from staleness.generators import level1, level2, level3  # noqa: E402
from build_dataset import build, _even_split  # noqa: E402

ALL_LEVELS = [level1, level2, level3]


# ---- schema-level invariants ------------------------------------------------

def test_equal_states_rejected():
    with pytest.raises(InvariantError):
        Record("p", "Kitchen", "Kitchen", 1).validate()


def test_bad_level_rejected():
    with pytest.raises(InvariantError):
        Record("p", "Kitchen", "Garage", 4).validate()


def test_empty_prompt_rejected():
    with pytest.raises(InvariantError):
        Record("   ", "Kitchen", "Garage", 1).validate()


# ---- generator-level invariants (all three levels) --------------------------

@pytest.mark.parametrize("gen", ALL_LEVELS)
def test_generator_states_never_equal(gen):
    rng = random.Random(123)
    for rec in gen.generate_batch(rng, 200):
        assert rec.correct_state != rec.stale_state


@pytest.mark.parametrize("gen,expected_level", zip(ALL_LEVELS, (1, 2, 3)))
def test_generator_tags_correct_level(gen, expected_level):
    rng = random.Random(7)
    assert gen.generate(rng).complexity_level == expected_level


# ---- orchestrator invariants ------------------------------------------------

def test_even_split_sums_correctly():
    for n in (0, 1, 2, 3, 5000, 5001, 5002):
        assert sum(_even_split(n)) == n


def test_build_is_deterministic():
    a = build(60, _even_split(60), seed=42)
    b = build(60, _even_split(60), seed=42)
    assert [r.to_dict() for r in a] == [r.to_dict() for r in b]


def test_build_respects_split_and_validates():
    recs = build(30, [10, 10, 10], seed=1)
    assert len(recs) == 30
    for r in recs:
        r.validate()  # raises on any bad row
    assert {r.complexity_level for r in recs} == {1, 2, 3}
