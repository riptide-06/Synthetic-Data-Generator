"""
Invariant tests for the stale-state generator.

Run:  python -m pytest tests/ -v
"""

from __future__ import annotations

import itertools
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from staleness.schema import Record, InvariantError  # noqa: E402
from staleness.narrative import Entity  # noqa: E402
from staleness.config import vocab  # noqa: E402
from staleness.config.controls import (  # noqa: E402
    CompressionMode,
    DistractorPosition,
    DistractorRole,
    EntityType,
    GenConfig,
    validate_count_range,
)
from staleness.generators import level1, level2, level3  # noqa: E402
from build_dataset import build, _even_split  # noqa: E402

ALL_LEVELS = [level1, level2, level3]

ALL_POSITIONS = [p.value for p in DistractorPosition if p is not DistractorPosition.NONE]
ALL_ROLES = [r.value for r in DistractorRole]
ALL_COMPRESSION = [c.value for c in CompressionMode]
ALL_ENTITY_TYPES = [e.value for e in EntityType]


# ---- schema-level invariants ------------------------------------------------

def _ok_record(**overrides) -> Record:
    """A minimal valid record; both states appear in the prompt as required."""
    kwargs = dict(
        prompt="It was in the Kitchen. It moved to the Garage.",
        correct_state="Garage",
        stale_state="Kitchen",
        complexity_level=1,
    )
    kwargs.update(overrides)
    return Record(**kwargs)


def test_equal_states_rejected():
    with pytest.raises(InvariantError):
        Record("p", "Kitchen", "Kitchen", 1).validate()


def test_bad_level_rejected():
    with pytest.raises(InvariantError):
        _ok_record(complexity_level=4).validate()


def test_empty_prompt_rejected():
    with pytest.raises(InvariantError):
        Record("   ", "Kitchen", "Garage", 1).validate()


def test_missing_correct_state_in_prompt_rejected():
    """Guards against a compression mode eating the evidence for the answer."""
    with pytest.raises(InvariantError):
        _ok_record(prompt="It was in the Kitchen.").validate()


def test_missing_stale_state_in_prompt_rejected():
    with pytest.raises(InvariantError):
        _ok_record(prompt="It moved to the Garage.").validate()


def test_bad_entity_type_rejected():
    with pytest.raises(InvariantError):
        _ok_record(entity_type="robot").validate()


def test_bad_condition_metadata_rejected():
    with pytest.raises(InvariantError):
        _ok_record(compression="squashed").validate()
    with pytest.raises(InvariantError):
        _ok_record(distractor_position="everywhere").validate()
    with pytest.raises(InvariantError):
        _ok_record(distractor_role="narrator").validate()


def test_distractor_metadata_must_be_consistent():
    # A position with no distractors, or distractors with no position, would
    # silently corrupt any group-by on condition.
    with pytest.raises(InvariantError):
        _ok_record(distractor_position="middle", n_distractors=0).validate()
    with pytest.raises(InvariantError):
        _ok_record(distractor_position="none", n_distractors=3).validate()


def test_old_schema_rows_still_load():
    """Rows written before entity_type existed must still construct + validate."""
    legacy = {
        "prompt": "It was in the Kitchen. It moved to the Garage.",
        "correct_state": "Garage",
        "stale_state": "Kitchen",
        "complexity_level": 2,
    }
    rec = Record(**legacy).validate()
    assert rec.entity_type == "object"
    assert rec.n_distractors == 0


# ---- generator-level invariants (all three levels) --------------------------

@pytest.mark.parametrize("gen", ALL_LEVELS)
def test_generator_states_never_equal(gen):
    rng = random.Random(123)
    for rec in gen.generate_batch(rng, 200):
        assert rec.correct_state != rec.stale_state


@pytest.mark.parametrize("gen,expected_level", list(zip(ALL_LEVELS, (1, 2, 3))))
def test_generator_tags_correct_level(gen, expected_level):
    rng = random.Random(7)
    assert gen.generate(rng).complexity_level == expected_level


@pytest.mark.parametrize("gen", ALL_LEVELS)
def test_both_entity_pools_are_used(gen):
    """entity_type=mixed must actually produce both categories."""
    rng = random.Random(11)
    recs = gen.generate_batch(rng, 200, GenConfig(entity_type="mixed"))
    assert {r.entity_type for r in recs} == {"object", "agent"}


@pytest.mark.parametrize("gen", ALL_LEVELS)
@pytest.mark.parametrize("entity_type", ALL_ENTITY_TYPES)
def test_entity_comes_from_the_right_pool(gen, entity_type):
    rng = random.Random(5)
    pool = vocab.OBJECTS if entity_type == "object" else vocab.AGENTS
    for rec in gen.generate_batch(rng, 50, GenConfig(entity_type=entity_type)):
        assert rec.entity_type == entity_type
        assert rec.entity in pool


# ---- the four control axes, exhaustively crossed ----------------------------

@pytest.mark.parametrize(
    "gen,compression,position,role",
    [
        (g, c, p, r)
        for g, c, p, r in itertools.product(
            ALL_LEVELS, ALL_COMPRESSION, ALL_POSITIONS, ALL_ROLES
        )
    ],
)
def test_every_condition_produces_valid_records(gen, compression, position, role):
    """
    The full cross-product must stay answerable. This is the test that catches a
    compression mode deleting the update, or a distractor landing somewhere that
    breaks the narrative contract.
    """
    rng = random.Random(99)
    cfg = GenConfig(
        entity_type="mixed",
        compression=compression,
        distractor_position=position,
        distractor_role=role,
        distractor_count=(2, 4),
    )
    for rec in gen.generate_batch(rng, 12, cfg):
        rec.validate()
        assert rec.correct_state in rec.prompt
        assert rec.stale_state in rec.prompt
        assert rec.compression == compression
        assert rec.distractor_position == position
        assert rec.distractor_role == role


@pytest.mark.parametrize("gen", ALL_LEVELS)
def test_aggressive_compression_drops_the_setup_but_keeps_the_update(gen):
    """
    AGGRESSIVE replaces everything before the update with a recap. The stale room
    must survive (in the recap) and the true room must survive (in the update).
    """
    rng = random.Random(31)
    cfg = GenConfig(entity_type="object", compression="aggressive", distractor_count=(3, 3))
    for rec in gen.generate_batch(rng, 30, cfg):
        assert "[Context compressed:" in rec.prompt
        assert rec.stale_state in rec.prompt   # restated by the summary
        assert rec.correct_state in rec.prompt  # untouched update turn


@pytest.mark.parametrize("gen", ALL_LEVELS)
def test_light_compression_removes_only_filler(gen):
    """LIGHT keeps the real setup verbatim and drops the distractors."""
    rng = random.Random(41)
    cfg = GenConfig(entity_type="object", compression="light", distractor_count=(3, 3))
    for rec in gen.generate_batch(rng, 30, cfg):
        assert "earlier message(s) of unrelated activity" in rec.prompt
        # None of the pooled distractor paragraphs may survive in front of the update.
        head = rec.prompt.split(rec.correct_state)[0]
        assert not any(d in head for d in vocab.DISTRACTOR_TEXTS)


def test_post_update_distractors_survive_compression():
    """Compression only ever touches the pre-update region."""
    rng = random.Random(17)
    cfg = GenConfig(
        entity_type="object",
        compression="aggressive",
        distractor_position="post_update",
        distractor_count=(2, 2),
    )
    for rec in level3.generate_batch(rng, 20, cfg):
        assert sum(d in rec.prompt for d in vocab.DISTRACTOR_TEXTS) == 2


def test_middle_and_pre_update_render_differently():
    """
    The conditional bridge turn is what makes these two positions distinct;
    without it they would collapse into the same text.
    """
    base = dict(entity_type="object", distractor_count=(2, 2))
    mid = level3.generate(random.Random(3), GenConfig(distractor_position="middle", **base))
    pre = level3.generate(random.Random(3), GenConfig(distractor_position="pre_update", **base))
    assert mid.prompt != pre.prompt
    assert "Some time passed." in pre.prompt
    assert "Some time passed." not in mid.prompt


def test_default_config_emits_no_bridge():
    """The spec'd templates must be untouched at default settings."""
    rng = random.Random(2)
    for gen in ALL_LEVELS:
        for rec in gen.generate_batch(rng, 20, GenConfig(entity_type="object")):
            assert "Some time passed" not in rec.prompt


@pytest.mark.parametrize("role", ["user", "assistant", "system"])
def test_distractor_role_labels_appear(role):
    rng = random.Random(23)
    cfg = GenConfig(
        entity_type="object",
        distractor_position="middle",
        distractor_role=role,
        distractor_count=(2, 2),
    )
    rec = level2.generate(rng, cfg)
    label = {"user": "User", "assistant": "Assistant", "system": "System"}[role]
    for text in vocab.DISTRACTOR_TEXTS:
        if text in rec.prompt:
            assert f"{label}: {text}" in rec.prompt


def test_distractors_never_mention_a_room():
    """
    Position control is only safe because the filler is location-free — a
    distractor injected AFTER the update must not imply another move.
    """
    for text in vocab.DISTRACTOR_TEXTS:
        for room in vocab.ROOMS:
            assert room.lower() not in text.lower()


def test_distractors_are_never_repeated_within_a_record():
    rng = random.Random(61)
    cfg = GenConfig(
        entity_type="object", distractor_position="scattered", distractor_count=(5, 5)
    )
    for rec in level3.generate_batch(rng, 20, cfg):
        used = [d for d in vocab.DISTRACTOR_TEXTS if d in rec.prompt]
        assert len(used) == 5
        assert all(rec.prompt.count(d) == 1 for d in used)


# ---- entity grammar ---------------------------------------------------------

def test_entity_reference_grammar():
    obj = Entity("rusty key", EntityType.OBJECT)
    agent = Entity("Drone R-7", EntityType.AGENT)
    assert obj.ref == "the rusty key" and obj.Ref == "The rusty key"
    assert agent.ref == "Drone R-7" and agent.Ref == "Drone R-7"


def test_agents_are_article_free_proper_nouns():
    for name in vocab.AGENTS:
        assert name[0].isupper(), f"{name!r} must be a proper noun"
        assert not name.lower().startswith("the ")


# ---- config resolution ------------------------------------------------------

def test_mixed_axes_are_deterministic():
    cfg = GenConfig(
        entity_type="mixed",
        compression="mixed",
        distractor_position="mixed",
        distractor_role="mixed",
    )
    a = [r.to_dict() for r in level3.generate_batch(random.Random(8), 40, cfg)]
    b = [r.to_dict() for r in level3.generate_batch(random.Random(8), 40, cfg)]
    assert a == b


def test_mixed_axes_cover_every_value():
    cfg = GenConfig(
        entity_type="mixed",
        compression="mixed",
        distractor_position="mixed",
        distractor_role="mixed",
        distractor_count=(1, 3),
    )
    recs = level3.generate_batch(random.Random(4), 600, cfg)
    assert {r.compression for r in recs} == set(ALL_COMPRESSION)
    assert {r.distractor_position for r in recs} == set(ALL_POSITIONS)
    assert {r.distractor_role for r in recs} == set(ALL_ROLES)


def test_zero_distractors_normalizes_position_to_none():
    cfg = GenConfig(
        entity_type="object", distractor_position="scattered", distractor_count=(0, 0)
    )
    for rec in level3.generate_batch(random.Random(6), 10, cfg):
        assert rec.n_distractors == 0
        assert rec.distractor_position == "none"


def test_validate_count_range():
    assert validate_count_range([3]) == (3, 3)
    assert validate_count_range([2, 5]) == (2, 5)
    for bad in ([-1], [4, 2], [1, 2, 3]):
        with pytest.raises(ValueError):
            validate_count_range(bad)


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


def test_build_threads_config_through_to_every_level():
    cfg = GenConfig(
        entity_type="agent",
        compression="aggressive",
        distractor_position="post_update",
        distractor_role="system",
        distractor_count=(2, 2),
    )
    recs = build(30, [10, 10, 10], seed=1, config=cfg)
    assert len(recs) == 30
    for r in recs:
        assert r.entity_type == "agent"
        assert r.compression == "aggressive"
        assert r.distractor_position == "post_update"
        assert r.distractor_role == "system"
        assert r.n_distractors == 2
