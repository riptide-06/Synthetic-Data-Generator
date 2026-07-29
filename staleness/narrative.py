"""
Scene assembly: turns, distractor injection, compression, and rendering.

This is the shared engine behind all three complexity levels. A level module no
longer builds a prompt string — it hands over a *skeleton* of turns and this
module does the four things the PI asked to control:

    build_prompt()
      1. inject distractors into named slots   (distractor POSITION control)
      2. attribute each distractor to a speaker (distractor ROLE control)
      3. summarize away earlier context         (COMPRESSION control)
      4. render turns to the final prompt text

-------------------------------------------------------------------------------
MECHANIC 1 — DISTRACTOR INJECTION (position + role)
-------------------------------------------------------------------------------
Every scene is an ordered list of turns with four fixed injection slots:

    [OPENING] setup turns [AFTER_SETUP] [BEFORE_UPDATE] update turns
    [AFTER_UPDATE] question turns

`DistractorPosition` maps onto those slots (SCATTERED round-robins across all
four). Distractors are drawn WITHOUT replacement from `vocab.DISTRACTOR_TEXTS`,
so a record never repeats a paragraph.

AFTER_SETUP and BEFORE_UPDATE both sit in the same gap, so on their own they
would render identically. To make "middle" and "just before the update" actually
distinct, each level supplies a short, neutral BRIDGE turn ("Some time passed.")
that is emitted ONLY when something occupies the BEFORE_UPDATE slot:

    MIDDLE      setup -> [distractors] -> update           (noise hugs the stale anchor)
    PRE_UPDATE  setup -> bridge -> [distractors] -> update  (noise hugs the update)
    SCATTERED   setup -> [some] -> bridge -> [rest] -> update

Because the bridge is conditional, the default configurations of levels 1 and 3
never emit it and still render byte-identically to the original spec'd templates.
The bridge text mentions no room and no subject, so it cannot leak the answer.

`DistractorRole` decides how each injected turn is attributed:
  * AUTO      -> narration in prose levels (1, 3), assistant in chat levels (2).
                 This reproduces the original level-3 haystack exactly.
  * USER / ASSISTANT / SYSTEM -> the turn is rendered with that speaker label
    ("System: ...") even in a prose level, which is itself a visible format
    shift and a legitimate thing to ablate on.

-------------------------------------------------------------------------------
MECHANIC 2 — COMPRESSION
-------------------------------------------------------------------------------
Simulates a context-management layer summarizing a long chat. The compressible
region is ALWAYS strictly `turns[:first_update_index]` — the update turn, any
post-update distractors, and the question are never touched. That boundary is
the safety property: compression can never delete the evidence for
`correct_state`, so the record stays answerable no matter how aggressive the
setting (`Record.validate()` re-checks this at write time).

  * NONE       — no-op.
  * LIGHT      — only DISTRACTOR turns before the update are removed, replaced
                 by one marker noting how many were dropped. Real setup turns
                 survive verbatim. Net effect: a shorter context with the same
                 facts, so this should make retrieval EASIER.
  * AGGRESSIVE — every turn before the update (setup AND distractors) collapses
                 into a single recap that keeps exactly one fact: the subject's
                 ORIGINAL room. The stale state is thereby re-asserted as a
                 recent, salient, authoritative-sounding claim while the true
                 update survives only as a single downstream turn. This should
                 make retrieval HARDER and is the interesting research cell.

The summary itself is emitted as a `system` turn in chat levels (that is where a
real summarizer injects it) and as narration in prose levels.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Sequence

from .config import vocab
from .config.controls import (
    CompressionMode,
    DistractorPosition,
    DistractorRole,
    EntityType,
    ResolvedConfig,
)


class Role(str, Enum):
    """Speaker attribution for a turn."""

    NARRATION = "narration"  # bare prose, no speaker label
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class TurnKind(str, Enum):
    """What structural job a turn does. Drives compression and paragraph glue."""

    SETUP = "setup"            # introduces the subject in room A (the stale state)
    BRIDGE = "bridge"          # neutral "time passed" beat separating the two mid slots
    UPDATE = "update"          # moves the subject to room B (the correct state)
    QUESTION = "question"      # the final query
    DISTRACTOR = "distractor"  # injected noise
    SUMMARY = "summary"        # compression artifact replacing removed turns


class Slot(str, Enum):
    """Named injection points, listed in narrative order."""

    OPENING = "opening"
    AFTER_SETUP = "after_setup"
    BEFORE_UPDATE = "before_update"
    AFTER_UPDATE = "after_update"


# Ordered so that slot index == narrative order; SCATTERED round-robins this list.
SLOT_ORDER = [Slot.OPENING, Slot.AFTER_SETUP, Slot.BEFORE_UPDATE, Slot.AFTER_UPDATE]

POSITION_TO_SLOTS = {
    DistractorPosition.NONE: [],
    DistractorPosition.START: [Slot.OPENING],
    DistractorPosition.MIDDLE: [Slot.AFTER_SETUP],
    DistractorPosition.PRE_UPDATE: [Slot.BEFORE_UPDATE],
    DistractorPosition.POST_UPDATE: [Slot.AFTER_UPDATE],
    DistractorPosition.SCATTERED: SLOT_ORDER,
}

ROLE_LABEL = {Role.USER: "User", Role.ASSISTANT: "Assistant", Role.SYSTEM: "System"}

# DistractorRole -> Role. AUTO is resolved per-format in `_distractor_role`.
_ROLE_MAP = {
    DistractorRole.USER: Role.USER,
    DistractorRole.ASSISTANT: Role.ASSISTANT,
    DistractorRole.SYSTEM: Role.SYSTEM,
}


@dataclass(frozen=True)
class Entity:
    """
    The tracked subject, plus the grammar needed to talk about it.

    Objects take a definite article ("the rusty key"); agents are proper nouns
    and take none ("Drone R-7"). Templates use `.ref` / `.Ref` and never have to
    branch on the pool themselves.
    """

    name: str
    type: EntityType

    @property
    def ref(self) -> str:
        """Mid-sentence reference."""
        return f"the {self.name}" if self.type is EntityType.OBJECT else self.name

    @property
    def Ref(self) -> str:
        """Sentence-initial reference (capitalized article for objects)."""
        return f"The {self.name}" if self.type is EntityType.OBJECT else self.name


@dataclass
class Turn:
    """One rendered unit of the prompt."""

    role: Role
    text: str
    kind: TurnKind


@dataclass
class Skeleton:
    """
    A level's narrative before any distractors or compression are applied.

    `chat_format` picks the renderer: chat levels get "Speaker: ..." lines joined
    by single newlines; prose levels get bare paragraphs joined by blank lines.

    `bridge` is the conditional "time passed" beat described in the module
    docstring. It is emitted only when the BEFORE_UPDATE slot is occupied, which
    is what keeps the default (bridge-free) output spec-faithful.
    """

    setup: List[Turn]
    update: List[Turn]
    question: List[Turn]
    chat_format: bool
    bridge: List[Turn] = field(default_factory=list)


def pick_entity(rng: random.Random, entity_type: EntityType) -> Entity:
    """Draw a subject from the pool selected by `entity_type`."""
    pool = vocab.OBJECTS if entity_type is EntityType.OBJECT else vocab.AGENTS
    return Entity(name=rng.choice(pool), type=entity_type)


def _distractor_role(cfg: ResolvedConfig, chat_format: bool) -> Role:
    """
    Resolve DistractorRole.AUTO against the host format.

    AUTO keeps the distractor indistinguishable from its surroundings — bare
    narration in prose, an assistant turn in chat — which is the baseline the
    other three roles are ablations against.
    """
    if cfg.distractor_role is DistractorRole.AUTO:
        return Role.ASSISTANT if chat_format else Role.NARRATION
    return _ROLE_MAP[cfg.distractor_role]


def _assign_distractors(
    rng: random.Random, cfg: ResolvedConfig, chat_format: bool
) -> dict:
    """
    Draw `cfg.n_distractors` paragraphs and bucket them into injection slots.

    Sampling is WITHOUT replacement, so the pool size caps the count. Returns a
    {Slot: [Turn]} map; slots not used by the position setting stay empty.
    """
    buckets = {slot: [] for slot in SLOT_ORDER}
    slots = POSITION_TO_SLOTS[cfg.distractor_position]
    if not slots or cfg.n_distractors == 0:
        return buckets

    k = min(cfg.n_distractors, len(vocab.DISTRACTOR_TEXTS))
    texts = rng.sample(vocab.DISTRACTOR_TEXTS, k)
    role = _distractor_role(cfg, chat_format)

    for i, text in enumerate(texts):
        # Round-robin puts distractor i in slot i % len(slots). For every
        # single-slot position that is just "all of them here"; for SCATTERED it
        # spreads them evenly across the whole narrative.
        buckets[slots[i % len(slots)]].append(
            Turn(role=role, text=text, kind=TurnKind.DISTRACTOR)
        )
    return buckets


def _apply_compression(
    turns: Sequence[Turn],
    cfg: ResolvedConfig,
    entity: Entity,
    room_a: str,
    chat_format: bool,
) -> List[Turn]:
    """
    Replace part of the pre-update history with a summary marker.

    See the module docstring for the research rationale. The one hard rule
    enforced here: we only ever rewrite `turns[:update_idx]`. Everything from the
    update onward is copied through untouched, which is what guarantees the row
    stays answerable.
    """
    if cfg.compression is CompressionMode.NONE:
        return list(turns)

    update_idx = next(
        (i for i, t in enumerate(turns) if t.kind is TurnKind.UPDATE), None
    )
    if update_idx is None:  # defensive: a level with no update can't be compressed
        return list(turns)

    head, tail = list(turns[:update_idx]), list(turns[update_idx:])
    # The summary is a context-management artifact, so it speaks as the system in
    # chat transcripts; in prose there is no speaker, so it reads as narration.
    summary_role = Role.SYSTEM if chat_format else Role.NARRATION

    if cfg.compression is CompressionMode.LIGHT:
        dropped = sum(1 for t in head if t.kind is TurnKind.DISTRACTOR)
        if dropped == 0:
            return list(turns)  # no filler to remove -> genuine no-op

        rebuilt: List[Turn] = []
        emitted_summary = False
        for turn in head:
            if turn.kind is TurnKind.DISTRACTOR:
                # Drop the filler, leaving one marker at the first removal point
                # so the seam is visible to the model (and to us when debugging).
                if not emitted_summary:
                    rebuilt.append(
                        Turn(
                            role=summary_role,
                            text=vocab.COMPRESSION_LIGHT_TEMPLATE.format(n=dropped),
                            kind=TurnKind.SUMMARY,
                        )
                    )
                    emitted_summary = True
                continue
            rebuilt.append(turn)
        return rebuilt + tail

    # AGGRESSIVE: the entire head — setup included — becomes one recap line that
    # preserves exactly one fact, the STALE room. room_a therefore still appears
    # in the prompt, and room_b still appears via the untouched update turn.
    recap = Turn(
        role=summary_role,
        text=vocab.COMPRESSION_AGGRESSIVE_TEMPLATE.format(entity=entity.ref, room=room_a),
        kind=TurnKind.SUMMARY,
    )
    return [recap] + tail


def _render(turns: Sequence[Turn], chat_format: bool) -> str:
    """
    Flatten turns into the final prompt string.

    Chat levels: one "Speaker: text" line per turn, single-newline separated.
    Prose levels: bare paragraphs, blank-line separated — except a SETUP turn
    immediately followed by an UPDATE turn is joined by a single space. That
    special case is what keeps the default level-1 output a single paragraph,
    byte-identical to the original spec'd template when nothing is injected
    between them.
    """
    parts = [
        t.text if t.role is Role.NARRATION else f"{ROLE_LABEL[t.role]}: {t.text}"
        for t in turns
    ]
    if not parts:
        return ""

    out = parts[0]
    for i in range(1, len(parts)):
        prev, cur = turns[i - 1], turns[i]
        if chat_format:
            glue = "\n"
        elif prev.kind is TurnKind.SETUP and cur.kind is TurnKind.UPDATE:
            glue = " "
        else:
            glue = "\n\n"
        out += glue + parts[i]
    return out


def build_prompt(
    rng: random.Random,
    skeleton: Skeleton,
    cfg: ResolvedConfig,
    entity: Entity,
    room_a: str,
) -> str:
    """
    Assemble one prompt: inject distractors, compress, render.

    `room_a` is the stale location and is needed here because AGGRESSIVE
    compression has to restate it in the recap.
    """
    buckets = _assign_distractors(rng, cfg, skeleton.chat_format)

    turns: List[Turn] = []
    turns += buckets[Slot.OPENING]
    turns += skeleton.setup
    turns += buckets[Slot.AFTER_SETUP]
    # The bridge only appears when something is about to occupy BEFORE_UPDATE —
    # that is the only case where it has a job to do (separating "middle" noise
    # from "just before the update" noise). Otherwise the level renders exactly
    # as its original template.
    if buckets[Slot.BEFORE_UPDATE]:
        turns += skeleton.bridge
    turns += buckets[Slot.BEFORE_UPDATE]
    turns += skeleton.update
    turns += buckets[Slot.AFTER_UPDATE]
    turns += skeleton.question

    turns = _apply_compression(turns, cfg, entity, room_a, skeleton.chat_format)
    return _render(turns, skeleton.chat_format)
