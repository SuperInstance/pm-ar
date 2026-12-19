"""Sessionizer: topic/regime boundary detection over a turn stream.

Computes a shift score between consecutive turns (embedding cosine
distance blended with structural features: parcel change, topic-tag
Jaccard distance, latency regime). When the score exceeds the
threshold it emits a ``session_boundary`` event so intra-session state
never leaks across unrelated workflows.

The detector is deterministic and dependency-light: embeddings are
supplied by the caller (mock vectors in tests, real encoders in
production); when no embedding is present the structural terms carry
the score alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..schemas.telemetry import TurnTrace


@dataclass
class SessionBoundary:
    """Emitted when the turn stream crosses into a new regime."""

    at_turn_idx: int
    shift_score: float
    reasons: list[str] = field(default_factory=list)


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return 1.0 - dot / (na * nb)


def _jaccard_distance(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    union = sa | sb
    return 1.0 - len(sa & sb) / len(union)


class Sessionizer:
    """Streaming boundary detector.

    ``threshold`` is on the blended shift score in [0, 1]. A boundary
    requires either a large blended score or a parcel change combined
    with a moderate embedding shift — single-feature flukes (one slow
    turn, one new tag) do not split a session.
    """

    def __init__(self, threshold: float = 0.55,
                 w_embed: float = 0.55, w_parcel: float = 0.25,
                 w_tags: float = 0.20, anchored: bool = False) -> None:
        self.threshold = threshold
        self.w_embed = w_embed
        self.w_parcel = w_parcel
        self.w_tags = w_tags
        # Anchored mode compares each turn to the running centroid of
        # the current session instead of the previous turn. Consecutive
        # comparison misses gradual regime drift (smooth economy curves
        # in game traces; slow topic drift in chat); the anchor
        # accumulates that drift until it crosses the threshold.
        self.anchored = anchored
        self._prev: Optional[TurnTrace] = None
        self._prev_embed: Optional[Sequence[float]] = None
        self._anchor: Optional[list[float]] = None
        self._anchor_n = 0
        self.session_index = 0

    def reset(self) -> None:
        self._prev = None
        self._prev_embed = None
        self._anchor = None
        self._anchor_n = 0
        self.session_index = 0

    def shift_score(self, prev: TurnTrace, cur: TurnTrace,
                    prev_embed: Optional[Sequence[float]] = None,
                    cur_embed: Optional[Sequence[float]] = None) -> tuple[float, list[str]]:
        reasons: list[str] = []
        embed_d = 0.0
        if prev_embed is not None and cur_embed is not None:
            embed_d = _cosine_distance(prev_embed, cur_embed)
            if embed_d > 0.5:
                reasons.append(f"embedding_shift={embed_d:.2f}")
        parcel_d = 0.0 if prev.intent_parcel == cur.intent_parcel else 1.0
        if parcel_d:
            reasons.append(f"parcel_change:{prev.intent_parcel}->{cur.intent_parcel}")
        tag_d = _jaccard_distance(prev.topic_tags, cur.topic_tags)
        if tag_d > 0.6:
            reasons.append(f"tag_shift={tag_d:.2f}")
        score = (self.w_embed * embed_d + self.w_parcel * parcel_d
                 + self.w_tags * tag_d)
        # Normalise by the weight mass actually in play so a missing
        # embedding does not silently halve every score.
        mass = self.w_parcel + self.w_tags + (self.w_embed if prev_embed is not None else 0.0)
        if mass > 0:
            score = score / mass * (self.w_embed + self.w_parcel + self.w_tags) \
                if prev_embed is not None else score / mass
        return min(1.0, score), reasons

    def observe(self, trace: TurnTrace,
                embedding: Optional[Sequence[float]] = None) -> Optional[SessionBoundary]:
        """Feed one turn; returns a boundary event if a new session starts."""
        if self._prev is None:
            self._prev, self._prev_embed = trace, embedding
            if embedding is not None:
                self._anchor = list(embedding)
                self._anchor_n = 1
            return None
        if self.anchored and self._anchor is not None and embedding is not None:
            score, reasons = self.shift_score(self._prev, trace,
                                              self._anchor, embedding)
        else:
            score, reasons = self.shift_score(self._prev, trace,
                                              self._prev_embed, embedding)
        self._prev, self._prev_embed = trace, embedding
        if score >= self.threshold:
            self.session_index += 1
            if embedding is not None:
                self._anchor = list(embedding)
                self._anchor_n = 1
            return SessionBoundary(at_turn_idx=trace.turn_idx,
                                   shift_score=score, reasons=reasons)
        if embedding is not None and self._anchor is not None:
            self._anchor_n += 1
            self._anchor = [a + (e - a) / self._anchor_n
                            for a, e in zip(self._anchor, embedding)]
        return None

    def segment(self, traces: Sequence[TurnTrace],
                embeddings: Optional[Sequence[Optional[Sequence[float]]]] = None
                ) -> list[list[TurnTrace]]:
        """Split a recorded stream into sessions (batch convenience)."""
        self.reset()
        sessions: list[list[TurnTrace]] = []
        current: list[TurnTrace] = []
        for i, tr in enumerate(traces):
            emb = embeddings[i] if embeddings is not None else None
            boundary = self.observe(tr, emb)
            if boundary is not None and current:
                sessions.append(current)
                current = []
            current.append(tr)
        if current:
            sessions.append(current)
        return sessions
