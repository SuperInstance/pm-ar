"""Core data contracts for PM-AR telemetry.

These dataclasses are the strict boundaries between modules: every trace
that enters the runtime is a :class:`TurnTrace`, every ephemeral
within-session belief lives in a :class:`StatePacket`, and only gated,
multi-session evidence may cross into trait storage as an
:class:`EvidenceBatch`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional


def _hash_payload(payload: Any) -> str:
    """Stable short hash of a JSON-serialisable payload (deterministic)."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class TurnTrace:
    """One observed agent turn.

    ``candidates`` are the options the agent could have picked (tool calls,
    orders, completions); ``chosen_idx`` is what it actually picked.
    ``user_edit_diff`` is the correction signal when a downstream actor
    (user, environment, game engine) overrides or rejects the choice —
    in the Neon Brass adapter this is the command-rejection record.
    """

    user_id: str
    session_id: str
    turn_idx: int
    prompt_hash: str
    intent_parcel: str
    candidates: list[str]
    chosen_idx: int
    user_edit_diff: Optional[str] = None
    tool_abandoned: bool = False
    latency_ms: int = 0
    topic_tags: list[str] = field(default_factory=list)

    @property
    def chosen(self) -> Optional[str]:
        if 0 <= self.chosen_idx < len(self.candidates):
            return self.candidates[self.chosen_idx]
        return None

    @property
    def overridden(self) -> bool:
        """True when the environment/user corrected this turn."""
        return self.user_edit_diff is not None or self.tool_abandoned

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TurnTrace":
        return cls(**d)


@dataclass
class EditDiff:
    """A structured correction: what was proposed vs. what was accepted."""

    proposed: str
    accepted: str
    kind: Literal["rejection", "rewrite", "abandonment", "override"] = "override"
    magnitude: float = 1.0  # 0 = cosmetic, 1 = full replacement

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EditDiff":
        return cls(**d)


@dataclass
class StatePacket:
    """Ephemeral within-session state.

    A StatePacket may steer the *current* session (routing hints, live
    hypothesis weights) but must never mutate persistent trait storage.
    The drift bench asserts this isolation: a single noisy session can
    fill a StatePacket to the brim and still leave every trait untouched.
    """

    user_id: str
    session_id: str
    hypothesis_weights: dict[str, float] = field(default_factory=dict)
    entropy: float = 0.0
    turn_count: int = 0
    parcels_seen: list[str] = field(default_factory=list)
    overrides: int = 0
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def certainty(self) -> float:
        """1 - normalised entropy of the live hypothesis weights."""
        return max(0.0, 1.0 - self.entropy)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceBatch:
    """Multi-session evidence that has passed the consolidation gate.

    Produced by the hypothesis tracer at session close; consumed by the
    hierarchical store. ``alpha`` is the consolidation weight
    (|T_s| scaled by certainty) applied when folding this batch into
    trait beliefs.
    """

    user_id: str
    session_ids: list[str]
    hypothesis_scores: dict[str, float]  # hypothesis_id -> mean session score in [-1, 1]
    parcels: list[str]
    turn_count: int
    alpha: float
    override_rate: float = 0.0
    abandonment_rate: float = 0.0
    ts: float = 0.0

    @property
    def batch_id(self) -> str:
        return _hash_payload({
            "user_id": self.user_id,
            "session_ids": self.session_ids,
            "hypothesis_scores": self.hypothesis_scores,
            "ts": self.ts,
        })

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvidenceBatch":
        return cls(**d)
