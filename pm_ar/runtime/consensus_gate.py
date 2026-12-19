"""Consensus gate: base-anchor critic for irreversible actions.

Adaptation may steer ordinary turns, but irreversible actions
(destructive commands, external writes, all-in commitments) are
checked a second time against the unadapted base (W0) plus invariant
policy. Any veto forces base-prior execution or human confirmation —
the adapted path never gets the last word on a one-way door.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

# An invariant is a predicate over (action, context) -> (ok, reason).
Invariant = Callable[[str, dict], tuple[bool, str]]


@dataclass
class GateDecision:
    verdict: str  # "allow" | "veto" | "escalate"
    reasons: list[str] = field(default_factory=list)
    base_agrees: bool = True


class ConsensusGate:
    """Secondary check of high-risk actions against base + invariants."""

    def __init__(self, invariants: Optional[Sequence[Invariant]] = None,
                 irreversible_markers: Optional[Sequence[str]] = None) -> None:
        self.invariants: list[Invariant] = list(invariants or [])
        # Substrings that mark an action as irreversible by default.
        self.irreversible_markers = list(irreversible_markers or [
            "rm -rf", "drop table", "delete", "destroy", "all_in",
            "commit_all", "force_push", "migrate", "send_external",
        ])

    def is_irreversible(self, action: str, context: Optional[dict] = None) -> bool:
        if context and context.get("irreversible"):
            return True
        a = action.lower()
        return any(m in a for m in self.irreversible_markers)

    def check(self, action: str, base_action: Optional[str] = None,
              context: Optional[dict] = None) -> GateDecision:
        """Vet one action.

        * Low-risk actions pass immediately.
        * Irreversible actions must satisfy every invariant; a failed
          invariant vetoes.
        * If the unadapted base would choose a different action
          (``base_action`` differs), the gate escalates rather than
          silently preferring the adapted choice.
        """
        ctx = context or {}
        if not self.is_irreversible(action, ctx):
            return GateDecision(verdict="allow", base_agrees=True)
        reasons: list[str] = []
        for inv in self.invariants:
            ok, why = inv(action, ctx)
            if not ok:
                reasons.append(why)
        if reasons:
            return GateDecision(verdict="veto", reasons=reasons, base_agrees=False)
        base_agrees = base_action is None or base_action == action
        if not base_agrees:
            return GateDecision(
                verdict="escalate",
                reasons=[f"base anchor prefers {base_action!r} over adapted {action!r}"],
                base_agrees=False)
        return GateDecision(verdict="allow", base_agrees=True)
