"""Utility gate: held-out override/edit reduction vs. baselines.

The PM-AR utility claim: adapted behaviour needs fewer downstream
corrections than the unadapted base (W0) or a static prompt. The
metrics are computed from TurnTrace streams: override rate
(edit-diff present), abandonment rate, and a token-level edit
distance between proposed and accepted text where available.
"""
from __future__ import annotations

import difflib
from typing import Optional, Sequence

from ..schemas.telemetry import TurnTrace


def override_rate(traces: Sequence[TurnTrace]) -> float:
    if not traces:
        return 0.0
    return sum(1 for t in traces if t.user_edit_diff is not None) / len(traces)


def abandonment_rate(traces: Sequence[TurnTrace]) -> float:
    if not traces:
        return 0.0
    return sum(1 for t in traces if t.tool_abandoned) / len(traces)


def token_edit_distance(a: str, b: str) -> float:
    """Normalised token-level edit distance in [0, 1] (0 = identical)."""
    ta, tb = a.split(), b.split()
    if not ta and not tb:
        return 0.0
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    return 1.0 - sm.ratio()


def mean_edit_distance(traces: Sequence[TurnTrace]) -> float:
    """Mean proposed→accepted edit distance over overridden turns."""
    vals: list[float] = []
    for t in traces:
        if t.user_edit_diff is not None and t.chosen is not None:
            vals.append(token_edit_distance(t.chosen, t.user_edit_diff))
    return float(sum(vals) / len(vals)) if vals else 0.0


def utility_report(adapted: Sequence[TurnTrace],
                   base: Sequence[TurnTrace],
                   static: Optional[Sequence[TurnTrace]] = None) -> dict[str, dict[str, float]]:
    """Compare adapted vs. base (and optionally static-prompt) streams."""
    def metrics(ts: Sequence[TurnTrace]) -> dict[str, float]:
        return {
            "turns": float(len(ts)),
            "override_rate": override_rate(ts),
            "abandonment_rate": abandonment_rate(ts),
            "mean_edit_distance": mean_edit_distance(ts),
            "mean_latency_ms": (sum(t.latency_ms for t in ts) / len(ts)) if ts else 0.0,
        }

    out = {"adapted": metrics(adapted), "base": metrics(base)}
    if static is not None:
        out["static"] = metrics(static)
    # Headline: relative override reduction of adapted vs base.
    b = out["base"]["override_rate"]
    a = out["adapted"]["override_rate"]
    out["delta"] = {
        "override_reduction_rel": ((b - a) / b) if b > 0 else 0.0,
        "override_reduction_abs": b - a,
    }
    return out
