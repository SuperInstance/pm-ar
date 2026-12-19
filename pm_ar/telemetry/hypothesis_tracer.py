"""Hypothesis tracer: online preference hypotheses with gated consolidation.

Maintains a bounded set K of candidate hypotheses per user. Within a
session, each turn scores every hypothesis (how well it predicted the
observed choice / correction) and weights move by a multiplicative
(exponentiated-gradient) rule. Weights live in a :class:`StatePacket`
— ephemeral by construction.

At session close the tracer computes the consolidation weight

    alpha_s  ∝  |T_s| · (1 − H(w))

(valid turns × certainty) and emits an :class:`EvidenceBatch`. Only
batches whose alpha clears ``min_alpha`` and whose session count
corroborates may move trait beliefs in the store; a single noisy
session produces a batch with low alpha that the store shrugs off.
That is the state–trait split, enforced in code rather than prose.

Scope promotion: a hypothesis whose supporting evidence spans ≥2
distinct parcels promotes ``parcel → cross_parcel``; ≥ ``global_parcel_span``
distinct parcels promotes to ``global``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from ..schemas.profile import TraitHypothesis
from ..schemas.telemetry import EvidenceBatch, StatePacket, TurnTrace

# A scorer maps (hypothesis, trace) -> score in [-1, 1], or None when
# the turn carries no evidence for this hypothesis. Sparse signals
# (e.g. build rejections, ~3% of turns) must return None on irrelevant
# turns: averaging them over every turn dilutes a real 90% rejection
# rate to a session score of 0.09 that never corroborates — measured
# in the Neon Brass E3 bench, hence this contract.
Scorer = Callable[[str, TurnTrace], Optional[float]]


@dataclass
class HypothesisSpec:
    """Static definition of one candidate hypothesis."""

    hypothesis_id: str
    statement: str
    parcel_ids: list[str] = field(default_factory=list)
    scorer: Optional[Scorer] = None


def _entropy(weights: Sequence[float]) -> float:
    """Normalised Shannon entropy of a weight vector, in [0, 1]."""
    total = sum(weights)
    if total <= 0 or len(weights) <= 1:
        return 0.0
    h = 0.0
    for w in weights:
        p = w / total
        if p > 0:
            h -= p * math.log(p)
    return h / math.log(len(weights))


class HypothesisTracer:
    """Per-user online hypothesis tracker.

    Parameters
    ----------
    specs:
        The bounded hypothesis set (K candidates).
    eta:
        Multiplicative-update learning rate.
    min_alpha:
        Consolidation gate: batches below this alpha are marked
        non-corroborating by the store.
    global_parcel_span:
        Distinct parcels needed for ``global`` scope promotion.
    """

    def __init__(self, specs: Sequence[HypothesisSpec], eta: float = 0.35,
                 min_alpha: float = 0.5, global_parcel_span: int = 4,
                 consolidation_scale: float = 25.0) -> None:
        if not specs:
            raise ValueError("HypothesisTracer needs at least one hypothesis")
        self.specs = {s.hypothesis_id: s for s in specs}
        self.eta = eta
        self.min_alpha = min_alpha
        self.global_parcel_span = global_parcel_span
        # Turns-per-unit-evidence scale for alpha: chat turns are dense
        # (25 ≈ one solid session); game decisions are sparse steps, so
        # the Neon Brass adapter passes a smaller scale.
        self.consolidation_scale = consolidation_scale
        # Session-local accumulators (reset per session).
        self._weights: dict[str, float] = {}
        self._score_sum: dict[str, float] = {}
        self._score_n: dict[str, int] = {}
        self._parcels_support: dict[str, set[str]] = {}
        self._packet: Optional[StatePacket] = None
        # Cross-session corroboration ledger (counts only — trait
        # beliefs themselves live in the store).
        self.corroborations: dict[str, int] = {h: 0 for h in self.specs}
        self.contradictions: dict[str, int] = {h: 0 for h in self.specs}
        self.parcel_span: dict[str, set[str]] = {h: set() for h in self.specs}
        self._folded: dict[str, tuple[int, int]] = {h: (0, 0) for h in self.specs}

    # -- session lifecycle -------------------------------------------------

    def begin_session(self, user_id: str, session_id: str) -> StatePacket:
        k = len(self.specs)
        self._weights = {h: 1.0 / k for h in self.specs}
        self._score_sum = {h: 0.0 for h in self.specs}
        self._score_n = {h: 0 for h in self.specs}
        self._parcels_support = {h: set() for h in self.specs}
        self._packet = StatePacket(user_id=user_id, session_id=session_id,
                                   hypothesis_weights=dict(self._weights))
        return self._packet

    @property
    def packet(self) -> StatePacket:
        if self._packet is None:
            raise RuntimeError("begin_session() must be called first")
        return self._packet

    def observe(self, trace: TurnTrace) -> StatePacket:
        """Score one turn against every hypothesis; update weights."""
        pkt = self.packet
        pkt.turn_count += 1
        if trace.intent_parcel not in pkt.parcels_seen:
            pkt.parcels_seen.append(trace.intent_parcel)
        if trace.overridden:
            pkt.overrides += 1
        for hid, spec in self.specs.items():
            if spec.scorer is None:
                continue
            raw = spec.scorer(hid, trace)
            if raw is None:
                continue  # turn carries no evidence for this hypothesis
            s = max(-1.0, min(1.0, raw))
            self._score_sum[hid] += s
            self._score_n[hid] += 1
            if s > 0.25:
                self._parcels_support[hid].add(trace.intent_parcel)
            # Multiplicative update, then renormalise onto the simplex.
            self._weights[hid] *= math.exp(self.eta * s)
        total = sum(self._weights.values())
        if total > 0:
            self._weights = {h: w / total for h, w in self._weights.items()}
        pkt.hypothesis_weights = dict(self._weights)
        pkt.entropy = _entropy(list(self._weights.values()))
        return pkt

    def session_scores(self) -> dict[str, float]:
        """Mean per-hypothesis score over the current session, in [-1, 1]."""
        out: dict[str, float] = {}
        for hid in self.specs:
            n = self._score_n.get(hid, 0)
            out[hid] = (self._score_sum[hid] / n) if n else 0.0
        return out

    def consolidation_alpha(self) -> float:
        """alpha_s ∝ |T_s| · (1 − H(w)), squashed to [0, 1) for gating.

        alpha = 1 − exp(−|T_s|·(1−H(w))/scale), so at the default
        scale of 25 a 25-turn certain session consolidates at ~0.63
        and a 3-turn coin-flip session at ~0.03.
        """
        pkt = self.packet
        raw = pkt.turn_count * pkt.certainty
        return 1.0 - math.exp(-raw / self.consolidation_scale)

    def close_session(self, ts: Optional[float] = None) -> EvidenceBatch:
        """Close the session and emit gated evidence for the store."""
        pkt = self.packet
        alpha = self.consolidation_alpha()
        scores = self.session_scores()
        corroborating = alpha >= self.min_alpha
        parcels: set[str] = set(pkt.parcels_seen)
        if corroborating:
            for hid, s in scores.items():
                if s > 0.25:
                    self.corroborations[hid] += 1
                    self.parcel_span[hid] |= self._parcels_support[hid]
                elif s < -0.25:
                    self.contradictions[hid] += 1
        batch = EvidenceBatch(
            user_id=pkt.user_id,
            session_ids=[pkt.session_id],
            hypothesis_scores=scores,
            parcels=sorted(parcels),
            turn_count=pkt.turn_count,
            alpha=alpha,
            override_rate=(pkt.overrides / pkt.turn_count) if pkt.turn_count else 0.0,
            ts=ts if ts is not None else time.time(),
        )
        return batch

    # -- trait materialisation ---------------------------------------------

    def scope_for(self, hypothesis_id: str) -> str:
        span = len(self.parcel_span.get(hypothesis_id, set()))
        if span >= self.global_parcel_span:
            return "global"
        if span >= 2:
            return "cross_parcel"
        return "parcel"

    def materialise_traits(self, prior: Optional[dict[str, TraitHypothesis]] = None,
                           ts: Optional[float] = None) -> dict[str, TraitHypothesis]:
        """Fold corroboration/contradiction counts into trait hypotheses.

        Posterior weight is a Beta mean: a prior pseudo-count of 4 at
        the previous weight, plus one success per newly corroborated
        session and one failure per newly contradicted session
        (already-folded counts are not double-counted, so materialise
        is idempotent). A hypothesis whose evidence stops arriving
        keeps its weight; one actively contradicted decays toward the
        prior instead of fossilising. No corroboration at all → the
        prior weight is returned exactly: the state–trait split.
        """
        prior = prior or {}
        now = ts if ts is not None else time.time()
        out: dict[str, TraitHypothesis] = {}
        for hid, spec in self.specs.items():
            prev = prior.get(hid)
            prev_w = prev.posterior_weight if prev else 0.5
            folded_s, folded_f = self._folded[hid]
            if prev is not None and folded_s + folded_f == 0 and prev.session_count > 0:
                # Cross-restart: split the prior's folded total by weight.
                folded_s = round(prev.session_count * prev_w)
                folded_f = prev.session_count - folded_s
            delta_s = max(0, self.corroborations[hid] - folded_s)
            delta_f = max(0, self.contradictions[hid] - folded_f)
            if delta_s == 0 and delta_f == 0 and prev is not None:
                out[hid] = prev
                continue
            pseudo = 4.0 + folded_s + folded_f
            w = (pseudo * prev_w + delta_s) / (pseudo + delta_s + delta_f)
            total = folded_s + folded_f + delta_s + delta_f
            var = (w * (1.0 - w)) / (pseudo + delta_s + delta_f + 1.0)
            self._folded[hid] = (folded_s + delta_s, folded_f + delta_f)
            out[hid] = TraitHypothesis(
                hypothesis_id=hid,
                statement=spec.statement,
                scope=self.scope_for(hid),  # type: ignore[arg-type]
                parcel_ids=sorted(self.parcel_span[hid]) or list(spec.parcel_ids),
                posterior_weight=w,
                session_count=total,
                variance=var,
                last_verified_ts=now if (delta_s or delta_f) else (prev.last_verified_ts if prev else now),
            )
        return out
