"""The PM-AR adaptive bot: full runtime wiring for a match series.

One match = one session. Within a match the strategy prompt is fixed
(the game fixes it at match start — the StatePacket's ephemeral role
is played by the live tracer weights, which steer nothing mid-match
but determine consolidation). Between matches:

1. Own decisions → TurnTraces → hypothesis tracer (self-weakness
   hypotheses) → EvidenceBatch with consolidation alpha.
2. Opponent opening features → archetype posterior (counter clause).
3. Mixture head update: basis credits from signature presence ×
   outcome margin, scaled by alpha — Dirichlet shrinkage means one
   match nudges, a series moves.
4. Divergence guard: KL + weight-L2 vs the base-profile prior,
   clamped if over budget (violations recorded, never hidden).
5. Consensus gate on the synthesised prompt (worker floor, barracks,
   attack intent); veto keeps the previous prompt.
6. Ledger snapshot of the full adaptation state.

The prompt-level "adapter" is the weight vector itself, so the basis
bank uses one-hot bases: synthesised ΔW_u = w_u, and the guard's L2
term is ||w_u − w_prior||₂ exactly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ..adaptation.mixture_head import MixtureHead
from ..adaptation.parcel_router import ParcelRouter
from ..runtime.consensus_gate import ConsensusGate
from ..runtime.divergence_guard import DivergenceGuard
from ..schemas.profile import DivergenceBudget
from ..schemas.routing import AdapterMixture
from ..schemas.telemetry import TurnTrace
from ..store.hierarchical_store import HierarchicalStore
from ..store.ledger import Ledger
from ..telemetry.hypothesis_tracer import HypothesisSpec, HypothesisTracer
from .opponent import ArchetypeModel, opening_features
from .parcels import PARCELS, parcel_of
from .strategy_bases import (BASE_NAMES, check_prompt, kl_divergence,
                             make_gate, prompt_distance, synthesise_prompt)
from .trace_loader import MatchTrace, command_traces, decision_features

# Game-adapter budget: prompt mixtures need more room than LoRA deltas
# to show measurable movement inside a 12-match series; the spec's
# defaults (KL 0.15) would freeze the mixture near the prior. The
# budget is still enforced and violations are reported.
GAME_BUDGET = DivergenceBudget(max_adapter_l2=0.45, max_kl_from_prior=0.30,
                               max_parcel_shift=0.35,
                               min_episodes_for_high_rank=50)


class OneHotBackend:
    """ModelBackend whose bases are one-hot vectors (prompt-level bank)."""

    def __init__(self, num_bases: int = len(BASE_NAMES)) -> None:
        self._n = num_bases

    @property
    def num_bases(self) -> int:
        return self._n

    def basis_tensor(self, m: int) -> np.ndarray:
        v = np.zeros(self._n)
        v[m] = 1.0
        return v

    def apply(self, base_logits: np.ndarray, delta: np.ndarray) -> np.ndarray:
        return base_logits + delta


# -- self-weakness hypotheses -----------------------------------------------------


def _score_build_rejections(hid: str, t: TurnTrace):
    if t.user_edit_diff and "build" in t.user_edit_diff:
        return 1.0
    if t.chosen == "build":
        return -0.4
    return None  # no build evidence this turn


def _score_slow_thinking(hid: str, t: TurnTrace):
    if t.latency_ms > 5000:
        return 1.0
    if t.latency_ms < 2000:
        return -0.5
    return 0.0


def _score_wait_heavy(hid: str, t: TurnTrace):
    return 1.0 if t.chosen == "wait" else -0.25


def _score_economy_neglect(hid: str, t: TurnTrace):
    if t.intent_parcel != "opening_economy":
        return None
    return -0.3 if t.chosen == "gather" else 0.6


WEAKNESS_SPECS = [
    HypothesisSpec("build_rejections", "build orders are rejected often",
                   ["opening_economy", "expansion"], _score_build_rejections),
    HypothesisSpec("slow_thinking", "decisions take too long, costing ticks",
                   PARCELS, _score_slow_thinking),
    HypothesisSpec("wait_heavy", "too many turns spent waiting",
                   PARCELS, _score_wait_heavy),
    HypothesisSpec("economy_neglect", "economy under-tended in the opening",
                   ["opening_economy"], _score_economy_neglect),
]

WEAKNESS_CLAUSES = {
    "build_rejections": "Only order a building when you have the brass and a "
                        "free building spot; never repeat a build order that "
                        "was just rejected — gather or train instead.",
    "slow_thinking": "Decide fast: prefer the obvious good order over the "
                     "perfect one; never spend a turn re-planning what is "
                     "already in motion.",
    "wait_heavy": "Never wait when a unit is idle: every turn, give idle "
                  "workers a gather order and idle barracks a train order.",
    "economy_neglect": "In the opening, workers come first: keep every "
                       "worker gathering until you have at least 8 on brass.",
}

PARCEL_CLAUSES = {
    "opening_economy": "In the opening, prioritise workers and your first "
                       "barracks over everything else.",
    "expansion": "While expanding, keep training units between buildings; "
                 "do not let production idle.",
    "skirmish": "In skirmishes, focus fire on one enemy at a time and pull "
                "wounded units back.",
    "siege": "When sieging, commit fully: bring every fighting unit and "
             "keep reinforcements flowing to the front.",
    "retreat": "When your base is threatened, pull every unit home and "
               "fight next to your hq; do not chase raiders across the map.",
}


def signature_scores(feats: Sequence[dict[str, float]]) -> dict[str, float]:
    """How strongly this match's play resembled each strategy basis, in [0, 1]."""
    if not feats:
        return {b: 0.0 for b in BASE_NAMES}
    of = opening_features(feats, 2000)
    max_army = max(f["army_supply"] for f in feats)
    max_fact = max(f["factories"] for f in feats)
    first_contact = of["first_contact_tick"]
    rush = min(1.0, of["army_2000"] / 8.0) * (1.0 if first_contact < 2500 else 0.4)
    turtle = min(1.0, of["workers_2000"] / 12.0) * (1.0 if first_contact > 2500 else 0.4)
    balanced = 1.0 - abs(of["workers_2000"] - 9.0) / 9.0
    balanced = max(0.0, balanced) * (0.7 if max_fact >= 1 else 0.4)
    harasser = (1.0 if of["closest_2000"] < 25 and of["army_2000"] < 6 else 0.2)
    sieger = min(1.0, max_army / 16.0) * (1.0 if max_fact >= 1 else 0.3)
    raw = {"rusher": rush, "turtle": turtle, "balanced": balanced,
           "harasser": harasser, "sieger": sieger}
    return {b: float(max(0.0, min(1.0, raw[b]))) for b in BASE_NAMES}


@dataclass
class StepRecord:
    step: int
    match_id: str
    opponent: str
    outcome: str
    margin: float
    weights_before: list[float]
    weights_after: list[float]
    kl_from_prior: float
    prompt_distance_from_base: float
    guard_violations: list[str] = field(default_factory=list)
    gate_veto: bool = False
    alpha: float = 0.0
    consolidated: bool = False
    opponent_posterior: dict[str, float] = field(default_factory=dict)
    traits: dict[str, float] = field(default_factory=dict)
    # Failure honesty: a degraded step records a match that could not
    # be played/observed (backend down, trace missing or degenerate).
    # Degraded steps never mutate adaptation state; the bot keeps its
    # previous prompt and the ledger records the failure explicitly.
    degraded: bool = False
    failure_reason: str = ""
    ledger_version: int = 0


class AdaptiveBot:
    """PM-AR adaptation state for one bot across a match series."""

    def __init__(self, user_id: str, base_weights: Sequence[float],
                 archetype_model: Optional[ArchetypeModel] = None,
                 budget: DivergenceBudget = GAME_BUDGET,
                 prior_concentration: float = 8.0,
                 consolidation_scale: float = 12.0,
                 credit_scale: float = 2.0) -> None:
        self.credit_scale = credit_scale
        self.user_id = user_id
        self.base_weights = np.asarray(base_weights, dtype=float)
        self.base_weights = self.base_weights / self.base_weights.sum()
        self.budget = budget
        self.head = MixtureHead(num_bases=len(BASE_NAMES),
                                prior_weights=list(self.base_weights),
                                prior_concentration=prior_concentration,
                                budget=budget)
        self.mixture = self.head.cold_start(user_id)
        self.tracer = HypothesisTracer(WEAKNESS_SPECS,
                                       consolidation_scale=consolidation_scale)
        self.store = HierarchicalStore(dim=len(WEAKNESS_SPECS))
        self.store.fit_cohorts([[1.0] + [0.0] * (len(WEAKNESS_SPECS) - 1),
                                [0.0, 1.0] + [0.0] * (len(WEAKNESS_SPECS) - 2)], k=2)
        self.store.enrol(user_id, theta0=[0.5] * len(WEAKNESS_SPECS))
        self.router = ParcelRouter(PARCELS, budget=budget)
        from ..adaptation.basis_bank import BasisBank
        self.guard = DivergenceGuard(BasisBank(OneHotBackend()), self.head,
                                     self.router, budget)
        self.gate: ConsensusGate = make_gate()
        self.ledger = Ledger()
        self.archetype_model = archetype_model
        self.base_prompt = synthesise_prompt(list(self.base_weights))
        self.current_prompt = self.base_prompt
        self.opponent_posterior: dict[str, float] = {}
        self.history: list[StepRecord] = []
        self._parcel_loss: dict[str, float] = {p: 0.0 for p in PARCELS}
        self._parcel_seen: dict[str, int] = {p: 0 for p in PARCELS}
        # Step-0 snapshot: cold start is a ledger version too, so a
        # rollback can target any step including the pristine prior.
        self.ledger.commit(self.store.profiles[user_id],
                           reason="cold start", ts=0.0)
        self._snapshots: list[dict] = [self._take_snapshot(step=0)]

    # -- snapshots / rollback / dashboard state --------------------------------

    def _take_snapshot(self, step: int) -> dict:
        profile = self.store.profiles[self.user_id]
        return {
            "step": step,
            "head_state": self.head.snapshot_state(self.user_id),
            "mixture_version": self.mixture.version,
            "profile_version": profile.version,
            "opponent_posterior": dict(self.opponent_posterior),
            "parcel_seen": dict(self._parcel_seen),
            "parcel_loss": dict(self._parcel_loss),
            "prompt": self.current_prompt,
        }

    def rollback_to_step(self, step: int, ts: float = 0.0) -> StepRecord:
        """Restore adaptation state exactly as of ``step`` (0 = cold start).

        Restores mixture evidence, trait profile (via the ledger),
        opponent posterior and parcel statistics, then re-derives the
        prompt deterministically. The rollback is itself committed to
        the ledger and recorded as a history step, so behaviour and
        ledger agree by construction.
        """
        if step < 0 or step >= len(self._snapshots):
            raise ValueError(f"no snapshot at step {step}")
        snap = self._snapshots[step]
        weights_before = list(self.mixture.mixing_weights)
        self.head.restore_state(self.user_id, snap["head_state"])
        self.mixture = self.head.current(
            self.user_id, version=snap["mixture_version"])
        self.store.profiles[self.user_id] = self.ledger.rollback(
            self.user_id, snap["profile_version"])
        self.opponent_posterior = dict(snap["opponent_posterior"])
        self._parcel_seen = dict(snap["parcel_seen"])
        self._parcel_loss = dict(snap["parcel_loss"])
        self.current_prompt = self.synthesise()
        self.ledger.commit(self.store.profiles[self.user_id],
                           reason=f"rollback to step {step}", ts=ts)
        traits = {h: t.posterior_weight for h, t in
                  self.store.profiles[self.user_id].hypotheses.items()}
        record = StepRecord(
            step=len(self.history) + 1, match_id=f"rollback-to-{step}",
            opponent="-", outcome="rollback", margin=0.0,
            weights_before=weights_before,
            weights_after=list(self.mixture.mixing_weights),
            kl_from_prior=kl_divergence(self.mixture.mixing_weights,
                                        list(self.base_weights)),
            prompt_distance_from_base=prompt_distance(self.current_prompt,
                                                      self.base_prompt),
            failure_reason=f"rollback to step {step}",
            ledger_version=self.store.profiles[self.user_id].version,
            opponent_posterior=dict(self.opponent_posterior),
            traits=traits)
        self.history.append(record)
        self._snapshots.append(self._take_snapshot(step=record.step))
        return record

    def observe_failed(self, match_id: str, opponent_label: str,
                       reason: str, ts: float = 0.0) -> StepRecord:
        """Record a match that could not be played or observed.

        Failure honesty contract: no trait, mixture or prompt mutation;
        the bot degrades to its current (base-anchored) prompt and the
        ledger carries the failure explicitly.
        """
        weights = list(self.mixture.mixing_weights)
        self.ledger.commit(self.store.profiles[self.user_id],
                           reason=f"failed match {match_id}: {reason}",
                           ts=ts)
        traits = {h: t.posterior_weight for h, t in
                  self.store.profiles[self.user_id].hypotheses.items()}
        record = StepRecord(
            step=len(self.history) + 1, match_id=match_id,
            opponent=opponent_label, outcome="failed", margin=0.0,
            weights_before=weights, weights_after=list(weights),
            kl_from_prior=kl_divergence(weights, list(self.base_weights)),
            prompt_distance_from_base=prompt_distance(self.current_prompt,
                                                      self.base_prompt),
            degraded=True, failure_reason=reason,
            ledger_version=self.store.profiles[self.user_id].version,
            opponent_posterior=dict(self.opponent_posterior),
            traits=traits)
        self.history.append(record)
        self._snapshots.append(self._take_snapshot(step=record.step))
        return record

    def state_dict(self) -> dict:
        """Dashboard-facing snapshot: every number traces to live state."""
        w = list(self.mixture.mixing_weights)
        kl = kl_divergence(w, list(self.base_weights))
        l2 = float(np.linalg.norm(np.asarray(w) - self.base_weights))
        traits = {h: t.posterior_weight for h, t in
                  self.store.profiles[self.user_id].hypotheses.items()}
        return {
            "user_id": self.user_id,
            "step": len(self.history),
            "ledger_version": self.store.profiles[self.user_id].version,
            "weights": {b: float(x) for b, x in zip(BASE_NAMES, w)},
            "base_weights": {b: float(x) for b, x in
                             zip(BASE_NAMES, self.base_weights)},
            "traits": traits,
            "opponent_posterior": dict(self.opponent_posterior),
            "kl_from_prior": kl,
            "l2_from_prior": l2,
            "budget": {
                "max_kl_from_prior": self.budget.max_kl_from_prior,
                "kl_headroom": self.budget.max_kl_from_prior - kl,
                "max_adapter_l2": self.budget.max_adapter_l2,
                "l2_headroom": self.budget.max_adapter_l2 - l2,
            },
            "prompt": self.current_prompt,
            "prompt_distance_from_base": prompt_distance(self.current_prompt,
                                                         self.base_prompt),
            "degraded": bool(self.history and self.history[-1].degraded),
            "steps": [
                {"step": r.step, "match_id": r.match_id,
                 "opponent": r.opponent, "outcome": r.outcome,
                 "margin": r.margin, "alpha": r.alpha,
                 "consolidated": r.consolidated,
                 "kl_from_prior": r.kl_from_prior,
                 "degraded": r.degraded,
                 "failure_reason": r.failure_reason,
                 "guard_violations": r.guard_violations,
                 "gate_veto": r.gate_veto,
                 "ledger_version": r.ledger_version}
                for r in self.history],
        }

    # -- prompt synthesis -----------------------------------------------------

    def _worst_parcel_clause(self) -> Optional[str]:
        worst, worst_rate = None, 0.0
        for p in PARCELS:
            seen = self._parcel_seen[p]
            if seen >= 10:
                rate = self._parcel_loss[p] / seen
                if rate > worst_rate:
                    worst, worst_rate = p, rate
        return PARCEL_CLAUSES[worst] if worst else None

    def synthesise(self) -> str:
        prompt = synthesise_prompt(list(self.mixture.mixing_weights),
                                   opponent_posterior=self.opponent_posterior)
        traits = self.store.profiles[self.user_id].hypotheses
        for hid, clause in WEAKNESS_CLAUSES.items():
            t = traits.get(hid)
            if t is not None and t.posterior_weight >= 0.65:
                prompt += " " + clause
        parcel_clause = self._worst_parcel_clause()
        if parcel_clause:
            prompt += " " + parcel_clause
        return prompt

    # -- series step ------------------------------------------------------------

    def observe_match(self, match: MatchTrace, player: int,
                      opponent_label: str, ts: float = 0.0) -> StepRecord:
        """Fold one finished match into the adaptation state.

        Degenerate traces (missing match_end, too few own decisions,
        or a timeout-dominated stream — the signature of a dead model
        backend) are routed to :meth:`observe_failed`: they record a
        degraded step and mutate nothing.
        """
        own = match.player_decisions(player)
        timeout_frac = (sum(1 for d in own if d.timed_out) / len(own)
                        if own else 1.0)
        if not match.end:
            return self.observe_failed(match.match_id, opponent_label,
                                       "trace has no match_end", ts=ts)
        if len(own) < 10:
            return self.observe_failed(
                match.match_id, opponent_label,
                f"degenerate trace: {len(own)} own decisions", ts=ts)
        if timeout_frac > 0.9:
            return self.observe_failed(
                match.match_id, opponent_label,
                f"backend unresponsive: {timeout_frac:.0%} decisions "
                "timed out", ts=ts)
        weights_before = list(self.mixture.mixing_weights)
        feats = [decision_features(d) for d in match.player_decisions(player)]
        # 1. Tracer session (self-weakness evidence).
        traces = command_traces(match, player, parcel_of=lambda f: parcel_of(f))
        self.tracer.begin_session(self.user_id, match.match_id)
        for tr in traces:
            self.tracer.observe(tr)
        batch = self.tracer.close_session(ts=ts)
        theta_obs = [max(0.0, batch.hypothesis_scores.get(s.hypothesis_id, 0.0))
                     for s in WEAKNESS_SPECS]
        self.store.ingest(batch, theta_obs, now=ts)
        self.store.set_hypotheses(self.user_id, self.tracer.materialise_traits(
            prior=self.store.profiles[self.user_id].hypotheses, ts=ts))
        # 2. Parcel loss bookkeeping (GPIP shifts learn from parcel outcomes).
        prev_parcel: Optional[str] = None
        for f in feats:
            p = parcel_of(f)
            self._parcel_seen[p] += 1
            self._parcel_loss[p] += max(0.0, f["d_own_value_lost"]
                                         - f["d_enemy_value_destroyed"]) / 100.0
            prev_parcel = p
        # 3. Opponent posterior for the *next* prompt's counter clause.
        opp_feats = [decision_features(d)
                     for d in match.player_decisions(1 - player)]
        if self.archetype_model is not None and opp_feats:
            self.opponent_posterior = self.archetype_model.posterior(
                opening_features(opp_feats, 2000))
        # 4. Mixture update: signature × outcome credits, alpha-scaled.
        # All permanent adaptation flows through the consolidation
        # gate: a sub-alpha session moves nothing, mixture included.
        margin = match.margin_for(player)
        outcome = match.outcome_for(player)
        consolidated = batch.alpha >= self.tracer.min_alpha
        if consolidated:
            sig = signature_scores(feats)
            credits = np.zeros(len(BASE_NAMES))
            for i, b in enumerate(BASE_NAMES):
                if margin > 0.05:
                    credits[i] = sig[b]
                elif margin < -0.05:
                    credits[i] = 0.5 * (1.0 - sig[b])
                else:
                    credits[i] = 0.5 * sig[b]
            # Counter-tilt: inferred rusher opponents push turtle weight.
            post = self.opponent_posterior
            if post.get("rusher", 0) > 0.5:
                credits[BASE_NAMES.index("turtle")] += 0.5
            if post.get("turtle", 0) > 0.5:
                credits[BASE_NAMES.index("sieger")] += 0.5
            self.mixture = self.head.update(self.user_id, list(credits),
                                            weight=self.credit_scale * batch.alpha,
                                            version=self.mixture.version + 1)
        # 5. Divergence guard (clamp + record).
        report = self.guard.check(self.mixture)
        violations = list(report.violations)
        if not report.ok:
            self.mixture = self.guard.clamp(self.mixture)
        # 6. Consensus gate on the synthesised prompt.
        candidate = self.synthesise()
        ok, _reasons = check_prompt(candidate, self.gate)
        gate_veto = not ok
        if ok:
            self.current_prompt = candidate
        # 7. Ledger snapshot.
        self.ledger.commit(self.store.profiles[self.user_id],
                           reason=f"after {match.match_id}", ts=ts)
        traits = {h: t.posterior_weight for h, t in
                  self.store.profiles[self.user_id].hypotheses.items()}
        record = StepRecord(
            step=len(self.history) + 1, match_id=match.match_id,
            opponent=opponent_label, outcome=outcome, margin=margin,
            weights_before=weights_before,
            weights_after=list(self.mixture.mixing_weights),
            kl_from_prior=kl_divergence(self.mixture.mixing_weights,
                                        list(self.base_weights)),
            prompt_distance_from_base=prompt_distance(self.current_prompt,
                                                      self.base_prompt),
            guard_violations=violations, gate_veto=gate_veto,
            alpha=batch.alpha, consolidated=consolidated,
            ledger_version=self.store.profiles[self.user_id].version,
            opponent_posterior=dict(self.opponent_posterior),
            traits=traits)
        self.history.append(record)
        self._snapshots.append(self._take_snapshot(step=record.step))
        return record
