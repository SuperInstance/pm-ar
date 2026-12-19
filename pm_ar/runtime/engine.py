"""Runtime engine: inference orchestration (single-pass and BMA).

The engine wires the pieces together for one turn:

1. Route the turn through the parcellated router (OOD → atlas prior).
2. Resolve the user's adapter mixture (stage-gated by the head).
3. Check the mixture against the divergence guard; clamp if needed.
4. Execute: single forward pass for low-risk turns; Bayesian model
   averaging over perturbed mixtures for ambiguous/high-stakes turns.
5. Pass irreversible actions through the consensus gate.

Everything model-specific goes through the ``ModelBackend`` protocol,
so the stub backend runs the full pipeline in tests.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..adaptation.basis_bank import BasisBank, ModelBackend
from ..adaptation.mixture_head import MixtureHead
from ..adaptation.parcel_router import ParcelRouter
from ..schemas.profile import DivergenceBudget
from ..schemas.routing import ExecutionPlan
from .consensus_gate import ConsensusGate
from .divergence_guard import DivergenceGuard


class Engine:
    """PM-AR inference orchestrator."""

    def __init__(self, backend: ModelBackend, head: MixtureHead,
                 router: ParcelRouter, gate: Optional[ConsensusGate] = None,
                 budget: Optional[DivergenceBudget] = None,
                 bma_samples: int = 8, seed: int = 0) -> None:
        self.backend = backend
        self.bank = BasisBank(backend)
        self.head = head
        self.router = router
        self.gate = gate or ConsensusGate()
        self.budget = budget or head.budget
        self.guard = DivergenceGuard(self.bank, head, router, self.budget)
        self.bma_samples = bma_samples
        self._rng = np.random.default_rng(seed)

    def plan(self, user_id: str, base_logits: Sequence[float],
             cohort_id: str = "cohort-0",
             declared_parcel: Optional[str] = None,
             risk: str = "low") -> ExecutionPlan:
        """Resolve routing + mixture + guard verdicts for one turn."""
        parcel, _probs, ood, entropy = self.router.route(
            user_id, base_logits, declared_parcel=declared_parcel)
        mixture = self.head.current(user_id, cohort_id=cohort_id)
        notes: list[str] = []
        mode = "single"
        if ood:
            notes.append("ood: atlas prior routing, shifts clamped")
        if mixture.user_id in self.guard.quarantined:
            mode = "base_fallback"
            notes.append("quarantined: base-prior execution")
        report = self.guard.check(mixture)
        if not report.ok:
            mixture = self.guard.clamp(mixture)
            notes.append(f"divergence clamp: {'; '.join(report.violations)}")
        if risk == "high" and mode == "single":
            mode = "bma"
            notes.append("high risk: bayesian model averaging")
            if self.budget.freeze_adapters_on_high_risk:
                mode = "base_fallback"
                notes.append("budget freezes adapters on high risk")
        return ExecutionPlan(
            user_id=user_id, parcel_id=parcel, mixture=mixture,
            mode=mode, risk=risk, routing_entropy=entropy, ood=ood,  # type: ignore[arg-type]
            notes=notes)

    def execute(self, user_id: str, base_logits: Sequence[float],
                cohort_id: str = "cohort-0",
                declared_parcel: Optional[str] = None,
                risk: str = "low",
                action: Optional[str] = None,
                base_action: Optional[str] = None) -> tuple[np.ndarray, ExecutionPlan]:
        """Run one turn end to end; returns (adapted logits, plan)."""
        plan = self.plan(user_id, base_logits, cohort_id=cohort_id,
                         declared_parcel=declared_parcel, risk=risk)
        base = np.asarray(base_logits, dtype=float)
        if plan.mode == "base_fallback":
            out = base.copy()
        elif plan.mode == "bma":
            outs = []
            for _ in range(self.bma_samples):
                w = self.head.sample(plan.mixture, self._rng)
                from ..schemas.routing import AdapterMixture
                m = AdapterMixture(user_id=user_id, cohort_id=cohort_id,
                                   mixing_weights=[float(x) for x in w],
                                   concentration=plan.mixture.concentration,
                                   residual_rank=plan.mixture.residual_rank)
                delta = self.bank.synthesise(m)
                outs.append(self.backend.apply(base, delta))
            out = np.mean(outs, axis=0)
        else:
            delta = self.bank.synthesise(plan.mixture)
            out = self.backend.apply(base, delta)
        if action is not None:
            decision = self.gate.check(action, base_action=base_action)
            plan.gate_verdict = decision.verdict  # type: ignore[assignment]
            plan.notes.extend(decision.reasons)
            if decision.verdict == "veto":
                out = base.copy()
                plan.mode = "base_fallback"
                plan.notes.append("consensus veto: base-prior execution")
        return out, plan
