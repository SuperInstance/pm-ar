"""Divergence guard: budget enforcement and quarantine.

Before any adaptation update commits, the guard measures three drifts
against the shared prior — adapter L2, KL of the mixture from the
cohort prior, and parcel-shift magnitude — and rejects (or clamps)
updates that exceed the :class:`DivergenceBudget`.

It also watches held-out utility: if a user's post-update held-out
edit distance regresses over a sliding window, the guard quarantines
the trait batch (store stops learning for that user) until released.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..adaptation.basis_bank import BasisBank
from ..adaptation.mixture_head import MixtureHead
from ..adaptation.parcel_router import ParcelRouter
from ..schemas.profile import DivergenceBudget
from ..schemas.routing import AdapterMixture


@dataclass
class GuardReport:
    ok: bool
    adapter_l2: float
    kl_from_prior: float
    max_parcel_shift: float
    violations: list[str] = field(default_factory=list)
    quarantined: bool = False


class DivergenceGuard:
    """Budget enforcement + held-out regression quarantine."""

    def __init__(self, bank: BasisBank, head: MixtureHead, router: ParcelRouter,
                 budget: Optional[DivergenceBudget] = None,
                 window: int = 5, regression_margin: float = 0.05) -> None:
        self.bank = bank
        self.head = head
        self.router = router
        self.budget = budget or head.budget
        self.window = window
        self.regression_margin = regression_margin
        self._held_out: dict[str, deque[float]] = {}
        self.quarantined: set[str] = set()

    def check(self, mixture: AdapterMixture) -> GuardReport:
        """Measure drift for a candidate mixture; never mutates state.

        Adapter L2 is measured as deviation from the *prior's*
        synthesised adapter, ||ΔW_u − ΔW_prior|| — the budget caps
        personalisation drift, not the shared adapter itself (the KL
        term is likewise prior-relative).
        """
        delta = self.bank.synthesise(mixture)
        prior_mixture = AdapterMixture(
            user_id=mixture.user_id, cohort_id=mixture.cohort_id,
            mixing_weights=[float(x) for x in self.head.prior],
            concentration=max(mixture.concentration, 1.0))
        delta_prior = self.bank.synthesise(prior_mixture)
        l2 = float(np.linalg.norm(delta - delta_prior))
        kl = self.head.kl_from_prior(mixture)
        shifts = [abs(b.shift) for b in self.router.boundaries(mixture.user_id)]
        max_shift = max(shifts) if shifts else 0.0
        violations: list[str] = []
        if l2 > self.budget.max_adapter_l2:
            violations.append(f"adapter_l2 {l2:.3f} > {self.budget.max_adapter_l2}")
        if kl > self.budget.max_kl_from_prior:
            violations.append(f"kl {kl:.3f} > {self.budget.max_kl_from_prior}")
        if max_shift > self.budget.max_parcel_shift:
            violations.append(
                f"parcel_shift {max_shift:.3f} > {self.budget.max_parcel_shift}")
        return GuardReport(
            ok=not violations, adapter_l2=l2, kl_from_prior=kl,
            max_parcel_shift=max_shift, violations=violations,
            quarantined=mixture.user_id in self.quarantined)

    def clamp(self, mixture: AdapterMixture) -> AdapterMixture:
        """Pull an over-budget mixture back inside the budget.

        KL is reduced by interpolating toward the prior (bisection on
        the interpolation factor); adapter L2 then shrinks with it
        because the synthesised delta is linear in the weights.
        """
        report = self.check(mixture)
        if report.ok:
            return mixture
        prior = self.head.prior
        w = np.asarray(mixture.mixing_weights, dtype=float)
        lo, hi = 0.0, 1.0  # hi = full prior
        best = mixture
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            cand_w = (1.0 - mid) * w + mid * prior
            cand = AdapterMixture(
                user_id=mixture.user_id, cohort_id=mixture.cohort_id,
                mixing_weights=[float(x) for x in cand_w],
                concentration=mixture.concentration,
                residual_rank=mixture.residual_rank, version=mixture.version)
            if self.check(cand).ok:
                best = cand
                hi = mid
            else:
                lo = mid
        return best

    # -- held-out regression quarantine -------------------------------------------

    def observe_held_out(self, user_id: str, edit_distance: float) -> bool:
        """Feed one held-out utility reading; returns True if quarantined now.

        Quarantine fires when the recent window's mean edit distance
        exceeds the earlier window's mean by ``regression_margin``
        (relative), i.e. adaptation made held-out behaviour *worse*.
        """
        hist = self._held_out.setdefault(user_id, deque(maxlen=2 * self.window))
        hist.append(float(edit_distance))
        if len(hist) < 2 * self.window:
            return user_id in self.quarantined
        vals = list(hist)
        earlier = float(np.mean(vals[: self.window]))
        recent = float(np.mean(vals[self.window:]))
        if recent > earlier * (1.0 + self.regression_margin) and recent > earlier:
            self.quarantined.add(user_id)
            return True
        return user_id in self.quarantined

    def release(self, user_id: str) -> None:
        self.quarantined.discard(user_id)
        self._held_out.pop(user_id, None)
