"""Mixture head: Dirichlet/MAP posterior mixing over the shared bases.

The head owns the developmental ladder:

* **Stage 0** (sparse history): cohort prior mixture only — the user's
  weights *are* the cohort centroid's weights; ΔW_u = 0 at synthesis.
* **Stage 1** (warm-up): posterior mixture weights with strong prior
  shrinkage — evidence moves weights through a Dirichlet posterior
  whose prior concentration is the cohort strength.
* **Stage 2** (mature, past ``min_episodes_for_high_rank``): a tiny
  residual adapter is permitted, still inside the divergence budget.

Updates are MAP estimates under a Dirichlet prior: outcome evidence
accumulates as pseudo-counts, so a handful of episodes can only nudge
the mixture — exactly the shrinkage the state–trait split demands.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from ..schemas.profile import DivergenceBudget
from ..schemas.routing import AdapterMixture


def _normalise(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(len(w), 1.0 / len(w))


class MixtureHead:
    """Dirichlet/MAP mixing with developmental gating.

    Parameters
    ----------
    num_bases:
        M, the size of the shared basis bank.
    prior_weights:
        Cohort prior mean over bases (the shrinkage target).
    prior_concentration:
        Dirichlet prior strength κ0. Larger = slower personalisation.
    budget:
        Divergence budget; stage-2 gating reads
        ``min_episodes_for_high_rank`` from it.
    """

    def __init__(self, num_bases: int,
                 prior_weights: Optional[Sequence[float]] = None,
                 prior_concentration: float = 8.0,
                 budget: Optional[DivergenceBudget] = None) -> None:
        self.num_bases = num_bases
        self.prior = _normalise(np.asarray(
            prior_weights if prior_weights is not None
            else np.full(num_bases, 1.0 / num_bases), dtype=float))
        self.kappa0 = float(prior_concentration)
        self.budget = budget or DivergenceBudget()
        self._counts: dict[str, np.ndarray] = {}
        self._episodes: dict[str, int] = {}

    # -- lifecycle -----------------------------------------------------------

    def cold_start(self, user_id: str, cohort_id: str = "cohort-0") -> AdapterMixture:
        """Stage 0: pure cohort prior, zero concentration of own evidence."""
        self._counts[user_id] = np.zeros(self.num_bases)
        self._episodes[user_id] = 0
        return AdapterMixture(user_id=user_id, cohort_id=cohort_id,
                              mixing_weights=[float(x) for x in self.prior],
                              concentration=0.0, residual_rank=0, version=1)

    def _posterior(self, user_id: str) -> tuple[np.ndarray, float]:
        counts = self._counts.get(user_id, np.zeros(self.num_bases))
        alpha = self.kappa0 * self.prior + counts
        mean = alpha / alpha.sum()
        concentration = float(counts.sum())
        return mean, concentration

    def current(self, user_id: str, cohort_id: str = "cohort-0",
                version: int = 1) -> AdapterMixture:
        mean, concentration = self._posterior(user_id)
        episodes = self._episodes.get(user_id, 0)
        residual_rank = 1 if episodes >= self.budget.min_episodes_for_high_rank else 0
        if concentration == 0.0:
            residual_rank = 0
        return AdapterMixture(
            user_id=user_id, cohort_id=cohort_id,
            mixing_weights=[float(x) for x in mean],
            concentration=concentration,
            residual_rank=residual_rank, version=version)

    # -- evidence --------------------------------------------------------------

    def update(self, user_id: str, basis_scores: Sequence[float],
               weight: float = 1.0, cohort_id: str = "cohort-0",
               version: int = 1) -> AdapterMixture:
        """Fold one episode's per-basis outcome scores into the posterior.

        ``basis_scores`` are non-negative credits (e.g. outcome-weighted
        responsibilities); they accumulate as Dirichlet pseudo-counts
        scaled by ``weight`` (typically the batch consolidation alpha,
        so unconsolidated sessions barely move the mixture).
        """
        scores = np.clip(np.asarray(basis_scores, dtype=float), 0.0, None)
        if len(scores) != self.num_bases:
            raise ValueError("basis_scores length must equal num_bases")
        if scores.sum() > 0:
            scores = scores / scores.sum()
        counts = self._counts.setdefault(user_id, np.zeros(self.num_bases))
        counts += weight * scores
        self._episodes[user_id] = self._episodes.get(user_id, 0) + 1
        return self.current(user_id, cohort_id=cohort_id, version=version)

    def episodes(self, user_id: str) -> int:
        return self._episodes.get(user_id, 0)

    # -- snapshot / restore (rollback support) ---------------------------------

    def snapshot_state(self, user_id: str) -> dict:
        """Serialisable copy of the head's evidence state for one user."""
        return {
            "counts": [float(x) for x in
                       self._counts.get(user_id, np.zeros(self.num_bases))],
            "episodes": int(self._episodes.get(user_id, 0)),
        }

    def restore_state(self, user_id: str, state: dict) -> None:
        """Restore evidence state exactly (ledger rollback path)."""
        counts = np.asarray(state["counts"], dtype=float)
        if len(counts) != self.num_bases:
            raise ValueError("snapshot counts length != num_bases")
        self._counts[user_id] = counts.copy()
        self._episodes[user_id] = int(state["episodes"])

    # -- divergence helpers ------------------------------------------------------

    def kl_from_prior(self, mixture: AdapterMixture) -> float:
        """KL(w_u || prior) in nats — the budget's KL term."""
        w = np.clip(np.asarray(mixture.mixing_weights, dtype=float), 1e-12, None)
        p = np.clip(self.prior, 1e-12, None)
        return float(np.sum(w * np.log(w / p)))

    def sample(self, mixture: AdapterMixture, rng: np.random.Generator) -> np.ndarray:
        """Draw a perturbed mixture for Bayesian model averaging."""
        alpha = np.asarray(mixture.mixing_weights) * max(mixture.concentration, 1.0) \
            + self.kappa0 * self.prior
        return rng.dirichlet(alpha)
