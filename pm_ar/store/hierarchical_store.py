"""Hierarchical Bayesian profile store (MS-HBM).

Population structure first, individual second:

* **Cohorts** are formed by spherical k-means over population profile
  means, giving :class:`CohortPrior` centroids — the cold-start
  shrinkage target for a user with no corroborated evidence.
* **Trait vectors** are precision-weighted blends of cohort prior and
  multi-session evidence::

      theta_hat_u = (tau0 * mu_c + tau_u * theta_bar_u) / (tau0 + tau_u)

  where ``tau_u`` grows with corroborated sessions and drops when
  abandonment or rollback events spike (the evidence stopped being
  trustworthy, so the prior reasserts itself).
* **Decay**: trait evidence decays with age so stale preferences lose
  precision instead of fossilising.
"""
from __future__ import annotations

import math
import time
from typing import Optional, Sequence

import numpy as np

from ..schemas.profile import CohortPrior, TraitHypothesis, UserProfile
from ..schemas.telemetry import EvidenceBatch


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def spherical_kmeans(points: Sequence[Sequence[float]], k: int,
                     iters: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means: cluster unit vectors by cosine similarity.

    Deterministic given ``seed``. Returns (centroids [k, d] unit rows,
    assignments [n]).
    """
    X = np.asarray(points, dtype=float)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("points must be a non-empty 2-D array")
    X = np.stack([_unit(x) for x in X])
    rng = np.random.default_rng(seed)
    # k-means++ style seeding on the sphere, deterministic under seed.
    centroids = [X[rng.integers(len(X))]]
    while len(centroids) < min(k, len(X)):
        sims = X @ np.stack(centroids).T
        d2 = 1.0 - sims.max(axis=1)
        d2 = np.clip(d2, 0.0, None)
        if d2.sum() <= 0:
            centroids.append(X[rng.integers(len(X))])
            continue
        probs = d2 / d2.sum()
        centroids.append(X[rng.choice(len(X), p=probs)])
    C = np.stack(centroids)
    assign = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        new_assign = np.argmax(X @ C.T, axis=1)
        if np.array_equal(new_assign, assign) and _ > 0:
            break
        assign = new_assign
        for j in range(len(C)):
            members = X[assign == j]
            if len(members):
                C[j] = _unit(members.mean(axis=0))
    return C, assign


class HierarchicalStore:
    """Cohort/trait/state storage with shrinkage, decay and promotion.

    Trait space is a fixed-dimension vector (one axis per tracked
    hypothesis, by convention). The store owns: cohort priors, user
    profiles, per-user evidence accumulators (theta_bar, tau_u), and
    the quarantine set fed by the divergence guard.
    """

    def __init__(self, dim: int, tau0: float = 4.0,
                 decay_half_life_s: float = 30 * 24 * 3600.0,
                 min_alpha: float = 0.5) -> None:
        self.dim = dim
        self.tau0 = tau0
        self.decay_half_life_s = decay_half_life_s
        self.min_alpha = min_alpha
        self.cohorts: dict[str, CohortPrior] = {}
        self.profiles: dict[str, UserProfile] = {}
        self._theta_bar: dict[str, np.ndarray] = {}
        self._tau_u: dict[str, float] = {}
        self._last_update: dict[str, float] = {}
        self.quarantined: set[str] = set()

    # -- cohorts -----------------------------------------------------------

    def fit_cohorts(self, population: Sequence[Sequence[float]], k: int,
                    labels: Optional[Sequence[str]] = None,
                    seed: int = 0) -> list[CohortPrior]:
        """Form cohort priors from population profile means."""
        C, assign = spherical_kmeans(population, k, seed=seed)
        self.cohorts = {}
        for j in range(len(C)):
            cid = f"cohort-{j}"
            self.cohorts[cid] = CohortPrior(
                cohort_id=cid,
                centroid=[float(x) for x in C[j]],
                tau0=self.tau0,
                member_count=int((assign == j).sum()),
                label=(labels[j] if labels and j < len(labels) else ""),
            )
        return list(self.cohorts.values())

    def add_cohort(self, prior: CohortPrior) -> None:
        self.cohorts[prior.cohort_id] = prior

    def nearest_cohort(self, theta: Sequence[float]) -> CohortPrior:
        if not self.cohorts:
            raise RuntimeError("no cohorts fitted; call fit_cohorts or add_cohort")
        t = _unit(np.asarray(theta, dtype=float))
        best, best_sim = None, -2.0
        for c in self.cohorts.values():
            sim = float(t @ _unit(np.asarray(c.centroid, dtype=float)))
            if sim > best_sim:
                best, best_sim = c, sim
        assert best is not None
        return best

    # -- profiles ------------------------------------------------------------

    def enrol(self, user_id: str, theta0: Optional[Sequence[float]] = None,
              cohort_id: Optional[str] = None) -> UserProfile:
        """Cold-start a user at their cohort prior (tau_u = 0)."""
        if cohort_id is None:
            seed_vec = theta0 if theta0 is not None else [0.0] * self.dim
            cohort = self.nearest_cohort(seed_vec) if self.cohorts else None
            cohort_id = cohort.cohort_id if cohort else "cohort-0"
            centroid = cohort.centroid if cohort else [0.0] * self.dim
        else:
            centroid = self.cohorts[cohort_id].centroid
        profile = UserProfile(
            user_id=user_id, cohort_id=cohort_id,
            trait_vector=[float(x) for x in centroid], tau_u=0.0, episodes=0,
        )
        self.profiles[user_id] = profile
        self._theta_bar[user_id] = np.asarray(centroid, dtype=float)
        self._tau_u[user_id] = 0.0
        self._last_update[user_id] = time.time()
        return profile

    def _decayed_tau(self, user_id: str, now: float) -> float:
        last = self._last_update.get(user_id, now)
        age = max(0.0, now - last)
        if self.decay_half_life_s <= 0:
            return self._tau_u.get(user_id, 0.0)
        return self._tau_u.get(user_id, 0.0) * (0.5 ** (age / self.decay_half_life_s))

    def trait_vector(self, user_id: str, now: Optional[float] = None) -> np.ndarray:
        """The shrinkage blend theta_hat_u at the current precision."""
        now = now if now is not None else time.time()
        profile = self.profiles[user_id]
        mu = np.asarray(self.cohorts[profile.cohort_id].centroid, dtype=float)
        tau_u = self._decayed_tau(user_id, now)
        theta_bar = self._theta_bar[user_id]
        return (self.tau0 * mu + tau_u * theta_bar) / (self.tau0 + tau_u)

    # -- evidence ingestion ---------------------------------------------------

    def ingest(self, batch: EvidenceBatch, theta_obs: Sequence[float],
               now: Optional[float] = None) -> UserProfile:
        """Fold one gated evidence batch into a user's trait estimate.

        Batches below ``min_alpha`` are recorded as episodes but move
        nothing (the state–trait split). Corroborating batches update
        the running evidence mean with precision weight alpha, grow
        tau_u, and — when abandonment spikes — *shrink* tau_u so the
        cohort prior reasserts itself.
        """
        now = now if now is not None else time.time()
        if batch.user_id not in self.profiles:
            self.enrol(batch.user_id, theta0=theta_obs)
        profile = self.profiles[batch.user_id]
        profile.episodes += 1
        if batch.alpha < self.min_alpha or batch.user_id in self.quarantined:
            return profile
        obs = np.asarray(theta_obs, dtype=float)
        tau_u = self._decayed_tau(batch.user_id, now)
        # Precision-weighted running mean of evidence.
        w = batch.alpha
        theta_bar = (tau_u * self._theta_bar[batch.user_id] + w * obs) / (tau_u + w)
        tau_u = tau_u + w
        # Trust dynamics: abandonment/rollback spikes erode precision.
        if batch.abandonment_rate > 0.3:
            tau_u *= 0.5
        elif batch.abandonment_rate > 0.15:
            tau_u *= 0.8
        self._theta_bar[batch.user_id] = theta_bar
        self._tau_u[batch.user_id] = tau_u
        self._last_update[batch.user_id] = now
        blended = self.trait_vector(batch.user_id, now=now)
        profile.trait_vector = [float(x) for x in blended]
        profile.tau_u = float(tau_u)
        profile.version += 1
        return profile

    def set_hypotheses(self, user_id: str,
                       hypotheses: dict[str, TraitHypothesis]) -> None:
        self.profiles[user_id].hypotheses = dict(hypotheses)

    # -- quarantine -------------------------------------------------------------

    def quarantine(self, user_id: str) -> None:
        """Freeze trait learning for a user (divergence guard hook)."""
        self.quarantined.add(user_id)

    def release(self, user_id: str) -> None:
        self.quarantined.discard(user_id)
