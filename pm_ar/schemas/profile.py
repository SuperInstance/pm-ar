"""Profile contracts: cohort priors, trait hypotheses, divergence budgets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class TraitHypothesis:
    """A persistent, cross-session belief about a user (or bot).

    Traits are only ever created or moved by gated :class:`EvidenceBatch`
    consolidation — never by a single session's StatePacket. ``scope``
    promotes from ``parcel`` to ``cross_parcel`` when the hypothesis
    explains choices across distinct parcels, and to ``global`` only when
    it holds across the whole atlas.
    """

    hypothesis_id: str
    statement: str
    scope: Literal["parcel", "cross_parcel", "global"]
    parcel_ids: list[str]
    posterior_weight: float          # [0, 1]
    session_count: int
    variance: float
    last_verified_ts: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TraitHypothesis":
        return cls(**d)


@dataclass
class CohortPrior:
    """A population centroid: the cold-start shrinkage target.

    ``centroid`` is a unit vector in trait space (spherical k-means);
    ``tau0`` is the prior precision used by the empirical-Bayes blend.
    """

    cohort_id: str
    centroid: list[float]
    tau0: float = 4.0
    member_count: int = 0
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CohortPrior":
        return cls(**d)


@dataclass
class DivergenceBudget:
    """Hard caps on how far adaptation may drift from the shared prior.

    The divergence guard enforces these before any update commits:
    adapter norm, KL from the cohort prior over mixture weights, and
    per-parcel routing shift. ``min_episodes_for_high_rank`` is the
    developmental gate for residual (stage-2) adapters.
    """

    max_adapter_l2: float = 0.25
    max_kl_from_prior: float = 0.15
    max_parcel_shift: float = 0.35
    min_episodes_for_high_rank: int = 50
    freeze_adapters_on_high_risk: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DivergenceBudget":
        return cls(**d)


@dataclass
class UserProfile:
    """Everything the runtime knows about one user, at one version.

    ``trait_vector`` is the precision-weighted blend of cohort prior and
    corroborated evidence; ``tau_u`` is the evidence precision that
    produced it (grows with corroborated sessions, drops on abandonment
    or rollback spikes).
    """

    user_id: str
    cohort_id: str
    trait_vector: list[float]
    tau_u: float = 0.0
    episodes: int = 0
    hypotheses: dict[str, TraitHypothesis] = field(default_factory=dict)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UserProfile":
        d = dict(d)
        d["hypotheses"] = {
            k: (v if isinstance(v, TraitHypothesis) else TraitHypothesis.from_dict(v))
            for k, v in d.get("hypotheses", {}).items()
        }
        return cls(**d)
