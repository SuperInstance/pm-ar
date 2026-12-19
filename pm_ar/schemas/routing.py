"""Routing contracts: parcel boundaries, adapter mixtures, execution plans."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class ParcelBoundary:
    """One parcel of the shared atlas plus a user's boundary shift.

    The atlas (parcel taxonomy) is shared by everyone; personalisation
    is a low-dimensional offset ``shift`` over the routing logits for
    this parcel, never a private taxonomy. Shifts are clamped to the
    divergence budget and zeroed entirely on out-of-distribution turns.
    """

    parcel_id: str
    description: str = ""
    shift: float = 0.0
    seen_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ParcelBoundary":
        return cls(**d)


@dataclass
class AdapterMixture:
    """A user's point on the shared-basis simplex.

    ``mixing_weights`` lies on Δ^{M-1} over the M shared bases;
    ``concentration`` is the Dirichlet pseudo-evidence strength — the
    developmental maturity of the mixture. ``residual_rank`` stays 0
    until the maturity gate (``min_episodes_for_high_rank``) clears.
    """

    user_id: str
    cohort_id: str
    mixing_weights: list[float]      # Simplex Δ^{M-1}
    concentration: float             # Pseudo-evidence strength (developmental maturity)
    residual_rank: int = 0           # 0 until maturity gate clears
    version: int = 1

    @property
    def stage(self) -> Literal[0, 1, 2]:
        """Developmental stage: 0 = prior only, 1 = mixture, 2 = residual."""
        if self.residual_rank > 0:
            return 2
        if self.concentration > 0:
            return 1
        return 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AdapterMixture":
        return cls(**d)


@dataclass
class ExecutionPlan:
    """What the runtime decided to do for one turn, and why."""

    user_id: str
    parcel_id: str
    mixture: AdapterMixture
    mode: Literal["single", "bma", "base_fallback"] = "single"
    risk: Literal["low", "high"] = "low"
    routing_entropy: float = 0.0
    ood: bool = False
    gate_verdict: Literal["allow", "veto", "escalate"] = "allow"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
