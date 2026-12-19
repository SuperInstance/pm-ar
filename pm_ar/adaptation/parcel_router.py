"""Group-prior parcellated router (GPIP).

The atlas — a fixed intent taxonomy — is shared by everyone.
Personalisation is a low-dimensional per-user offset δ_u over routing
logits, never a private taxonomy. Two safety rules are structural:

* **OOD clamp**: if routing entropy is high, or the parcel is unseen
  in the user's history, δ_u is clamped to 0 and the shared atlas
  prior routes the turn.
* **Budget clamp**: |δ_u| per parcel never exceeds
  ``DivergenceBudget.max_parcel_shift``.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from ..schemas.profile import DivergenceBudget
from ..schemas.routing import ParcelBoundary


class ParcelRouter:
    """Shared-atlas routing with per-user boundary shifts."""

    def __init__(self, atlas: Sequence[str],
                 budget: Optional[DivergenceBudget] = None,
                 entropy_threshold: float = 0.85) -> None:
        if not atlas:
            raise ValueError("atlas must contain at least one parcel")
        self.atlas = list(atlas)
        self.budget = budget or DivergenceBudget()
        self.entropy_threshold = entropy_threshold
        self._index = {p: i for i, p in enumerate(self.atlas)}
        self._shifts: dict[str, np.ndarray] = {}
        self._seen: dict[str, np.ndarray] = {}

    # -- per-user state --------------------------------------------------------

    def _user_state(self, user_id: str) -> tuple[np.ndarray, np.ndarray]:
        if user_id not in self._shifts:
            self._shifts[user_id] = np.zeros(len(self.atlas))
            self._seen[user_id] = np.zeros(len(self.atlas), dtype=int)
        return self._shifts[user_id], self._seen[user_id]

    def boundaries(self, user_id: str) -> list[ParcelBoundary]:
        shifts, seen = self._user_state(user_id)
        return [ParcelBoundary(parcel_id=p, shift=float(shifts[i]),
                                seen_count=int(seen[i]))
                for i, p in enumerate(self.atlas)]

    def set_shift(self, user_id: str, parcel_id: str, shift: float) -> float:
        """Set a boundary shift, clamped to the divergence budget."""
        shifts, _ = self._user_state(user_id)
        clamped = max(-self.budget.max_parcel_shift,
                      min(self.budget.max_parcel_shift, float(shift)))
        shifts[self._index[parcel_id]] = clamped
        return clamped

    def learn_shift(self, user_id: str, parcel_id: str, delta: float) -> float:
        shifts, _ = self._user_state(user_id)
        i = self._index[parcel_id]
        return self.set_shift(user_id, parcel_id, float(shifts[i] + delta))

    # -- routing -----------------------------------------------------------------

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max()
        e = np.exp(z)
        return e / e.sum()

    @staticmethod
    def _entropy(p: np.ndarray) -> float:
        p = np.clip(p, 1e-12, None)
        return float(-np.sum(p * np.log(p)) / math.log(len(p))) if len(p) > 1 else 0.0

    def route(self, user_id: str, base_logits: Sequence[float],
              declared_parcel: Optional[str] = None) -> tuple[str, np.ndarray, bool, float]:
        """Route one turn.

        Returns (parcel_id, probabilities, ood, entropy). When OOD
        fires (high entropy or unseen declared parcel), the user's
        shifts are ignored for this turn — the atlas prior decides.
        """
        logits = np.asarray(base_logits, dtype=float).copy()
        if len(logits) != len(self.atlas):
            raise ValueError("base_logits length must equal atlas size")
        shifts, seen = self._user_state(user_id)
        base_probs = self._softmax(logits)
        entropy = self._entropy(base_probs)
        unseen = (declared_parcel is not None
                  and declared_parcel in self._index
                  and seen[self._index[declared_parcel]] == 0)
        ood = entropy >= self.entropy_threshold or unseen
        if not ood:
            logits = logits + shifts
        probs = self._softmax(logits)
        parcel = self.atlas[int(np.argmax(probs))]
        # Record the sighting only for parcels the atlas actually chose
        # or the caller declared — history is what "seen" means.
        seen[self._index[parcel]] += 1
        if declared_parcel in self._index:
            seen[self._index[declared_parcel]] += 1
        return parcel, probs, ood, entropy

    def shift_norm(self, user_id: str) -> float:
        shifts, _ = self._user_state(user_id)
        return float(np.linalg.norm(shifts))
