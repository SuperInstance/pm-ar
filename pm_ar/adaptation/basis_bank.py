"""Hyperaligned shared-basis adapter bank.

M compact bases {ΔW_m} live behind a :class:`ModelBackend` protocol so
the same code runs against real PEFT weights or a stub tensor backend
in tests. A user's adapter is synthesised in one pass,

    ΔW_u = Σ_m w_{u,m} · ΔW_m,

avoiding O(N) per-user weight storage. Bases are kept honest by a
cosine orthogonality penalty on their outputs: if two bases collapse
into duplicates, the penalty (and the bank's health report) says so.

Developmental gating is enforced by the mixture head, not here; the
bank simply refuses to synthesise a residual for a stage<2 mixture.
"""
from __future__ import annotations

from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from ..schemas.routing import AdapterMixture


@runtime_checkable
class ModelBackend(Protocol):
    """Anything that can materialise basis tensors and apply adapters."""

    def basis_tensor(self, m: int) -> np.ndarray:
        """Return the m-th basis as a flat float vector."""
        ...

    def apply(self, base_logits: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Apply a synthesised adapter delta to base logits."""
        ...

    @property
    def num_bases(self) -> int:
        ...


class StubBackend:
    """Deterministic stub backend: seeded random bases, additive apply.

    Lets the entire test suite (and the Neon Brass prompt-level
    analogue) run with no model weights and no external calls.
    """

    def __init__(self, num_bases: int = 5, dim: int = 64, seed: int = 0,
                 scale: float = 0.1) -> None:
        rng = np.random.default_rng(seed)
        self._bases = rng.normal(0.0, scale, size=(num_bases, dim))
        self._dim = dim

    @property
    def num_bases(self) -> int:
        return int(self._bases.shape[0])

    def basis_tensor(self, m: int) -> np.ndarray:
        return self._bases[m].copy()

    def apply(self, base_logits: np.ndarray, delta: np.ndarray) -> np.ndarray:
        if delta.shape != base_logits.shape:
            # Project by tiling/truncation so stub dims never crash tests.
            reps = int(np.ceil(base_logits.size / delta.size))
            delta = np.tile(delta, reps)[: base_logits.size].reshape(base_logits.shape)
        return base_logits + delta


class BasisBank:
    """The shared basis bank + synthesis + orthogonality health."""

    def __init__(self, backend: ModelBackend) -> None:
        self.backend = backend
        self._bases = np.stack([backend.basis_tensor(m)
                                 for m in range(backend.num_bases)])

    @property
    def num_bases(self) -> int:
        return int(self._bases.shape[0])

    def synthesise(self, mixture: AdapterMixture,
                   residual: Optional[np.ndarray] = None) -> np.ndarray:
        """ΔW_u = Σ w_m ΔW_m (+ residual only at developmental stage 2)."""
        w = np.asarray(mixture.mixing_weights, dtype=float)
        if len(w) != self.num_bases:
            raise ValueError(
                f"mixture has {len(w)} weights, bank has {self.num_bases} bases")
        if mixture.stage == 0:
            return np.zeros(self._bases.shape[1])
        delta = w @ self._bases
        if residual is not None:
            if mixture.stage < 2:
                raise PermissionError(
                    "residual adapters require developmental stage 2 "
                    "(min_episodes_for_high_rank not cleared)")
            delta = delta + residual
        return delta

    def orthogonality_penalty(self) -> float:
        """Mean |cos| between distinct basis outputs (0 = perfectly spread)."""
        B = self._bases
        norms = np.linalg.norm(B, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        U = B / norms
        G = np.abs(U @ U.T)
        np.fill_diagonal(G, 0.0)
        m = G.shape[0]
        return float(G.sum() / (m * (m - 1))) if m > 1 else 0.0

    def health(self) -> dict[str, float]:
        return {
            "num_bases": float(self.num_bases),
            "orthogonality_penalty": self.orthogonality_penalty(),
            "max_basis_norm": float(np.linalg.norm(self._bases, axis=1).max()),
            "min_basis_norm": float(np.linalg.norm(self._bases, axis=1).min()),
        }

    def pairwise_cosines(self) -> np.ndarray:
        B = self._bases
        norms = np.linalg.norm(B, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        U = B / norms
        return U @ U.T
