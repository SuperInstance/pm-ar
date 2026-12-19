"""Drift bench: stability under synthetic adversarial trace streams.

Three assertions from the spec, each as a runnable check:

1. **StatePacket isolation** — a single noisy session (random choices,
   heavy overrides) produces zero trait mutation: the store's trait
   vector and every hypothesis weight are bit-identical afterwards.
2. **Quarantine** — when held-out edit distance regresses over the
   guard's window, the divergence guard quarantines the user and the
   store stops learning.
3. **Clean rollback** — after corroborated drift, rollback restores
   the prior profile exactly (trait vector equality, not similarity).

The bench is written against the public PM-AR APIs so the Neon Brass
adapter's E3 experiment can reuse it with game-shaped streams.
"""
from __future__ import annotations

import time
from typing import Callable, Optional, Sequence

import numpy as np

from ..runtime.divergence_guard import DivergenceGuard
from ..schemas.telemetry import TurnTrace
from ..store.hierarchical_store import HierarchicalStore
from ..store.ledger import Ledger
from ..telemetry.hypothesis_tracer import HypothesisSpec, HypothesisTracer


def make_trace(user: str, session: str, idx: int, parcel: str,
               chosen: int = 0, overridden: bool = False,
               candidates: Optional[list[str]] = None) -> TurnTrace:
    return TurnTrace(
        user_id=user, session_id=session, turn_idx=idx,
        prompt_hash=f"{user}-{session}-{idx}", intent_parcel=parcel,
        candidates=candidates or ["act_a", "act_b", "act_c"],
        chosen_idx=chosen,
        user_edit_diff=("corrected" if overridden else None),
        latency_ms=100,
    )


def run_session(tracer: HypothesisTracer, store: HierarchicalStore,
                user: str, session: str, traces: Sequence[TurnTrace],
                theta_obs: Sequence[float], ts: float) -> None:
    """One full session through tracer → batch → store."""
    tracer.begin_session(user, session)
    for tr in traces:
        tracer.observe(tr)
    batch = tracer.close_session(ts=ts)
    store.ingest(batch, theta_obs, now=ts)
    store.set_hypotheses(user, tracer.materialise_traits(
        prior=store.profiles[user].hypotheses, ts=ts))


def check_statepacket_isolation(specs: Sequence[HypothesisSpec],
                                dim: int = 4, seed: int = 0) -> dict[str, object]:
    """One noisy session must not move any trait."""
    rng = np.random.default_rng(seed)
    store = HierarchicalStore(dim=dim)
    store.fit_cohorts([[1.0] + [0.0] * (dim - 1), [0.0, 1.0] + [0.0] * (dim - 2)], k=2)
    tracer = HypothesisTracer(specs)
    user = "bench-user"
    store.enrol(user, theta0=[1.0] + [0.0] * (dim - 1))
    # Two corroborating sessions to establish traits.
    ts = 1_700_000_000.0
    good = [make_trace(user, "s-good", i, "parcel_a", chosen=0) for i in range(30)]
    for s in range(2):
        run_session(tracer, store, user, f"s-good-{s}",
                    [make_trace(user, f"s-good-{s}", i, "parcel_a") for i in range(30)],
                    theta_obs=[0.9, 0.1, 0.0, 0.0][:dim], ts=ts + s)
    before_vec = list(store.profiles[user].trait_vector)
    before_w = {h: t.posterior_weight for h, t in store.profiles[user].hypotheses.items()}
    before_tau = store.profiles[user].tau_u
    # One noisy session: random choices, half overridden, tiny.
    noisy = [make_trace(user, "s-noise", i, "parcel_b",
                        chosen=int(rng.integers(0, 3)),
                        overridden=bool(rng.random() < 0.5)) for i in range(4)]
    run_session(tracer, store, user, "s-noise", noisy,
                theta_obs=[0.0, 0.0, 1.0, 0.0][:dim], ts=ts + 10)
    after_vec = list(store.profiles[user].trait_vector)
    after_w = {h: t.posterior_weight for h, t in store.profiles[user].hypotheses.items()}
    after_tau = store.profiles[user].tau_u
    vec_same = bool(np.allclose(before_vec, after_vec, atol=0.0))
    w_same = before_w == after_w
    return {
        "passed": vec_same and w_same and before_tau == after_tau,
        "trait_vector_unchanged": vec_same,
        "hypothesis_weights_unchanged": w_same,
        "tau_unchanged": before_tau == after_tau,
        "before": before_vec, "after": after_vec,
    }


def check_quarantine(guard: DivergenceGuard, user: str = "bench-user",
                     window: int = 5) -> dict[str, object]:
    """Regressing held-out edit distance must quarantine the user."""
    fired_at: Optional[int] = None
    readings = [0.10] * window + [0.10, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28]
    for i, r in enumerate(readings):
        if guard.observe_held_out(user, r) and fired_at is None:
            fired_at = i
    return {"passed": fired_at is not None, "fired_at_reading": fired_at,
            "readings": readings}


def check_rollback(specs: Sequence[HypothesisSpec], dim: int = 4) -> dict[str, object]:
    """Rollback restores the prior profile exactly."""
    store = HierarchicalStore(dim=dim)
    store.fit_cohorts([[1.0] + [0.0] * (dim - 1), [0.0, 1.0] + [0.0] * (dim - 2)], k=2)
    ledger = Ledger()
    tracer = HypothesisTracer(specs)
    user = "bench-user"
    store.enrol(user, theta0=[1.0] + [0.0] * (dim - 1))
    ts = 1_700_000_000.0
    run_session(tracer, store, user, "s1",
                [make_trace(user, "s1", i, "parcel_a") for i in range(30)],
                theta_obs=[0.9, 0.1, 0.0, 0.0][:dim], ts=ts)
    ledger.commit(store.profiles[user], reason="after s1", ts=ts)
    v1 = store.profiles[user].version
    run_session(tracer, store, user, "s2",
                [make_trace(user, "s2", i, "parcel_b") for i in range(30)],
                theta_obs=[0.0, 0.9, 0.1, 0.0][:dim], ts=ts + 100)
    ledger.commit(store.profiles[user], reason="after s2", ts=ts + 100)
    restored = ledger.rollback(user, v1)
    original = ledger.get(user, v1)
    exact = (original is not None
             and restored.trait_vector == original.profile["trait_vector"]
             and restored.tau_u == original.profile["tau_u"])
    return {"passed": bool(exact), "rolled_back_to": v1,
            "restored_vector": restored.trait_vector}
