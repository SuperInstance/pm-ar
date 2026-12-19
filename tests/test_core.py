"""Deterministic unit tests for the PM-AR core (mock logits/embeddings only)."""
import math

import numpy as np
import pytest

from pm_ar.adaptation.basis_bank import BasisBank, StubBackend
from pm_ar.adaptation.mixture_head import MixtureHead
from pm_ar.adaptation.parcel_router import ParcelRouter
from pm_ar.eval.drift_bench import (check_quarantine, check_rollback,
                                    check_statepacket_isolation, make_trace)
from pm_ar.eval.edit_distance import utility_report
from pm_ar.eval.identifiability import attribution_accuracy
from pm_ar.runtime.consensus_gate import ConsensusGate
from pm_ar.runtime.divergence_guard import DivergenceGuard
from pm_ar.runtime.engine import Engine
from pm_ar.schemas.profile import DivergenceBudget
from pm_ar.schemas.telemetry import TurnTrace
from pm_ar.store.hierarchical_store import HierarchicalStore, spherical_kmeans
from pm_ar.store.ledger import Ledger
from pm_ar.telemetry.hypothesis_tracer import HypothesisSpec, HypothesisTracer
from pm_ar.telemetry.sessionizer import Sessionizer


def tr(idx, parcel="parcel_a", chosen=0, overridden=False, session="s1", tags=None):
    return TurnTrace(user_id="u1", session_id=session, turn_idx=idx,
                     prompt_hash=f"h{idx}", intent_parcel=parcel,
                     candidates=["a", "b", "c"], chosen_idx=chosen,
                     user_edit_diff="fix" if overridden else None,
                     topic_tags=tags or [])


# -- sessionizer ---------------------------------------------------------------

def test_sessionizer_detects_regime_shift():
    sz = Sessionizer(threshold=0.5)
    traces = [tr(i, "code_edit", tags=["py"]) for i in range(5)] + \
             [tr(5 + i, "retrieval", tags=["web"]) for i in range(5)]
    embs = [[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5
    sessions = sz.segment(traces, embs)
    assert len(sessions) == 2
    assert len(sessions[0]) == 5 and len(sessions[1]) == 5


def test_sessionizer_no_split_on_single_fluke():
    sz = Sessionizer(threshold=0.5)
    traces = [tr(i, "code_edit", tags=["py"]) for i in range(6)]
    embs = [[1.0, 0.0]] * 3 + [[0.9, 0.1]] + [[1.0, 0.0]] * 2
    sessions = sz.segment(traces, embs)
    assert len(sessions) == 1


# -- hypothesis tracer -----------------------------------------------------------

def _specs():
    def scorer_a(hid, t):
        return 1.0 if t.chosen_idx == 0 else -0.5

    def scorer_b(hid, t):
        return 1.0 if t.chosen_idx == 1 else -0.5

    return [HypothesisSpec("pref_a", "prefers a", ["parcel_a"], scorer_a),
            HypothesisSpec("pref_b", "prefers b", ["parcel_a"], scorer_b)]


def test_tracer_weights_follow_evidence():
    tracer = HypothesisTracer(_specs())
    tracer.begin_session("u1", "s1")
    for i in range(20):
        tracer.observe(tr(i, chosen=0))
    w = tracer.packet.hypothesis_weights
    assert w["pref_a"] > 0.9
    assert tracer.packet.certainty > 0.5


def test_tracer_alpha_gates_short_noisy_sessions():
    tracer = HypothesisTracer(_specs())
    tracer.begin_session("u1", "s-short")
    for i in range(3):
        tracer.observe(tr(i, chosen=i % 3))
    batch = tracer.close_session(ts=1000.0)
    assert batch.alpha < tracer.min_alpha
    assert tracer.corroborations["pref_a"] == 0


def test_tracer_scope_promotion():
    tracer = HypothesisTracer(_specs(), global_parcel_span=3)
    for s, parcel in enumerate(["parcel_a", "parcel_b"]):
        tracer.begin_session("u1", f"s{s}")
        for i in range(30):
            tracer.observe(tr(i, parcel=parcel, chosen=0, session=f"s{s}"))
        tracer.close_session(ts=1000.0 + s)
    assert tracer.scope_for("pref_a") == "cross_parcel"
    traits = tracer.materialise_traits(ts=2000.0)
    assert traits["pref_a"].posterior_weight > 0.6


# -- store -----------------------------------------------------------------------

def test_spherical_kmeans_recovers_clusters():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal([1, 0, 0], 0.05, (20, 3)),
                     rng.normal([0, 1, 0], 0.05, (20, 3))])
    C, assign = spherical_kmeans(pts, 2, seed=0)
    assert C.shape == (2, 3)
    assert len(set(assign[:20])) == 1 and len(set(assign[20:])) == 1
    assert assign[0] != assign[-1]


def test_store_shrinkage_moves_toward_evidence():
    store = HierarchicalStore(dim=3)
    store.fit_cohorts([[1, 0, 0], [0, 1, 0]], k=2)
    store.enrol("u1", theta0=[1, 0, 0])
    from pm_ar.schemas.telemetry import EvidenceBatch
    for i in range(6):
        batch = EvidenceBatch(user_id="u1", session_ids=[f"s{i}"],
                              hypothesis_scores={}, parcels=["parcel_a"],
                              turn_count=30, alpha=0.9, ts=1000.0 + i)
        store.ingest(batch, [0.0, 1.0, 0.0], now=1000.0 + i)
    v = store.trait_vector("u1", now=1010.0)
    assert v[1] > v[0]  # evidence overcame the prior
    assert store.profiles["u1"].tau_u > 4.0


def test_store_ignores_sub_alpha_batches():
    store = HierarchicalStore(dim=3)
    store.fit_cohorts([[1, 0, 0], [0, 1, 0]], k=2)
    store.enrol("u1", theta0=[1, 0, 0])
    from pm_ar.schemas.telemetry import EvidenceBatch
    before = list(store.profiles["u1"].trait_vector)
    batch = EvidenceBatch(user_id="u1", session_ids=["s"], hypothesis_scores={},
                          parcels=[], turn_count=2, alpha=0.05, ts=1000.0)
    store.ingest(batch, [0, 1, 0], now=1000.0)
    assert store.profiles["u1"].trait_vector == before
    assert store.profiles["u1"].episodes == 1


def test_store_abandonment_erodes_tau():
    store = HierarchicalStore(dim=3)
    store.fit_cohorts([[1, 0, 0], [0, 1, 0]], k=2)
    store.enrol("u1", theta0=[1, 0, 0])
    from pm_ar.schemas.telemetry import EvidenceBatch
    good = EvidenceBatch(user_id="u1", session_ids=["s1"], hypothesis_scores={},
                         parcels=[], turn_count=30, alpha=1.0, ts=1000.0)
    store.ingest(good, [0, 1, 0], now=1000.0)
    tau_after_good = store.profiles["u1"].tau_u
    bad = EvidenceBatch(user_id="u1", session_ids=["s2"], hypothesis_scores={},
                        parcels=[], turn_count=30, alpha=1.0,
                        abandonment_rate=0.6, ts=1001.0)
    store.ingest(bad, [0, 1, 0], now=1001.0)
    assert store.profiles["u1"].tau_u < tau_after_good + 1.0  # halved, not grown


# -- ledger ------------------------------------------------------------------------

def test_ledger_diff_and_rollback_exact():
    result = check_rollback(_specs())
    assert result["passed"]


def test_ledger_export_import_roundtrip():
    store = HierarchicalStore(dim=2)
    store.fit_cohorts([[1, 0], [0, 1]], k=2)
    p = store.enrol("u1", theta0=[1, 0])
    ledger = Ledger()
    ledger.commit(p, reason="enrol", ts=1000.0)
    blob = ledger.export_json()
    ledger2 = Ledger()
    ledger2.import_json(blob)
    assert ledger2.latest("u1").profile["trait_vector"] == p.trait_vector


# -- adaptation ----------------------------------------------------------------------

def test_mixture_head_shrinkage_and_stages():
    budget = DivergenceBudget(min_episodes_for_high_rank=3)
    head = MixtureHead(num_bases=4, prior_concentration=8.0, budget=budget)
    m0 = head.cold_start("u1")
    assert m0.stage == 0 and m0.concentration == 0.0
    m = head.update("u1", [1, 0, 0, 0], weight=1.0)
    assert m.stage == 1
    assert m.mixing_weights[0] > 0.25  # moved toward basis 0
    assert m.mixing_weights[0] < 0.5   # but shrunk by the prior
    head.update("u1", [1, 0, 0, 0], weight=1.0)
    m2 = head.update("u1", [1, 0, 0, 0], weight=1.0)
    assert m2.residual_rank == 1 and m2.stage == 2


def test_basis_bank_synthesis_and_residual_gate():
    bank = BasisBank(StubBackend(num_bases=3, dim=8, seed=1))
    head = MixtureHead(num_bases=3)
    m0 = head.cold_start("u1")
    assert np.allclose(bank.synthesise(m0), 0.0)  # stage 0 => no adapter
    m1 = head.update("u1", [1, 0, 0], weight=2.0)
    delta = bank.synthesise(m1)
    assert np.linalg.norm(delta) > 0
    with pytest.raises(PermissionError):
        bank.synthesise(m1, residual=np.ones(8))
    assert 0.0 <= bank.orthogonality_penalty() <= 1.0


def test_router_ood_clamp_and_budget():
    router = ParcelRouter(["a", "b", "c"], entropy_threshold=0.9)
    router.set_shift("u1", "b", 5.0)  # over budget -> clamped
    assert abs(router.boundaries("u1")[1].shift) <= 0.35
    # Near-uniform logits => high entropy => OOD, shifts ignored.
    parcel, probs, ood, ent = router.route("u1", [0.0, 0.0, 0.0])
    assert ood
    # Confident logits on a seen parcel => personalised routing.
    router.route("u1", [3.0, 0.0, 0.0], declared_parcel="a")
    parcel, probs, ood, ent = router.route("u1", [2.0, 0.1, 0.0],
                                           declared_parcel="a")
    assert not ood
    assert parcel == "a"


# -- runtime ---------------------------------------------------------------------------

def _engine():
    backend = StubBackend(num_bases=3, dim=3, seed=2)
    head = MixtureHead(num_bases=3)
    router = ParcelRouter(["a", "b", "c"])
    return Engine(backend, head, router)


def test_engine_single_pass_and_gate_veto():
    eng = _engine()
    eng.head.update("u1", [1, 0, 0], weight=3.0)
    out, plan = eng.execute("u1", [1.0, 0.0, 0.0])
    assert out.shape == (3,)
    assert plan.mode in ("single", "bma")
    # Irreversible action the base disagrees with => escalate, not allow.
    out2, plan2 = eng.execute("u1", [1.0, 0.0, 0.0], action="delete_all",
                              base_action="keep")
    assert plan2.gate_verdict == "escalate"


def test_consensus_gate_invariant_veto():
    gate = ConsensusGate(invariants=[
        lambda a, c: (c.get("workers", 0) >= 6, "worker floor violated")])
    d = gate.check("all_in_attack", context={"irreversible": True, "workers": 3})
    assert d.verdict == "veto"
    d2 = gate.check("all_in_attack", context={"irreversible": True, "workers": 8})
    assert d2.verdict == "allow"
    d3 = gate.check("gather", context={"workers": 0})
    assert d3.verdict == "allow"  # low-risk passes


def test_divergence_guard_clamp_and_quarantine():
    bank = BasisBank(StubBackend(num_bases=3, dim=16, seed=3, scale=0.5))
    head = MixtureHead(num_bases=3, prior_concentration=1.0)
    router = ParcelRouter(["a", "b", "c"])
    guard = DivergenceGuard(bank, head, router)
    m = head.cold_start("u1")
    for _ in range(30):
        m = head.update("u1", [1, 0, 0], weight=5.0)
    report = guard.check(m)
    assert not report.ok  # KL blew the budget
    clamped = guard.clamp(m)
    assert guard.check(clamped).ok
    q = check_quarantine(guard)
    assert q["passed"]


# -- eval gates ---------------------------------------------------------------------------

def test_statepacket_isolation():
    result = check_statepacket_isolation(_specs())
    assert result["passed"], result


def test_identifiability_beats_chance():
    rng = np.random.default_rng(0)
    feats, labels = [], []
    for u in range(4):
        centre = np.zeros(6)
        centre[u] = 3.0
        for _ in range(6):
            feats.append(centre + rng.normal(0, 0.3, 6))
            labels.append(f"user-{u}")
    r = attribution_accuracy(feats, labels)
    assert r["accuracy"] > 0.9
    assert r["accuracy"] > r["chance"]


def test_utility_report_reduction():
    base = [tr(i, overridden=(i % 2 == 0)) for i in range(20)]
    adapted = [tr(i, overridden=(i % 10 == 0)) for i in range(20)]
    rep = utility_report(adapted, base)
    assert rep["delta"]["override_reduction_rel"] > 0.5
