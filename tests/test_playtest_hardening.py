"""Playtest-hardening tests: failure honesty, rollback, PEFT wiring.

These assert the contracts the PM-AR playtest exercises live:
a dead backend degrades visibly without corrupting state, rollback
restores behaviour and ledger exactly, and the LoRA basis path is
real (safetensors in, ΔW out, bank maths identical).
"""
import numpy as np
import pytest

from pm_ar.adaptation.basis_bank import BasisBank
from pm_ar.adaptation.peft_backend import (FakePeftBackend, PeftBackend,
                                           adapter_stats, lora_delta,
                                           read_safetensors,
                                           write_safetensors)
from pm_ar.neon_brass.adaptive import AdaptiveBot
from pm_ar.neon_brass.strategy_bases import kl_divergence
from pm_ar.schemas.routing import AdapterMixture
from tests.test_neon_brass import _match

BASE_W = [0.7, 0.075, 0.075, 0.075, 0.075]


def _bot():
    return AdaptiveBot("pmar-test", BASE_W)


# -- failure honesty -----------------------------------------------------------


def test_observe_failed_mutates_nothing():
    bot = _bot()
    bot.observe_match(_match("m1"), 0, "scripted:hard", ts=1.0)
    w0 = list(bot.mixture.mixing_weights)
    p0 = bot.current_prompt
    t0 = {h: t.posterior_weight for h, t in
          bot.store.profiles["pmar-test"].hypotheses.items()}
    rec = bot.observe_failed("m2", "scripted:hard",
                             "backend unreachable", ts=2.0)
    assert rec.degraded and rec.outcome == "failed"
    assert list(bot.mixture.mixing_weights) == w0
    assert bot.current_prompt == p0
    t1 = {h: t.posterior_weight for h, t in
          bot.store.profiles["pmar-test"].hypotheses.items()}
    assert t1 == t0
    # The ledger records the failure explicitly.
    reasons = [s.reason for s in bot.ledger.history("pmar-test")]
    assert any("failed match m2" in r for r in reasons)
    assert bot.state_dict()["degraded"] is True


def test_degenerate_trace_routes_to_failed():
    bot = _bot()
    m = _match("m-short", ticks=200)  # 4 own decisions < 10
    rec = bot.observe_match(m, 0, "scripted:hard", ts=1.0)
    assert rec.degraded and "degenerate" in rec.failure_reason
    assert list(bot.mixture.mixing_weights) == list(bot.base_weights)

    m2 = _match("m-noend")
    m2.end = {}
    rec2 = bot.observe_match(m2, 0, "scripted:hard", ts=2.0)
    assert rec2.degraded and "match_end" in rec2.failure_reason


def test_timeout_dominated_trace_routes_to_failed():
    bot = _bot()
    m = _match("m-timeout")
    for d in m.decisions:
        if d.player == 0:
            d.timed_out = True
    rec = bot.observe_match(m, 0, "scripted:hard", ts=1.0)
    assert rec.degraded and "timed out" in rec.failure_reason


# -- rollback --------------------------------------------------------------------


def test_rollback_restores_weights_traits_and_prompt_exactly():
    bot = _bot()
    bot.observe_match(_match("m1", winner=0), 0, "scripted:hard", ts=1.0)
    snap_w = list(bot.mixture.mixing_weights)
    snap_p = bot.current_prompt
    snap_t = {h: t.posterior_weight for h, t in
              bot.store.profiles["pmar-test"].hypotheses.items()}
    bot.observe_match(_match("m2", winner=1, rejected_builds=True), 0,
                      "scripted:hard", ts=2.0)
    bot.observe_match(_match("m3", winner=1), 0, "scripted:hard", ts=3.0)
    rec = bot.rollback_to_step(1, ts=4.0)
    assert rec.outcome == "rollback"
    assert list(bot.mixture.mixing_weights) == pytest.approx(snap_w)
    assert bot.current_prompt == snap_p
    t = {h: x.posterior_weight for h, x in
         bot.store.profiles["pmar-test"].hypotheses.items()}
    assert t == snap_t
    # Ledger agrees: a rollback commit exists and the restored profile
    # version matches the step-1 snapshot's profile version.
    reasons = [s.reason for s in bot.ledger.history("pmar-test")]
    assert "rollback to step 1" in reasons
    assert rec.ledger_version == bot._snapshots[1]["profile_version"]


def test_rollback_to_cold_start():
    bot = _bot()
    bot.observe_match(_match("m1", winner=0), 0, "scripted:hard", ts=1.0)
    bot.rollback_to_step(0, ts=2.0)
    assert list(bot.mixture.mixing_weights) == pytest.approx(list(bot.base_weights))
    assert bot.current_prompt == bot.base_prompt


def test_rollback_out_of_range_raises():
    bot = _bot()
    with pytest.raises(ValueError):
        bot.rollback_to_step(5)


# -- dashboard state ---------------------------------------------------------------


def test_state_dict_numbers_match_live_state():
    bot = _bot()
    bot.observe_match(_match("m1", winner=0), 0, "scripted:hard", ts=1.0)
    st = bot.state_dict()
    assert sum(st["weights"].values()) == pytest.approx(1.0)
    kl = kl_divergence(list(bot.mixture.mixing_weights),
                       list(bot.base_weights))
    assert st["kl_from_prior"] == pytest.approx(kl)
    assert st["budget"]["kl_headroom"] == pytest.approx(
        bot.budget.max_kl_from_prior - kl)
    assert st["step"] == 1 and st["degraded"] is False
    assert st["steps"][0]["match_id"] == "m1"


# -- PEFT wiring -------------------------------------------------------------------


def test_safetensors_roundtrip_and_lora_delta(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 8)).astype(np.float32)
    b = rng.normal(size=(6, 4)).astype(np.float32)
    path = tmp_path / "adapter_model.safetensors"
    write_safetensors(path, {
        "base_model.model.layers.0.q_proj.lora_A.default.weight": a,
        "base_model.model.layers.0.q_proj.lora_B.default.weight": b,
    })
    tensors = read_safetensors(path)
    assert np.allclose(tensors["base_model.model.layers.0.q_proj.lora_A.default.weight"], a)
    deltas = lora_delta(tensors, alpha=64.0, r=32)
    expected = 2.0 * (b.astype(np.float64) @ a.astype(np.float64))
    assert np.allclose(deltas["base_model.model.layers.0.q_proj"], expected)


def test_fake_peft_backend_through_basis_bank():
    rng = np.random.default_rng(1)
    bases = []
    for _ in range(3):
        bases.append([(rng.normal(size=(2, 5)), rng.normal(size=(7, 2))),
                      (rng.normal(size=(2, 3)), rng.normal(size=(4, 2)))])
    backend = FakePeftBackend(bases, alpha=64.0, r=32)
    bank = BasisBank(backend)
    mixture = AdapterMixture(user_id="u", cohort_id="c",
                             mixing_weights=[0.5, 0.3, 0.2],
                             concentration=10.0, residual_rank=0, version=1)
    delta = bank.synthesise(mixture)
    manual = sum(w * backend.basis_tensor(i)
                 for i, w in enumerate([0.5, 0.3, 0.2]))
    assert np.allclose(delta, manual)
    health = bank.health()
    assert health["num_bases"] == 3.0
    assert 0.0 <= health["orthogonality_penalty"] <= 1.0
    name = backend.synthesise_adapter([0.5, 0.3, 0.2])
    assert name == "pmar-mixture" and backend.synthesised


def test_peft_backend_basis_from_safetensors(tmp_path):
    rng = np.random.default_rng(2)
    path = tmp_path / "adapter_model.safetensors"
    write_safetensors(path, {
        "base_model.model.m.q_proj.lora_A.default.weight":
            rng.normal(size=(4, 6)).astype(np.float32),
        "base_model.model.m.q_proj.lora_B.default.weight":
            rng.normal(size=(5, 4)).astype(np.float32),
    })
    cfg = {"lora_alpha": 64, "r": 32}
    backend = PeftBackend([(path, cfg)])
    assert backend.num_bases == 1
    vec = backend.basis_tensor(0)
    assert vec.shape == (30,)
    stats = adapter_stats(path, cfg)
    assert stats["modules"] == 1 and stats["delta_l2"] > 0
    with pytest.raises(NotImplementedError):
        backend.apply(np.zeros(4), np.zeros(4))


def test_gram_mixture_l2_matches_dense():
    rng = np.random.default_rng(3)
    bases = [[(rng.normal(size=(2, 5)), rng.normal(size=(7, 2)))]
             for _ in range(3)]
    backend = FakePeftBackend(bases, alpha=64.0, r=32)
    w = [0.5, 0.3, 0.2]
    w0 = [0.7, 0.2, 0.1]
    dense = np.linalg.norm(sum((wi - w0i) * backend.basis_tensor(i)
                               for i, (wi, w0i) in enumerate(zip(w, w0))))
    assert backend.mixture_l2(w, w0) == pytest.approx(dense)
    assert backend.mixture_l2(w, w) == pytest.approx(0.0)
    assert -1.0 <= backend.pairwise_cosine(0, 1) <= 1.0
