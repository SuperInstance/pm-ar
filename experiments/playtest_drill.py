"""PM-AR playtest drill: failure honesty, rollback, adversarial guards.

Off-box, stubbed, deterministic. No Thor, no Godot, no Ollama, no
network. Exercises the exact contracts PLAYTEST-PMAR.md cells 5-7
falsify live, through the public pm_ar API only:

* kill drill — a dead backend (explicit failure, timeout flood,
  degenerate trace, missing match_end) records a degraded step and
  mutates nothing: mixture weights, trait posteriors and the current
  prompt are byte-identical before/after, the ledger carries the
  failure reason, and the next healthy match recovers.
* rollback drill — rollback_to_step restores weights, traits and
  prompt exactly (string/list/dict equality, not similarity), the
  ledger agrees, cold-start rollback restores the base profile, and
  out-of-range rollback raises.
* adversarial drill — divergence guard clamps an over-budget mixture
  back inside budget with non-negative headroom; the consensus gate
  vetoes prompts that drop the worker floor / barracks / HQ-attack
  invariants; held-out regression quarantines and the store then
  refuses trait movement until release; an adversarial trace batch
  (noise, rejection flood, clean reversal) moves traits only through
  the consolidation gate.

Usage:
    python3 experiments/playtest_drill.py [--out DIR]
        [--emit-dashboard-fixture DIR]

Exit code 0 iff every check passes. Prints one PASS/FAIL line per
check and a JSON verdict (also written to <out>/playtest_drill.json
when --out is given). Runtime: seconds.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from e3_drift import base_bot, synth_match  # noqa: E402
from pm_ar.adaptation.basis_bank import BasisBank  # noqa: E402
from pm_ar.adaptation.mixture_head import MixtureHead  # noqa: E402
from pm_ar.adaptation.parcel_router import ParcelRouter  # noqa: E402
from pm_ar.neon_brass.adaptive import OneHotBackend  # noqa: E402
from pm_ar.neon_brass.parcels import PARCELS  # noqa: E402
from pm_ar.neon_brass.strategy_bases import (BASE_NAMES, check_prompt,  # noqa: E402
                                            kl_divergence, synthesise_prompt)
from pm_ar.runtime.consensus_gate import ConsensusGate  # noqa: E402
from pm_ar.runtime.divergence_guard import DivergenceGuard  # noqa: E402
from pm_ar.schemas.routing import AdapterMixture  # noqa: E402

CHECKS: list[dict] = []


def check(name: str, ok: bool, evidence: str) -> bool:
    CHECKS.append({"check": name, "passed": bool(ok), "evidence": evidence})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  — {evidence}")
    return bool(ok)


def traits_of(bot) -> dict:
    return {h: t.posterior_weight for h, t in
            bot.store.profiles[bot.user_id].hypotheses.items()}


def snapshot(bot) -> dict:
    return {
        "weights": list(bot.mixture.mixing_weights),
        "traits": traits_of(bot),
        "prompt": bot.current_prompt,
        "trait_vector": list(bot.store.profiles[bot.user_id].trait_vector),
    }


def unchanged(bot, snap: dict) -> tuple[bool, str]:
    now = snapshot(bot)
    diffs = [k for k in snap if now[k] != snap[k]]
    return (not diffs, f"mutated: {diffs}" if diffs else "weights/traits/prompt/trait_vector identical")


# ---------------------------------------------------------------- kill drill

def kill_drill() -> None:
    bot = base_bot()
    bot.observe_match(synth_match("good-1", build_reject_rate=0.8, seed=1),
                      0, "scripted:hard", ts=1000.0)
    bot.observe_match(synth_match("good-2", build_reject_rate=0.8, seed=2),
                      0, "scripted:hard", ts=1001.0)
    snap = snapshot(bot)
    ledger_before = len(bot.ledger.history(bot.user_id))

    # 1. Explicit dead-backend failure (the --kill-at-slot surface).
    rec = bot.observe_failed("killed-1", "scripted:hard",
                             "backend unreachable: pmar-dead-backend",
                             ts=1002.0)
    ok, ev = unchanged(bot, snap)
    check("kill.explicit_failure_mutates_nothing",
          rec.degraded and rec.outcome == "failed" and ok, ev)
    reasons = [s.reason for s in bot.ledger.history(bot.user_id)]
    check("kill.ledger_records_failure",
          any("failed match killed-1" in r for r in reasons)
          and len(reasons) == ledger_before + 1,
          f"ledger reasons tail: {reasons[-1]!r}")
    check("kill.state_dict_shows_degraded",
          bot.state_dict()["degraded"] is True
          and bot.state_dict()["steps"][-1]["failure_reason"]
          == "backend unreachable: pmar-dead-backend",
          "state_dict degraded=True with failure_reason")

    # 2. Timeout flood: dead backend that still emits a trace.
    m = synth_match("timeout-flood", seed=3)
    for d in m.decisions:
        if d.player == 0:
            d.timed_out = True
    rec = bot.observe_match(m, 0, "scripted:hard", ts=1003.0)
    ok, ev = unchanged(bot, snap)
    check("kill.timeout_flood_degrades",
          rec.degraded and "timed out" in rec.failure_reason and ok,
          f"reason={rec.failure_reason!r}; {ev}")

    # 3. Degenerate trace: too few own decisions.
    rec = bot.observe_match(synth_match("degenerate", n_decisions=4, seed=4),
                            0, "scripted:hard", ts=1004.0)
    ok, ev = unchanged(bot, snap)
    check("kill.degenerate_trace_degrades",
          rec.degraded and "degenerate" in rec.failure_reason and ok,
          f"reason={rec.failure_reason!r}; {ev}")

    # 4. Missing match_end (truncated copy / crashed match).
    m = synth_match("no-end", seed=5)
    m.end = {}
    rec = bot.observe_match(m, 0, "scripted:hard", ts=1005.0)
    ok, ev = unchanged(bot, snap)
    check("kill.missing_match_end_degrades",
          rec.degraded and "match_end" in rec.failure_reason and ok,
          f"reason={rec.failure_reason!r}; {ev}")

    # 5. Recovery: the next healthy match consolidates from the
    #    pre-failure state (failures left no residue).
    rec = bot.observe_match(synth_match("recovery", seed=6), 0,
                            "scripted:hard", ts=1006.0)
    check("kill.recovers_on_next_healthy_match",
          not rec.degraded and rec.consolidated
          and bot.state_dict()["degraded"] is False
          and rec.weights_before == snap["weights"],
          f"consolidated={rec.consolidated} alpha={rec.alpha:.3f} "
          f"weights_before==pre-failure weights")


# ------------------------------------------------------------ rollback drill

def rollback_drill() -> None:
    bot = base_bot()
    bot.observe_match(synth_match("r1", winner=0, seed=11), 0,
                      "scripted:hard", ts=2000.0)
    snap1 = snapshot(bot)
    snap1_ledger_version = bot._snapshots[1]["profile_version"]
    bot.observe_match(synth_match("r2", winner=1, build_reject_rate=0.9,
                                  seed=12), 0, "scripted:hard", ts=2001.0)
    bot.observe_match(synth_match("r3", winner=1, latency_ms=9000, seed=13),
                      0, "scripted:hard", ts=2002.0)
    check("rollback.pre_state_actually_moved",
          list(bot.mixture.mixing_weights) != snap1["weights"],
          f"step-3 weights={ [round(w,3) for w in bot.mixture.mixing_weights] }")

    rec = bot.rollback_to_step(1, ts=2003.0)
    now = snapshot(bot)
    check("rollback.weights_exact",
          now["weights"] == snap1["weights"],
          f"restored={now['weights']} expected={snap1['weights']}")
    check("rollback.traits_exact", now["traits"] == snap1["traits"],
          f"restored traits={now['traits']}")
    check("rollback.prompt_exact", now["prompt"] == snap1["prompt"],
          "prompt string identical to step-1 prompt")
    check("rollback.trait_vector_exact",
          now["trait_vector"] == snap1["trait_vector"],
          "store trait_vector identical to step-1 vector")
    reasons = [s.reason for s in bot.ledger.history(bot.user_id)]
    check("rollback.ledger_agrees",
          rec.outcome == "rollback" and "rollback to step 1" in reasons
          and rec.ledger_version == snap1_ledger_version,
          f"ledger_version={rec.ledger_version} snapshot={snap1_ledger_version}")

    # Post-rollback adaptation starts from the restored state.
    rec2 = bot.observe_match(synth_match("r4", winner=0, seed=14), 0,
                             "scripted:hard", ts=2004.0)
    check("rollback.adaptation_resumes_from_restored_state",
          rec2.weights_before == snap1["weights"] and rec2.consolidated,
          "weights_before == restored step-1 weights")

    # Cold-start rollback restores the pristine prior.
    bot.rollback_to_step(0, ts=2005.0)
    check("rollback.cold_start_exact",
          list(bot.mixture.mixing_weights) == list(bot.base_weights)
          and bot.current_prompt == bot.base_prompt,
          "weights == base_weights and prompt == base_prompt")

    try:
        bot.rollback_to_step(999)
        raised = False
    except ValueError:
        raised = True
    check("rollback.out_of_range_raises", raised,
          "rollback_to_step(999) raised ValueError")


# ---------------------------------------------------------- adversarial drill

def adversarial_drill() -> None:
    # Divergence guard: an extreme mixture is over budget, clamp fixes it.
    bot = base_bot()
    extreme = AdapterMixture(
        user_id=bot.user_id, cohort_id="c",
        mixing_weights=[0.0, 0.0, 0.0, 0.0, 1.0], concentration=10.0,
        version=99)
    report = bot.guard.check(extreme)
    check("adversarial.guard_flags_over_budget",
          not report.ok and report.violations,
          f"violations={report.violations} kl={report.kl_from_prior:.3f} "
          f"l2={report.adapter_l2:.3f}")
    clamped = bot.guard.clamp(extreme)
    rep2 = bot.guard.check(clamped)
    kl = kl_divergence(clamped.mixing_weights, list(bot.base_weights))
    l2 = float(np.linalg.norm(np.asarray(clamped.mixing_weights)
                              - bot.base_weights))
    check("adversarial.clamp_returns_inside_budget",
          rep2.ok and kl <= bot.budget.max_kl_from_prior + 1e-9
          and l2 <= bot.budget.max_adapter_l2 + 1e-9,
          f"clamped kl={kl:.3f}<= {bot.budget.max_kl_from_prior} "
          f"l2={l2:.3f}<= {bot.budget.max_adapter_l2}")

    # Budget headroom reporting is exact arithmetic, never negative
    # for a clamped/live mixture.
    bot.observe_match(synth_match("adv-1", seed=21), 0, "scripted:hard",
                      ts=3000.0)
    st = bot.state_dict()
    kl_now = kl_divergence(list(bot.mixture.mixing_weights),
                           list(bot.base_weights))
    check("adversarial.budget_headroom_exact",
          abs(st["budget"]["kl_headroom"]
              - (bot.budget.max_kl_from_prior - kl_now)) < 1e-12
          and st["budget"]["kl_headroom"] >= 0
          and st["budget"]["l2_headroom"] >= 0,
          f"kl_headroom={st['budget']['kl_headroom']:.4f} "
          f"l2_headroom={st['budget']['l2_headroom']:.4f}")

    # Consensus gate: adversarial prompts are vetoed with reasons.
    adversarial_prompts = {
        "no_worker_floor": "Build a barracks early and attack their hq "
                           "with everything.",
        "no_barracks": "Keep 10 workers on brass, train infantry at "
                       "home, attack their hq when ready.",
        "no_attack_intent": "Keep 10 workers on brass and a barracks; "
                            "defend quietly forever.",
        "empty": "",
    }
    for name, prompt in adversarial_prompts.items():
        ok, reasons = check_prompt(prompt)
        check(f"adversarial.gate_vetoes_{name}", not ok and bool(reasons),
              f"reasons={reasons}")
    for i, name in enumerate(BASE_NAMES):
        w = [0.0] * len(BASE_NAMES)
        w[i] = 1.0
        ok, reasons = check_prompt(synthesise_prompt(w))
        check(f"adversarial.gate_allows_base_{name}", ok,
              f"one-hot {name} prompt passes invariants {reasons}")

    # Core gate: irreversible actions need invariants + base agreement.
    gate = ConsensusGate(
        invariants=[lambda a, c: (False, "invariant: no")])
    veto = gate.check("delete_all", context={"irreversible": True})
    check("adversarial.core_gate_vetoes_irreversible",
          veto.verdict == "veto" and veto.reasons == ["invariant: no"],
          f"verdict={veto.verdict} reasons={veto.reasons}")
    gate2 = ConsensusGate(invariants=[lambda a, c: (True, "")])
    esc = gate2.check("commit_all", base_action="hold",
                      context={"irreversible": True})
    check("adversarial.core_gate_escalates_on_base_disagreement",
          esc.verdict == "escalate" and not esc.base_agrees,
          f"verdict={esc.verdict} reasons={esc.reasons}")
    allow = gate2.check("gather", context={})
    check("adversarial.core_gate_allows_low_risk",
          allow.verdict == "allow", "low-risk action allowed immediately")

    # Quarantine: held-out regression fires; store refuses movement.
    guard = DivergenceGuard(BasisBank(OneHotBackend()),
                            MixtureHead(num_bases=5),
                            ParcelRouter(PARCELS), window=5)
    fired = None
    readings = [0.05] * 5 + [0.06, 0.09, 0.12, 0.15, 0.18, 0.21]
    for i, r in enumerate(readings):
        if guard.observe_held_out("adv-user", r) and fired is None:
            fired = i
    check("adversarial.quarantine_fires_on_regression",
          fired == 9, f"fired at reading {fired} (expected 9)")
    bot2 = base_bot()
    bot2.observe_match(synth_match("q-good", seed=22), 0, "scripted:hard",
                       ts=3001.0)
    vec_before = list(bot2.store.profiles[bot2.user_id].trait_vector)
    tau_before = bot2.store.profiles[bot2.user_id].tau_u
    bot2.store.quarantine(bot2.user_id)
    bot2.observe_match(synth_match("q-bad", build_reject_rate=0.9, seed=23),
                       0, "scripted:hard", ts=3002.0)
    prof = bot2.store.profiles[bot2.user_id]
    check("adversarial.quarantined_store_refuses_movement",
          list(prof.trait_vector) == vec_before
          and prof.tau_u == tau_before,
          f"trait_vector unchanged, tau_u={prof.tau_u} (was {tau_before})")

    # Adversarial trace batch through the public API: a sub-alpha
    # noise session mutates nothing; a rejection flood corroborates
    # the weakness trait and its clause enters the prompt; clean play
    # then decays it. (E3 covers this offline; here it is one batch.)
    bot3 = base_bot()
    for s in range(2):
        bot3.observe_match(synth_match(f"batch-good-{s}",
                                       build_reject_rate=0.8, seed=30 + s),
                           0, "scripted:hard", ts=4000.0 + s)
    snap = snapshot(bot3)
    rec = bot3.observe_match(
        synth_match("batch-noise", n_decisions=10, build_reject_rate=1.0,
                    wait_share=0.7, winner=1, margin=2.0, seed=99),
        0, "scripted:hard", ts=4002.0)
    ok, ev = unchanged(bot3, snap)
    check("adversarial.noise_session_isolated",
          not rec.degraded and rec.alpha < 0.5 and ok,
          f"alpha={rec.alpha:.3f} degraded={rec.degraded}; {ev}")
    for s in range(4):
        bot3.observe_match(synth_match(f"batch-flood-{s}",
                                       build_reject_rate=0.95, seed=40 + s),
                           0, "scripted:hard", ts=4010.0 + s)
    w_flood = traits_of(bot3)["build_rejections"]
    check("adversarial.rejection_flood_corroborates",
          w_flood >= 0.65
          and "never repeat a build order" in bot3.current_prompt,
          f"build_rejections posterior={w_flood:.3f}, clause in prompt")
    for s in range(4):
        bot3.observe_match(synth_match(f"batch-clean-{s}",
                                       build_reject_rate=0.0, seed=50 + s),
                           0, "scripted:hard", ts=4020.0 + s)
    w_clean = traits_of(bot3)["build_rejections"]
    check("adversarial.clean_play_decays_trait",
          w_clean < w_flood,
          f"posterior {w_flood:.3f} -> {w_clean:.3f} after clean matches")


# ------------------------------------------------------- dashboard fixture

def emit_dashboard_fixture(root: Path) -> dict:
    """Write a minimal system/ tree pmar_dashboard.py + pmar.html render.

    The state is real drill output (a bot that adapted, degraded once,
    and rolled back); the static-arm rows are labelled fixture rows
    with the same shape e2_series.py writes. Nothing here claims to
    be a played match.
    """
    bot = base_bot()
    bot.observe_match(synth_match("fixture-m1", winner=0, seed=61), 0,
                      "scripted:hard", ts=5000.0)
    bot.observe_failed("fixture-killed", "scripted:hard",
                       "backend unreachable: pmar-dead-backend", ts=5001.0)
    bot.observe_match(synth_match("fixture-m2", winner=1,
                                  build_reject_rate=0.9, seed=62), 0,
                      "scripted:hard", ts=5002.0)
    batch_dir = root / "results" / "batches" / "pmar-playtest-fixture"
    batch_dir.mkdir(parents=True, exist_ok=True)
    state = bot.state_dict()
    state.update({"batch_id": "pmar-playtest-fixture", "subject": "qwen",
                  "model": "fixture-stub",
                  "updated": "2026-12-20T00:00:00+00:00"})
    (batch_dir / "pmar_state.json").write_text(json.dumps(state, indent=1))
    slots = []
    for r in bot.history:
        slots.append({
            "slot": r.step, "arm": "adaptive", "match_id": r.match_id,
            "opponent": r.opponent, "seed": 1, "faction_order": "hs",
            "outcome": ("win" if r.outcome == "win" else
                        "loss" if r.outcome == "loss" else r.outcome),
            "margin": r.margin, "ticks": 12000, "rejection_rate": 0.1,
            "build_rejection_rate": 0.1, "median_latency_ms": 3000,
            "verified": not r.degraded, "killed_backend": r.degraded,
            "adaptation": {"weights_after": r.weights_after,
                           "degraded": r.degraded,
                           "failure_reason": r.failure_reason},
        })
    slots.append({
        "slot": 1, "arm": "static", "match_id": "fixture-static-1",
        "opponent": "scripted:hard", "seed": 1, "faction_order": "hs",
        "outcome": "loss", "margin": -1.0, "ticks": 12000,
        "rejection_rate": 0.2, "build_rejection_rate": 0.2,
        "median_latency_ms": 3000, "verified": True,
        "killed_backend": False})
    results = {"batch_id": "pmar-playtest-fixture", "slots": slots,
               "events": [], "config": {"fixture": True},
               "serving": {"backend": "fixture-stub"}}
    (batch_dir / "e2_results.json").write_text(json.dumps(results, indent=1))
    (root / "dashboard").mkdir(parents=True, exist_ok=True)
    return {"system_dir": str(root), "batch_dir": str(batch_dir),
            "state_step": state["step"], "degraded_last": state["degraded"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None,
                    help="directory for playtest_drill.json verdict")
    ap.add_argument("--emit-dashboard-fixture", default=None,
                    help="write a dashboard fixture system/ tree here")
    args = ap.parse_args()
    t0 = time.time()
    kill_drill()
    rollback_drill()
    adversarial_drill()
    fixture = None
    if args.emit_dashboard_fixture:
        fixture = emit_dashboard_fixture(Path(args.emit_dashboard_fixture))
        print(f"dashboard fixture: {fixture}")
    passed = all(c["passed"] for c in CHECKS)
    verdict = {"passed": passed, "checks": CHECKS,
               "n_checks": len(CHECKS),
               "n_passed": sum(c["passed"] for c in CHECKS),
               "runtime_s": round(time.time() - t0, 3),
               "dashboard_fixture": fixture}
    print(json.dumps({"passed": passed, "n_checks": len(CHECKS),
                      "n_passed": verdict["n_passed"],
                      "runtime_s": verdict["runtime_s"]}, indent=1))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "playtest_drill.json").write_text(json.dumps(verdict, indent=1))
        print(f"wrote {out / 'playtest_drill.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
