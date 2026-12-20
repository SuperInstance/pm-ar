"""E2 series runner (generalised): adaptive bot vs its static twin.

Subjects: qwen (drill-strong, slow) and llama (fast, shallow).
Iteration knobs (budget, prior concentration, consolidation scale,
credit scale) are CLI parameters so iteration 2 is a parameter
change, not a rewrite. Playtest hooks: --kill-at-slot simulates a
dead model backend for one adaptive slot (nonexistent Ollama model
-> failed/degenerate match -> degraded step, no state mutation);
--rollback-after-slot/--rollback-to-step exercises live rollback.

Pre-registered questions (per subject/iteration):
H1  adaptive late-series (second half) mean margin > static.
H2  adaptive command-rejection rate declines across the series.
H3  adaptive W-D-L >= static.

Design: slots = opponents x seeds x both faction orders, v2 @
12,000 ticks, arms interleaved. Every match replay-verified before
it counts. Waits for other league lanes to clear the box and checks
portal courtesy before each match. Writes pmar_state.json after
every adaptive step for the dashboard.

Run on the Thor:  python3 e2_series.py --subject qwen [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/caseydigennaro/neon-brass-thor")
SYSTEM = ROOT / "system"
NB = ROOT / "neon-brass"
GODOT = ROOT / "tools" / "godot"
OLLAMA = "http://127.0.0.1:11434"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pm_ar.neon_brass.adaptive import GAME_BUDGET, AdaptiveBot  # noqa: E402
from pm_ar.neon_brass.opponent import ArchetypeModel, match_samples  # noqa: E402
from pm_ar.neon_brass.trace_loader import load_batch, load_match  # noqa: E402
from pm_ar.schemas.profile import DivergenceBudget  # noqa: E402

SUBJECTS = {
    "qwen": {"model": "qwen3.5:9b",
             "base_weights": [0.7, 0.075, 0.075, 0.075, 0.075]},
    "llama": {"model": "llama3.2:3b",
              "base_weights": [0.075, 0.55, 0.25, 0.05, 0.075]},
}
GEMMA_STRATEGY = ("Play a balanced game. Keep 8 to 10 workers on brass, build a "
                  "barracks early and a factory when you can afford it. Train a "
                  "mix of infantry and tanks, keep them together, and attack "
                  "their hq when your army is clearly bigger. If attacked, pull "
                  "back to your base and fight there.")


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat()} {msg}", flush=True)


def llm_controller(model: str, profile: str, strategy: str) -> dict:
    return {"advisor": False, "advisor_pick": False, "backend": "ollama",
            "base_url": OLLAMA, "max_commands": 12, "max_think_ms": 20000,
            "mode": "strategy", "model": model, "plan": True,
            "profile": profile, "prompt": "rules", "strategy": strategy,
            "type": "llm", "think": False, "max_tokens": 384}


def opponent_controller(opp: str) -> dict:
    if opp.startswith("scripted:"):
        return {"type": "scripted", "level": opp.split(":", 1)[1]}
    return llm_controller("neon-brass-gemma", "gemma-sft-balanced", GEMMA_STRATEGY)


def build_config(match_id: str, model: str, strategy: str, profile: str,
                 opp: str, seed: int, faction_order: str, out: Path) -> dict:
    me = llm_controller(model, profile, strategy)
    op = opponent_controller(opp)
    if faction_order == "hs":
        players = [{"faction": "hackers", "controller": me},
                   {"faction": "suits", "controller": op}]
    else:
        players = [{"faction": "suits", "controller": me},
                   {"faction": "hackers", "controller": op}]
    return {"max_ticks": 12000, "time_mode": "fast", "speed": 1.0,
            "fixed_latency_ticks": 0, "headless": True, "ruleset": "v2",
            "seed": seed, "match_id": match_id, "players": players,
            "trace_path": str(out / f"{match_id}.jsonl"),
            "replay_path": str(out / "replays" / f"{match_id}.replay.json")}


def harness_hash() -> str:
    """Fingerprint of the match harness this series runs under.

    A mid-series harness change (e.g. the Gemma lane's think-key fix
    merging) breaks within-series A/B comparability, so the runner
    records the fingerprint at series start and stops for review if
    it changes."""
    import hashlib

    h = hashlib.sha256()
    files = [SYSTEM / "league.py"] + sorted((SYSTEM / "harness").glob("*.py"))
    for f in files:
        if f.exists():
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


# Active match/inference drivers on the shared box. Waiter shells
# (run-post-round2.sh, run_league_phase.py, round2-finisher.sh) are
# deliberately NOT matched: they wait for this series, so blocking
# on them would deadlock.
BUSY_PATTERN = (r"league\.py|round2\.py|harness/profiles\.py|"
                r"harness/scenarios\.py|tools/godot|census")
WAITER_MARKERS = ("run-post-round2", "run_league_phase",
                  "round2-finisher", "e2_series", "pmar",
                  "census_gapfill", "census_additions", "census_loop", "census-items")
# census_gapfill / census_additions (+ its census_loop driver) are guarded
# gap-harvesters: their probes yield to live LLM godot matches and their
# smokes need a sustained all-clear, so waiting on their mere existence
# deadlocks E2 (found live 2026-12-20 14:33Z after round2.done: census
# loop passes + 600s sleeps keep a census proc alive indefinitely).
# Their own godot smokes still match BUSY_PATTERN via tools/godot.
# census-items: gapfill's per-item eval.py probe children (cmdline carries
# census-items60 paths, no waiter marker); items chain ~15s apart under a
# per-item guard that yields once an E2 match is live, so they must not
# block E2 from starting (found live 2026-12-20 14:39Z).


def wait_for_box() -> None:
    while True:
        ps = subprocess.run(["pgrep", "-af", BUSY_PATTERN],
                            capture_output=True, text=True).stdout
        busy = [ln for ln in ps.splitlines()
                if not any(m in ln for m in WAITER_MARKERS)]
        if not busy:
            break
        log(f"other lane on the box ({len(busy)} procs); waiting 120s")
        time.sleep(120)
    while True:
        t0 = time.time()
        try:
            with urllib.request.urlopen("http://127.0.0.1:8100/", timeout=10) as r:
                r.read(64)
            dt = time.time() - t0
        except Exception:
            dt = 99.0
        if dt < 2.0:
            log(f"portal courtesy ok ({dt:.2f}s); proceeding")
            return
        log(f"portal slow ({dt:.2f}s); yielding 120s")
        time.sleep(120)


def warm_models(models) -> None:
    for tag in models:
        body = json.dumps({"model": tag, "prompt": "OK", "stream": False,
                           "keep_alive": "60m"}).encode()
        req = urllib.request.Request(f"{OLLAMA}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                r.read()
            log(f"warmed {tag}")
        except Exception as ex:  # noqa: BLE001
            log(f"WARM FAILED {tag}: {ex}")


def run_match(config: dict, out: Path) -> dict:
    cfg_path = out / "configs" / f"{config['match_id']}.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    (out / "replays").mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(config, indent=1))
    cmd = [str(GODOT), "--headless", "--path", str(NB / "game"),
           "-s", "res://runner/cli_main.gd", "--", f"--match={cfg_path}"]
    log(f"run {config['match_id']}")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        rc, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        rc, stdout, stderr = -1, "", "match subprocess timed out (3600s)"
    wall = time.time() - t0
    summary = {}
    try:
        summary = json.loads(stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        log(f"  no summary JSON (rc={rc}): {stdout[-300:]} {stderr[-300:]}")
    return {"wall_s": wall, "exit_code": rc, "summary": summary}


def verify_replay(replay_path: str, expected_hash: str) -> bool:
    if not expected_hash:
        return False
    cmd = [str(GODOT), "--headless", "--path", str(NB / "game"),
           "-s", "res://runner/cli_main.gd", "--", f"--verify-replay={replay_path}"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        res = json.loads(p.stdout.strip().splitlines()[-1])
        return bool(res.get("ok")) and res.get("got") == expected_hash
    except Exception as ex:  # noqa: BLE001
        log(f"  verify failed: {ex}")
        return False


def match_metrics(trace_path: str, player: int = 0) -> dict:
    m = load_match(trace_path)
    decs = m.player_decisions(player)
    cmds = sum(d.issued for d in decs)
    rej = sum(d.rejected for d in decs)
    build_cmds = build_rej = 0
    for d in decs:
        for c, r in zip(d.commands, d.results):
            if c.get("tool") == "build":
                build_cmds += 1
                if not r.get("ok", True):
                    build_rej += 1
    lat = sorted(d.latency_ms for d in decs)
    return {
        "outcome": m.outcome_for(player), "margin": m.margin_for(player),
        "winner": m.winner, "ticks": m.ticks,
        "end_reason": m.end.get("end_reason"),
        "commands": cmds, "rejected": rej,
        "rejection_rate": (rej / cmds) if cmds else 0.0,
        "build_rejection_rate": (build_rej / build_cmds) if build_cmds else 0.0,
        "median_latency_ms": lat[len(lat) // 2] if lat else 0,
        "decisions": len(decs),
        "final_hash_hex": m.end.get("final_hash_hex"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", choices=sorted(SUBJECTS), default="qwen")
    ap.add_argument("--batch-id", default=None)
    ap.add_argument("--opponents", default="scripted:hard,gemma-sft-balanced")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--budget-kl", type=float, default=GAME_BUDGET.max_kl_from_prior)
    ap.add_argument("--budget-l2", type=float, default=GAME_BUDGET.max_adapter_l2)
    ap.add_argument("--prior-concentration", type=float, default=8.0)
    ap.add_argument("--consolidation-scale", type=float, default=12.0)
    ap.add_argument("--credit-scale", type=float, default=2.0)
    ap.add_argument("--kill-at-slot", type=int, default=0,
                    help="playtest: adaptive slot N runs with a dead backend")
    ap.add_argument("--rollback-after-slot", type=int, default=0)
    ap.add_argument("--rollback-to-step", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-wait", action="store_true")
    args = ap.parse_args()

    subj = SUBJECTS[args.subject]
    batch_id = args.batch_id or f"pmar-ab-{args.subject}-20261219"
    out = SYSTEM / "results" / "batches" / batch_id
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "e2_results.json"
    state_path = out / "pmar_state.json"
    results: dict = {"batch_id": batch_id, "slots": [], "events": [],
                     "started": None, "config": vars(args),
                     "serving": {
                         "backend": "ollama",
                         "base_url": OLLAMA,
                         "subject_model": subj["model"],
                         "gemma_model": "neon-brass-gemma (q4_0 GGUF)",
                         "max_think_ms": 20000, "max_tokens": 384,
                         "serving_config_ref": "neon-brass-thor "
                         "system/results/serving-config.md — baseline "
                         "row (Ollama q4_0) adopted; recommendation "
                         "pending measurement at series start",
                     }}
    if results_path.exists():
        results = json.loads(results_path.read_text())
    # Serving fingerprint: harness + config recorded at series start;
    # a mid-series change stops the runner for review (comparability).
    results["serving"].setdefault("harness_sha256", harness_hash())
    done_ids = {s["match_id"] for s in results["slots"]}

    corpus = []
    for batch in ("league-20261219-a", "playtest-20261219", "league-20261219-b"):
        d = SYSTEM / "results" / "batches" / batch
        if d.exists():
            corpus.extend(load_batch(d))
    arch_model = ArchetypeModel.fit([(f, a) for f, a, _ in match_samples(corpus)])
    log(f"archetype model fit on {len(corpus)} matches")

    budget = DivergenceBudget(max_adapter_l2=args.budget_l2,
                              max_kl_from_prior=args.budget_kl,
                              max_parcel_shift=GAME_BUDGET.max_parcel_shift,
                              min_episodes_for_high_rank=50)
    bot = AdaptiveBot(f"pmar-{args.subject}-adaptive", subj["base_weights"],
                      archetype_model=arch_model, budget=budget,
                      prior_concentration=args.prior_concentration,
                      consolidation_scale=args.consolidation_scale,
                      credit_scale=args.credit_scale)
    static_prompt = bot.base_prompt
    log(f"subject={args.subject} model={subj['model']} batch={batch_id}")
    log(f"static twin prompt == adaptive start prompt: {static_prompt[:60]}...")

    def write_state() -> None:
        st = bot.state_dict()
        st["batch_id"] = batch_id
        st["subject"] = args.subject
        st["model"] = subj["model"]
        st["updated"] = datetime.now(timezone.utc).isoformat()
        state_path.write_text(json.dumps(st, indent=1))

    write_state()
    if not args.skip_wait and not args.dry_run:
        wait_for_box()
    if not args.dry_run:
        warm_models({subj["model"], "neon-brass-gemma"})
    results["started"] = results.get("started") or datetime.now(timezone.utc).isoformat()

    slots = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        for opp in args.opponents.split(","):
            for fo in ("hs", "sh"):
                slots.append({"seed": seed, "opponent": opp, "faction_order": fo})

    for slot_idx, slot in enumerate(slots, start=1):
        for arm in ("adaptive", "static"):
            mid = (f"pmar-{arm}_vs_{slot['opponent'].replace(':', '-')}"
                   f"__{slot['faction_order']}__s{slot['seed']}")
            if mid in done_ids:
                log(f"skip done {mid}")
                if arm == "adaptive":
                    trace = out / f"{mid}.jsonl"
                    if trace.exists():
                        bot.observe_match(load_match(trace), 0,
                                          slot["opponent"], ts=float(slot_idx))
                    else:
                        bot.observe_failed(mid, slot["opponent"],
                                           "trace missing on resume",
                                           ts=float(slot_idx))
                    write_state()
                continue
            strategy = bot.current_prompt if arm == "adaptive" else static_prompt
            profile = f"pmar-{args.subject}-{arm}"
            model = subj["model"]
            killed = (arm == "adaptive" and args.kill_at_slot == slot_idx)
            if killed:
                model = "pmar-dead-backend"
                log(f"PLAYTEST KILL: slot {slot_idx} adaptive runs with "
                    f"dead backend model {model!r}")
            config = build_config(mid, model, strategy, profile,
                                  slot["opponent"], slot["seed"],
                                  slot["faction_order"], out)
            if args.dry_run:
                log(f"DRY {mid} strategy={strategy[:80]}...")
                continue
            if harness_hash() != results["serving"]["harness_sha256"]:
                log("HARNESS-CHANGED mid-series; stopping for review "
                    "(series is resumable; comparability decision needed)")
                results["events"].append(
                    {"event": "harness_changed", "slot": slot_idx,
                     "at": datetime.now(timezone.utc).isoformat(),
                     "new_sha256": harness_hash()})
                results_path.write_text(json.dumps(results, indent=2))
                return 3
            wait_for_box()
            run = run_match(config, out)
            trace_path = Path(config["trace_path"])
            entry = {"slot": slot_idx, "arm": arm, "match_id": mid, **slot,
                     "wall_s": run["wall_s"], "exit_code": run["exit_code"],
                     "killed_backend": killed}
            if trace_path.exists() and trace_path.stat().st_size > 0:
                metrics = match_metrics(str(trace_path), player=0)
                verified = verify_replay(config["replay_path"],
                                         metrics["final_hash_hex"] or "")
                entry.update(metrics)
                entry["verified"] = verified
                if arm == "adaptive":
                    rec = bot.observe_match(load_match(trace_path), 0,
                                            slot["opponent"],
                                            ts=float(slot_idx))
                    entry["adaptation"] = {
                        "weights_before": rec.weights_before,
                        "weights_after": rec.weights_after,
                        "kl_from_prior": rec.kl_from_prior,
                        "prompt_distance_from_base": rec.prompt_distance_from_base,
                        "alpha": rec.alpha, "consolidated": rec.consolidated,
                        "guard_violations": rec.guard_violations,
                        "gate_veto": rec.gate_veto, "traits": rec.traits,
                        "opponent_posterior": rec.opponent_posterior,
                        "degraded": rec.degraded,
                        "failure_reason": rec.failure_reason,
                        "ledger_version": rec.ledger_version,
                        "prompt_next": bot.current_prompt,
                    }
                    write_state()
            else:
                entry.update({"outcome": "failed", "margin": 0.0,
                              "verified": False, "decisions": 0,
                              "rejection_rate": 0.0, "median_latency_ms": 0})
                if arm == "adaptive":
                    rec = bot.observe_failed(
                        mid, slot["opponent"],
                        f"no trace produced (exit {run['exit_code']})",
                        ts=float(slot_idx))
                    entry["adaptation"] = {
                        "degraded": True,
                        "failure_reason": rec.failure_reason,
                        "weights_after": rec.weights_after,
                        "ledger_version": rec.ledger_version,
                        "prompt_next": bot.current_prompt,
                    }
                    write_state()
            results["slots"].append(entry)
            results_path.write_text(json.dumps(results, indent=1))
            log(f"done {mid}: {entry['outcome']} margin={entry['margin']:.2f} "
                f"rej={entry.get('rejection_rate', 0):.3f} "
                f"verified={entry['verified']}")
        if args.rollback_after_slot == slot_idx:
            rec = bot.rollback_to_step(args.rollback_to_step,
                                       ts=float(slot_idx) + 0.5)
            results["events"].append(
                {"type": "rollback", "after_slot": slot_idx,
                 "to_step": args.rollback_to_step,
                 "weights_after": rec.weights_after,
                 "prompt_next": bot.current_prompt})
            results_path.write_text(json.dumps(results, indent=1))
            write_state()
            log(f"PLAYTEST ROLLBACK after slot {slot_idx} -> step "
                f"{args.rollback_to_step}; prompt now: "
                f"{bot.current_prompt[:80]}...")
    write_state()
    log("E2 series complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
