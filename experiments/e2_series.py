"""E2: live A/B series — PM-AR adaptive qwen35 vs its static twin.

Pre-registered falsifiable questions:

H1  Adaptation helps late: the adaptive arm's mean returns margin
    over matches 7–12 exceeds the static arm's over the same slots.
H2  The trait-clause pathway works: the adaptive arm's command
    rejection rate declines across the series.
H3  Headline: adaptive W-D-L is at least the static twin's.

Design: 12 slots (opponents scripted:hard / gemma-sft-balanced ×
seeds 1–3 × both faction orders), v2 @ 12,000 ticks. Arms interleave
(A_k, S_k share opponent/seed/faction) to control for box drift; the
adaptive arm's state updates after each of its matches. Every match
is replay-verified before it counts. The runner waits for the
round-2 league to clear the box, checks portal courtesy before each
match, and runs one match at a time.

Run on the Thor:  python3 e2_series.py [--dry-run]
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
BATCH_ID = "pmar-ab-20261219"
OUT = SYSTEM / "results" / "batches" / BATCH_ID
OLLAMA = "http://127.0.0.1:11434"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pm_ar.neon_brass.adaptive import AdaptiveBot  # noqa: E402
from pm_ar.neon_brass.opponent import ArchetypeModel, match_samples  # noqa: E402
from pm_ar.neon_brass.trace_loader import load_batch, load_match  # noqa: E402

QWEN_BASE_WEIGHTS = [0.7, 0.075, 0.075, 0.075, 0.075]  # rusher-dominant prior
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
    if opp == "scripted:hard":
        return {"type": "scripted", "level": "hard"}
    return llm_controller("neon-brass-gemma", "gemma-sft-balanced", GEMMA_STRATEGY)


def build_config(match_id: str, strategy: str, profile: str, opp: str,
                 seed: int, faction_order: str) -> dict:
    me = llm_controller("qwen3.5:9b", profile, strategy)
    op = opponent_controller(opp)
    if faction_order == "hs":
        players = [{"faction": "hackers", "controller": me},
                   {"faction": "suits", "controller": op}]
    else:  # "sh": our bot stays player 0, playing suits
        players = [{"faction": "suits", "controller": me},
                   {"faction": "hackers", "controller": op}]
    return {"max_ticks": 12000, "time_mode": "fast", "speed": 1.0,
            "fixed_latency_ticks": 0, "headless": True, "ruleset": "v2",
            "seed": seed, "match_id": match_id, "players": players,
            "trace_path": str(OUT / f"{match_id}.jsonl"),
            "replay_path": str(OUT / "replays" / f"{match_id}.replay.json")}


def wait_for_box() -> None:
    """Wait until round-2 league processes clear; portal courtesy check."""
    while True:
        ps = subprocess.run(["pgrep", "-af", "league.py|round2.py"],
                            capture_output=True, text=True).stdout
        busy = [ln for ln in ps.splitlines() if "pmar" not in ln]
        if not busy:
            break
        log(f"round-2 still on the box ({len(busy)} procs); waiting 120s")
        time.sleep(120)
    # Portal courtesy: Casey's interactive use outranks us.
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


def warm_models() -> None:
    for tag in ("qwen3.5:9b", "neon-brass-gemma"):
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


def run_match(config: dict) -> dict:
    cfg_path = OUT / "configs" / f"{config['match_id']}.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "replays").mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(config, indent=1))
    cmd = [str(GODOT), "--headless", "--path", str(NB / "game"),
           "-s", "res://runner/cli_main.gd", "--", f"--match={cfg_path}"]
    log(f"run {config['match_id']}")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    wall = time.time() - t0
    summary = {}
    try:
        summary = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        log(f"  no summary JSON (rc={p.returncode}): {p.stdout[-300:]} {p.stderr[-300:]}")
    return {"wall_s": wall, "exit_code": p.returncode, "summary": summary}


def verify_replay(replay_path: str, expected_hash: str) -> bool:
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


def schedule() -> list[dict]:
    slots = []
    for seed in (1, 2, 3):
        for opp in ("scripted:hard", "gemma-sft-balanced"):
            for fo in ("hs", "sh"):
                slots.append({"seed": seed, "opponent": opp, "faction_order": fo})
    return slots


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-wait", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "e2_results.json"
    results: dict = {"batch_id": BATCH_ID, "slots": [], "started": None}
    if results_path.exists():
        results = json.loads(results_path.read_text())
    done_ids = {s["match_id"] for s in results["slots"]}

    # Archetype model from the existing corpus (opponent posterior).
    corpus = []
    for batch in ("league-20261219-a", "playtest-20261219", "league-20261219-b"):
        d = SYSTEM / "results" / "batches" / batch
        if d.exists():
            corpus.extend(load_batch(d))
    arch_model = ArchetypeModel.fit([(f, a) for f, a, _ in match_samples(corpus)])
    log(f"archetype model fit on {len(corpus)} matches")

    bot = AdaptiveBot("pmar-qwen-adaptive", QWEN_BASE_WEIGHTS,
                      archetype_model=arch_model)
    static_prompt = bot.base_prompt
    log(f"static twin prompt == adaptive start prompt: {static_prompt[:60]}...")

    if not args.skip_wait and not args.dry_run:
        wait_for_box()
    if not args.dry_run:
        warm_models()
    results["started"] = datetime.now(timezone.utc).isoformat()

    for slot_idx, slot in enumerate(schedule(), start=1):
        for arm in ("adaptive", "static"):
            mid = (f"pmar-{arm}_vs_{slot['opponent'].replace(':', '-')}"
                   f"__{slot['faction_order']}__s{slot['seed']}")
            if mid in done_ids:
                log(f"skip done {mid}")
                if arm == "adaptive":
                    # Rebuild adaptation state from the recorded trace.
                    bot.observe_match(load_match(OUT / f"{mid}.jsonl"), 0,
                                      slot["opponent"], ts=float(slot_idx))
                continue
            strategy = bot.current_prompt if arm == "adaptive" else static_prompt
            profile = "pmar-qwen-adaptive" if arm == "adaptive" else "pmar-qwen-static"
            config = build_config(mid, strategy, profile, slot["opponent"],
                                  slot["seed"], slot["faction_order"])
            if args.dry_run:
                log(f"DRY {mid} strategy={strategy[:80]}...")
                continue
            wait_for_box()
            run = run_match(config)
            trace_path = config["trace_path"]
            metrics = match_metrics(trace_path, player=0)
            verified = verify_replay(config["replay_path"],
                                     metrics["final_hash_hex"] or "")
            entry = {"slot": slot_idx, "arm": arm, "match_id": mid,
                     **slot, **metrics, "verified": verified,
                     "wall_s": run["wall_s"]}
            if arm == "adaptive":
                rec = bot.observe_match(load_match(trace_path), 0,
                                        slot["opponent"], ts=float(slot_idx))
                entry["adaptation"] = {
                    "weights_before": rec.weights_before,
                    "weights_after": rec.weights_after,
                    "kl_from_prior": rec.kl_from_prior,
                    "prompt_distance_from_base": rec.prompt_distance_from_base,
                    "alpha": rec.alpha, "consolidated": rec.consolidated,
                    "guard_violations": rec.guard_violations,
                    "gate_veto": rec.gate_veto, "traits": rec.traits,
                    "opponent_posterior": rec.opponent_posterior,
                    "prompt_next": bot.current_prompt,
                }
            results["slots"].append(entry)
            results_path.write_text(json.dumps(results, indent=1))
            log(f"done {mid}: {metrics['outcome']} margin={metrics['margin']:.2f} "
                f"rej={metrics['rejection_rate']:.3f} verified={verified}")
    log("E2 series complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
