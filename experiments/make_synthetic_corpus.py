"""Generate a small synthetic Neon Brass trace corpus for E1 smoke runs.

The real E1 corpus (league-20261219-a + playtest-20261219, 32 matches,
~511 MB of JSONL) is not in this repo: data/ is gitignored and the
traces live with the league batches on the Thor. A stranger with only
this repo therefore cannot reproduce the headline E1 numbers — and
should not be handed a traceback for it.

This generator writes a deterministic synthetic corpus in the exact
on-disk format pm_ar.neon_brass.trace_loader.load_corpus reads
(<root>/<batch>/*.jsonl, match_start / decision / match_end lines),
with four archetype-shaped player streams (rusher / turtle / balanced
/ scripted) whose opening features differ the way the real seats'
do. E1 runs end-to-end on it; the numbers are a smoke test of the
pipeline, NOT a reproduction of the headline results, and every
output must be labelled synthetic.

Usage:
    python3 experiments/make_synthetic_corpus.py [out_dir]
    python3 experiments/e1_offline.py data/traces-synthetic

Default out_dir: data/traces-synthetic (gitignored, like data/).
Deterministic: fixed seeds, no wall-clock fields; re-running
overwrites byte-identical files (sha256 manifest printed).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Archetype stream shapes: (barracks_tick, workers@2000, army@2000,
# closest@2000, latency_ms, build_reject_rate, thinking_len)
SHAPES = {
    "rusher":   dict(barracks=300, workers=7, army=9, closest=18.0,
                     latency=5200, reject=0.10, think="rush plan " * 6),
    "turtle":   dict(barracks=1500, workers=13, army=2, closest=80.0,
                     latency=700, reject=0.05, think="hold " * 2),
    "balanced": dict(barracks=800, workers=10, army=5, closest=45.0,
                     latency=3400, reject=0.15, think="balanced plan " * 4),
    "scripted": dict(barracks=600, workers=9, army=6, closest=55.0,
                     latency=10, reject=0.0, think=""),
}
CONTROLLERS = {
    "rusher": {"type": "llm", "profile": "qwen35-rusher"},
    "turtle": {"type": "llm", "profile": "llama32-turtle"},
    "balanced": {"type": "llm", "profile": "nemotron30-balanced"},
    "scripted": {"type": "scripted", "level": "hard"},
}
# 8 matches: every archetype appears 4 times (16 player-samples).
PAIRINGS = [("rusher", "turtle"), ("rusher", "balanced"),
            ("turtle", "scripted"), ("balanced", "scripted")]
N_DECISIONS = 120  # per player, ticks 0..5950 step 50


def _obs(tick: int, shape: dict, frac: float) -> dict:
    workers = max(4, round(4 + (shape["workers"] - 4) * min(1.0, frac * 1.6)))
    infantry = round(shape["army"] * min(1.0, max(0.0, frac - 0.15) * 1.4))
    barracks = 1 if tick >= shape["barracks"] else 0
    factories = 1 if tick >= shape["barracks"] + 1500 else 0
    closest = max(shape["closest"], 90.0 - frac * 80.0)
    units = [{"id": i, "type": "worker", "x": 10.0, "y": 10.0}
             for i in range(workers)]
    units += [{"id": 100 + i, "type": "infantry", "x": 10.0, "y": 10.0}
              for i in range(infantry)]
    if units:
        units[0]["x"] = 56.0 - closest
        units[0]["y"] = 56.0
    buildings = [{"type": "barracks"}] * barracks + \
        [{"type": "factory"}] * factories
    enemies = 2 if (frac > 0.55 and shape["closest"] < 40) else 0
    return {
        "tick": tick,
        "resources": {"brass": 500 + int(frac * 900),
                      "pop": workers + infantry},
        "own": {"hq": {"hp": 2200}, "units": units, "buildings": buildings},
        "summary": {"own_army_supply": infantry, "threats_near_hq": 0,
                    "idle_workers": []},
        "visible_enemies": [{}] * enemies,
        "known_enemy_buildings": [],
        "map": {"enemy_start": [56, 56]},
        "events": [],
    }


def _player_decisions(player: int, arch: str, seed: int) -> list[dict]:
    shape = SHAPES[arch]
    rng = np.random.default_rng(seed * 100 + player)
    out = []
    for i in range(N_DECISIONS):
        tick = i * 50
        frac = i / N_DECISIONS
        cmds, results = [{"tool": "gather", "units": [1]}], [{"ok": True}]
        if tick == shape["barracks"] or tick == shape["barracks"] + 1500:
            cmds.append({"tool": "build", "building": "barracks"})
            results.append({"ok": bool(rng.random() >= shape["reject"])})
        if tick >= shape["barracks"] and i % 3 == 0:
            cmds.append({"tool": "train", "unit": "infantry"})
            results.append({"ok": True})
        if arch == "rusher" and frac > 0.5:
            cmds.append({"tool": "move", "units": [100]})
            results.append({"ok": True})
        out.append({
            "type": "decision", "tick": tick, "player": player,
            "latency_ms": shape["latency"], "cost_ticks": shape["latency"] // 50,
            "timed_out": False, "commands": cmds, "results": results,
            "obs": _obs(tick, shape, frac),
            "reward": {"shaping": {"d_brass_gathered": 30,
                                   "d_enemy_value_destroyed": 0,
                                   "d_own_value_lost": 0}},
            "thinking": shape["think"],
        })
    return out


def make_match(match_id: str, arch_a: str, arch_b: str, seed: int) -> list[dict]:
    lines = [{
        "type": "match_start", "match_id": match_id, "ruleset": "v2",
        "seed": seed, "factions": ["hackers", "suits"],
        "controllers": [CONTROLLERS[arch_a], CONTROLLERS[arch_b]],
        "synthetic": True,
    }]
    decs = _player_decisions(0, arch_a, seed) + _player_decisions(1, arch_b, seed)
    lines.extend(sorted(decs, key=lambda d: (d["tick"], d["player"])))
    winner = seed % 2
    lines.append({"type": "match_end", "winner": winner,
                  "ticks": N_DECISIONS * 50,
                  "returns": [1.5, -1.0] if winner == 0 else [-1.0, 1.5]})
    return lines


def generate(root: Path) -> dict:
    batch = root / "synthetic-a"
    batch.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for pi, (a, b) in enumerate(PAIRINGS):
        for seed in (1, 2):
            mid = f"synthetic-{a}_vs_{b}__s{seed}"
            path = batch / f"{mid}.jsonl"
            text = "\n".join(json.dumps(x) for x in make_match(mid, a, b, seed))
            path.write_text(text + "\n")
            manifest[path.name] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    (batch / "manifest.json").write_text(json.dumps(
        {"synthetic": True, "generator": "experiments/make_synthetic_corpus.py",
         "files": manifest}, indent=1))
    return manifest


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/traces-synthetic")
    manifest = generate(root)
    print(f"wrote {len(manifest)} synthetic matches under {root}/synthetic-a")
    for name, sha in sorted(manifest.items()):
        print(f"  {sha[:16]}  {name}")
    print("SYNTHETIC corpus: E1 numbers from it are pipeline smoke "
          "tests, not headline reproductions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
