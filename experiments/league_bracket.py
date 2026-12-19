"""League bracket: enter the adapted bot against the round-1/2 field.

Freezes the adaptive bot's learned prompt as a league profile
(profiles/pmar-adaptive-<subject>.md) and runs league.py round-robin
against the field, so its standing is comparable to the league
table rather than only A/B. The frozen profile is honest about what
it is: the prompt PM-AR converged to, played statically. Live
adaptation continues in series mode (e2_series.py).

Run on the Thor after a series completes:
  python3 league_bracket.py --state <batch>/pmar_state.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/caseydigennaro/neon-brass-thor")
SYSTEM = ROOT / "system"
FIELD = ["gemma-sft-balanced", "qwen35-rusher", "llama32-turtle",
         "nemotron30-balanced", "scripted:hard"]


def wait_for_box() -> None:
    while True:
        ps = subprocess.run(["pgrep", "-af", "league.py|round2.py|e2_series.py"],
                            capture_output=True, text=True).stdout
        busy = [ln for ln in ps.splitlines() if "league_bracket" not in ln]
        if not busy:
            return
        print(f"box busy ({len(busy)} procs); waiting 120s", flush=True)
        time.sleep(120)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="pmar_state.json path")
    ap.add_argument("--batch-id", default=None)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    state = json.loads(Path(args.state).read_text())
    subject = state.get("subject", "qwen")
    model = state.get("model", "qwen3.5:9b")
    profile_name = f"pmar-adaptive-{subject}"
    profile_path = SYSTEM / "profiles" / f"{profile_name}.md"
    profile_path.write_text(
        f"---\nname: {profile_name}\nmodel: ollama:{model}\n"
        f"description: PM-AR adapted {subject} (frozen prompt from "
        f"{state.get('batch_id', '?')}, step {state.get('step', '?')}, "
        f"KL {state.get('kl_from_prior', 0):.3f} from base).\n---\n"
        f"{state['prompt']}\n")
    print(f"wrote {profile_path}")
    batch_id = args.batch_id or f"pmar-bracket-{subject}-20261219"
    seats = [profile_name] + FIELD
    cmd = [sys.executable, "league.py", "league", "--seats", *seats,
           "--ruleset", "v2", "--max-ticks", "12000",
           "--seeds", str(args.seeds), "--batch-id", batch_id]
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    wait_for_box()
    p = subprocess.run(cmd, cwd=SYSTEM)
    print(f"league exited {p.returncode}; batch {batch_id}")
    subprocess.run([sys.executable, "league.py", "dashboard"], cwd=SYSTEM)
    subprocess.run([sys.executable, "experiments/pmar_dashboard.py"],
                   cwd=ROOT.parent / "pm-ar-thor")
    return p.returncode


if __name__ == "__main__":
    raise SystemExit(main())
