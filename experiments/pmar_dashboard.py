"""Generate dashboard/pmar.json from PM-AR series state on disk.

Reads every results/batches/pmar*/ directory: pmar_state.json (live
adaptation state written by e2_series.py after each step) and
e2_results.json (per-match A/B records). The dashboard panel renders
exactly these numbers; the playtest checks them against disk.
Run on the Thor: python3 pmar_dashboard.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/caseydigennaro/neon-brass-thor")
SYSTEM = ROOT / "system"
BATCHES = SYSTEM / "results" / "batches"
OUT = SYSTEM / "dashboard" / "pmar.json"


def arm_summary(slots: list[dict]) -> dict:
    out = {}
    for arm in ("adaptive", "static"):
        rows = [s for s in slots if s.get("arm") == arm and s.get("verified")]
        w = sum(1 for s in rows if s["outcome"] == "win")
        d = sum(1 for s in rows if s["outcome"] == "draw")
        l = sum(1 for s in rows if s["outcome"] == "loss")
        half = len(rows) // 2
        late = rows[half:] if half else rows
        out[arm] = {
            "played": len(rows), "w": w, "d": d, "l": l,
            "mean_margin": (sum(s["margin"] for s in rows) / len(rows)
                            if rows else 0.0),
            "late_mean_margin": (sum(s["margin"] for s in late) / len(late)
                                 if late else 0.0),
            "mean_rejection_rate": (sum(s.get("rejection_rate", 0.0)
                                        for s in rows) / len(rows)
                                    if rows else 0.0),
            "median_latency_ms": (sorted(s.get("median_latency_ms", 0)
                                         for s in rows)[len(rows) // 2]
                                  if rows else 0),
        }
    return out


def main() -> int:
    series = []
    for batch_dir in sorted(BATCHES.glob("pmar*")):
        state_path = batch_dir / "pmar_state.json"
        results_path = batch_dir / "e2_results.json"
        entry: dict = {"batch_id": batch_dir.name}
        if state_path.exists():
            entry["state"] = json.loads(state_path.read_text())
        if results_path.exists():
            results = json.loads(results_path.read_text())
            entry["config"] = results.get("config", {})
            entry["events"] = results.get("events", [])
            entry["arms"] = arm_summary(results.get("slots", []))
            entry["matches"] = [
                {k: s.get(k) for k in
                 ("slot", "arm", "match_id", "opponent", "seed",
                  "faction_order", "outcome", "margin", "ticks",
                  "rejection_rate", "build_rejection_rate",
                  "median_latency_ms", "verified", "killed_backend")}
                for s in results.get("slots", [])]
            entry["adaptation"] = [
                {"slot": s["slot"], **(s.get("adaptation") or {})}
                for s in results.get("slots", []) if s.get("arm") == "adaptive"]
        if "state" in entry or "matches" in entry:
            series.append(entry)
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(),
               "series": series}
    OUT.write_text(json.dumps(payload, indent=1))
    print(f"wrote {OUT} with {len(series)} series")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
