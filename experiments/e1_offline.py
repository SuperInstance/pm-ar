"""E1 full report: opponent ID (+confusion), identifiability (+ablations),
sessionizer alignment. Writes experiments/e1_results.json.

Usage: python3 experiments/e1_offline.py [data/traces]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pm_ar.eval.identifiability import attribution_accuracy
from pm_ar.neon_brass.e1 import (_identity_features, e1_identifiability,
                                 e1_opponent_id, e1_sessionizer_alignment,
                                 load_corpus)
from pm_ar.neon_brass.opponent import (ArchetypeModel, archetype_of,
                                       match_samples, opening_features)
from pm_ar.neon_brass.trace_loader import decision_features


def confusion_at(matches, horizon=2000) -> dict:
    samples = match_samples(matches, horizon=3000)
    by_match: dict[str, list] = defaultdict(list)
    for f, a, mid in samples:
        by_match[mid].append((f, a))
    conf: Counter = Counter()
    for m in matches:
        train = [(f, a) for mid, ss in by_match.items() if mid != m.match_id
                 for f, a in ss]
        model = ArchetypeModel.fit(train)
        for p in range(2):
            if p >= len(m.labels):
                continue
            arch = archetype_of(m.labels[p])
            feats = [decision_features(d) for d in m.player_decisions(p)]
            if arch is None or len(feats) < 5:
                continue
            pred = model.predict(opening_features(feats, horizon))
            conf[f"{arch}->{pred}"] += 1
    return dict(sorted(conf.items()))


def identifiability_ablations(matches) -> dict:
    feats, labels = [], []
    for m in matches:
        for p in range(2):
            if p >= len(m.labels):
                continue
            fv = _identity_features(m, p)
            if fv is None:
                continue
            feats.append(fv)
            labels.append(m.labels[p])
    # Feature layout: 8 tool shares + [rej_rate, build_rej_rate,
    # median_latency, median_cost, thinking_len, decision_rate, timeout_rate]
    behaviour = [[v for i, v in enumerate(f) if i not in (10, 11, 12)] for f in feats]
    latency_only = [[f[10], f[11]] for f in feats]
    return {
        "full": attribution_accuracy(feats, labels)["accuracy"],
        "behaviour_only_no_latency": attribution_accuracy(behaviour, labels)["accuracy"],
        "latency_only": attribution_accuracy(latency_only, labels)["accuracy"],
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", nargs="?", default="data/traces",
                    help="trace corpus root (<root>/<batch>/*.jsonl)")
    ap.add_argument("--out", default=None,
                    help="results JSON path (default: "
                         "experiments/e1_results.json; synthetic corpora "
                         "default to e1_results_synthetic.json so a "
                         "smoke run can never clobber headline results)")
    ap.add_argument("--batches", default=None,
                    help="comma-separated batch dirs to include "
                         "(headline reproduction: "
                         "league-20261219-a,playtest-20261219)")
    args = ap.parse_args()
    batches = ([b.strip() for b in args.batches.split(",") if b.strip()]
               if args.batches else None)
    try:
        matches = load_corpus(args.root, batches=batches)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
    report = {
        "matches": len(matches),
        "batches": sorted({Path(m.path).parent.name for m in matches}),
        "e1a_opponent_id": e1_opponent_id(matches),
        "e1a_confusion_2000": confusion_at(matches, 2000),
        "e1b_identifiability": e1_identifiability(matches),
        "e1b_ablations": identifiability_ablations(matches),
        "e1c_sessionizer": e1_sessionizer_alignment(matches),
    }
    synthetic = any(b.startswith("synthetic") for b in report["batches"])
    report["synthetic_corpus"] = synthetic
    if args.out:
        out = Path(args.out)
    elif synthetic:
        out = Path(__file__).parent / "e1_results_synthetic.json"
    else:
        out = Path(__file__).parent / "e1_results.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    print(f"wrote {out}" + (" (SYNTHETIC corpus — smoke numbers, "
                             "not headline reproductions)" if synthetic
                            else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
