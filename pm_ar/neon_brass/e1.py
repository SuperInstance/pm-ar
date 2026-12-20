"""E1: offline trace experiments on the existing Neon Brass corpus.

E1a — Opponent identification. Leave-one-match-out: fit the archetype
model on every other match, predict each held-out player's archetype
from their first N ticks. Falsifiable question: does the tracer beat
the majority baseline, and how early does the true archetype's
posterior cross 0.8?

E1b — Identifiability. Leave-one-out nearest-centroid attribution of
anonymised (match, player) feature vectors to seat labels. Question:
are bots identifiable from behaviour alone, well above chance?

E1c — Sessionizer/parcel alignment. The PM-AR sessionizer over the
phase-feature stream should place boundaries at parcel transitions.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..eval.identifiability import attribution_accuracy
from ..telemetry.sessionizer import Sessionizer
from .opponent import (ARCHETYPES, ArchetypeModel, archetype_of,
                       crossing_tick, match_samples, opening_features)
from .parcels import feature_vector, parcel_stream, parcel_transitions
from .trace_loader import MatchTrace, decision_features, decision_traces, load_batch
from .parcels import parcel_of


def load_corpus(data_root: str | Path,
                batches: Optional[Sequence[str]] = None) -> list[MatchTrace]:
    """Load every match under <root>/<batch>/*.jsonl.

    ``batches`` restricts to the named batch directories — required to
    reproduce frozen results (E1's headline corpus is exactly
    league-20261219-a + playtest-20261219; later batches added to the
    same root change every number).
    """
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"E1 trace corpus not found: {root} (expected "
            f"<root>/<batch>/*.jsonl). The real corpus "
            f"(league-20261219-a + playtest-20261219) is not in this "
            f"repo — data/ is gitignored; it lives with the league "
            f"batches on the Thor (neon-brass-thor system/results/"
            f"batches/). For an off-box pipeline smoke run: "
            f"python3 experiments/make_synthetic_corpus.py && "
            f"python3 experiments/e1_offline.py data/traces-synthetic "
            f"(synthetic numbers, labelled as such).")
    matches: list[MatchTrace] = []
    for batch in sorted(root.iterdir()):
        if batch.is_dir() and (batches is None or batch.name in batches):
            matches.extend(load_batch(batch))
    if not matches:
        raise FileNotFoundError(
            f"E1 trace corpus at {root} contains no .jsonl matches "
            f"(expected <root>/<batch>/*.jsonl"
            + (f"; batches filter={list(batches)}" if batches else "")
            + ")")
    return matches


# -- E1a: opponent identification -----------------------------------------------


def e1_opponent_id(matches: Sequence[MatchTrace],
                   horizons: Sequence[int] = (500, 1000, 2000, 3000)) -> dict:
    samples = match_samples(matches, horizon=3000)
    by_match: dict[str, list[tuple[dict, str]]] = {}
    for feats, arch, mid in samples:
        by_match.setdefault(mid, []).append((feats, arch))
    results: dict[int, dict] = {}
    crossings: list[Optional[int]] = []
    feats_by_match_player: dict[tuple[str, int], list[dict]] = {}
    for m in matches:
        for player in range(2):
            feats_by_match_player[(m.match_id, player)] = [
                decision_features(d) for d in m.player_decisions(player)]
    for horizon in horizons:
        correct = total = 0
        majority_correct = 0
        for m in matches:
            train = [(f, a) for mid, ss in by_match.items() if mid != m.match_id
                     for f, a in ss]
            if len({a for _, a in train}) < 2:
                continue
            model = ArchetypeModel.fit(train)
            majority = Counter(a for _, a in train).most_common(1)[0][0]
            for player in range(2):
                if player >= len(m.labels):
                    continue
                arch = archetype_of(m.labels[player])
                feats = feats_by_match_player.get((m.match_id, player), [])
                if arch is None or len(feats) < 5:
                    continue
                pred = model.predict(opening_features(feats, horizon))
                total += 1
                correct += int(pred == arch)
                majority_correct += int(majority == arch)
        results[horizon] = {
            "accuracy": correct / total if total else float("nan"),
            "majority_baseline": majority_correct / total if total else float("nan"),
            "n": total,
        }
    # Crossing ticks with the full-corpus model (descriptive, not CV).
    full = ArchetypeModel.fit([(f, a) for f, a, _ in samples])
    for m in matches:
        for player in range(2):
            if player >= len(m.labels):
                continue
            arch = archetype_of(m.labels[player])
            feats = feats_by_match_player.get((m.match_id, player), [])
            if arch is None or len(feats) < 5:
                continue
            crossings.append(crossing_tick(full, feats, arch))
    crossed = [c for c in crossings if c is not None]
    return {
        "horizons": results,
        "crossing_0.8": {
            "crossed_fraction": len(crossed) / len(crossings) if crossings else 0.0,
            "median_tick": float(np.median(crossed)) if crossed else None,
            "n": len(crossings),
        },
        "archetype_counts": dict(Counter(a for _, a, _ in samples)),
    }


# -- E1b: identifiability -----------------------------------------------------------


def _identity_features(match: MatchTrace, player: int) -> Optional[list[float]]:
    decs = match.player_decisions(player)
    if len(decs) < 10:
        return None
    feats = [decision_features(d) for d in decs]
    total_cmds = sum(f["commands"] for f in feats) or 1.0
    tools = ["gather", "move", "wait", "note", "build", "train", "cancel", "set_rally"]
    shares = [sum(f[f"cmd_{t}"] for f in feats) / total_cmds for t in tools]
    rejected = sum(f["rejected"] for f in feats)
    build_cmds = sum(f["cmd_build"] for f in feats)
    build_rej = 0
    for d in decs:
        for c, r in zip(d.commands, d.results):
            if c.get("tool") == "build" and not r.get("ok", True):
                build_rej += 1
    lat = sorted(f["latency_ms"] for f in feats)
    cost = sorted(f["cost_ticks"] for f in feats)
    think_len = [len(d.thinking) for d in decs]
    ticks = max(match.ticks, 1)
    return shares + [
        rejected / total_cmds,
        build_rej / build_cmds if build_cmds else 0.0,
        float(lat[len(lat) // 2]) / 1000.0,
        float(cost[len(cost) // 2]),
        float(np.mean(think_len)) / 100.0 if think_len else 0.0,
        len(decs) / ticks * 1000.0,
        sum(1 for d in decs if d.timed_out) / len(decs),
    ]


def e1_identifiability(matches: Sequence[MatchTrace]) -> dict:
    feats: list[list[float]] = []
    labels: list[str] = []
    for m in matches:
        for player in range(2):
            if player >= len(m.labels):
                continue
            fv = _identity_features(m, player)
            if fv is None:
                continue
            feats.append(fv)
            labels.append(m.labels[player])
    r = attribution_accuracy(feats, labels)
    r["label_counts"] = dict(Counter(labels))
    return r


# -- E1c: sessionizer / parcel alignment ----------------------------------------------


def e1_sessionizer_alignment(matches: Sequence[MatchTrace],
                             tolerance: int = 5) -> dict:
    """Boundary recall/precision: parcel-blind sessionizer vs transitions.

    The sessionizer sees only feature embeddings (constant parcel, no
    tags) — feeding it the parcel labels would make the test circular.
    Both the consecutive-turn and anchored (session-centroid) variants
    are scored; the anchored one accumulates gradual drift.
    """
    def evaluate(anchored: bool, threshold: float) -> dict:
        total_trans = hit_trans = total_bounds = hit_bounds = 0
        for m in matches:
            for player in range(2):
                feats = [decision_features(d) for d in m.player_decisions(player)]
                if len(feats) < 20:
                    continue
                transitions = parcel_transitions(parcel_stream(feats))
                if not transitions:
                    continue
                traces = decision_traces(m, player, parcel_of=lambda f: "phase")
                for tr in traces:
                    tr.topic_tags = []
                embs = [list(feature_vector(f)) for f in feats]
                sz = Sessionizer(threshold=threshold, anchored=anchored,
                                 w_embed=1.0, w_parcel=0.0, w_tags=0.0)
                bounds: list[int] = []
                for i, (tr, emb) in enumerate(zip(traces, embs)):
                    if sz.observe(tr, emb) is not None:
                        bounds.append(i)
                total_bounds += len(bounds)
                for t in transitions:
                    total_trans += 1
                    if any(abs(b - t) <= tolerance for b in bounds):
                        hit_trans += 1
                for b in bounds:
                    if any(abs(b - t) <= tolerance for t in transitions):
                        hit_bounds += 1
        rec = hit_trans / total_trans if total_trans else float("nan")
        prec = hit_bounds / total_bounds if total_bounds else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return {"recall": rec, "precision": prec, "f1": f1,
                "boundaries": total_bounds, "transitions": total_trans}

    return {
        "tolerance_decisions": tolerance,
        "consecutive_th0.05": evaluate(False, 0.05),
        "anchored_th0.05": evaluate(True, 0.05),
        "anchored_th0.10": evaluate(True, 0.10),
    }


def run_e1(data_root: str | Path) -> dict:
    matches = load_corpus(data_root)
    return {
        "matches": len(matches),
        "batches": sorted({Path(m.path).parent.name for m in matches}),
        "e1a_opponent_id": e1_opponent_id(matches),
        "e1b_identifiability": e1_identifiability(matches),
        "e1c_sessionizer": e1_sessionizer_alignment(matches),
    }


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "data/traces"
    try:
        result = run_e1(root)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps(result, indent=1, default=str))
