"""Highlight: E1 archetype-identification confidence vs tick.

Two curves over the frozen E1 corpus (the batches recorded in
experiments/e1_results.json), leave-one-match-out, using the same
estimator as pm_ar.neon_brass.e1.e1_opponent_id: the model is trained
on each training match's 3000-tick opening features and tested on the
held-out match's opening features at each horizon. With this method
the curve reproduces the frozen E1 horizons exactly (76.6% @500,
84.4% @1000, 96.9% @2000, 96.9% @3000); the script asserts that
before writing.

  * mean posterior assigned to the true archetype, by tick horizon;
  * identification accuracy, by tick horizon.

Rendered as a dependency-free SVG for docs/highlights/, with the
numbers in JSON alongside.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pm_ar.neon_brass.opponent import (ArchetypeModel, archetype_of,  # noqa: E402
                                       match_samples, opening_features)
from pm_ar.neon_brass.trace_loader import decision_features, load_batch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TICKS = [250, 500, 750, 1000, 1500, 2000, 2500, 3000]
# Frozen E1 corpus: the batches recorded in experiments/e1_results.json.
FROZEN_BATCHES = ["league-20261219-a", "playtest-20261219"]


def load_corpus() -> tuple[list, list[str]]:
    matches, batches = [], []
    for name in FROZEN_BATCHES:
        loaded = load_batch(ROOT / "data" / "traces" / name)
        matches.extend(loaded)
        batches.append(f"{name} ({len(loaded)})")
    return matches, batches


def curves(matches) -> dict:
    # Training samples exactly as e1_opponent_id builds them:
    # match_samples at horizon 3000, grouped by match.
    samples = match_samples(matches, horizon=3000)
    by_match: dict[str, list] = {}
    for feats, arch, mid in samples:
        by_match.setdefault(mid, []).append((feats, arch))
    feats_by_mp = {}
    for m in matches:
        for p in range(2):
            feats_by_mp[(m.match_id, p)] = [
                decision_features(d) for d in m.player_decisions(p)]
    out = {"ticks": TICKS, "mean_true_posterior": [], "accuracy": [],
           "n_samples": 0, "n_matches": len(matches)}
    for horizon in TICKS:
        posteriors, correct, total = [], 0, 0
        for m in matches:
            train = [(f, a) for mid, ss in by_match.items() if mid != m.match_id
                     for f, a in ss]
            if len({a for _, a in train}) < 2:
                continue
            model = ArchetypeModel.fit(train)
            for p in range(2):
                if p >= len(m.labels):
                    continue
                arch = archetype_of(m.labels[p])
                feats = feats_by_mp.get((m.match_id, p), [])
                if arch is None or len(feats) < 5:
                    continue
                post = model.posterior(opening_features(feats, horizon))
                posteriors.append(post.get(arch, 0.0))
                pred = max(post, key=post.get) if post else None
                correct += int(pred == arch)
                total += 1
        out["mean_true_posterior"].append(float(np.mean(posteriors)))
        out["accuracy"].append(correct / total)
        out["n_samples"] = total
    return out


def verify_against_frozen(data: dict) -> None:
    frozen = json.loads((ROOT / "experiments" / "e1_results.json").read_text())
    horizons = frozen["e1a_opponent_id"]["horizons"]
    for tick, acc in zip(data["ticks"], data["accuracy"]):
        key = str(tick)
        if key in horizons:
            expected = horizons[key]["accuracy"]
            status = "OK" if abs(acc - expected) < 1e-12 else "MISMATCH"
            print(f"horizon {tick}: curve {acc:.6f} vs frozen {expected:.6f} {status}")
            assert status == "OK", f"E1 curve diverges from frozen numbers at {tick}"


def svg(data: dict) -> str:
    w, h, pad_l, pad_b, pad_t, pad_r = 880, 480, 70, 60, 72, 30
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    xmax = max(data["ticks"])

    def x(t):
        return pad_l + iw * t / xmax

    def y(v):
        return pad_t + ih * (1 - v)

    def line(vals, colour):
        pts = " ".join(f"{x(t):.1f},{y(v):.1f}"
                       for t, v in zip(data["ticks"], vals))
        dots = "".join(f'<circle cx="{x(t):.1f}" cy="{y(v):.1f}" r="4" '
                       f'fill="{colour}"/>' for t, v in zip(data["ticks"], vals))
        return (f'<polyline points="{pts}" fill="none" stroke="{colour}" '
                f'stroke-width="2.5"/>{dots}')

    grid = ""
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        grid += (f'<line x1="{pad_l}" y1="{y(v):.1f}" x2="{w - pad_r}" '
                 f'y2="{y(v):.1f}" stroke="#ddd"/>'
                 f'<text x="{pad_l - 10}" y="{y(v) + 4:.1f}" font-size="12" '
                 f'text-anchor="end" fill="#555">{v:.2f}</text>')
    for t in data["ticks"]:
        grid += (f'<text x="{x(t):.1f}" y="{h - pad_b + 22}" font-size="12" '
                 f'text-anchor="middle" fill="#555">{t}</text>')
    # 0.8 confidence line
    grid += (f'<line x1="{pad_l}" y1="{y(0.8):.1f}" x2="{w - pad_r}" '
             f'y2="{y(0.8):.1f}" stroke="#c0392b" stroke-dasharray="5,4"/>'
             f'<text x="{w - pad_r - 4}" y="{y(0.8) - 6:.1f}" font-size="12" '
             f'text-anchor="end" fill="#c0392b">0.8 confidence</text>')
    acc = data["accuracy"]
    post = data["mean_true_posterior"]
    labels = ""
    for t, v in zip(data["ticks"], acc):
        labels += (f'<text x="{x(t):.1f}" y="{y(v) - 10:.1f}" font-size="11" '
                   f'text-anchor="middle" fill="#1a5276">{v:.0%}</text>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">
<rect width="{w}" height="{h}" fill="white"/>
<text x="{pad_l}" y="30" font-size="19" font-weight="bold" fill="#222">Who is across the board? Archetype identification vs tick</text>
<text x="{pad_l}" y="48" font-size="12.5" fill="#555">Leave-one-match-out, {data["n_matches"]} matches / {data["n_samples"]} player samples, frozen E1 corpus. Reproduces frozen horizons (96.9% @2000).</text>
<text x="{pad_l}" y="64" font-size="11.5" fill="#777">Corpus: {data["corpus"]}</text>
{grid}
{line(post, "#b7950b")}
{line(acc, "#1a5276")}
{labels}
<text x="{x(3000) - 6:.1f}" y="{y(acc[-1]) - 14:.1f}" font-size="13" text-anchor="end" fill="#1a5276">identification accuracy</text>
<text x="{x(3000) - 6:.1f}" y="{y(post[-1]) + 30:.1f}" font-size="13" text-anchor="end" fill="#b7950b">mean posterior on true archetype</text>
<text x="{pad_l + iw / 2:.0f}" y="{h - 12}" font-size="13" text-anchor="middle" fill="#333">ticks observed</text>
</svg>'''


def main() -> int:
    matches, batches = load_corpus()
    data = curves(matches)
    verify_against_frozen(data)
    data["corpus"] = " + ".join(batches)
    data["method"] = ("e1_opponent_id estimator: train on 3000-tick opening "
                      "features (leave-one-match-out), test at each horizon; "
                      "frozen E1 corpus")
    out_dir = ROOT / "docs" / "highlights"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e1-posterior-curve.json").write_text(json.dumps(data, indent=1))
    (out_dir / "e1-posterior-curve.svg").write_text(svg(data))
    print(json.dumps(data, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
