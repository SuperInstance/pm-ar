"""Highlight: E1 archetype-identification confidence vs tick.

Two curves over the offline corpus, leave-one-match-out:
  * mean posterior assigned to the true archetype, by tick horizon;
  * identification accuracy, by tick horizon.
Rendered as a dependency-free SVG for docs/highlights/, with the
numbers in JSON alongside. Every point traces to the same corpus
and model as experiments/e1_offline.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pm_ar.neon_brass.opponent import (ARCHETYPES, ArchetypeModel,  # noqa: E402
                                       archetype_of, opening_features)
from pm_ar.neon_brass.trace_loader import (decision_features,  # noqa: E402
                                          load_batch)

ROOT = Path(__file__).resolve().parent.parent
TICKS = [250, 500, 750, 1000, 1500, 2000, 2500, 3000]


def load_corpus() -> tuple[list, list[str]]:
    matches, batches = [], []
    for batch in sorted((ROOT / "data" / "traces").iterdir()):
        if batch.is_dir():
            loaded = load_batch(batch)
            matches.extend(loaded)
            batches.append(f"{batch.name} ({len(loaded)})")
    return matches, batches


def curves(matches) -> dict:
    # Player samples: (match_idx, features, archetype)
    samples = []
    for mi, m in enumerate(matches):
        for p in (0, 1):
            feats = [decision_features(d) for d in m.player_decisions(p)]
            if len(feats) < 5:
                continue
            samples.append((mi, feats, archetype_of(m.labels[p])))
    out = {"ticks": TICKS, "mean_true_posterior": [], "accuracy": [],
           "n_samples": len(samples), "n_matches": len(matches)}
    for horizon in TICKS:
        posteriors, correct = [], 0
        for mi, feats, truth in samples:
            train = [(opening_features(f, horizon), a)
                     for mj, f, a in samples if mj != mi]
            model = ArchetypeModel.fit(train)
            post = model.posterior(opening_features(feats, horizon))
            posteriors.append(post.get(truth, 0.0))
            pred = max(post, key=post.get) if post else None
            correct += int(pred == truth)
        out["mean_true_posterior"].append(float(np.mean(posteriors)))
        out["accuracy"].append(correct / len(samples))
    return out


def svg(data: dict) -> str:
    w, h, pad_l, pad_b, pad_t, pad_r = 880, 480, 70, 60, 50, 30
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
<text x="{pad_l}" y="48" font-size="12.5" fill="#555">Leave-one-match-out, {data["n_matches"]} matches / {data["n_samples"]} player samples. Corpus: {data["corpus"]}.</text>
{grid}
{line(post, "#b7950b")}
{line(acc, "#1a5276")}
{labels}
<text x="{x(3000) - 6:.1f}" y="{y(acc[-1]) + 26:.1f}" font-size="13" text-anchor="end" fill="#1a5276">identification accuracy</text>
<text x="{x(3000) - 6:.1f}" y="{y(post[-1]) + 26:.1f}" font-size="13" text-anchor="end" fill="#b7950b">mean posterior on true archetype</text>
<text x="{pad_l + iw / 2:.0f}" y="{h - 12}" font-size="13" text-anchor="middle" fill="#333">ticks observed</text>
</svg>'''


def main() -> int:
    matches, batches = load_corpus()
    data = curves(matches)
    data["corpus"] = " + ".join(batches)
    out_dir = ROOT / "docs" / "highlights"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e1-posterior-curve.json").write_text(json.dumps(data, indent=1))
    (out_dir / "e1-posterior-curve.svg").write_text(svg(data))
    print(json.dumps(data, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
