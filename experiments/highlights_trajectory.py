"""Highlight: adaptation trajectory across an E2 series.

Reads an e2_results.json and renders three SVG panels: (1) mixture
weights per adaptive step (stacked bars), (2) opponent-posterior +
rejection-rate trajectory, and (3) divergence-budget spend (KL and
weight-L2 from the prior, against their caps). L2 is recomputed from
the recorded weights_after and the series prior (slot 1 weights_before);
KL is the recorded kl_from_prior. Every point traces to a
replay-verified match record in the batch.

Usage: python3 experiments/highlights_trajectory.py <batch_dir>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASES = ["rusher", "turtle", "balanced", "harasser", "sieger"]
COLOURS = {"rusher": "#c0392b", "turtle": "#2471a3", "balanced": "#229954",
           "harasser": "#b7950b", "sieger": "#7d3c98"}


def stacked_weights(steps: list[dict], subject: str, batch: str) -> str:
    w, h, pad_l, pad_b, pad_t = 880, 420, 60, 50, 68
    iw, ih = w - pad_l - 150, h - pad_t - pad_b
    n = max(len(steps), 1)
    bw = iw / n
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<text x="{pad_l}" y="30" font-size="18" font-weight="bold" fill="#222">Strategy mixture across the series — {subject}</text>',
           f'<text x="{pad_l}" y="48" font-size="12.5" fill="#555">Batch {batch}. Each bar: mixture weights after that adaptive match. Movement is the adaptation.</text>']
    for i, s in enumerate(steps):
        weights = s.get("weights_after") or []
        x = pad_l + i * bw + 2
        y = pad_t + ih
        for j, b in enumerate(BASES):
            v = weights[j] if j < len(weights) else 0.0
            bh = v * ih
            y -= bh
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 4:.1f}" height="{bh:.1f}" fill="{COLOURS[b]}"/>')
        out.append(f'<text x="{x + bw / 2 - 2:.1f}" y="{h - pad_b + 20}" font-size="11" text-anchor="middle" fill="#555">{i + 1}</text>')
        out.append(f'<text x="{x + bw / 2 - 2:.1f}" y="{pad_t - 6}" font-size="10.5" text-anchor="middle" fill="#333">{s.get("outcome", "")[:1].upper()}</text>')
    lx = pad_l + iw + 16
    for j, b in enumerate(BASES):
        out.append(f'<rect x="{lx}" y="{pad_t + j * 24}" width="14" height="14" fill="{COLOURS[b]}"/>'
                   f'<text x="{lx + 20}" y="{pad_t + j * 24 + 12}" font-size="13" fill="#333">{b}</text>')
    out.append(f'<text x="{pad_l + iw / 2:.0f}" y="{h - 10}" font-size="13" text-anchor="middle" fill="#333">adaptive match number (letter = outcome)</text></svg>')
    return "".join(out)


def posterior_panel(steps: list[dict], matches: list[dict], subject: str, batch: str) -> str:
    w, h, pad_l, pad_b, pad_t = 880, 420, 60, 50, 68
    iw, ih = w - pad_l - 30, h - pad_t - pad_b
    n = max(len(steps), 1)

    def x(i):
        return pad_l + iw * (i + 0.5) / n

    def y(v):
        return pad_t + ih * (1 - v)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<text x="{pad_l}" y="30" font-size="18" font-weight="bold" fill="#222">What the bot believed, and how cleanly it played — {subject}</text>',
           f'<text x="{pad_l}" y="48" font-size="12.5" fill="#555">Batch {batch}. Gold: top opponent posterior after that match. Blue: rejection rate (lower = cleaner).</text>']
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{pad_l}" y1="{y(v):.1f}" x2="{w - 30}" y2="{y(v):.1f}" stroke="#ddd"/>'
                   f'<text x="{pad_l - 8}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#555">{v:.2f}</text>')
    rej = {m["slot"]: m.get("rejection_rate", 0.0) for m in matches
           if m.get("arm") == "adaptive"}
    post_pts, rej_pts = [], []
    for i, s in enumerate(steps):
        post = s.get("opponent_posterior") or {}
        top = max(post.values()) if post else 0.0
        post_pts.append(f"{x(i):.1f},{y(top):.1f}")
        rej_pts.append(f"{x(i):.1f},{y(min(rej.get(s.get('slot', i + 1), 0.0), 1.0)):.1f}")
        out.append(f'<text x="{x(i):.1f}" y="{h - pad_b + 20}" font-size="11" text-anchor="middle" fill="#555">{i + 1}</text>')
    out.append(f'<polyline points="{" ".join(post_pts)}" fill="none" stroke="#b7950b" stroke-width="2.5"/>')
    out.append(f'<polyline points="{" ".join(rej_pts)}" fill="none" stroke="#1a5276" stroke-width="2.5"/>')
    out.append(f'<text x="{pad_l + iw / 2:.0f}" y="{h - 10}" font-size="13" text-anchor="middle" fill="#333">adaptive match number</text></svg>')
    return "".join(out)


def budget_panel(steps: list[dict], prior: list[float], budget_kl: float,
                 budget_l2: float, subject: str, batch: str) -> str:
    w, h, pad_l, pad_b, pad_t = 880, 420, 60, 50, 68
    iw, ih = w - pad_l - 30, h - pad_t - pad_b
    n = max(len(steps), 1)
    ymax = 0.5

    def x(i):
        return pad_l + iw * (i + 0.5) / n

    def y(v):
        return pad_t + ih * (1 - v / ymax)

    def l2_of(weights):
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(weights, prior)))

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<text x="{pad_l}" y="30" font-size="18" font-weight="bold" fill="#222">Divergence budget spend — {subject}</text>',
           f'<text x="{pad_l}" y="48" font-size="12.5" fill="#555">Batch {batch}. Purple: KL from prior (recorded). Teal: weight L2 from prior (recomputed). Dashed: caps.</text>']
    for v in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        out.append(f'<line x1="{pad_l}" y1="{y(v):.1f}" x2="{w - 30}" y2="{y(v):.1f}" stroke="#ddd"/>'
                   f'<text x="{pad_l - 8}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#555">{v:.1f}</text>')
    out.append(f'<line x1="{pad_l}" y1="{y(budget_kl):.1f}" x2="{w - 30}" y2="{y(budget_kl):.1f}" stroke="#7d3c98" stroke-dasharray="5,4"/>'
               f'<text x="{w - 34}" y="{y(budget_kl) - 6:.1f}" font-size="12" text-anchor="end" fill="#7d3c98">KL cap {budget_kl}</text>')
    out.append(f'<line x1="{pad_l}" y1="{y(budget_l2):.1f}" x2="{w - 30}" y2="{y(budget_l2):.1f}" stroke="#148f77" stroke-dasharray="5,4"/>'
               f'<text x="{w - 34}" y="{y(budget_l2) - 6:.1f}" font-size="12" text-anchor="end" fill="#148f77">L2 cap {budget_l2}</text>')
    kl_pts, l2_pts = [], []
    for i, s in enumerate(steps):
        kl_pts.append(f"{x(i):.1f},{y(s.get('kl_from_prior', 0.0)):.1f}")
        l2_pts.append(f"{x(i):.1f},{y(l2_of(s.get('weights_after') or prior)):.1f}")
        out.append(f'<text x="{x(i):.1f}" y="{h - pad_b + 20}" font-size="11" text-anchor="middle" fill="#555">{i + 1}</text>')
    out.append(f'<polyline points="{" ".join(kl_pts)}" fill="none" stroke="#7d3c98" stroke-width="2.5"/>')
    out.append(f'<polyline points="{" ".join(l2_pts)}" fill="none" stroke="#148f77" stroke-width="2.5"/>')
    if steps:
        last = steps[-1]
        out.append(f'<text x="{x(len(steps) - 1):.1f}" y="{y(last.get("kl_from_prior", 0.0)) + 18:.1f}" font-size="12" text-anchor="end" fill="#7d3c98">KL {last.get("kl_from_prior", 0.0):.3f}</text>')
        out.append(f'<text x="{x(len(steps) - 1):.1f}" y="{y(l2_of(last.get("weights_after") or prior)) - 8:.1f}" font-size="12" text-anchor="end" fill="#148f77">L2 {l2_of(last.get("weights_after") or prior):.3f}</text>')
    out.append(f'<text x="{pad_l + iw / 2:.0f}" y="{h - 10}" font-size="13" text-anchor="middle" fill="#333">adaptive match number</text></svg>')
    return "".join(out)


def main() -> int:
    batch_dir = Path(sys.argv[1])
    results = json.loads((batch_dir / "e2_results.json").read_text())
    steps = [{"slot": s["slot"], "outcome": s.get("outcome"),
              "match_id": s.get("match_id"), "opponent": s.get("opponent"),
              "verified": s.get("verified"),
              "final_hash_hex": s.get("final_hash_hex"),
              **(s.get("adaptation") or {})}
             for s in results["slots"] if s.get("arm") == "adaptive"]
    steps.sort(key=lambda s: s["slot"])
    config = results.get("config", {})
    subject = config.get("subject", batch_dir.name)
    prior = steps[0]["weights_before"] if steps else []
    budget_kl = float(config.get("budget_kl", 0.3))
    budget_l2 = float(config.get("budget_l2", 0.45))
    for s in steps:
        s["l2_from_prior"] = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(s.get("weights_after") or prior, prior)))
    out_dir = ROOT / "docs" / "highlights"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = batch_dir.name
    (out_dir / f"trajectory-{tag}-weights.svg").write_text(
        stacked_weights(steps, subject, tag))
    (out_dir / f"trajectory-{tag}-beliefs.svg").write_text(
        posterior_panel(steps, results["slots"], subject, tag))
    (out_dir / f"trajectory-{tag}-budget.svg").write_text(
        budget_panel(steps, prior, budget_kl, budget_l2, subject, tag))
    (out_dir / f"trajectory-{tag}.json").write_text(json.dumps(
        {"batch": tag, "subject": subject, "bases": BASES,
         "prior_weights": prior, "budget_kl": budget_kl,
         "budget_l2": budget_l2, "steps": steps}, indent=1))
    print(f"wrote trajectory highlights for {tag} ({len(steps)} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
