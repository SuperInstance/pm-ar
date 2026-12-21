"""Highlight: the E2 margin story, both subjects, every slot.

Per-slot paired margin (adaptive minus static, same seed/opponent/
faction order) for the qwen and llama E2 series. All 12 slots per
subject are plotted; nothing is selected. H1 (pre-registered) is the
late-series (slots 7-12) mean-margin comparison and is annotated with
its recorded verdict. Margin = subject returns minus opponent
returns, from replay-verified matches only.

Usage: python3 experiments/highlights_margins.py <qwen_batch_dir> <llama_batch_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def paired(results: dict) -> list[dict]:
    by_slot: dict[int, dict] = {}
    for s in results["slots"]:
        by_slot.setdefault(s["slot"], {})[s["arm"]] = s
    rows = []
    for slot in sorted(by_slot):
        a, t = by_slot[slot]["adaptive"], by_slot[slot]["static"]
        rows.append({
            "slot": slot, "seed": a["seed"], "opponent": a["opponent"],
            "faction_order": a["faction_order"],
            "adaptive_margin": a["margin"], "static_margin": t["margin"],
            "delta": a["margin"] - t["margin"],
            "adaptive_outcome": a["outcome"], "static_outcome": t["outcome"],
            "adaptive_match_id": a["match_id"], "static_match_id": t["match_id"],
            "adaptive_final_hash_hex": a["final_hash_hex"],
            "static_final_hash_hex": t["final_hash_hex"],
            "verified": bool(a.get("verified") and t.get("verified")),
        })
    return rows


def h1(rows: list[dict]) -> dict:
    late = [r for r in rows if r["slot"] >= 7]
    ad = sum(r["adaptive_margin"] for r in late) / len(late)
    st = sum(r["static_margin"] for r in late) / len(late)
    return {"late_adaptive_mean": ad, "late_static_mean": st,
            "pass": ad > st,
            "mean_delta_all": sum(r["delta"] for r in rows) / len(rows)}


def panel(rows: list[dict], subject: str, batch: str, y0: int) -> str:
    w = 880
    pad_l, pad_r = 60, 30
    iw = w - pad_l - pad_r
    ph = 300
    pad_t = y0 + 64
    pad_b = 44
    ih = ph - 64 - pad_b
    stats = h1(rows)
    vmax = max(3.5, max(abs(r["delta"]) for r in rows) * 1.15)
    n = len(rows)
    bw = iw / n

    def y(v):
        return pad_t + ih * (1 - (v + vmax) / (2 * vmax))

    verdict = "PASS" if stats["pass"] else "FAIL"
    out = [f'<text x="{pad_l}" y="{y0 + 26}" font-size="17" font-weight="bold" fill="#222">{subject} — paired margin delta per slot (adaptive - static)</text>',
           f'<text x="{pad_l}" y="{y0 + 46}" font-size="12.5" fill="#555">Batch {batch}. H1 late-series (slots 7–12): adaptive {stats["late_adaptive_mean"]:.3f} vs static {stats["late_static_mean"]:.3f} - {verdict}. Mean delta, all slots: {stats["mean_delta_all"]:+.3f}.</text>']
    for v in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
        if abs(v) > vmax:
            continue
        colour = "#888" if v == 0 else "#ddd"
        out.append(f'<line x1="{pad_l}" y1="{y(v):.1f}" x2="{w - pad_r}" y2="{y(v):.1f}" stroke="{colour}"/>'
                   f'<text x="{pad_l - 8}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#555">{v:+.0f}</text>')
    # late-series shading (slots 7-12)
    lx = pad_l + 6 * bw
    out.append(f'<rect x="{lx:.1f}" y="{pad_t}" width="{6 * bw:.1f}" height="{ih}" fill="#f4ecd8" opacity="0.7"/>'
               f'<text x="{lx + 3 * bw:.1f}" y="{pad_t + 14}" font-size="11" text-anchor="middle" fill="#8a6d1f">H1 window (slots 7–12)</text>')
    for i, r in enumerate(rows):
        x = pad_l + i * bw + 3
        d = r["delta"]
        top, bot = (y(d), y(0.0)) if d >= 0 else (y(0.0), y(d))
        colour = "#229954" if d > 0 else ("#c0392b" if d < 0 else "#888")
        out.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw - 6:.1f}" height="{max(bot - top, 1.5):.1f}" fill="{colour}"/>')
        label_y = top - 5 if d >= 0 else bot + 14
        out.append(f'<text x="{x + (bw - 6) / 2:.1f}" y="{label_y:.1f}" font-size="10" text-anchor="middle" fill="#333">{d:+.2f}</text>')
        out.append(f'<text x="{x + (bw - 6) / 2:.1f}" y="{pad_t + ih + 18}" font-size="11" text-anchor="middle" fill="#555">{r["slot"]}</text>')
        if r["adaptive_outcome"] == "draw":
            out.append(f'<text x="{x + (bw - 6) / 2:.1f}" y="{pad_t + ih + 32}" font-size="10" text-anchor="middle" fill="#1a5276">draw</text>')
    out.append(f'<text x="{pad_l + iw / 2:.0f}" y="{pad_t + ih + 42}" font-size="12" text-anchor="middle" fill="#333">slot (same seed / opponent / faction order for both arms)</text>')
    return "".join(out)


def main() -> int:
    qwen_dir, llama_dir = Path(sys.argv[1]), Path(sys.argv[2])
    series = []
    for batch_dir in (qwen_dir, llama_dir):
        results = json.loads((batch_dir / "e2_results.json").read_text())
        rows = paired(results)
        series.append({"batch": batch_dir.name,
                       "subject": results.get("config", {}).get("subject", batch_dir.name),
                       "rows": rows, "h1": h1(rows)})
    w, h = 880, 700
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<text x="60" y="34" font-size="19" font-weight="bold" fill="#222">The margin story: what adaptation bought, slot by slot</text>',
           f'<text x="60" y="54" font-size="12.5" fill="#555">Every E2 slot, both subjects. Green: adaptive out-margined its static twin on the paired slot. Red: it did not.</text>']
    svg.append(panel(series[0]["rows"], series[0]["subject"], series[0]["batch"], 70))
    svg.append(panel(series[1]["rows"], series[1]["subject"], series[1]["batch"], 390))
    svg.append("</svg>")
    out_dir = ROOT / "docs" / "highlights"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "margin-story.svg").write_text("".join(svg))
    (out_dir / "margin-story.json").write_text(json.dumps(
        {"series": series}, indent=1))
    for s in series:
        print(s["subject"], s["batch"], "H1", s["h1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
