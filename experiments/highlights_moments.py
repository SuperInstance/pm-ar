"""Highlight: board-state diagrams for the four captioned moments.

Reads docs/highlights/moments.json (extracted on the Thor from the
match traces: each player's latest decision observation at-or-before
the frame tick) and renders one SVG state diagram per moment. These
diagrams are reconstructions from recorded observations, labelled as
such; the game-rendered frames (experiments/highlights_frames.py)
are the primary visuals and the diagrams are their cross-check.

Usage: python3 experiments/highlights_moments.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HL = ROOT / "docs" / "highlights"
COLOURS = ["#1565c0", "#c62828"]


def diagram(m: dict) -> str:
    scale = 10
    pad_l, pad_t, pad_b = 50, 96, 86
    w = pad_l + 72 * scale + 30
    h = pad_t + 72 * scale + pad_b

    def x(v):
        return pad_l + v * scale

    def y(v):
        return pad_t + v * scale

    obs = m["obs_at_frame"]
    labels = m["player_labels"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<text x="{pad_l}" y="30" font-size="17" font-weight="bold" fill="#222">{m["title"]}</text>',
           f'<text x="{pad_l}" y="52" font-size="12" fill="#555">{m["batch"]} · {m["match_id"]} · frame tick {m["frame_tick"]} (observations at ticks {m["obs_ticks"]["0"]} / {m["obs_ticks"]["1"]})</text>',
           f'<text x="{pad_l}" y="70" font-size="12" fill="#555">P0 {labels[0]} (blue) vs P1 {labels[1]} (red)</text>',
           f'<text x="{pad_l}" y="86" font-size="11" fill="#777">circle worker · triangle infantry · square tank/other · star HQ · diamond mast</text>',
           f'<rect x="{pad_l}" y="{pad_t}" width="{72 * scale}" height="{72 * scale}" fill="#f5f0e1" stroke="#999"/>']
    for g in range(0, 73, 12):
        out.append(f'<line x1="{x(g)}" y1="{pad_t}" x2="{x(g)}" y2="{pad_t + 72 * scale}" stroke="#ddd"/>'
                   f'<line x1="{pad_l}" y1="{y(g)}" x2="{pad_l + 72 * scale}" y2="{y(g)}" stroke="#ddd"/>')
    # masts (from P0 obs; positions are map-fixed)
    for mast in obs["0"].get("masts", []):
        mx, my = x(mast["x"]), y(mast["y"])
        out.append(f'<polygon points="{mx},{my - 8} {mx + 8},{my} {mx},{my + 8} {mx - 8},{my}" fill="none" stroke="#666" stroke-width="1.5"/>')
    for p in ("0", "1"):
        o = obs[p]
        col = COLOURS[int(p)]
        for b in o["buildings"]:
            alpha = "0.55" if b.get("done") else "0.25"
            out.append(f'<rect x="{x(b["x"]) - 10:.0f}" y="{y(b["y"]) - 10:.0f}" width="20" height="20" fill="{col}" fill-opacity="{alpha}" stroke="#222" stroke-width="0.5"/>')
        hq = o["hq"]
        hx, hy = x(hq["x"]), y(hq["y"])
        pts = []
        for k in range(10):
            import math
            r = 11 if k % 2 == 0 else 4.5
            ang = -math.pi / 2 + k * math.pi / 5
            pts.append(f"{hx + r * math.cos(ang):.1f},{hy + r * math.sin(ang):.1f}")
        label_x = hx + 16 if hx < pad_l + 360 else hx - 16
        anchor = "start" if hx < pad_l + 360 else "end"
        out.append(f'<polygon points="{" ".join(pts)}" fill="{col}" stroke="#222" stroke-width="0.8"/>'
                   f'<text x="{label_x:.0f}" y="{hy - 14:.0f}" font-size="11" text-anchor="{anchor}" fill="#222">P{p} HQ {hq["hp"]}/{hq["max_hp"]}</text>')
        for u in o["units"]:
            ux, uy = x(u["x"]), y(u["y"])
            if u["type"] == "worker":
                out.append(f'<circle cx="{ux:.0f}" cy="{uy:.0f}" r="4" fill="{col}" stroke="#222" stroke-width="0.5"/>')
            elif u["type"] == "infantry":
                out.append(f'<polygon points="{ux:.0f},{uy - 6:.0f} {ux + 5:.0f},{uy + 4:.0f} {ux - 5:.0f},{uy + 4:.0f}" fill="{col}" stroke="#222" stroke-width="0.5"/>')
            else:
                out.append(f'<rect x="{ux - 5:.0f}" y="{uy - 5:.0f}" width="10" height="10" fill="{col}" stroke="#222" stroke-width="0.5"/>')
    foot = [
        f'At frame tick: P0 pop {obs["0"]["pop"]}, army {obs["0"]["army_count"]} ({obs["0"]["army_hp"]} hp), workers {obs["0"]["worker_count"]} · P1 pop {obs["1"]["pop"]}, army {obs["1"]["army_count"]} ({obs["1"]["army_hp"]} hp), workers {obs["1"]["worker_count"]}.',
        "State diagram reconstructed from decision observations in the match trace — not a game screenshot.",
        f'replay_sha256 {m["replay_sha256"]} · final_state_hash {m["final_hash_hex"]}',
    ]
    for i, line in enumerate(foot):
        out.append(f'<text x="{pad_l}" y="{pad_t + 72 * scale + 24 + i * 18}" font-size="11.5" fill="#444">{line}</text>')
    out.append("</svg>")
    return "".join(out)


def main() -> int:
    moments = json.loads((HL / "moments.json").read_text())
    for m in moments:
        path = HL / f'moment-{m["key"]}-state.svg'
        path.write_text(diagram(m))
        print("wrote", path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
