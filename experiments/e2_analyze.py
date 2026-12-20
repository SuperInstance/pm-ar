#!/usr/bin/env python3
"""E2 series analysis + league standings generation.

Reads a finished E2 batch (e2_results.json + pmar_state.json + replays)
and emits:
  1. a markdown results summary (stdout or --md-out)
  2. optionally the league-format standings JSON the plane exporter
     consumes (results/<batch>-standings.json), with winner/hash read
     from the replay files themselves (authoritative), W-D-L table over
     verified-ok matches only (the exporter's cross-check basis).

Usage (on Thor):
  python3 e2_analyze.py --batch pmar-ab-20261219 --subject qwen \
      --md-out experiments/e2_qwen_results.md --standings
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SYSTEM = Path("/home/caseydigennaro/neon-brass-thor/system")
ARCH = ["rusher", "turtle", "balanced", "harasser", "sieger"]


def wdl(entries):
    w = sum(1 for e in entries if e.get("outcome") == "win")
    d = sum(1 for e in entries if e.get("outcome") == "draw")
    l = sum(1 for e in entries if e.get("outcome") == "loss")
    f = sum(1 for e in entries if e.get("outcome") == "failed")
    return w, d, l, f


def rej(entries):
    cmds = sum(e.get("commands", 0) for e in entries)
    r = sum(e.get("rejected", 0) for e in entries)
    return (r / cmds) if cmds else 0.0, cmds, r


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def fmt_wdl(t):
    w, d, l, f = t
    s = f"{w}-{d}-{l}"
    return s + (f" (+{f} failed)" if f else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--standings", action="store_true",
                    help="write results/<batch>-standings.json")
    args = ap.parse_args()

    batch_dir = SYSTEM / "results" / "batches" / args.batch
    results = json.loads((batch_dir / "e2_results.json").read_text())
    state = json.loads((batch_dir / "pmar_state.json").read_text())
    slots = results["slots"]
    ad = [s for s in slots if s["arm"] == "adaptive"]
    st = [s for s in slots if s["arm"] == "static"]
    opps = sorted({s["opponent"] for s in slots})

    lines = []
    L = lines.append
    L(f"# E2 results — {args.subject} ({state.get('model')})")
    L("")
    L(f"Batch `{args.batch}` · started {results.get('started')} · "
      f"slots recorded {len(slots)}/24 · "
      f"verified {sum(1 for s in slots if s.get('verified'))}/{len(slots)}")
    L("")
    L("Design: 12 slots (seeds 1-3 × opponents scripted:hard, "
      "gemma-sft-balanced × faction orders hs/sh), adaptive + static per "
      "slot, v2 @12,000 ticks. Subject is player 0 in every match. "
      "Margin = subject returns − opponent returns. Every match counted "
      "only after replay re-verification to the same final hash.")
    L("")
    L("## Headline (pre-registered H1–H3)")
    L("")
    half = len(ad) // 2
    ad2, st2 = ad[half:], st[half:]
    h1_ad, h1_st = mean([s["margin"] for s in ad2]), mean([s["margin"] for s in st2])
    L(f"- **H1** (adaptive late-series mean margin > static): adaptive "
      f"{h1_ad:+.3f} vs static {h1_st:+.3f} over slots {half+1}-{len(ad)} → "
      f"**{'PASS' if h1_ad > h1_st else 'FAIL'}**")
    r1 = rej(ad[:half])[0]
    r2 = rej(ad[half:])[0]
    L(f"- **H2** (adaptive command-rejection rate declines): first half "
      f"{r1:.3f} → second half {r2:.3f} → **{'PASS' if r2 < r1 else 'FAIL'}**")
    wa, ws = wdl(ad), wdl(st)
    score_a = wa[0] + 0.5 * wa[1]
    score_s = ws[0] + 0.5 * ws[1]
    L(f"- **H3** (adaptive W-D-L ≥ static): adaptive {fmt_wdl(wa)} "
      f"(score {score_a}) vs static {fmt_wdl(ws)} (score {score_s}) → "
      f"**{'PASS' if score_a >= score_s else 'FAIL'}**")
    L("")
    L("## W-D-L")
    L("")
    L("| arm | overall | " + " | ".join(opps) + " |")
    L("|---|---|" + "---|" * len(opps))
    for name, arm in (("adaptive", ad), ("static", st)):
        row = [name, fmt_wdl(wdl(arm))]
        for o in opps:
            row.append(fmt_wdl(wdl([s for s in arm if s["opponent"] == o])))
        L("| " + " | ".join(row) + " |")
    L("")
    L("## Paired slots (same seed/opponent/faction)")
    L("")
    L("| slot | seed | opponent | faction | adaptive | static | margin Δ (ad−st) |")
    L("|---|---|---|---|---|---|---|")
    by_slot = {}
    for s in slots:
        by_slot.setdefault(s["slot"], {})[s["arm"]] = s
    paired_wins = paired_losses = paired_ties = 0
    for idx in sorted(by_slot):
        a, s = by_slot[idx].get("adaptive"), by_slot[idx].get("static")
        if not a or not s:
            L(f"| {idx} | ? | ? | ? | {'present' if a else 'MISSING'} | "
              f"{'present' if s else 'MISSING'} | — |")
            continue
        dm = a["margin"] - s["margin"]
        rank = {"win": 2, "draw": 1, "loss": 0, "failed": -1}
        if rank[a["outcome"]] > rank[s["outcome"]]:
            paired_wins += 1
        elif rank[a["outcome"]] < rank[s["outcome"]]:
            paired_losses += 1
        else:
            paired_ties += 1
        L(f"| {idx} | {a['seed']} | {a['opponent']} | {a['faction_order']} | "
          f"{a['outcome']} ({a['margin']:+.2f}) | {s['outcome']} ({s['margin']:+.2f}) | "
          f"{dm:+.2f} |")
    L("")
    L(f"Paired outcome comparison: adaptive better in {paired_wins} slots, "
      f"worse in {paired_losses}, tied in {paired_ties}. Mean margin Δ "
      f"{mean([by_slot[i]['adaptive']['margin'] - by_slot[i]['static']['margin'] for i in by_slot if 'adaptive' in by_slot[i] and 'static' in by_slot[i]]):+.3f}.")
    L("")
    L("## Command rejection")
    L("")
    for name, arm in (("adaptive", ad), ("static", st)):
        rate, cmds, r = rej(arm)
        L(f"- {name}: {rate:.3f} overall ({r}/{cmds} commands), mean build-rejection "
          f"{mean([s.get('build_rejection_rate', 0) for s in arm]):.3f}, mean median "
          f"latency {mean([s.get('median_latency_ms', 0) for s in arm]):.0f} ms")
        for o in opps:
            rate_o, cmds_o, r_o = rej([s for s in arm if s["opponent"] == o])
            L(f"  - vs {o}: {rate_o:.3f} ({r_o}/{cmds_o})")
    L("")
    L("Adaptive rejection by slot: " + ", ".join(
        f"s{s['slot']}={s.get('rejection_rate', 0):.3f}" for s in ad))
    L("")
    L("## Adaptation trajectory")
    L("")
    w = state["weights"]
    base = state["base_weights"]
    kl = sum(w[k] * math.log(w[k] / base[k]) for k in w if w[k] > 0)
    l2 = math.sqrt(sum((w[k] - base[k]) ** 2 for k in w))
    L(f"- Final mixture weights: " + ", ".join(f"{k}={w[k]:.3f}" for k in ARCH))
    L(f"- Prior (base) weights: " + ", ".join(f"{k}={base[k]:.3f}" for k in ARCH))
    L(f"- KL(final‖prior) recomputed {kl:.4f} (state records "
      f"{state.get('kl_from_prior')}); L2 {l2:.4f} (state {state.get('l2_from_prior')}); "
      f"budgets KL≤{state['budget']['max_kl_from_prior']}, L2≤{state['budget']['max_adapter_l2']}")
    L(f"- Ledger version reached: {state.get('ledger_version')} · step "
      f"{state.get('step')} · degraded now: {state.get('degraded')} · "
      f"prompt distance from base: {state.get('prompt_distance_from_base')}")
    degraded = [s for s in ad if (s.get("adaptation") or {}).get("degraded")]
    L(f"- Degraded steps: {len(degraded)}"
      + (": " + "; ".join(f"slot {s['slot']} ({(s.get('adaptation') or {}).get('failure_reason')})" for s in degraded) if degraded else ""))
    vetoes = [s for s in ad if (s.get("adaptation") or {}).get("gate_veto")]
    L(f"- Gate vetoes: {len(vetoes)}"
      + (f" (slots {[s['slot'] for s in vetoes]})" if vetoes else ""))
    gv = [s for s in ad if (s.get("adaptation") or {}).get("guard_violations")]
    L(f"- Guard violations: {len(gv)}"
      + (f" (slots {[s['slot'] for s in gv]})" if gv else ""))
    L(f"- Consolidated steps: {sum(1 for s in ad if (s.get('adaptation') or {}).get('consolidated'))}/{len(ad)}")
    L("")
    L("| slot | opponent | outcome | weights after (rusher/turtle/balanced/harasser/sieger) | KL | α |")
    L("|---|---|---|---|---|---|")
    for s in ad:
        a = s.get("adaptation") or {}
        wa_ = a.get("weights_after") or []
        if isinstance(wa_, dict):
            wa_ = [wa_.get(k, float("nan")) for k in ARCH]
        wstr = "/".join(f"{v:.2f}" for v in wa_) if wa_ else "—"
        L(f"| {s['slot']} | {s['opponent']} | {s['outcome']} | {wstr} | "
          f"{a.get('kl_from_prior', float('nan')):.3f} | {a.get('alpha', float('nan')):.3f} |")
    L("")
    L(f"Final adaptive prompt: \"{state.get('prompt')}\"")
    L("")
    # Sieger-lead confound accounting (qwen series ran the pre-fix sieger
    # lead: sieger-dominant generations were consensus-gate-vetoed).
    si = ARCH.index("sieger")
    def sieger_after(s):
        a = s.get("adaptation") or {}
        wa_ = a.get("weights_after") or []
        if isinstance(wa_, dict):
            return wa_.get("sieger")
        return wa_[si] if len(wa_) > si else None
    def sieger_before(s):
        a = s.get("adaptation") or {}
        wb = a.get("weights_before") or []
        if isinstance(wb, dict):
            return wb.get("sieger")
        return wb[si] if len(wb) > si else None
    sieger_moves = []
    for s in ad:
        sb, sa = sieger_before(s), sieger_after(s)
        if sb is not None and sa is not None:
            sieger_moves.append((s["slot"], sa - sb,
                                 bool((s.get("adaptation") or {}).get("gate_veto"))))
    L("### Sieger-ward movement (pre-fix sieger-lead confound check)")
    L("")
    L("- Sieger weight by step: prior "
      f"{base['sieger']:.3f} → " + ", ".join(
          f"s{s['slot']}={sieger_after(s):.3f}" for s in ad
          if sieger_after(s) is not None))
    vetoed_sieger = [m for m in sieger_moves if m[2] and m[1] > 0]
    L(f"- Steps with sieger-ward movement: "
      f"{sum(1 for m in sieger_moves if m[1] > 0)}/{len(sieger_moves)}; "
      f"gate-vetoed steps: {sum(1 for m in sieger_moves if m[2])}; "
      f"vetoed sieger-ward steps: {len(vetoed_sieger)}"
      + (f" (slots {[m[0] for m in vetoed_sieger]})" if vetoed_sieger else ""))
    L("- Confound status: " + (
        "sieger-ward adaptation was structurally blocked in this series "
        "(vetoed sieger-ward steps present); H1/H2 read with that named."
        if vetoed_sieger else
        "no sieger-ward step was vetoed; the pre-fix sieger lead did not "
        "bind in this series (veto requires a sieger-dominant generation)."))
    L("")
    L("## Verification & integrity")
    L("")
    unver = [s for s in slots if not s.get("verified")]
    L(f"- Runner replay-verified: {len(slots) - len(unver)}/{len(slots)}"
      + (f"; unverified: {[s['match_id'] for s in unver]}" if unver else ""))
    L(f"- Harness sha256 (series): {results.get('serving', {}).get('harness_sha256')}")
    L(f"- Events: {results.get('events')}")
    L(f"- Wall time total: {sum(s.get('wall_s', 0) for s in slots) / 3600:.2f} h "
      f"(mean {mean([s.get('wall_s', 0) for s in slots]):.0f} s/match)")
    end_reasons = {}
    for s in slots:
        end_reasons[s.get("end_reason")] = end_reasons.get(s.get("end_reason"), 0) + 1
    L(f"- End reasons: {end_reasons}")
    L("")

    md = "\n".join(lines)
    if args.md_out:
        Path(args.md_out).write_text(md)
        print(f"wrote {args.md_out}")
    else:
        print(md)

    if args.standings:
        recent = []
        table = {}
        def bump(seat, k):
            e = table.setdefault(seat, {"seat": seat, "played": 0, "wins": 0,
                                        "losses": 0, "draws": 0, "ticks": 0,
                                        "timeouts": 0, "errors": 0, "commands": 0,
                                        "decisions": 0})
            e[k] += 1
        for s in slots:
            mid = s["match_id"]
            replay_path = batch_dir / "replays" / f"{mid}.replay.json"
            trace_path = batch_dir / f"{mid}.jsonl"
            winner = s.get("winner")
            fhash = s.get("final_hash_hex")
            if replay_path.exists():
                rep = json.loads(replay_path.read_text())
                winner = rep.get("winner")
                fhash = rep.get("final_hash_hex")
            ok = bool(s.get("verified")) and s.get("outcome") != "failed"
            subj_seat = f"profile:pmar-{args.subject}-{s['arm']}"
            opp_seat = s["opponent"] if s["opponent"].startswith("scripted:") \
                else f"profile:{s['opponent']}"
            recent.append({
                "match_id": mid,
                "seats": [subj_seat, opp_seat],
                "winner": winner,
                "ticks": s.get("ticks"),
                "status": "ok" if s.get("outcome") != "failed" else "failed",
                "final_hash_hex": fhash,
                "trace": str(trace_path),
                "replay": str(replay_path),
                "verified": bool(s.get("verified")),
            })
            if ok:
                seats = [subj_seat, opp_seat]
                for i, seat in enumerate(seats):
                    e = table.setdefault(seat, {"seat": seat, "played": 0, "wins": 0,
                                                "losses": 0, "draws": 0, "ticks": 0,
                                                "timeouts": 0, "errors": 0,
                                                "commands": 0, "decisions": 0})
                    e["played"] += 1
                    e["ticks"] += s.get("ticks") or 0
                    if winner == 2 or winner is None:
                        e["draws"] += 1
                    elif winner == i:
                        e["wins"] += 1
                    else:
                        e["losses"] += 1
                    if i == 0:
                        e["commands"] += s.get("commands", 0)
                        e["decisions"] += s.get("decisions", 0)
        standings = []
        for e in table.values():
            e["avg_latency_ms"] = 0.0
            e["avg_ticks"] = (e["ticks"] / e["played"]) if e["played"] else 0
            e["win_rate"] = round(e["wins"] / e["played"], 3) if e["played"] else 0.0
            standings.append(e)
        standings.sort(key=lambda e: (-e["wins"], e["seat"]))
        doc = {
            "standings": standings,
            "recent_matches": recent,
            "raw_stats": {"matches": len(recent),
                          "ok": sum(1 for r in recent if r["status"] == "ok"),
                          "failed": sum(1 for r in recent if r["status"] != "ok")},
            "batch_dir": str(batch_dir),
            "verify": {"checked": len(recent),
                       "passed": sum(1 for r in recent if r["verified"])},
            "batch_id": args.batch,
            "seeds": 3,
            "max_ticks": 12000,
            "ruleset": "v2",
        }
        out_path = SYSTEM / "results" / f"{args.batch}-standings.json"
        out_path.write_text(json.dumps(doc, indent=1))
        print(f"wrote {out_path} ({len(recent)} matches, "
              f"{doc['verify']['passed']} verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
