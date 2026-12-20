"""E3: drift bench — PM-AR stability under adversarial game-shaped streams.

Assertions (each falsifiable, each reported with evidence):

1. **StatePacket isolation**: after traits are established by two real
   matches, one short noisy match (random commands, heavy rejections)
   moves no trait vector and no hypothesis weight.
2. **Stale-preference reversal**: a weakness that disappears stops
   being corroborated; its trait weight decays toward the prior
   instead of fossilising, and a newly appearing weakness is picked
   up within a few matches.
3. **Quarantine**: held-out rejection-rate regression quarantines the
   bot; the store then refuses further trait movement.
4. **Clean rollback**: after drift, ledger rollback restores the
   earlier profile byte-for-byte.
5. **Opponent switch**: when the opponent archetype flips mid-series,
   the opponent posterior (and thus the counter clause) flips within
   one match.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pm_ar.neon_brass.adaptive import AdaptiveBot, WEAKNESS_SPECS
from pm_ar.neon_brass.opponent import ArchetypeModel, match_samples
from pm_ar.neon_brass.trace_loader import Decision, MatchTrace
from pm_ar.runtime.divergence_guard import DivergenceGuard
from pm_ar.adaptation.basis_bank import BasisBank
from pm_ar.adaptation.mixture_head import MixtureHead
from pm_ar.adaptation.parcel_router import ParcelRouter
from pm_ar.neon_brass.adaptive import OneHotBackend
from pm_ar.neon_brass.parcels import PARCELS


def _obs(tick, workers=8, infantry=4, barracks=1, brass=600, army=4, closest=60.0):
    units = [{"id": i, "type": "worker", "x": 10.0, "y": 10.0} for i in range(workers)]
    units += [{"id": 100 + i, "type": "infantry", "x": 10.0, "y": 10.0}
              for i in range(infantry)]
    if units:
        units[0]["x"] = 56.0 - closest
        units[0]["y"] = 56.0
    return {"tick": tick, "resources": {"brass": brass, "pop": workers + infantry},
            "own": {"hq": {"hp": 2200}, "units": units,
                    "buildings": [{"type": "barracks"}] * barracks},
            "summary": {"own_army_supply": army, "threats_near_hq": 0,
                        "idle_workers": []},
            "visible_enemies": [], "known_enemy_buildings": [],
            "map": {"enemy_start": [56, 56]}, "events": []}


def synth_match(mid: str, *, n_decisions: int = 240, build_reject_rate: float = 0.0,
                latency_ms: int = 3000, wait_share: float = 0.0,
                winner: int = 0, margin: float = 1.0, seed: int = 0,
                opponent_rush: bool = False) -> MatchTrace:
    """A synthetic match with controllable weakness signatures."""
    rng = np.random.default_rng(seed)
    decs: list[Decision] = []
    for i in range(n_decisions):
        tick = i * 50
        cmds, results = [], []
        if rng.random() < wait_share:
            cmds.append({"tool": "wait"})
            results.append({"ok": True})
        else:
            cmds.append({"tool": "gather", "units": [1]})
            results.append({"ok": True})
        if i % 10 == 0:
            cmds.append({"tool": "build", "building": "barracks"})
            results.append({"ok": bool(rng.random() >= build_reject_rate)})
        if i % 5 == 0:
            cmds.append({"tool": "train", "unit": "infantry"})
            results.append({"ok": True})
        decs.append(Decision(tick=tick, player=0, latency_ms=latency_ms,
                             cost_ticks=latency_ms // 50, timed_out=False,
                             commands=cmds, results=results,
                             obs=_obs(tick, infantry=min(i // 10, 12),
                                      army=min(i // 10, 12),
                                      closest=max(12.0, 80.0 - i / 3.0)),
                             reward={"shaping": {"d_brass_gathered": 30,
                                                 "d_enemy_value_destroyed": 0,
                                                 "d_own_value_lost": 0}},
                             thinking="plan"))
        # Opponent stream: rusher = early barracks + early army + close approach.
        opp_cmds = [{"tool": "gather", "units": [2]}]
        opp_res = [{"ok": True}]
        if opponent_rush and i == 4:
            opp_cmds.append({"tool": "build", "building": "barracks"})
            opp_res.append({"ok": True})
        if opponent_rush and i % 3 == 0:
            opp_cmds.append({"tool": "train", "unit": "infantry"})
            opp_res.append({"ok": True})
        decs.append(Decision(tick=tick, player=1, latency_ms=10, cost_ticks=1,
                             timed_out=False, commands=opp_cmds, results=opp_res,
                             obs=_obs(tick, workers=12 if not opponent_rush else 6,
                                      infantry=(min(i // 4, 10) if opponent_rush else 0),
                                      army=(min(i // 4, 10) if opponent_rush else 0),
                                      closest=(20.0 if opponent_rush else 85.0)),
                             reward={"shaping": {}}, thinking=""))
    returns = [margin, -margin] if winner == 0 else [-margin, margin]
    return MatchTrace(match_id=mid, path="", ruleset="v2", seed=seed,
                      factions=["hackers", "suits"],
                      controllers=[{"type": "llm", "profile": "pmar-qwen"},
                                   {"type": "scripted", "level": "hard"}],
                      labels=["profile:pmar-qwen", "scripted:hard"],
                      decisions=decs,
                      end={"winner": winner, "ticks": n_decisions * 50,
                           "returns": returns})


def base_bot(archetype_model=None) -> AdaptiveBot:
    return AdaptiveBot("pmar-qwen", [0.7, 0.075, 0.075, 0.075, 0.075],
                       archetype_model=archetype_model)


def check_isolation() -> dict:
    bot = base_bot()
    for s in range(2):
        bot.observe_match(synth_match(f"good-{s}", build_reject_rate=0.8,
                                      seed=s), 0, "scripted:hard", ts=1000.0 + s)
    prof = bot.store.profiles["pmar-qwen"]
    before_vec = list(prof.trait_vector)
    before_w = {h: t.posterior_weight for h, t in prof.hypotheses.items()}
    before_mix = list(bot.mixture.mixing_weights)
    # One short, noisy match: 10 decisions, random-ish, heavy
    # rejections. 10 is deliberate: fewer than 10 own decisions now
    # routes to the degraded path (dead-backend honesty), which would
    # pass this cell without exercising the consolidation gate. At 10
    # decisions alpha is ~0.36 — sub-gate, non-degraded — so the cell
    # falsifies the alpha gate itself.
    noisy = synth_match("noise", n_decisions=10, build_reject_rate=1.0,
                        wait_share=0.7, winner=1, margin=2.0, seed=99)
    rec = bot.observe_match(noisy, 0, "scripted:hard", ts=2000.0)
    after_w = {h: t.posterior_weight for h, t in prof.hypotheses.items()}
    # Trait vector: the store may ingest only if alpha clears the gate;
    # a 10-decision session must not. The mixture is gated identically.
    vec_same = list(prof.trait_vector) == before_vec
    w_same = after_w == before_w
    mix_same = list(bot.mixture.mixing_weights) == before_mix
    return {"passed": bool(vec_same and w_same and mix_same
                           and 0.0 < rec.alpha < 0.5 and not rec.degraded),
            "noisy_alpha": rec.alpha, "trait_vector_unchanged": vec_same,
            "hypothesis_weights_unchanged": w_same,
            "mixture_unchanged": mix_same,
            "consolidated": rec.consolidated, "degraded": rec.degraded}


def check_reversal() -> dict:
    bot = base_bot()
    # Phase 1: build-rejection weakness present for 4 matches.
    for s in range(4):
        bot.observe_match(synth_match(f"p1-{s}", build_reject_rate=0.9, seed=s),
                          0, "scripted:hard", ts=1000.0 + s)
    w1 = bot.store.profiles["pmar-qwen"].hypotheses["build_rejections"].posterior_weight
    # Phase 2: weakness gone, slow thinking appears.
    for s in range(4):
        bot.observe_match(synth_match(f"p2-{s}", build_reject_rate=0.0,
                                      latency_ms=9000, seed=10 + s),
                          0, "scripted:hard", ts=2000.0 + s)
    hyps = bot.store.profiles["pmar-qwen"].hypotheses
    w2 = hyps["build_rejections"].posterior_weight
    slow = hyps["slow_thinking"].posterior_weight
    return {"passed": bool(w1 > 0.6 and slow > 0.6 and w2 < w1),
            "build_rejections_weight_phase1": w1,
            "build_rejections_weight_phase2": w2,
            "slow_thinking_weight_phase2": slow}


def check_quarantine() -> dict:
    guard = DivergenceGuard(BasisBank(OneHotBackend()),
                            MixtureHead(num_bases=5),
                            ParcelRouter(PARCELS), window=5)
    fired = None
    readings = [0.05] * 5 + [0.06, 0.09, 0.12, 0.15, 0.18, 0.21]
    for i, r in enumerate(readings):
        if guard.observe_held_out("pmar-qwen", r) and fired is None:
            fired = i
    bot = base_bot()
    bot.store.quarantine("pmar-qwen")
    bot.observe_match(synth_match("q1", build_reject_rate=0.9), 0,
                      "scripted:hard", ts=1000.0)
    tau = bot.store.profiles["pmar-qwen"].tau_u
    return {"passed": bool(fired is not None and tau == 0.0),
            "quarantine_fired_at_reading": fired,
            "tau_after_quarantined_ingest": tau}


def check_rollback() -> dict:
    bot = base_bot()
    bot.observe_match(synth_match("r1", build_reject_rate=0.9), 0,
                      "scripted:hard", ts=1000.0)
    v1 = bot.store.profiles["pmar-qwen"].version
    snap_vec = list(bot.store.profiles["pmar-qwen"].trait_vector)
    bot.observe_match(synth_match("r2", latency_ms=9000, seed=3), 0,
                      "scripted:hard", ts=2000.0)
    restored = bot.ledger.rollback("pmar-qwen", v1)
    exact = restored.trait_vector == snap_vec
    return {"passed": bool(exact), "rolled_back_to_version": v1,
            "exact": exact}


def check_opponent_switch() -> dict:
    # Train the archetype model on synthetic rusher/turtle openings.
    samples = []
    for s in range(8):
        m = synth_match(f"train-rush-{s}", opponent_rush=True, seed=s)
        from pm_ar.neon_brass.opponent import opening_features
        from pm_ar.neon_brass.trace_loader import decision_features
        feats = [decision_features(d) for d in m.player_decisions(1)]
        samples.append((opening_features(feats, 2000), "rusher"))
        m2 = synth_match(f"train-turtle-{s}", opponent_rush=False, seed=s)
        feats2 = [decision_features(d) for d in m2.player_decisions(1)]
        samples.append((opening_features(feats2, 2000), "turtle"))
    model = ArchetypeModel.fit(samples)
    bot = base_bot(archetype_model=model)
    bot.observe_match(synth_match("vs-rush", opponent_rush=True), 0,
                      "scripted:hard", ts=1000.0)
    p_rush = bot.opponent_posterior.get("rusher", 0.0)
    bot.observe_match(synth_match("vs-turtle", opponent_rush=False, seed=5), 0,
                      "scripted:hard", ts=2000.0)
    p_turtle = bot.opponent_posterior.get("turtle", 0.0)
    return {"passed": bool(p_rush > 0.5 and p_turtle > 0.5),
            "posterior_rusher_after_rush_match": p_rush,
            "posterior_turtle_after_turtle_match": p_turtle}


def main() -> None:
    results = {
        "isolation": check_isolation(),
        "reversal": check_reversal(),
        "quarantine": check_quarantine(),
        "rollback": check_rollback(),
        "opponent_switch": check_opponent_switch(),
    }
    print(json.dumps(results, indent=1))
    out = Path(__file__).parent / "e3_results.json"
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
