"""Tests for the Neon Brass adapter layer (synthetic traces, deterministic)."""
import json

import numpy as np
import pytest

from pm_ar.neon_brass.adaptive import AdaptiveBot, signature_scores
from pm_ar.neon_brass.opponent import (ArchetypeModel, archetype_of,
                                       opening_features)
from pm_ar.neon_brass.parcels import parcel_of, parcel_stream
from pm_ar.neon_brass.strategy_bases import (BASE_NAMES, check_prompt,
                                            kl_divergence, synthesise_prompt)
from pm_ar.neon_brass.trace_loader import (MatchTrace, command_traces,
                                          decision_features, decision_traces)


def _obs(tick, workers=4, infantry=0, barracks=0, brass=500, enemies=0,
         threats=0, army=0, closest=80.0):
    units = [{"id": i, "type": "worker", "x": 10.0, "y": 10.0} for i in range(workers)]
    units += [{"id": 100 + i, "type": "infantry", "x": 10.0, "y": 10.0}
              for i in range(infantry)]
    if units:
        units[0]["x"] = 56.0 - closest
        units[0]["y"] = 56.0
    return {
        "tick": tick, "resources": {"brass": brass, "pop": workers + infantry},
        "own": {"hq": {"hp": 2200}, "units": units,
                "buildings": [{"type": "barracks"}] * barracks},
        "summary": {"own_army_supply": army, "threats_near_hq": threats,
                    "idle_workers": []},
        "visible_enemies": [{}] * enemies,
        "known_enemy_buildings": [],
        "map": {"enemy_start": [56, 56]},
        "events": [],
    }


def _match(mid="m1", winner=0, ticks=12000, rejected_builds=False):
    from pm_ar.neon_brass.trace_loader import Decision
    decs = []
    for i, tick in enumerate(range(0, ticks, 50)):
        cmds = [{"tool": "gather", "units": [1]}]
        results = [{"ok": True}]
        if tick == 500:
            cmds.append({"tool": "build", "building": "barracks"})
            results.append({"ok": not rejected_builds})
        if tick >= 1000:
            cmds.append({"tool": "train", "unit": "infantry"})
            results.append({"ok": True})
        decs.append(Decision(
            tick=tick, player=0, latency_ms=3000, cost_ticks=60,
            timed_out=False, commands=cmds, results=results,
            obs=_obs(tick, workers=min(4 + tick // 500, 10),
                     infantry=max(0, (tick - 1000) // 300),
                     barracks=1 if tick >= 500 else 0,
                     army=max(0, (tick - 1000) // 300),
                     closest=max(10.0, 80.0 - tick / 50.0)),
            reward={"shaping": {"d_brass_gathered": 30,
                                "d_enemy_value_destroyed": 0,
                                "d_own_value_lost": 0}},
            thinking="plan"))
        decs.append(Decision(
            tick=tick, player=1, latency_ms=10, cost_ticks=1,
            timed_out=False, commands=[{"tool": "gather", "units": [2]}],
            results=[{"ok": True}], obs=_obs(tick),
            reward={"shaping": {}}, thinking=""))
    return MatchTrace(
        match_id=mid, path="", ruleset="v2", seed=1,
        factions=["hackers", "suits"],
        controllers=[{"type": "llm", "profile": "qwen35-rusher"},
                     {"type": "scripted", "level": "hard"}],
        labels=["profile:qwen35-rusher", "scripted:hard"],
        decisions=decs,
        end={"winner": winner, "ticks": ticks, "returns": [1.5, -1.0]})


def test_parcel_classification():
    assert parcel_of({"barracks": 0, "army_supply": 0}) == "opening_economy"
    assert parcel_of({"barracks": 1, "army_supply": 2}) == "expansion"
    assert parcel_of({"barracks": 1, "army_supply": 4, "visible_enemies": 2}) == "skirmish"
    assert parcel_of({"barracks": 1, "army_supply": 14, "closest_approach": 10}) == "siege"
    assert parcel_of({"barracks": 1, "army_supply": 3, "threats_near_hq": 2}) == "retreat"


def test_turn_trace_conversion_rejection_signal():
    m = _match(rejected_builds=True)
    traces = decision_traces(m, 0, parcel_of=parcel_of)
    assert traces
    assert any(t.user_edit_diff and "build" in t.user_edit_diff for t in traces)
    assert all(t.intent_parcel in ("opening_economy", "expansion", "skirmish",
                                   "siege", "retreat") for t in traces)
    # Command grain: successful builds are visible as chosen=build turns
    # (the contradiction evidence a dominant-tool summary would hide).
    m2 = _match(rejected_builds=False)
    ctraces = command_traces(m2, 0, parcel_of=parcel_of)
    builds = [t for t in ctraces if t.chosen == "build"]
    assert builds and all(t.user_edit_diff is None for t in builds)


def test_opening_features_shape():
    m = _match()
    feats = [decision_features(d) for d in m.player_decisions(0)]
    of = opening_features(feats, 2000)
    assert of["first_barracks_tick"] == 500
    assert of["workers_2000"] >= 8
    assert 0.0 <= of["gather_share"] <= 1.0


def test_archetype_model_posterior():
    samples = []
    for arch, base in [("rusher", 300), ("turtle", 1500)]:
        for i in range(6):
            feats = {k: 0.0 for k in
                     ["first_barracks_tick", "workers_1000", "workers_2000",
                      "infantry_1000", "infantry_2000", "army_2000", "brass_1000",
                      "gather_share", "train_share", "build_share", "move_share",
                      "closest_2000", "first_contact_tick", "decisions_2000",
                      "rejection_rate", "median_latency"]}
            feats["first_barracks_tick"] = base + i * 10
            feats["workers_2000"] = 7 if arch == "rusher" else 13
            samples.append((feats, arch))
    model = ArchetypeModel.fit(samples)
    probe = dict(samples[0][0])
    assert model.predict(probe) == "rusher"
    post = model.posterior(probe)
    assert abs(sum(post.values()) - 1.0) < 1e-9


def test_strategy_synthesis_and_gate():
    w = [0.7, 0.075, 0.075, 0.075, 0.075]
    prompt = synthesise_prompt(w, opponent_posterior={"rusher": 0.9})
    assert "Rush" in prompt
    assert "early infantry attack" in prompt
    ok, reasons = check_prompt(prompt)
    assert ok, reasons
    ok2, reasons2 = check_prompt("Wait quietly and do nothing.")
    assert not ok2 and reasons2


def test_adaptive_bot_series_step():
    base = [0.7, 0.075, 0.075, 0.075, 0.075]
    bot = AdaptiveBot("pmar-qwen", base)
    rec = bot.observe_match(_match(winner=0), player=0,
                            opponent_label="scripted:hard", ts=1000.0)
    assert rec.outcome == "win"
    assert rec.alpha > 0.5
    assert abs(sum(rec.weights_after) - 1.0) < 1e-9
    assert rec.kl_from_prior >= 0.0
    assert not rec.gate_veto
    # A loss moves weights away from the losing signature.
    rec2 = bot.observe_match(_match(mid="m2", winner=1), player=0,
                             opponent_label="scripted:hard", ts=2000.0)
    assert rec2.outcome == "loss"
    assert rec2.weights_after != rec.weights_after
    # Ledger recorded cold start + both steps (cold start is v1 so
    # rollback can target the pristine prior).
    hist = bot.ledger.history("pmar-qwen")
    assert len(hist) == 3
    assert hist[0].reason == "cold start"


def test_signature_scores_bounds():
    m = _match()
    feats = [decision_features(d) for d in m.player_decisions(0)]
    sig = signature_scores(feats)
    assert set(sig) == set(BASE_NAMES)
    assert all(0.0 <= v <= 1.0 for v in sig.values())


def test_kl_divergence_zero_at_prior():
    w = [0.2] * 5
    assert kl_divergence(w, w) == pytest.approx(0.0, abs=1e-9)
    assert archetype_of("scripted:hard") == "scripted"
    assert archetype_of("profile:llama32-turtle") == "turtle"
