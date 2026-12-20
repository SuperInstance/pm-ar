"""Unit tests for experiments/e2_standings.py (E2 -> league standings).

Synthetic batches only: fabricated e2_results.json + bookend traces +
replays in the real schemas. Verification is injected (recorded mode
or a fake Godot), so nothing here needs the Thor or Godot.
"""
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "e2_standings",
    Path(__file__).resolve().parent.parent / "experiments" / "e2_standings.py")
ES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ES)

LEAGUE_TOP_KEYS = {"standings", "recent_matches", "raw_stats", "batch_dir",
                   "verify", "batch_id", "league_exit", "seeds",
                   "max_ticks", "ruleset"}
RECENT_KEYS = {"match_id", "seats", "winner", "ticks", "status",
               "final_hash_hex", "trace", "replay", "verified"}
ROW_KEYS = {"seat", "played", "wins", "losses", "draws", "ticks",
            "timeouts", "errors", "commands", "decisions",
            "avg_latency_ms", "avg_ticks", "win_rate"}
RAW_KEYS = {"matches", "ok", "failed", "avg_match_ticks",
            "avg_match_minutes", "avg_wall_ms", "draws", "by_controller",
            "by_faction", "by_pairing", "verify", "rulesets",
            "end_reasons", "by_map"}


def _players(subj_lat=1000.0, opp_lat=0.0):
    return [
        {"controller": "llm", "decisions": 100, "timeouts": 1,
         "errors": 0, "avg_latency_ms": subj_lat, "avg_cost_ticks": 20.0,
         "total_cost_ticks": 2000, "commands": 90, "rejected": 9,
         "dropped": 0, "orders_mode": "strategy", "orders": 0},
        {"controller": "llm", "decisions": 80, "timeouts": 0,
         "errors": 0, "avg_latency_ms": opp_lat, "avg_cost_ticks": 0.0,
         "total_cost_ticks": 0, "commands": 70, "rejected": 7,
         "dropped": 0, "orders_mode": "strategy", "orders": 0},
    ]


def _controllers(arm, opponent):
    subj = {"type": "llm", "profile": f"pmar-qwen-{arm}",
            "model": "qwen3.5:9b", "strategy": "Rush. Base prompt."}
    if opponent.startswith("scripted:"):
        opp = {"type": "scripted", "level": opponent.split(":", 1)[1]}
    else:
        opp = {"type": "llm", "profile": opponent,
               "model": "neon-brass-gemma"}
    return [subj, opp]


def add_match(batch: Path, slot: int, arm: str, opponent: str,
              winner: int, *, verified=True, ruleset="v2",
              hash_override=None, failed=False):
    mid = (f"pmar-{arm}_vs_{opponent.replace(':', '-')}"
           f"__hs__s{slot}")
    fhash = hash_override or f"{slot:016x}"
    entry = {"slot": slot, "arm": arm, "match_id": mid, "seed": slot,
             "opponent": opponent, "faction_order": "hs",
             "wall_s": 400.0, "exit_code": 0, "killed_backend": False}
    if failed:
        entry.update({"outcome": "failed", "margin": 0.0,
                      "verified": False, "decisions": 0,
                      "rejection_rate": 0.0, "median_latency_ms": 0})
        return entry
    ctrls = _controllers(arm, opponent)
    config = {"max_ticks": 12000, "ruleset": ruleset, "seed": slot,
              "match_id": mid,
              "players": [{"faction": "hackers", "controller": ctrls[0]},
                          {"faction": "suits", "controller": ctrls[1]}]}
    start = {"v": 1, "match_id": mid, "type": "match_start",
             "config": config, "seed": slot,
             "factions": ["hackers", "suits"], "controllers": ctrls,
             "ruleset": ruleset, "map_name": "district_two"}
    end = {"v": 1, "match_id": mid, "type": "match_end",
           "winner": winner, "ticks": 8000,
           "returns": [1.0, -1.0] if winner == 0 else [-1.0, 1.0],
           "wall_ms": 400000, "final_hash_hex": fhash,
           "players": _players(), "end_reason": "hq"}
    (batch / f"{mid}.jsonl").write_text(
        json.dumps(start) + "\n" + json.dumps(end) + "\n")
    (batch / "replays").mkdir(exist_ok=True)
    (batch / "replays" / f"{mid}.replay.json").write_text(json.dumps({
        "v": 1, "config": config, "actions": [], "final_hash_hex": fhash,
        "ticks": 8000, "winner": winner, "map_name": "district_two"}))
    outcome = {0: "win", 1: "loss", 2: "draw"}[winner]
    entry.update({"outcome": outcome, "margin": 2.0 if winner == 0 else -2.0,
                  "winner": winner, "ticks": 8000, "end_reason": "hq",
                  "commands": 90, "rejected": 9, "rejection_rate": 0.1,
                  "build_rejection_rate": 0.0, "median_latency_ms": 900,
                  "decisions": 100, "final_hash_hex": fhash,
                  "verified": verified})
    return entry


def make_batch(tmp_path: Path, entries, *, batch_id="pmar-ab-20261219",
               ledger=7):
    system = tmp_path / "system"
    batch = system / "results" / "batches" / batch_id
    batch.mkdir(parents=True)
    (batch / "e2_results.json").write_text(json.dumps({
        "batch_id": batch_id, "slots": entries, "events": [],
        "started": "2026-12-20T00:00:00+00:00",
        "config": {"subject": "qwen",
                   "opponents": "scripted:hard,gemma-sft-balanced",
                   "seeds": "1,2,3"},
        "serving": {}}))
    (batch / "pmar_state.json").write_text(json.dumps({
        "user_id": "pmar-qwen-adaptive", "step": 3,
        "ledger_version": ledger,
        "weights": {"rusher": 0.6, "turtle": 0.1, "balanced": 0.1,
                    "harasser": 0.1, "sieger": 0.1},
        "traits": {"rusher": 0.8}, "model": "qwen3.5:9b",
        "subject": "qwen", "batch_id": batch_id}))
    (system / "plane").mkdir(parents=True)
    (system / "plane" / "nb-exporter.mjs").write_text(
        "export const SEASON_REGISTRY = {\n"
        f"  '{batch_id}': 'neon-v2',\n"
        "};\n")
    return system, batch


def run_emit(system, batch, **kw):
    out = system / "results" / f"{batch.name}-standings.json"
    kw.setdefault("verify_mode", "recorded")
    rc, doc = ES.emit(batch, system, out, **kw)
    return rc, doc, out


def exporter_wdl(doc):
    """The exporter's W-D-L cross-check basis, recomputed."""
    wdl = {}
    for m in doc["recent_matches"]:
        if m["verified"] is not True or m["status"] != "ok":
            continue
        for i, seat in enumerate(m["seats"]):
            e = wdl.setdefault(seat, {"wins": 0, "draws": 0, "losses": 0})
            if m["winner"] == 2:
                e["draws"] += 1
            elif m["winner"] == i:
                e["wins"] += 1
            else:
                e["losses"] += 1
    return wdl


# ------------------------------------------------------------------ tests
def test_schema_matches_league_format(tmp_path):
    system, batch = make_batch(tmp_path, [])
    entries = [add_match(batch, 1, "adaptive", "scripted:hard", 0),
               add_match(batch, 1, "static", "scripted:hard", 1)]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    rc, doc, _ = run_emit(system, batch)
    assert rc == 0
    assert set(doc) == LEAGUE_TOP_KEYS | {"e2"}
    assert all(set(m) == RECENT_KEYS for m in doc["recent_matches"])
    assert all(set(r) == ROW_KEYS for r in doc["standings"])
    assert set(doc["raw_stats"]) == RAW_KEYS
    assert doc["ruleset"] == "v2" and doc["max_ticks"] == 12000
    assert doc["e2"]["season"]["season_id"] == "neon-v2"
    assert doc["e2"]["state"]["version"] == "pmar-ledger-7"


def test_ab_arms_are_distinct_bots_and_crosscheck_passes(tmp_path):
    system, batch = make_batch(tmp_path, [])
    entries = [
        add_match(batch, 1, "adaptive", "scripted:hard", 0),
        add_match(batch, 1, "static", "scripted:hard", 1),
        add_match(batch, 2, "adaptive", "gemma-sft-balanced", 2),
        add_match(batch, 2, "static", "gemma-sft-balanced", 1),
    ]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    rc, doc, _ = run_emit(system, batch)
    seats = {r["seat"] for r in doc["standings"]}
    assert seats == {"profile:pmar-qwen-adaptive",
                     "profile:pmar-qwen-static", "scripted:hard",
                     "profile:gemma-sft-balanced"}
    table = {r["seat"]: r for r in doc["standings"]}
    for seat, wdl in exporter_wdl(doc).items():
        t = table[seat]
        assert (t["wins"], t["draws"], t["losses"]) == \
            (wdl["wins"], wdl["draws"], wdl["losses"]), seat
    assert table["profile:pmar-qwen-adaptive"]["wins"] == 1
    assert table["profile:pmar-qwen-static"]["wins"] == 0
    assert table["scripted:hard"]["avg_latency_ms"] == 0.0
    assert table["profile:pmar-qwen-adaptive"]["commands"] == 180


def test_unverified_and_failed_listed_not_counted(tmp_path):
    system, batch = make_batch(tmp_path, [])
    entries = [
        add_match(batch, 1, "adaptive", "scripted:hard", 0),
        add_match(batch, 2, "adaptive", "scripted:hard", 0,
                  verified=False),
        add_match(batch, 3, "static", "scripted:hard", 0, failed=True),
    ]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    rc, doc, _ = run_emit(system, batch)
    assert rc == 2  # partial: exclusions present
    assert doc["verify"] == {"checked": 2, "passed": 1}
    by_id = {m["match_id"]: m for m in doc["recent_matches"]}
    unv = [m for m in doc["recent_matches"] if not m["verified"]]
    assert len(unv) == 2
    assert {m["status"] for m in unv} == {"ok", "failed"}
    table = {r["seat"]: r for r in doc["standings"]}
    assert table["profile:pmar-qwen-adaptive"]["played"] == 1
    assert "profile:pmar-qwen-static" not in table
    assert len(doc["e2"]["excluded"]) == 2


def test_zero_verified_refused_no_file(tmp_path):
    system, batch = make_batch(tmp_path, [])
    entries = [add_match(batch, 1, "adaptive", "scripted:hard", 0,
                         verified=False)]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    out = system / "results" / f"{batch.name}-standings.json"
    with pytest.raises(ValueError, match="zero verified"):
        ES.emit(batch, system, out, verify_mode="recorded")
    assert not out.exists()


def test_hash_drift_excluded(tmp_path):
    system, batch = make_batch(tmp_path, [])
    good = add_match(batch, 1, "adaptive", "scripted:hard", 0)
    drift = add_match(batch, 2, "adaptive", "scripted:hard", 0)
    drift["final_hash_hex"] = "deadbeefdeadbeef"  # slot disagrees
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": [good, drift]}))
    rc, doc, _ = run_emit(system, batch)
    assert rc == 2 and doc["e2"]["counted"] == 1
    assert "final_hash_hex drift" in doc["e2"]["excluded"][0]["reason"]


def test_idempotent_rerun_and_cache(tmp_path):
    system, batch = make_batch(tmp_path, [])
    entries = [add_match(batch, 1, "adaptive", "scripted:hard", 0),
               add_match(batch, 1, "static", "scripted:hard", 1)]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    rc1, doc1, out = run_emit(system, batch)
    rc2, doc2, _ = run_emit(system, batch)
    d1 = {k: v for k, v in doc1.items() if k != "e2"}
    d2 = {k: v for k, v in doc2.items() if k != "e2"}
    assert d1 == d2
    cache = doc2["e2"]["verification"]["cache"]
    assert len(cache) == 2
    assert all(v["verified"] for v in cache.values())


def test_godot_mode_uses_injected_verifier(tmp_path, monkeypatch):
    system, batch = make_batch(tmp_path, [])
    entries = [add_match(batch, 1, "adaptive", "scripted:hard", 0)]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    calls = []
    monkeypatch.setattr(ES, "godot_verify",
                        lambda g, gd, rp, h: calls.append(rp.name) or True)
    out = system / "results" / f"{batch.name}-standings.json"
    rc, doc = ES.emit(batch, system, out, verify_mode="godot",
                      godot=Path("/bin/godot"), game_dir=Path("/game"))
    assert rc == 0 and len(calls) == 1
    assert doc["e2"]["verification"]["mode"] == "godot"


def test_v1_ruleset_files_to_neon_v1(tmp_path):
    system, batch = make_batch(tmp_path, [], batch_id="pmar-ab-v1-test")
    entries = [add_match(batch, 1, "adaptive", "scripted:hard", 0,
                         ruleset="v1")]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    # registry fixture says neon-v2 for the default id; use insert path
    (system / "plane" / "nb-exporter.mjs").write_text(
        "export const SEASON_REGISTRY = {\n"
        "  'league-x': 'neon-v2',\n};\n")
    rc, doc, _ = run_emit(system, batch)
    assert doc["ruleset"] == "v1"
    assert doc["e2"]["season"]["season_id"] == "neon-v1"
    assert "registered" in doc["e2"]["season"]["registry"]
    text = (system / "plane" / "nb-exporter.mjs").read_text()
    assert "'pmar-ab-v1-test': 'neon-v1'" in text


def test_registry_wrong_season_refused(tmp_path):
    exporter = tmp_path / "nb-exporter.mjs"
    exporter.write_text("export const SEASON_REGISTRY = {\n"
                        "  'pmar-ab-20261219': 'neon-v1',\n};\n")
    with pytest.raises(ValueError, match="registered as neon-v1"):
        ES.ensure_registered(exporter, "pmar-ab-20261219", "neon-v2")


def test_state_snapshot_downgrade_refused(tmp_path):
    system, batch = make_batch(tmp_path, [], ledger=9)
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({
        "user_id": "pmar-qwen-adaptive", "ledger_version": 3,
        "weights": {"rusher": 1.0}, "traits": {}}))
    with pytest.raises(ValueError, match="downgrade"):
        ES.ensure_state_snapshot(batch, "qwen", stale)


def test_static_profile_registered_from_replay_strategy(tmp_path):
    system, batch = make_batch(tmp_path, [])
    entries = [add_match(batch, 1, "static", "scripted:hard", 1)]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    rc, doc, _ = run_emit(system, batch)
    prof = system / "profiles" / "pmar-qwen-static.md"
    assert prof.exists()
    assert "name: pmar-qwen-static" in prof.read_text()
    assert doc["e2"]["static_profile"].startswith("written")
    # differing existing profile is left untouched without force
    prof.write_text("hand-edited\n")
    rc, doc, _ = run_emit(system, batch)
    assert prof.read_text() == "hand-edited\n"
    assert "left untouched" in doc["e2"]["static_profile"]


def test_mixed_rulesets_refused(tmp_path):
    system, batch = make_batch(tmp_path, [])
    entries = [add_match(batch, 1, "adaptive", "scripted:hard", 0,
                         ruleset="v2"),
               add_match(batch, 2, "adaptive", "scripted:hard", 0,
                         ruleset="v1")]
    (batch / "e2_results.json").write_text(json.dumps(
        {**json.loads((batch / "e2_results.json").read_text()),
         "slots": entries}))
    out = system / "results" / f"{batch.name}-standings.json"
    with pytest.raises(ValueError, match="non-uniform rulesets"):
        ES.emit(batch, system, out, verify_mode="recorded")
