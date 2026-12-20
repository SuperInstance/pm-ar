"""Tests for the PM-AR playtest fixtures (PLAYTEST-PMAR.md prep).

The playtest drill and synthetic corpus are the zero-shot playtester's
turnkey tools; these tests keep them honest: the drill's 36 checks
must pass, the synthetic corpus must run E1 end-to-end without
clobbering headline results, and the dashboard fixture must render
numbers that match the state on disk.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

import make_synthetic_corpus
import playtest_drill
import pmar_dashboard
from pm_ar.neon_brass.e1 import load_corpus, run_e1


def test_playtest_drill_all_checks_pass():
    playtest_drill.CHECKS.clear()
    playtest_drill.kill_drill()
    playtest_drill.rollback_drill()
    playtest_drill.adversarial_drill()
    failed = [c for c in playtest_drill.CHECKS if not c["passed"]]
    assert not failed, failed
    assert len(playtest_drill.CHECKS) == 36


def test_synthetic_corpus_runs_e1(tmp_path):
    manifest = make_synthetic_corpus.generate(tmp_path)
    assert len(manifest) == 8
    matches = load_corpus(tmp_path)
    assert len(matches) == 8
    assert all(m.end for m in matches)
    result = run_e1(tmp_path)
    assert result["matches"] == 8
    assert result["batches"] == ["synthetic-a"]
    # Archetype-shaped streams: opponent ID must beat chance by a lot
    # at 2000 ticks (pipeline smoke, not a headline claim).
    acc = result["e1a_opponent_id"]["horizons"][2000]["accuracy"]
    assert acc >= 0.75
    # Deterministic: regenerating yields identical hashes.
    assert make_synthetic_corpus.generate(tmp_path) == manifest


def test_missing_corpus_error_names_the_fix(tmp_path):
    try:
        load_corpus(tmp_path / "nope")
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError as e:
        assert "make_synthetic_corpus" in str(e)
        assert "not in this repo" in str(e)


def test_dashboard_fixture_numbers_match_state(tmp_path):
    info = playtest_drill.emit_dashboard_fixture(tmp_path)
    payload = pmar_dashboard.build_payload(tmp_path)
    assert len(payload["series"]) == 1
    entry = payload["series"][0]
    assert entry["batch_id"] == "pmar-playtest-fixture"
    on_disk = json.loads(
        (Path(info["batch_dir"]) / "pmar_state.json").read_text())
    assert entry["state"]["weights"] == on_disk["weights"]
    assert entry["state"]["step"] == on_disk["step"] == 3
    # The killed fixture step is visible, not hidden: degraded in the
    # steps table, excluded from verified arm counts.
    steps = entry["state"]["steps"]
    assert [s["degraded"] for s in steps] == [False, True, False]
    assert entry["arms"]["adaptive"]["played"] == 2
    assert entry["arms"]["static"]["played"] == 1
    # Budget headroom in the payload is exact, non-negative arithmetic.
    b = entry["state"]["budget"]
    assert abs(b["kl_headroom"] + entry["state"]["kl_from_prior"]
               - b["max_kl_from_prior"]) < 1e-12
    assert b["kl_headroom"] >= 0 and b["l2_headroom"] >= 0
