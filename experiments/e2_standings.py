#!/usr/bin/env python3
"""E2 standings emitter: PM-AR A/B matches -> league-format standings.

e2_series.py writes e2_results.json + traces + replays into
results/batches/<batch>/ but no league-format standings, so the plane
exporter (system/plane/nb-exporter.mjs) never picks E2 matches up.
This emitter closes that gap: it reads a batch dir's e2_results.json,
traces and replays, re-verifies every finished match's replay under
Godot (the league.verify_batch_replays pattern — ok && got ==
final_hash_hex), and emits results/<batch>-standings.json in the
exact format league.parse_batch + league.do_league produce
(standings / recent_matches / raw_stats / batch_dir / verify /
batch_id / league_exit / seeds / max_ticks / ruleset), plus an "e2"
metadata block (the league_bracket.py "bracket" block precedent).

Counting rule (exporter contract): only verified + status "ok"
matches count in the standings table. The exporter's W-D-L
cross-check recomputes W-D-L from exported (verified, ok) matches
and errors on any mismatch with the table, so the table is built
over exactly that set. Finished-but-unverified and failed matches
are still listed in recent_matches (verified false / status
"failed") and named in e2.excluded with the reason — never silently
dropped, never counted.

Bot identity: the adaptive arm is profile:pmar-<subject>-adaptive
(the pmar_state user_id — the exporter keys PM-AR traits by
neon:<user_id> and stamps version pmar-ledger-<n>); the static arm
is its own bot, profile:pmar-<subject>-static, so the A/B is two
bots on the plane. Opponents keep league seats (scripted:hard,
profile:gemma-sft-balanced). Seats are derived from the slot
(arm + opponent) and cross-checked against the trace controllers
and the replay config — a mismatch excludes the match.

Season: ruleset + max_ticks are read from the batch's own match
configs/replays (never assumed) and must be uniform; the season is
the ruleset era (v2 -> neon-v2, v1 -> neon-v1) and the batch's
SEASON_REGISTRY entry in nb-exporter.mjs is verified against it
(one-line insert if absent, the league_bracket precedent; the
exporter's own ruleset guard refuses a misfiled match anyway).

Traits: the batch dir's pmar_state.json is the exporter's trait
source. The emitter validates it (user_id == adaptive bot id,
ledger int, weights ~1) and records version pmar-ledger-<n>;
--state copies a snapshot in (refusing a ledger downgrade). Across
batches the exporter's sorted scan makes the bracket snapshot
(pmar-bracket-...) win over the E2 one (pmar-ab-...), pinning
traits at bracket time — intended, mirrored from league_bracket.

Idempotent + resumable: standings are rebuilt deterministically
from e2_results.json on every run (re-running after more slots
land updates the table; match_ids are unique by construction, so
nothing double-counts). Replay verifications are cached in the e2
block keyed by replay sha256, so a re-run only Godot-verifies new
or changed replays (--force-verify redoes all). A batch with zero
verified matches is refused: exit 1, no standings written.

Exit codes: 0 clean · 2 partial (exclusions present, standings
written) · 1 hard fail (zero verified, schema/registry/state
break). --verify-mode recorded trusts e2_results' recorded
verified flags after hash-consistency checks (trace == replay ==
slot); it exists for Godot-free dry-runs and is labelled in the
e2 block. The real run uses godot mode.

Run on the Thor when an E2 series completes:
  python3 experiments/e2_standings.py --batch pmar-ab-20261219
then the export timer (10 min) posts it, or sync manually with
plane/export-and-post.mjs (see docs/league-entry.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_SYSTEM = Path("/home/caseydigennaro/neon-brass-thor/system")
SEASON_BY_RULESET = {"v1": "neon-v1", "v2": "neon-v2"}
ARM_ORDER = {"adaptive": 0, "static": 1}
SLUG_RE = re.compile(r"^[a-z0-9-]+$")


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat()} {msg}", flush=True)


# ------------------------------------------------------------------ seats
def subject_seat(subject: str, arm: str) -> str:
    return f"profile:pmar-{subject}-{arm}"


def opponent_seat(opponent: str) -> str:
    return opponent if opponent.startswith("scripted:") \
        else f"profile:{opponent}"


def seat_for_controller(controller: dict) -> str:
    """league/trace_loader seat label for a controller dict."""
    if controller.get("type") == "scripted":
        return f"scripted:{controller.get('level', '?')}"
    if controller.get("profile"):
        return f"profile:{controller['profile']}"
    return f"llm:{controller.get('model', '?')}"


# -------------------------------------------------------------- trace I/O
def read_trace_bookends(trace_path: Path) -> tuple[dict, dict]:
    """(match_start, match_end) of a trace without parsing decisions.

    The standings aggregation needs only the bookends: start carries
    controllers/factions/ruleset/seed, end carries winner/ticks/
    returns/final_hash_hex/end_reason/wall_ms and per-player stats
    (decisions/timeouts/errors/avg_latency_ms/commands) — the same
    players[] league.parse_batch consumes via manifest summaries.
    """
    start: dict = {}
    end: dict = {}
    with trace_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue  # truncated line from a mid-write copy
            if e.get("type") == "match_start":
                start = e
            elif e.get("type") == "match_end":
                end = e
    return start, end


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


# ------------------------------------------------------------ verification
def godot_verify(godot: Path, game_dir: Path, replay_path: Path,
                 expected_hash: str) -> bool:
    """league.verify_batch_replays pattern for one replay."""
    if not expected_hash:
        return False
    cmd = [str(godot), "--headless", "--path", str(game_dir),
           "-s", "res://runner/cli_main.gd", "--",
           f"--verify-replay={replay_path}"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        res = json.loads(p.stdout.strip().splitlines()[-1])
        return bool(res.get("ok")) and res.get("got") == expected_hash
    except Exception as ex:  # noqa: BLE001 - a failed verify is a finding
        log(f"  verify error {replay_path.name}: {ex}")
        return False


# ------------------------------------------------------------------- state
def load_state(path: Path) -> dict:
    state = json.loads(path.read_text())
    problems = []
    if not SLUG_RE.match(state.get("user_id") or ""):
        problems.append(f"user_id {state.get('user_id')!r} is not a slug")
    if not isinstance(state.get("ledger_version"), int):
        problems.append("ledger_version is not an int")
    weights = state.get("weights") or {}
    if not isinstance(weights, dict) or not weights:
        problems.append("weights missing/not an object")
    else:
        vals = list(weights.values())
        if any(not isinstance(v, (int, float)) or v < 0 or v > 1
               for v in vals):
            problems.append("weights contain a non-probability value")
        if abs(sum(vals) - 1.0) > 0.05:
            problems.append(f"weights sum {sum(vals):.3f} != ~1")
    if not isinstance(state.get("traits") or {}, dict):
        problems.append("traits is not an object")
    if problems:
        raise ValueError("invalid pmar_state: " + "; ".join(problems))
    return state


def ensure_state_snapshot(batch_dir: Path, subject: str,
                          state_arg: Path | None,
                          write: bool = True) -> dict:
    """Validate the batch's pmar_state.json (exporter trait source).

    With --state, copy the snapshot in first (refusing a ledger
    downgrade so a stale state cannot restamp the batch backwards).
    """
    batch_state = batch_dir / "pmar_state.json"
    if state_arg is not None:
        src = load_state(state_arg)
        if batch_state.exists():
            cur = load_state(batch_state)
            if src["ledger_version"] < cur["ledger_version"]:
                raise ValueError(
                    f"--state ledger {src['ledger_version']} < batch "
                    f"snapshot ledger {cur['ledger_version']}; refusing "
                    f"to downgrade the trait snapshot")
        if write:
            batch_state.write_text(json.dumps(src, indent=1) + "\n")
            log(f"state snapshot copied: {state_arg} -> {batch_state}")
        state = src
    else:
        if not batch_state.exists():
            raise ValueError(
                f"{batch_state} missing; the exporter would attach no "
                f"PM-AR traits. Pass --state <pmar_state.json>.")
        state = load_state(batch_state)
    expected = f"pmar-{subject}-adaptive"
    if state["user_id"] != expected:
        raise ValueError(
            f"state user_id {state['user_id']!r} != adaptive bot id "
            f"{expected!r}; traits would attach to the wrong bot")
    return state


# ---------------------------------------------------------------- registry
def registry_season(exporter_text: str, batch_id: str) -> str | None:
    m = re.search(rf"'{re.escape(batch_id)}':\s*'([^']+)'", exporter_text)
    return m.group(1) if m else None


def ensure_registered(exporter: Path, batch_id: str, season: str,
                      write: bool = True) -> str:
    """Verify (or one-line insert) the batch's SEASON_REGISTRY entry."""
    text = exporter.read_text()
    existing = registry_season(text, batch_id)
    if existing == season:
        return "already registered"
    if existing is not None:
        raise ValueError(
            f"batch {batch_id} registered as {existing}, derived "
            f"season is {season}; fix the registry by hand")
    if not write:
        return "absent (would insert; --no-register)"
    anchor = re.search(r"(export const SEASON_REGISTRY = \{.*?)(\n\};)",
                       text, re.DOTALL)
    if not anchor:
        raise ValueError("SEASON_REGISTRY block not found in exporter; "
                         "register the batch by hand")
    line = (f"\n  '{batch_id}': '{season}', // PM-AR E2 A/B "
            f"(experiments/e2_standings.py)")
    new_text = text[:anchor.start(2)] + line + text[anchor.start(2):]
    exporter.write_text(new_text)
    p = subprocess.run(["node", "--check", str(exporter)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        exporter.write_text(text)
        raise ValueError(f"node --check failed after registry insert: "
                         f"{p.stderr}")
    if registry_season(exporter.read_text(), batch_id) != season:
        raise ValueError("registry insert did not verify on re-parse")
    return "registered (one line inserted, node --check ok)"


# ------------------------------------------------------------- aggregation
def _blank_row(seat: str) -> dict:
    return {"seat": seat, "played": 0, "wins": 0, "losses": 0,
            "draws": 0, "ticks": 0, "latency_ms": [], "timeouts": 0,
            "errors": 0, "commands": 0, "decisions": 0}


def build_standings_table(counted: list[dict]) -> list[dict]:
    """league.parse_batch table math over the counted matches."""
    standings: dict[str, dict] = {}
    for m in counted:
        for i, seat in enumerate(m["seats"]):
            s = standings.setdefault(seat, _blank_row(seat))
            s["played"] += 1
            if m["winner"] == 2:
                s["draws"] += 1
            elif m["winner"] == i:
                s["wins"] += 1
            else:
                s["losses"] += 1
            if m.get("ticks"):
                s["ticks"] += m["ticks"]
            players = m.get("_players") or []
            if i < len(players):
                p = players[i]
                if p.get("avg_latency_ms") is not None:
                    s["latency_ms"].append(p["avg_latency_ms"])
                s["timeouts"] += p.get("timeouts", 0)
                s["errors"] += p.get("errors", 0)
                s["commands"] += p.get("commands", 0)
                s["decisions"] += p.get("decisions", 0)
    table = []
    for s in standings.values():
        lat = s.pop("latency_ms")
        s["avg_latency_ms"] = round(sum(lat) / len(lat), 1) if lat else None
        s["avg_ticks"] = round(s["ticks"] / s["played"]) if s["played"] else None
        s["win_rate"] = round(s["wins"] / s["played"], 3) if s["played"] else None
        table.append(s)
    # parse_batch sorts (-win_rate, -wins); seat added as a final
    # tiebreak so re-runs are byte-stable.
    table.sort(key=lambda s: (-(s["win_rate"] or 0), -s["wins"], s["seat"]))
    return table


def _weighted_mean(pairs: list[tuple[float, float]]) -> float:
    tot = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / tot if tot else 0.0


def build_raw_stats(slots_total: int, counted: list[dict],
                    verify_counts: dict) -> dict:
    """Harness stats.json shape, computed over the counted matches."""
    ticks = [m["ticks"] for m in counted if m.get("ticks")]
    avg_ticks = round(sum(ticks) / len(ticks), 1) if ticks else 0.0
    by_controller: dict[str, dict] = {}
    by_faction: dict[str, dict] = {}
    by_pairing: dict[str, dict] = {}
    end_reasons: dict[str, int] = {}
    by_map: dict[str, dict] = {}
    for m in counted:
        for i, seat in enumerate(m["seats"]):
            c = by_controller.setdefault(seat, {
                "matches": 0, "wins": 0, "losses": 0, "draws": 0,
                "decisions": 0, "timeouts": 0, "_lat": [], "_cost": []})
            c["matches"] += 1
            if m["winner"] == 2:
                c["draws"] += 1
            elif m["winner"] == i:
                c["wins"] += 1
            else:
                c["losses"] += 1
            players = m.get("_players") or []
            if i < len(players):
                p = players[i]
                c["decisions"] += p.get("decisions", 0)
                c["timeouts"] += p.get("timeouts", 0)
                d = p.get("decisions", 0)
                if p.get("avg_latency_ms") is not None and d:
                    c["_lat"].append((p["avg_latency_ms"], d))
                if p.get("avg_cost_ticks") is not None and d:
                    c["_cost"].append((p["avg_cost_ticks"], d))
            factions = m.get("_factions") or []
            if i < len(factions):
                f = by_faction.setdefault(factions[i], {
                    "matches": 0, "wins": 0, "losses": 0, "draws": 0})
                f["matches"] += 1
                if m["winner"] == 2:
                    f["draws"] += 1
                elif m["winner"] == i:
                    f["wins"] += 1
                else:
                    f["losses"] += 1
        pr = by_pairing.setdefault(m["_pairing"], {
            "matches": 0, "p0_wins": 0, "p1_wins": 0, "draws": 0,
            "_ticks": []})
        pr["matches"] += 1
        if m["winner"] == 2:
            pr["draws"] += 1
        elif m["winner"] == 0:
            pr["p0_wins"] += 1
        else:
            pr["p1_wins"] += 1
        if m.get("ticks"):
            pr["_ticks"].append(m["ticks"])
        er = m.get("_end_reason")
        if er:
            end_reasons[er] = end_reasons.get(er, 0) + 1
        mp = by_map.setdefault(m.get("_map") or "unknown",
                               {"matches": 0, "_ticks": []})
        mp["matches"] += 1
        if m.get("ticks"):
            mp["_ticks"].append(m["ticks"])
    for c in by_controller.values():
        lat, cost = c.pop("_lat"), c.pop("_cost")
        c["avg_think_ms"] = round(_weighted_mean(lat), 2)
        c["avg_cost_ticks"] = round(_weighted_mean(cost), 3)
        c["win_rate"] = round(c["wins"] / c["matches"], 4) if c["matches"] else 0.0
    for f in by_faction.values():
        f["win_rate"] = round(f["wins"] / f["matches"], 4) if f["matches"] else 0.0
    for pr in by_pairing.values():
        t = pr.pop("_ticks")
        pr["avg_ticks"] = round(sum(t) / len(t), 1) if t else 0.0
        pr["p0_win_rate"] = round(pr["p0_wins"] / pr["matches"], 4) \
            if pr["matches"] else 0.0
    for mp in by_map.values():
        t = mp.pop("_ticks")
        mp["avg_minutes"] = round((sum(t) / len(t)) / 1200, 2) if t else 0.0
    walls = [m["_wall_ms"] for m in counted if m.get("_wall_ms")]
    return {
        "matches": slots_total,
        "ok": len(counted),
        "failed": slots_total - len(counted),
        "avg_match_ticks": avg_ticks,
        "avg_match_minutes": round(avg_ticks / 1200, 2),
        "avg_wall_ms": round(sum(walls) / len(walls), 1) if walls else 0.0,
        "draws": sum(1 for m in counted if m["winner"] == 2),
        "by_controller": by_controller,
        "by_faction": by_faction,
        "by_pairing": by_pairing,
        "verify": verify_counts,
        "rulesets": sorted({m["_ruleset"] for m in counted}),
        "end_reasons": end_reasons,
        "by_map": by_map,
    }


# --------------------------------------------------------- static profile
def ensure_static_profile(system_dir: Path, subject: str, state: dict,
                          static_strategies: set[str],
                          write: bool = True, force: bool = False) -> str:
    """Register profiles/pmar-<subject>-static.md (bracket precedent).

    Without a profile file the exporter stamps the static bot's
    version "unknown" (warning only, export still succeeds). The
    profile body is the strategy the static arm actually played,
    read from its replays — authoritative, and every static replay
    must agree on it. The adaptive profile is league_bracket.py's
    to write (frozen converged prompt); the emitter never touches it.
    """
    name = f"pmar-{subject}-static"
    path = system_dir / "profiles" / f"{name}.md"
    if len(static_strategies) != 1:
        return (f"skipped: {len(static_strategies)} distinct static "
                f"strategies across replays (expected 1)")
    strategy = next(iter(static_strategies))
    text = (f"---\nname: {name}\nmodel: ollama:{state['model']}\n"
            f"max_think_ms: 20000\nthink: false\n"
            f"description: PM-AR static twin of {state['user_id']} "
            f"(unadapted base prompt, E2 A/B control arm; "
            f"batch {state.get('batch_id', '?')}).\n---\n"
            f"{strategy.strip()}\n")
    if path.exists() and path.read_text() == text:
        return "already registered (identical)"
    if path.exists() and not force:
        return (f"exists with different content; left untouched "
                f"(--force-profile to overwrite)")
    if not write:
        return "absent (would write; dry-run)"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return f"written ({path})"


# ------------------------------------------------------------------- emit
def collect_matches(batch_dir: Path, subject: str, verify_fn,
                    cache: dict) -> tuple[list[dict], list[dict], dict]:
    """Read slots+traces+replays; classify counted vs excluded.

    verify_fn(replay_path, expected_hash) -> bool is called for
    finished, hash-consistent matches not already in the cache
    (cache: match_id -> {replay_sha256, verified}).
    Returns (recent_matches, counted, meta) where recent entries
    carry private _-prefixed fields the caller strips before emit.
    """
    results = json.loads((batch_dir / "e2_results.json").read_text())
    slots = sorted(results.get("slots") or [],
                   key=lambda s: (s.get("slot", 0),
                                  ARM_ORDER.get(s.get("arm"), 9),
                                  s.get("match_id", "")))
    seen: set[str] = set()
    recent: list[dict] = []
    counted: list[dict] = []
    excluded: list[dict] = []
    rulesets: set[str] = set()
    max_ticks_seen: set[int] = set()
    checked = passed = 0
    new_cache: dict = {}

    for s in slots:
        mid = s["match_id"]
        if mid in seen:
            excluded.append({"match_id": mid,
                             "reason": "duplicate slot entry in "
                                       "e2_results.json (ignored)"})
            continue
        seen.add(mid)
        seats = [subject_seat(subject, s["arm"]),
                 opponent_seat(s["opponent"])]
        trace_path = batch_dir / f"{mid}.jsonl"
        replay_path = batch_dir / "replays" / f"{mid}.replay.json"
        entry = {"match_id": mid, "seats": seats,
                 "winner": s.get("winner"), "ticks": s.get("ticks"),
                 "status": "failed",
                 "final_hash_hex": s.get("final_hash_hex"),
                 "trace": str(trace_path), "replay": str(replay_path),
                 "verified": False}
        reasons: list[str] = []

        if s.get("outcome") == "failed" or not trace_path.exists() \
                or trace_path.stat().st_size == 0:
            reasons.append("no finished trace (failed/unplayed slot)")
            recent.append(entry)
            excluded.append({"match_id": mid, "reason": "; ".join(reasons)})
            continue
        if not replay_path.exists():
            reasons.append("replay file missing")
            recent.append(entry)
            excluded.append({"match_id": mid, "reason": "; ".join(reasons)})
            continue

        start, end = read_trace_bookends(trace_path)
        replay = json.loads(replay_path.read_text())
        cfg = replay.get("config") or {}
        if cfg.get("ruleset"):
            rulesets.add(cfg["ruleset"])
        if cfg.get("max_ticks"):
            max_ticks_seen.add(int(cfg["max_ticks"]))

        winner = end.get("winner")
        entry["winner"] = winner
        entry["ticks"] = end.get("ticks", s.get("ticks"))
        entry["final_hash_hex"] = end.get("final_hash_hex")
        if winner not in (0, 1, 2) or not end.get("final_hash_hex"):
            reasons.append("trace has no match_end winner/hash")
        # Seat identity: slot vs trace controllers vs replay config.
        trace_seats = [seat_for_controller(c)
                       for c in start.get("controllers") or []]
        replay_seats = [seat_for_controller(p.get("controller") or {})
                        for p in cfg.get("players") or []]
        if trace_seats and trace_seats != seats:
            reasons.append(f"trace seats {trace_seats} != slot seats {seats}")
        if replay_seats and replay_seats != seats:
            reasons.append(f"replay seats {replay_seats} != slot seats {seats}")
        # Hash + winner consistency (the exporter errors on any drift).
        hashes = {"slot": s.get("final_hash_hex"),
                  "trace": end.get("final_hash_hex"),
                  "replay": replay.get("final_hash_hex")}
        if len({h for h in hashes.values() if h}) > 1:
            reasons.append(f"final_hash_hex drift: {hashes}")
        winners = {"slot": s.get("winner"), "trace": winner,
                   "replay": replay.get("winner")}
        if len({w for w in winners.values() if w is not None}) > 1:
            reasons.append(f"winner drift: {winners}")
        entry["status"] = "ok" if winner in (0, 1, 2) else "failed"
        entry["_players"] = end.get("players") or []
        entry["_factions"] = start.get("factions") or [
            (p.get("faction")) for p in cfg.get("players") or []]
        entry["_end_reason"] = end.get("end_reason") or s.get("end_reason")
        entry["_map"] = replay.get("map_name") or start.get("map_name")
        entry["_wall_ms"] = end.get("wall_ms")
        entry["_ruleset"] = cfg.get("ruleset") or start.get("ruleset")
        entry["_strategy"] = ((cfg.get("players") or [{}])[0]
                              .get("controller") or {}).get("strategy")
        entry["_pairing"] = (f"pmar-{s['arm']}_vs_"
                             f"{s['opponent'].replace(':', '-')}")

        if reasons:
            recent.append(entry)
            excluded.append({"match_id": mid, "reason": "; ".join(reasons)})
            continue

        # Replay verification (cached by replay sha256).
        checked += 1
        rsha = sha256_file(replay_path)
        cached = cache.get(mid) or {}
        if cached.get("replay_sha256") == rsha \
                and isinstance(cached.get("verified"), bool):
            verified = cached["verified"]
        else:
            verified = bool(verify_fn(replay_path,
                                      end["final_hash_hex"], s))
        new_cache[mid] = {"replay_sha256": rsha, "verified": verified}
        entry["verified"] = verified
        if verified:
            passed += 1
            counted.append(entry)
        else:
            excluded.append({"match_id": mid,
                             "reason": "replay verification failed"})
        recent.append(entry)

    meta = {"results": results, "slots": slots, "excluded": excluded,
            "rulesets": rulesets, "max_ticks_seen": max_ticks_seen,
            "verify": {"checked": checked, "passed": passed},
            "cache": new_cache}
    return recent, counted, meta


def emit(batch_dir: Path, system_dir: Path, out_path: Path, *,
         verify_mode: str = "godot", godot: Path | None = None,
         game_dir: Path | None = None, state_arg: Path | None = None,
         register: bool = True, force_verify: bool = False,
         static_profile: bool = True, force_profile: bool = False,
         write: bool = True) -> tuple[int, dict]:
    """Build (and unless write=False, write) the standings document."""
    batch_id = batch_dir.name
    results_probe = json.loads((batch_dir / "e2_results.json").read_text())
    subject = (results_probe.get("config") or {}).get("subject") or "qwen"

    state = ensure_state_snapshot(batch_dir, subject, state_arg,
                                  write=write)

    cache: dict = {}
    if out_path.exists() and not force_verify:
        try:
            prev = json.loads(out_path.read_text())
            cache = (prev.get("e2") or {}).get("verification", {}) \
                .get("cache") or {}
        except Exception:  # noqa: BLE001 - a corrupt prior must not block
            cache = {}

    if verify_mode == "godot":
        if godot is None or game_dir is None:
            raise ValueError("godot verify mode needs --godot and --game-dir")

        def verify_fn(replay_path, expected, slot):
            return godot_verify(godot, game_dir, replay_path, expected)
    elif verify_mode == "recorded":
        def verify_fn(replay_path, expected, slot):
            return slot.get("verified") is True
    else:
        raise ValueError(f"unknown verify mode {verify_mode!r}")

    recent, counted, meta = collect_matches(batch_dir, subject,
                                            verify_fn, cache)
    if not counted:
        raise ValueError(
            f"zero verified matches in {batch_id} "
            f"({len(meta['slots'])} slots recorded, "
            f"{meta['verify']['checked']} checked); refusing to emit "
            f"standings")
    if len(meta["rulesets"]) != 1:
        raise ValueError(f"non-uniform rulesets across replays: "
                         f"{sorted(meta['rulesets'])}; refusing to file")
    if len(meta["max_ticks_seen"]) != 1:
        raise ValueError(f"non-uniform max_ticks across replays: "
                         f"{sorted(meta['max_ticks_seen'])}")
    ruleset = next(iter(meta["rulesets"]))
    max_ticks = next(iter(meta["max_ticks_seen"]))
    season = SEASON_BY_RULESET.get(ruleset)
    if season is None:
        raise ValueError(f"ruleset {ruleset!r} has no season mapping")

    exporter = system_dir / "plane" / "nb-exporter.mjs"
    registry_status = "exporter not found (skipped)"
    if exporter.exists():
        registry_status = ensure_registered(exporter, batch_id, season,
                                            write=register and write)
    static_strategies = {m.get("_strategy") for m in counted
                         if m["seats"][0] == subject_seat(subject, "static")
                         and m.get("_strategy")}
    profile_status = "skipped (--no-static-profile)" if not static_profile \
        else ensure_static_profile(system_dir, subject, state,
                                   static_strategies, write=write,
                                   force=force_profile)

    table = build_standings_table(counted)
    raw_stats = build_raw_stats(len(meta["slots"]), counted,
                                meta["verify"])
    seeds = len({s.get("seed") for s in meta["slots"]})
    cfg = meta["results"].get("config") or {}
    expected = None
    try:
        n_opp = len([o for o in str(cfg.get("opponents", "")).split(",")
                     if o])
        n_seeds = len([x for x in str(cfg.get("seeds", "")).split(",")
                       if x])
        expected = n_opp * n_seeds * 2 * 2  # orders x arms
    except Exception:  # noqa: BLE001
        expected = None

    clean_recent = [{k: v for k, v in m.items()
                     if not k.startswith("_")} for m in recent]
    doc = {
        "standings": table,
        "recent_matches": clean_recent,
        "raw_stats": raw_stats,
        "batch_dir": str(batch_dir),
        "verify": meta["verify"],
        "batch_id": batch_id,
        "league_exit": 0,
        "seeds": seeds,
        "max_ticks": max_ticks,
        "ruleset": ruleset,
        "e2": {
            "emitter": "experiments/e2_standings.py",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "subject": subject,
            "model": state.get("model"),
            "arms": {
                "adaptive": {
                    "seat": subject_seat(subject, "adaptive"),
                    "bot_id": f"neon:pmar-{subject}-adaptive"},
                "static": {
                    "seat": subject_seat(subject, "static"),
                    "bot_id": f"neon:pmar-{subject}-static"},
            },
            "opponents": sorted({s["opponent"] for s in meta["slots"]}),
            "slots_recorded": len(meta["slots"]),
            "slots_expected": expected,
            "series_complete": (expected is not None
                                and len(meta["slots"]) >= expected),
            "counted": len(counted),
            "excluded": meta["excluded"],
            "verification": {"mode": verify_mode, "cache": meta["cache"]},
            "state": {
                "user_id": state["user_id"],
                "step": state.get("step"),
                "ledger_version": state["ledger_version"],
                "version": f"pmar-ledger-{state['ledger_version']}",
                "snapshot": str(batch_dir / "pmar_state.json"),
            },
            "season": {"season_id": season, "ruleset": ruleset,
                       "max_ticks": max_ticks,
                       "registry": registry_status},
            "static_profile": profile_status,
        },
    }
    if write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1))
        log(f"standings: {out_path} (counted {len(counted)}/"
            f"{len(meta['slots'])}, verify "
            f"{meta['verify']['passed']}/{meta['verify']['checked']}, "
            f"season {season}, registry: {registry_status})")
    return (2 if meta["excluded"] else 0), doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", default=None,
                    help="batch id under <system-dir>/results/batches/")
    ap.add_argument("--batch-dir", default=None,
                    help="explicit batch dir (overrides --batch)")
    ap.add_argument("--system-dir", default=str(DEFAULT_SYSTEM))
    ap.add_argument("--out", default=None,
                    help="default <system-dir>/results/<batch>-standings.json")
    ap.add_argument("--state", default=None,
                    help="pmar_state.json to snapshot into the batch dir")
    ap.add_argument("--verify-mode", choices=["godot", "recorded"],
                    default="godot")
    ap.add_argument("--godot", default=None,
                    help="default <system-dir>/../tools/godot")
    ap.add_argument("--game-dir", default=None,
                    help="default <system-dir>/../neon-brass/game")
    ap.add_argument("--force-verify", action="store_true",
                    help="ignore the verification cache; re-verify all")
    ap.add_argument("--no-register", action="store_true",
                    help="verify the season registry only; never insert")
    ap.add_argument("--no-static-profile", action="store_true",
                    help="do not register profiles/pmar-<subject>-static.md")
    ap.add_argument("--force-profile", action="store_true",
                    help="overwrite a differing static profile")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute + print the summary; write standings "
                         "only to --out if given, touch nothing else")
    args = ap.parse_args()

    system_dir = Path(args.system_dir)
    batch_dir = Path(args.batch_dir) if args.batch_dir else \
        system_dir / "results" / "batches" / (args.batch or "")
    if not args.batch and not args.batch_dir:
        ap.error("pass --batch or --batch-dir")
    if not (batch_dir / "e2_results.json").exists():
        print(f"no e2_results.json in {batch_dir}", file=sys.stderr)
        return 1
    out_path = Path(args.out) if args.out else \
        system_dir / "results" / f"{batch_dir.name}-standings.json"
    godot = Path(args.godot) if args.godot else \
        system_dir.parent / "tools" / "godot"
    game_dir = Path(args.game_dir) if args.game_dir else \
        system_dir.parent / "neon-brass" / "game"
    try:
        rc, doc = emit(
            batch_dir, system_dir, out_path,
            verify_mode=args.verify_mode, godot=godot,
            game_dir=game_dir,
            state_arg=Path(args.state) if args.state else None,
            register=not args.no_register,
            force_verify=args.force_verify,
            static_profile=not args.no_static_profile,
            force_profile=args.force_profile,
            write=not args.dry_run or bool(args.out))
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as ex:
        print(f"E2 STANDINGS REFUSED: {ex}", file=sys.stderr)
        return 1
    for row in doc["standings"]:
        print(f"  {row['seat']}: {row['wins']}-{row['draws']}-"
              f"{row['losses']} (played {row['played']}, "
              f"win_rate {row['win_rate']})")
    for ex in doc["e2"]["excluded"]:
        print(f"  excluded {ex['match_id']}: {ex['reason']}")
    print(f"counted {doc['e2']['counted']}/{doc['e2']['slots_recorded']} "
          f"· season {doc['e2']['season']['season_id']} · adaptive "
          f"version {doc['e2']['state']['version']} · rc={rc}")
    if rc == 0:
        print("plane path: the export timer (10m) picks up "
              f"{out_path.name}; to sync now:\n"
              f"  node {system_dir}/plane/export-and-post.mjs "
              f"--system-dir {system_dir} "
              f"--out {system_dir}/results/plane-outbox")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
