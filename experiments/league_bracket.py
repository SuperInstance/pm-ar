"""League bracket: enter the PM-AR adapted bot against the neon-v2 field.

Freezes the adaptive bot's learned prompt as a league profile
(profiles/<user_id>.md, e.g. pmar-qwen-adaptive) and plays it against
every field seat of the headline neon-v2 season, so its Glicko rating
on the Thor Plane is measured against the same field as the league
table rather than only in the E2 A/B. The frozen profile is honest
about what it is: the prompt PM-AR converged to, played statically.
Live adaptation continues in series mode (e2_series.py).

Matrix (star bracket): adaptive vs each of 6 field seats
(scripted:hard, scripted:normal, gemma-sft-balanced, qwen35-rusher,
llama32-turtle, nemotron30-balanced) x seeds 1-3 x both faction
orders = 36 matches, v2 ruleset @ 12,000 ticks (the neon-v2 headline
season configuration). Field-vs-field pairings are deliberately not
replayed: they already exist in the season (league-20261219-b) and
replaying them would double-count in the exporter's Glicko pass and
add ~11 h of box time that measures nothing about the adaptive bot.

Path to the public plane (all existing machinery, reused):
  batch.json -> harness/run_batch.py (traces + replays + manifest)
  -> league.parse_batch + league.verify_batch_replays (every counted
     match re-runs its replay to the same final hash)
  -> results/<batch>-standings.json (league format)
  -> plane/nb-exporter.mjs (batch must be in SEASON_REGISTRY; PM-AR
     traits attach by bot_id neon:<user_id> from pmar_state.json)
  -> export timer posts to thor-plane /neon-brass/ standings + bot
     page (trait hypotheses + mixture weights render per version).

The profile name IS the state user_id. That is load-bearing: the
exporter keys PM-AR traits by neon:<user_id>, so a differently named
profile would silently lose trait attachment and split the bot's
plane identity.

Run on the Thor after a series completes:
  python3 league_bracket.py --state <batch>/pmar_state.json --dry-run
  python3 league_bracket.py --state <batch>/pmar_state.json

--dry-run is Godot-free and box-free: it generates the profile, the
batch.json and the full 36-match matrix from profile files plus the
league-20261219-b controller templates, validates every link in the
path above, and writes the artifacts to a scratch dir. Safe while
another lane holds the box.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/caseydigennaro/neon-brass-thor")
SYSTEM = ROOT / "system"
NB = ROOT / "neon-brass"
GODOT = ROOT / "tools" / "godot"
PROFILES_DIR = SYSTEM / "profiles"
RESULTS = SYSTEM / "results"
EXPORTER = SYSTEM / "plane" / "nb-exporter.mjs"
TRAIT_SYNC = SYSTEM / "plane" / "trait-sync.mjs"
TEMPLATE_BATCH = RESULTS / "batches" / "league-20261219-b"

FIELD = ["scripted:hard", "scripted:normal", "gemma-sft-balanced",
         "qwen35-rusher", "llama32-turtle", "nemotron30-balanced"]
RULESET = "v2"
MAX_TICKS = 12000
SEASON = "neon-v2"
FACTION_ORDERS = [["hackers", "suits"], ["suits", "hackers"]]
# E2 adaptive-arm serving (e2_series.llm_controller): think off,
# 20 s think cap. The profile frontmatter carries both so the bracket
# bot is the E2 bot, not a re-served variant. (E2 also sets
# max_tokens=384; the game's profile format has no max_tokens key, so
# the game default applies in league play — recorded in
# docs/league-entry.md.)
ADAPTIVE_THINK = False
ADAPTIVE_MAX_THINK_MS = 20000
# Subject -> base league profile whose controller templates the
# adaptive seat in dry-run (same model, same serving defaults).
SUBJECT_BASE = {"qwen": "qwen35-rusher", "llama": "llama32-turtle"}
# Frontmatter keys the game accepts (game/ai/bot_profiles.gd KEYS).
PROFILE_KEYS = {"name", "model", "backend", "base_url", "api_key_env",
                "mode", "decision_interval", "max_think_ms",
                "temperature", "think", "description"}
SLUG_RE = re.compile(r"^[a-z0-9-]+$")

# Box contention: mirror e2_series.BUSY_PATTERN / WAITER_MARKERS so the
# bracket and the series agree on what "busy" means. Waiter shells
# that themselves wait for a series must not block (deadlock).
BUSY_PATTERN = (r"league\.py|round2\.py|harness/profiles\.py|"
                r"harness/scenarios\.py|tools/godot|census|e2_series\.py|"
                r"league_bracket\.py|run_batch\.py")
WAITER_MARKERS = ("run-post-round2", "run_league_phase", "round2-finisher",
                  "census_gapfill", "census_additions", "census_loop",
                  "census-items")
# census waiters mirror e2_series (guarded gap-harvesters; their godot
# smokes still block via tools/godot).


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat()} {msg}", flush=True)


# ---------------------------------------------------------------- state
def load_state(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(
            f"pmar_state not found: {path} (expected the E2 batch's "
            f"pmar_state.json, e.g. ~/neon-brass-thor/system/results/"
            f"batches/pmar-ab-20261219/pmar_state.json on the Thor; "
            f"see docs/league-entry.md run command)")
    try:
        state = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f"pmar_state is not valid JSON: {path}: {e}")
    problems = []
    user_id = state.get("user_id", "")
    if not SLUG_RE.match(user_id or ""):
        problems.append(f"user_id {user_id!r} is not a slug")
    if not state.get("model"):
        problems.append("model missing")
    if not (state.get("prompt") or "").strip():
        problems.append("prompt missing/empty")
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
    traits = state.get("traits") or {}
    if not isinstance(traits, dict):
        problems.append("traits is not an object")
    elif any(not isinstance(v, (int, float)) for v in traits.values()):
        problems.append("traits contain a non-numeric posterior")
    if problems:
        raise SystemExit("invalid pmar_state: " + "; ".join(problems))
    return state


def trait_payload(state: dict) -> dict:
    """The exact payload the exporter will attach (trait-sync rules)."""
    return {
        "bot_id": f"neon:{state['user_id']}",
        "version": f"pmar-ledger-{state['ledger_version']}",
        "trait_hypotheses": state.get("traits") or {},
        "mixture_weights": state.get("weights") or {},
    }


# -------------------------------------------------------------- profiles
def profile_text(state: dict) -> str:
    user_id = state["user_id"]
    desc = (f"PM-AR adapted {state.get('subject', '?')} (frozen prompt from "
            f"{state.get('batch_id', '?')}, step {state.get('step', '?')}, "
            f"ledger {state['ledger_version']}, "
            f"KL {state.get('kl_from_prior', 0):.3f} from base; "
            f"think off, E2 serving).")
    return (f"---\nname: {user_id}\nmodel: ollama:{state['model']}\n"
            f"max_think_ms: {ADAPTIVE_MAX_THINK_MS}\nthink: false\n"
            f"description: {desc}\n---\n{state['prompt'].strip()}\n")


def parse_profile_text(text: str) -> tuple[dict, str]:
    """Godot-free profile parse, mirroring league.profile_roster."""
    meta, prompt, in_meta = {}, [], False
    for line in text.splitlines():
        if line.strip() == "---":
            in_meta = not in_meta
            continue
        if in_meta and ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
        elif not in_meta:
            prompt.append(line)
    return meta, " ".join(p.strip() for p in prompt if p.strip())


def parse_profile_file(path: Path) -> tuple[dict, str]:
    return parse_profile_text(path.read_text())


def template_controllers() -> dict[str, dict]:
    """profile -> controller from the neon-v2 headline batch (ground
    truth for what the game built from these profile files)."""
    batch = json.loads((TEMPLATE_BATCH / "batch.json").read_text())
    out: dict[str, dict] = {}
    for pairing in batch["pairings"]:
        for side in ("p0", "p1"):
            c = pairing[side]
            if c.get("type") == "llm" and c.get("profile"):
                out[c["profile"]] = c
    return out


def scripted_controller(seat: str) -> dict:
    return {"type": "scripted", "level": seat.split(":", 1)[1]}


def adaptive_controller(state: dict, templates: dict[str, dict]) -> dict:
    base_name = SUBJECT_BASE[state.get("subject", "qwen")]
    c = copy.deepcopy(templates[base_name])
    c["profile"] = state["user_id"]
    c["strategy"] = state["prompt"].strip()
    c["model"] = state["model"]
    c["think"] = ADAPTIVE_THINK
    c["max_think_ms"] = ADAPTIVE_MAX_THINK_MS
    return c


def dry_controllers(state: dict) -> tuple[dict[str, dict], list[str]]:
    """Controllers without Godot: field from templates (drift-checked
    against current profile files), adaptive from its base template."""
    templates = template_controllers()
    problems: list[str] = []
    controllers: dict[str, dict] = {}
    for seat in FIELD:
        if seat.startswith("scripted:"):
            controllers[seat] = scripted_controller(seat)
            continue
        path = PROFILES_DIR / f"{seat}.md"
        if not path.exists():
            problems.append(f"field profile missing: {path}")
            continue
        meta, strategy = parse_profile_file(path)
        tmpl = templates.get(seat)
        if tmpl is None:
            problems.append(f"no template controller for {seat} in "
                            f"{TEMPLATE_BATCH.name}")
            continue
        model = (meta.get("model") or "").removeprefix("ollama:")
        if tmpl.get("model") != model:
            problems.append(f"{seat}: template model {tmpl.get('model')!r} "
                            f"!= profile model {model!r} (drift)")
        if tmpl.get("strategy") != strategy:
            problems.append(f"{seat}: template strategy != current "
                            f"profile body (drift)")
        if "max_think_ms" in meta and \
                int(meta["max_think_ms"]) != tmpl.get("max_think_ms"):
            problems.append(f"{seat}: template max_think_ms "
                            f"{tmpl.get('max_think_ms')} != profile "
                            f"{meta['max_think_ms']} (drift)")
        controllers[seat] = copy.deepcopy(tmpl)
    base_name = SUBJECT_BASE.get(state.get("subject", "qwen"))
    if base_name not in templates:
        problems.append(f"no template controller for subject base "
                        f"{base_name}")
    else:
        controllers[state["user_id"]] = adaptive_controller(state, templates)
    return controllers, problems


def e2_llm_controller(model: str, profile: str, strategy: str) -> dict:
    """Exact E2 serving controller (mirror of e2_series.llm_controller).

    The bracket adaptive seat is built directly, not via the game
    profile loader: the loader caps profile prompts at 600 chars
    (docs/orders.md), while E2 adapted prompts legitimately grow past
    it (qwen final: 1158 chars) and E2 match configs carried them
    directly (slot 12 ran and replay-verified at 1158 chars). Building
    the controller directly keeps the bracket measuring the exact
    converged prompt under the exact E2 serving shape. The profile .md
    is still written as the human record; the loader per-profile error
    for it is expected and harmless.
    """
    return {"advisor": False, "advisor_pick": False, "backend": "ollama",
            "base_url": "http://127.0.0.1:11434", "max_commands": 12,
            "max_think_ms": ADAPTIVE_MAX_THINK_MS, "mode": "strategy",
            "model": model, "plan": True, "profile": profile,
            "prompt": "rules", "strategy": strategy, "type": "llm",
            "think": ADAPTIVE_THINK, "max_tokens": 384}


def godot_controllers(profile_name: str, state: dict) -> dict[str, dict]:
    """Field controllers as the game builds them; adaptive seat direct."""
    env = dict(os.environ)
    env["GODOT"] = str(GODOT)
    p = subprocess.run(
        [sys.executable, "harness/profiles.py", "list", "--json",
         "--dir", str(PROFILES_DIR)],
        cwd=NB, env=env, capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        raise SystemExit(f"profiles.py list failed: {p.stderr[-2000:]}")
    loaded = json.loads(p.stdout)
    by_name = {pr["name"]: pr["controller"] for pr in loaded["profiles"]}
    controllers: dict[str, dict] = {}
    for seat in FIELD:
        if seat.startswith("scripted:"):
            controllers[seat] = scripted_controller(seat)
        elif seat in by_name:
            controllers[seat] = copy.deepcopy(by_name[seat])
        else:
            raise SystemExit(f"game did not load profile {seat!r}; "
                             f"errors: {loaded.get('errors')}")
    controllers[profile_name] = e2_llm_controller(
        state["model"], profile_name, state["prompt"].strip())
    if profile_name not in by_name:
        log(f"note: game profile loader did not load {profile_name!r} "
            f"(expected past the 600-char profile cap); adaptive seat "
            f"built directly with E2 serving, strategy "
            f"{len(state['prompt'].strip())} chars")
    return controllers


# ----------------------------------------------------------------- batch
def build_batch(batch_id: str, profile_name: str,
                controllers: dict[str, dict], seeds: int,
                seed_start: int) -> dict:
    pairings = []
    for opp in FIELD:
        pairings.append({
            "name": f"{profile_name}_vs_{opp}".replace(":", "-"),
            "p0": controllers[profile_name],
            "p1": controllers[opp],
        })
    return {
        "batch_id": batch_id,
        "_doc": (f"PM-AR league bracket: {profile_name} vs the neon-v2 "
                 f"field ({', '.join(FIELD)}); star bracket, both "
                 f"faction orders. Field-vs-field pairings already "
                 f"exist in league-20261219-b."),
        "base_config": {"max_ticks": MAX_TICKS, "time_mode": "fast",
                        "ruleset": RULESET},
        "pairings": pairings,
        "seeds": {"start": int(seed_start), "count": int(seeds)},
        "factions": FACTION_ORDERS,
    }


def matrix_rows(batch: dict) -> list[dict]:
    rows = []
    start, count = batch["seeds"]["start"], batch["seeds"]["count"]
    for pairing in batch["pairings"]:
        for seed in range(start, start + count):
            for order in ("hs", "sh"):
                rows.append({
                    "match_id": f"{pairing['name']}__{order}__s{seed}",
                    "pairing": pairing["name"],
                    "seed": seed,
                    "faction_order": order,
                })
    return rows


def duration_estimate(profile_name: str) -> dict:
    """Wall-time estimate from league-20261219-b measured wall_s.

    Per-opponent median for the subject-base seat's pairings; the
    mirror pairing (adaptive vs its own base profile) has no league-b
    precedent, so the slowest base-seat pairing is the labelled proxy.
    Range: median-sum .. mean-scaled (league-b mean/median ratio).
    """
    import statistics
    manifest = json.loads((TEMPLATE_BATCH / "manifest.json").read_text())
    per_pairing: dict[str, list[float]] = {}
    all_walls: list[float] = []
    for m in manifest["matches"]:
        if m.get("wall_s"):
            per_pairing.setdefault(m["pairing"], []).append(m["wall_s"])
            all_walls.append(m["wall_s"])
    base = SUBJECT_BASE["qwen"] if "qwen" in profile_name else \
        SUBJECT_BASE["llama"]
    medians: dict[str, float] = {}
    for opp in FIELD:
        key = f"{base}_vs_{opp}".replace(":", "-")
        alt = f"{opp}_vs_{base}".replace(":", "-")
        vals = per_pairing.get(key) or per_pairing.get(alt)
        if vals:
            medians[opp] = statistics.median(vals)
    proxy = max(medians.values()) if medians else 0
    per_opp = {}
    for opp in FIELD:
        per_opp[opp] = medians.get(opp, proxy)
    matches_per_opp = 6  # 3 seeds x 2 faction orders (default matrix)
    median_sum_s = sum(per_opp.values()) * matches_per_opp
    ratio = (statistics.mean(all_walls) / statistics.median(all_walls)
             if all_walls else 1.0)
    return {
        "per_opponent_median_s": {k: round(v) for k, v in per_opp.items()},
        "mirror_proxy_s": round(proxy),
        "median_sum_h": round(median_sum_s / 3600, 1),
        "mean_scaled_h": round(median_sum_s * ratio / 3600, 1),
        "source": "league-20261219-b manifest wall_s (90 matches)",
    }


# --------------------------------------------------------------- registry
def registry_season(batch_id: str) -> str | None:
    text = EXPORTER.read_text()
    m = re.search(rf"'{re.escape(batch_id)}':\s*'([^']+)'", text)
    return m.group(1) if m else None


def ensure_registered(batch_id: str) -> str:
    """Insert '<batch_id>': 'neon-v2' into SEASON_REGISTRY if absent.

    One line per batch is the exporter's designed registration path.
    Verified with node --check and a re-parse; refuses to guess if the
    anchor is missing.
    """
    existing = registry_season(batch_id)
    if existing:
        if existing != SEASON:
            raise SystemExit(f"batch {batch_id} registered as {existing}, "
                             f"expected {SEASON}; fix the registry by hand")
        return "already registered"
    text = EXPORTER.read_text()
    anchor = "  'pmar-ab-20261219': 'neon-v2',\n"
    if anchor not in text:
        raise SystemExit("SEASON_REGISTRY anchor line not found in "
                         "nb-exporter.mjs; register the batch by hand")
    line = (f"  '{batch_id}': '{SEASON}', // PM-AR league bracket "
            f"(experiments/league_bracket.py)\n")
    EXPORTER.write_text(text.replace(anchor, anchor + line, 1))
    p = subprocess.run(["node", "--check", str(EXPORTER)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"node --check failed after registry insert: "
                         f"{p.stderr}")
    if registry_season(batch_id) != SEASON:
        raise SystemExit("registry insert did not verify on re-parse")
    return "registered (one line inserted, node --check ok)"


# ------------------------------------------------------------------ box
def wait_for_box() -> None:
    while True:
        ps = subprocess.run(["pgrep", "-af", BUSY_PATTERN],
                            capture_output=True, text=True).stdout
        busy = [ln for ln in ps.splitlines()
                if "league_bracket" not in ln
                and not any(w in ln for w in WAITER_MARKERS)]
        if not busy:
            return
        log(f"box busy ({len(busy)} procs); waiting 120s")
        for ln in busy[:5]:
            log(f"  {ln[:160]}")
        time.sleep(120)


# --------------------------------------------------------------- dry run
def dry_run(state: dict, batch_id: str, seeds: int, seed_start: int,
            out_dir: Path) -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))

    user_id = state["user_id"]
    check("state valid (slug/model/prompt/ledger/weights/traits)",
          True, f"user_id={user_id} step={state.get('step')} "
                f"ledger={state['ledger_version']}")

    text = profile_text(state)
    meta, strategy = parse_profile_text(text)
    check("profile frontmatter keys within game KEYS",
          set(meta) <= PROFILE_KEYS, f"keys={sorted(meta)}")
    check("profile name == user_id (trait-attachment identity)",
          meta.get("name") == user_id, f"name={meta.get('name')}")
    check("profile model == state model",
          meta.get("model") == f"ollama:{state['model']}",
          meta.get("model", ""))
    check("profile strategy == state prompt",
          strategy == " ".join(state["prompt"].split()),
          f"{len(strategy)} chars")
    check("profile serving mirrors E2 arm (think off, 20s cap)",
          meta.get("think") == "false"
          and meta.get("max_think_ms") == str(ADAPTIVE_MAX_THINK_MS),
          f"think={meta.get('think')} max_think_ms={meta.get('max_think_ms')}")

    controllers, problems = dry_controllers(state)
    check("field controllers template-matched (no drift)",
          not problems, "; ".join(problems) or
          f"{len(controllers)} seats from {TEMPLATE_BATCH.name}")
    ac = controllers.get(user_id, {})
    check("adaptive controller identity/serving",
          ac.get("profile") == user_id
          and ac.get("strategy") == state["prompt"].strip()
          and ac.get("think") is False
          and ac.get("max_think_ms") == ADAPTIVE_MAX_THINK_MS
          and ac.get("model") == state["model"],
          json.dumps({k: ac.get(k) for k in
                      ("profile", "model", "think", "max_think_ms")}))

    batch = build_batch(batch_id, user_id, controllers, seeds, seed_start)
    rows = matrix_rows(batch)
    expected = len(FIELD) * seeds * 2
    check("batch matrix complete",
          len(batch["pairings"]) == len(FIELD)
          and len(rows) == expected
          and len({r["match_id"] for r in rows}) == expected
          and batch["base_config"] == {"max_ticks": MAX_TICKS,
                                        "time_mode": "fast",
                                        "ruleset": RULESET},
          f"{len(batch['pairings'])} pairings x {seeds} seeds x 2 "
          f"orders = {len(rows)} matches")

    standings_file = RESULTS / f"{batch_id}-standings.json"
    check("batch id free (no standings yet)", not standings_file.exists(),
          str(standings_file))
    batch_dir = RESULTS / "batches" / batch_id
    existing_batch = batch_dir / "batch.json"
    if existing_batch.exists():
        same = json.loads(existing_batch.read_text()) == batch
        check("existing batch.json identical (resume-safe)", same,
              str(existing_batch))
    else:
        check("batch dir absent (fresh bracket)", True, str(batch_dir))
    check("batch id sorts after pmar-ab-20261219 (trait last-wins)",
          batch_id > "pmar-ab-20261219", batch_id)

    season = registry_season(batch_id)
    check("season registration", season == SEASON or season is None,
          f"registered={season} (insert happens at real-run start)"
          if season is None else f"registered={season}")

    payload = trait_payload(state)
    w = list(payload["mixture_weights"].values())
    check("trait payload valid (trait-sync rules)",
          payload["bot_id"] == f"neon:{user_id}"
          and re.match(r"^pmar-ledger-\d+$", payload["version"]) is not None
          and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in w)
          and abs(sum(w) - 1.0) <= 0.05,
          json.dumps(payload)[:220])

    est = duration_estimate(user_id)
    check("duration estimate from measured league-b walls", True,
          f"~{est['median_sum_h']}h median-sum, "
          f"~{est['mean_scaled_h']}h mean-scaled (+ verify/warm)")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{user_id}.md").write_text(text)
    (out_dir / "batch.json").write_text(json.dumps(batch, indent=1) + "\n")
    (out_dir / "matrix.txt").write_text(
        "\n".join(f"{r['match_id']}  seed={r['seed']} "
                  f"order={r['faction_order']}" for r in rows) + "\n")
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "batch_id": batch_id, "profile": user_id,
        "state": {"batch_id": state.get("batch_id"),
                  "step": state.get("step"),
                  "ledger_version": state["ledger_version"]},
        "checks": [{"name": n, "ok": ok, "detail": d}
                   for n, ok, d in checks],
        "matrix_matches": len(rows),
        "trait_payload": payload,
        "duration_estimate": est,
    }
    (out_dir / "dry-run-report.json").write_text(
        json.dumps(report, indent=1) + "\n")

    print(f"dry-run artifacts: {out_dir}")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")
    failed = [n for n, ok, _ in checks if not ok]
    print(f"matrix: {len(rows)} matches "
          f"({user_id} vs {len(FIELD)} field seats x {seeds} seeds x 2)")
    print(f"duration estimate: ~{est['median_sum_h']}-"
          f"{est['mean_scaled_h']}h serial + replay verify + warm-ups")
    if failed:
        print(f"DRY-RUN FAILED: {failed}")
        return 1
    print("DRY-RUN OK: configs generate correctly; no matches run, "
          "no league state touched")
    return 0


# --------------------------------------------------------------- real run
def real_run(state: dict, state_path: Path, batch_id: str, seeds: int,
             seed_start: int, allow_step0: bool, force: bool) -> int:
    user_id = state["user_id"]
    if state.get("step", 0) == 0 and not allow_step0:
        raise SystemExit("state is step 0 (unadapted base prompt); "
                         "refusing to bracket it. Run after the series "
                         "completes, or pass --allow-step0 deliberately.")

    # 1. Register the profile (name == user_id; see module docstring).
    profile_path = PROFILES_DIR / f"{user_id}.md"
    text = profile_text(state)
    if profile_path.exists() and profile_path.read_text() != text \
            and not force:
        raise SystemExit(f"{profile_path} exists with different content; "
                         f"inspect it, then re-run with --force if the "
                         f"overwrite is intended")
    profile_path.write_text(text)
    log(f"wrote {profile_path}")

    # 2. Season registration + trait pre-flight (exporter gates).
    log(f"season registry: {ensure_registered(batch_id)}")
    p = subprocess.run(["node", str(TRAIT_SYNC), "--system-dir",
                        str(SYSTEM), "--dry-run"],
                       capture_output=True, text=True)
    print(p.stdout)
    if p.returncode == 1:
        raise SystemExit("trait-sync reports invalid PM-AR state; "
                         "fix the state file, not this script")

    # 3. Batch dir + frozen state snapshot (exporter trait source).
    batch_dir = RESULTS / "batches" / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / "pmar_state.json").write_text(
        json.dumps(state, indent=1) + "\n")
    log(f"state snapshot: {batch_dir / 'pmar_state.json'} "
        f"(source {state_path})")

    # 4. Controllers as the game builds them; cross-check the adaptive
    #    seat against the dry-run template build.
    controllers = godot_controllers(user_id, state)
    dry, problems = dry_controllers(state)
    if problems:
        log(f"WARNING template drift (game controllers win): {problems}")
    ac, dc = controllers[user_id], dry.get(user_id, {})
    for key in ("profile", "strategy", "model", "think", "max_think_ms"):
        if ac.get(key) != dc.get(key):
            log(f"WARNING adaptive controller {key}: game={ac.get(key)!r} "
                f"template={dc.get(key)!r} (game wins)")

    batch = build_batch(batch_id, user_id, controllers, seeds, seed_start)
    batch_path = batch_dir / "batch.json"
    if batch_path.exists() and \
            json.loads(batch_path.read_text()) != batch and not force:
        raise SystemExit(f"{batch_path} exists and differs; refusing to "
                         f"mix brackets in one batch dir (--force to "
                         f"overwrite the batch definition)")
    batch_path.write_text(json.dumps(batch, indent=1) + "\n")
    rows = matrix_rows(batch)
    log(f"batch {batch_path}: {len(batch['pairings'])} pairings, "
        f"{len(rows)} matches")

    # 5. Box, warm, play (serial: latency numbers stay clean).
    wait_for_box()
    sys.path.insert(0, str(SYSTEM))
    import league as league_mod  # noqa: E402
    league_mod.warm_models()
    env = league_mod.env()
    p = subprocess.run(
        [sys.executable, "harness/run_batch.py", str(batch_path),
         "--out", str(RESULTS / "batches"), "--godot", str(GODOT),
         "--parallel", "1", "--resume"],
        cwd=NB, env=env)
    log(f"run_batch exited {p.returncode}")

    # 6. Standings in league format (mirror league.do_league).
    agg = league_mod.parse_batch(batch_dir)
    checked, passed = league_mod.verify_batch_replays(batch_dir, agg)
    agg["verify"] = {"checked": checked, "passed": passed}
    agg["batch_id"] = batch_id
    agg["league_exit"] = p.returncode
    agg["seeds"] = seeds
    agg["max_ticks"] = MAX_TICKS
    agg["ruleset"] = RULESET
    agg["bracket"] = {
        "profile": user_id,
        "source_state_batch": state.get("batch_id"),
        "source_step": state.get("step"),
        "ledger_version": state["ledger_version"],
        "opponents": FIELD,
        "matrix_matches": len(rows),
    }
    standings_path = RESULTS / f"{batch_id}-standings.json"
    standings_path.write_text(json.dumps(agg, indent=1))
    log(f"standings: {standings_path} (replay verify {passed}/{checked})")
    if passed < checked:
        log("WARNING: unverified finished matches present; the exporter "
            "will flag the W-D-L cross-check. Investigate the failed "
            "replays above; do not hand-edit standings.")

    # Head-to-head summary for the report.
    seat = f"profile:{user_id}"
    for opp in FIELD:
        opp_seat = opp if opp.startswith("scripted:") else f"profile:{opp}"
        w = d = losses = 0
        for m in agg["recent_matches"]:
            if seat not in (m.get("seats") or []) or \
                    opp_seat not in (m.get("seats") or []):
                continue
            if m.get("winner") is None:
                continue
            i = m["seats"].index(seat)
            if m["winner"] == 2:
                d += 1
            elif m["winner"] == i:
                w += 1
            else:
                losses += 1
        log(f"  {user_id} vs {opp}: {w}-{d}-{losses}")

    subprocess.run([sys.executable, "league.py", "dashboard"], cwd=SYSTEM)
    pmar_dash = ROOT.parent / "pm-ar-thor" / "experiments" / \
        "pmar_dashboard.py"
    if pmar_dash.exists():
        subprocess.run([sys.executable, str(pmar_dash)],
                       cwd=pmar_dash.parent.parent)

    print("\nplane path: the export timer (10m) picks up "
          f"{standings_path.name} automatically; to sync now:\n"
          f"  node {SYSTEM}/plane/export-and-post.mjs "
          f"--system-dir {SYSTEM} --out {RESULTS}/plane-outbox\n"
          "then verify:\n"
          "  https://thor-plane.casey-digennaro.workers.dev/neon-brass/\n"
          f"  bot page for neon:{user_id} (traits render per version "
          f"pmar-ledger-{state['ledger_version']})")
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state", required=True, help="pmar_state.json path")
    ap.add_argument("--batch-id", default=None,
                    help="default pmar-bracket-<subject>-e2")
    ap.add_argument("--seeds", type=int, default=3,
                    help="seeds per pairing (default 3: seeds 1-3)")
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true",
                    help="generate + validate configs only (no Godot, "
                         "no matches, no league state touched)")
    ap.add_argument("--dry-run-dir", default=None)
    ap.add_argument("--allow-step0", action="store_true",
                    help="bracket an unadapted step-0 state deliberately")
    ap.add_argument("--force", action="store_true",
                    help="overwrite a differing profile/batch definition")
    args = ap.parse_args()

    state_path = Path(args.state)
    state = load_state(state_path)
    batch_id = args.batch_id or \
        f"pmar-bracket-{state.get('subject', 'qwen')}-e2"
    if args.dry_run:
        out_dir = Path(args.dry_run_dir) if args.dry_run_dir else \
            Path.home() / "pm-ar-thor" / f"bracket-dryrun-{batch_id}"
        return dry_run(state, batch_id, args.seeds, args.seed_start,
                       out_dir)
    return real_run(state, state_path, batch_id, args.seeds,
                    args.seed_start, args.allow_step0, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
