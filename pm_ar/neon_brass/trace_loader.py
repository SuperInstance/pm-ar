"""Neon Brass trace loading and PM-AR feature extraction.

A Neon Brass match trace is JSONL: one ``match_start``, a stream of
``decision`` events (observation, issued tool-call commands, per-command
results, latency, reward shaping), and one ``match_end``. This module
turns that into:

* :class:`MatchTrace` — parsed match with per-player decision streams;
* per-decision feature dicts (economy, army, contact, command mix,
  rejections) — the substrate for parcels, opponent hypotheses and
  identifiability;
* :class:`TurnTrace` conversion — the PM-AR contract, where a command
  rejection by the game engine is the ``user_edit_diff`` override
  signal and a timed-out decision is ``tool_abandoned``.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..schemas.telemetry import TurnTrace

TOOLS = ["gather", "move", "wait", "note", "build", "train", "cancel", "set_rally"]


@dataclass
class Decision:
    tick: int
    player: int
    latency_ms: int
    cost_ticks: int
    timed_out: bool
    commands: list[dict]
    results: list[dict]
    obs: dict
    reward: dict
    thinking: str = ""

    @property
    def rejected(self) -> int:
        return sum(1 for r in self.results if not r.get("ok", True))

    @property
    def issued(self) -> int:
        return len(self.commands)


@dataclass
class MatchTrace:
    match_id: str
    path: str
    ruleset: str
    seed: int
    factions: list[str]
    controllers: list[dict]
    labels: list[str]           # seat labels, e.g. "profile:qwen35-rusher"
    decisions: list[Decision] = field(default_factory=list)
    end: dict = field(default_factory=dict)

    @property
    def winner(self) -> Optional[int]:
        return self.end.get("winner")

    @property
    def ticks(self) -> int:
        return int(self.end.get("ticks", 0))

    @property
    def returns(self) -> list[float]:
        return list(self.end.get("returns", []))

    def outcome_for(self, player: int) -> str:
        """'win' | 'loss' | 'draw' — cap draws decided by returns margin."""
        w = self.winner
        if w is None:
            return "draw"
        if w == player:
            return "win"
        if w == 2:
            # Tick-cap: the league counts winner==2 as a draw, but the
            # returns margin is the finer signal; keep both.
            return "draw"
        return "loss"

    def margin_for(self, player: int) -> float:
        r = self.returns
        if len(r) < 2:
            return 0.0
        return float(r[player] - r[1 - player])

    def player_decisions(self, player: int) -> list[Decision]:
        return [d for d in self.decisions if d.player == player]


def _label_for(controller: dict) -> str:
    if controller.get("type") == "scripted":
        return f"scripted:{controller.get('level', '?')}"
    profile = controller.get("profile")
    if profile:
        return f"profile:{profile}"
    return f"llm:{controller.get('model', '?')}"


def load_match(path: str | Path) -> MatchTrace:
    p = Path(path)
    start: dict = {}
    end: dict = {}
    decisions: list[Decision] = []
    with p.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                # A trace copied mid-write can carry a truncated final
                # line; skip it rather than losing the whole match.
                continue
            t = e.get("type")
            if t == "match_start":
                start = e
            elif t == "match_end":
                end = e
            elif t == "decision":
                decisions.append(Decision(
                    tick=int(e.get("tick", 0)),
                    player=int(e.get("player", 0)),
                    latency_ms=int(e.get("latency_ms", 0)),
                    cost_ticks=int(e.get("cost_ticks", 0)),
                    timed_out=bool(e.get("timed_out", False)),
                    commands=e.get("commands", []) or [],
                    results=e.get("results", []) or [],
                    obs=e.get("obs", {}) or {},
                    reward=e.get("reward", {}) or {},
                    thinking=e.get("thinking", "") or "",
                ))
    controllers = start.get("controllers", [])
    return MatchTrace(
        match_id=start.get("match_id", p.stem),
        path=str(p),
        ruleset=start.get("ruleset", "?"),
        seed=int(start.get("seed", 0)),
        factions=start.get("factions", []),
        controllers=controllers,
        labels=[_label_for(c) for c in controllers],
        decisions=decisions,
        end=end,
    )


def load_batch(batch_dir: str | Path) -> list[MatchTrace]:
    return [load_match(p) for p in sorted(Path(batch_dir).glob("*.jsonl"))]


# -- per-decision features -------------------------------------------------------


def decision_features(d: Decision) -> dict[str, float]:
    """Flat numeric features for one decision (the parcel/tracer substrate)."""
    obs = d.obs
    own = obs.get("own", {})
    units = own.get("units", []) or []
    buildings = own.get("buildings", []) or []
    summary = obs.get("summary", {}) or {}
    resources = obs.get("resources", {}) or {}
    shaping = (d.reward or {}).get("shaping", {}) or {}
    tools = [c.get("tool", "?") for c in d.commands]
    f: dict[str, float] = {
        "tick": float(d.tick),
        "brass": float(resources.get("brass", 0)),
        "pop": float(resources.get("pop", 0)),
        "workers": float(sum(1 for u in units if u.get("type") == "worker")),
        "infantry": float(sum(1 for u in units if u.get("type") == "infantry")),
        "tanks": float(sum(1 for u in units if u.get("type") == "tank")),
        "army_supply": float(summary.get("own_army_supply", 0)),
        "barracks": float(sum(1 for b in buildings if b.get("type") == "barracks")),
        "factories": float(sum(1 for b in buildings if b.get("type") == "factory")),
        "hq_hp": float((own.get("hq") or {}).get("hp", 0)),
        "visible_enemies": float(len(obs.get("visible_enemies", []) or [])),
        "known_enemy_buildings": float(len(obs.get("known_enemy_buildings", []) or [])),
        "threats_near_hq": float(summary.get("threats_near_hq", 0)),
        "idle_workers": float(len(summary.get("idle_workers", []) or [])),
        "commands": float(d.issued),
        "rejected": float(d.rejected),
        "latency_ms": float(d.latency_ms),
        "cost_ticks": float(d.cost_ticks),
        "d_brass_gathered": float(shaping.get("d_brass_gathered", 0)),
        "d_enemy_value_destroyed": float(shaping.get("d_enemy_value_destroyed", 0)),
        "d_own_value_lost": float(shaping.get("d_own_value_lost", 0)),
    }
    for tool in TOOLS:
        f[f"cmd_{tool}"] = float(tools.count(tool))
    # Closest approach of own units to the enemy start (attack intent).
    enemy_start = (obs.get("map", {}) or {}).get("enemy_start")
    if enemy_start and units:
        ex, ey = float(enemy_start[0]), float(enemy_start[1])
        f["closest_approach"] = min(
            math.hypot(float(u.get("x", 0)) - ex, float(u.get("y", 0)) - ey)
            for u in units)
    else:
        f["closest_approach"] = 999.0
    return f


def player_feature_stream(match: MatchTrace, player: int) -> list[dict[str, float]]:
    return [decision_features(d) for d in match.player_decisions(player)]


# -- TurnTrace conversion ----------------------------------------------------------


def decision_traces(match: MatchTrace, player: int,
                    parcel_of=None) -> list[TurnTrace]:
    """One TurnTrace per decision (sessionizer/regime analysis grain).

    The chosen candidate is the decision's dominant tool; a decision
    with any rejected command carries a ``user_edit_diff``. For
    hypothesis evidence use :func:`command_traces` instead — a
    dominant-tool summary hides minority commands (a build order
    riding alongside a gather order vanishes), which silently
    starves sparse-signal hypotheses of contradictions.
    """
    decs = match.player_decisions(player)
    vocab = sorted({c.get("tool", "?") for d in decs for c in d.commands}) or ["wait"]
    label = match.labels[player] if player < len(match.labels) else f"player-{player}"
    out: list[TurnTrace] = []
    for i, d in enumerate(decs):
        feats = decision_features(d)
        tools = [c.get("tool", "?") for c in d.commands]
        dominant = max(set(tools), key=tools.count) if tools else "wait"
        chosen_idx = vocab.index(dominant) if dominant in vocab else 0
        edit = None
        if d.rejected:
            bad = [c.get("tool", "?") for c, r in zip(d.commands, d.results)
                   if not r.get("ok", True)]
            edit = f"rejected:{','.join(bad)}"
        parcel = parcel_of(feats) if parcel_of else "unknown"
        prompt_hash = hashlib.sha256(
            f"{match.match_id}|{d.tick}|{feats['brass']:.0f}|{feats['army_supply']:.0f}"
            .encode()).hexdigest()[:16]
        out.append(TurnTrace(
            user_id=label, session_id=match.match_id, turn_idx=i,
            prompt_hash=prompt_hash, intent_parcel=parcel,
            candidates=vocab, chosen_idx=chosen_idx,
            user_edit_diff=edit, tool_abandoned=d.timed_out,
            latency_ms=d.latency_ms,
            topic_tags=[match.ruleset, match.factions[player]
                        if player < len(match.factions) else "?"],
        ))
    return out


def command_traces(match: MatchTrace, player: int,
                   parcel_of=None) -> list[TurnTrace]:
    """One TurnTrace per issued command (hypothesis-evidence grain).

    Each command is a turn: candidates are the tool vocabulary, the
    chosen candidate is the command's tool, and a rejected command
    carries the ``user_edit_diff``. Decision latency is attributed to
    each command in the bundle.
    """
    decs = match.player_decisions(player)
    vocab = sorted({c.get("tool", "?") for d in decs for c in d.commands}) or ["wait"]
    label = match.labels[player] if player < len(match.labels) else f"player-{player}"
    out: list[TurnTrace] = []
    idx = 0
    for d in decs:
        feats = decision_features(d)
        parcel = parcel_of(feats) if parcel_of else "unknown"
        cmds = d.commands or [{"tool": "wait"}]
        for j, c in enumerate(cmds):
            tool = c.get("tool", "?")
            ok = True
            if j < len(d.results):
                ok = bool(d.results[j].get("ok", True))
            out.append(TurnTrace(
                user_id=label, session_id=match.match_id, turn_idx=idx,
                prompt_hash=hashlib.sha256(
                    f"{match.match_id}|{d.tick}|{j}|{tool}".encode()
                ).hexdigest()[:16],
                intent_parcel=parcel,
                candidates=vocab,
                chosen_idx=vocab.index(tool) if tool in vocab else 0,
                user_edit_diff=None if ok else f"rejected:{tool}",
                tool_abandoned=d.timed_out,
                latency_ms=d.latency_ms,
                topic_tags=[match.ruleset, match.factions[player]
                            if player < len(match.factions) else "?"],
            ))
            idx += 1
    return out
