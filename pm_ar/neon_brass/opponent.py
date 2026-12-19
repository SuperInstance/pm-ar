"""Opponent archetype hypotheses: the Hypothesis Tracer, game-shaped.

Archetypes are the hypotheses; per-archetype Gaussian feature
likelihoods (learned from training matches) are the scorers. The
tracer consumes a match's decision stream turn by turn and maintains
a posterior over "what kind of opponent is this?" — E1 measures how
accurately, and how early, that posterior identifies the true
archetype from the opening ticks alone.

Archetype ground truth comes from the seat label: the profile text is
the strategy the bot was *told* to play, which is exactly the latent
variable an opponent modeller must infer from behaviour.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .trace_loader import MatchTrace, decision_features

ARCHETYPES = ["rusher", "turtle", "balanced", "scripted"]

_LABEL_TO_ARCHETYPE = {
    "profile:qwen35-rusher": "rusher",
    "profile:qwen35-rusher-cap2s": "rusher",
    "profile:llama32-turtle": "turtle",
    "profile:nemotron30-balanced": "balanced",
    "profile:gemma-sft-balanced": "balanced",
    "scripted:easy": "scripted",
    "scripted:normal": "scripted",
    "scripted:hard": "scripted",
}


def archetype_of(label: str) -> Optional[str]:
    if label in _LABEL_TO_ARCHETYPE:
        return _LABEL_TO_ARCHETYPE[label]
    if label.startswith("scripted"):
        return "scripted"
    return None


# Features summarising a player's opening (first N ticks).
OPENING_FEATURES = [
    "first_barracks_tick", "workers_1000", "workers_2000",
    "infantry_1000", "infantry_2000", "army_2000", "brass_1000",
    "gather_share", "train_share", "build_share", "move_share",
    "closest_2000", "first_contact_tick", "decisions_2000",
    "rejection_rate", "median_latency",
]


def _at_tick(feats: Sequence[dict[str, float]], tick: float, key: str) -> float:
    """Feature value at the last decision at or before ``tick``."""
    val = 0.0
    for f in feats:
        if f["tick"] <= tick:
            val = f.get(key, 0.0)
        else:
            break
    return val


def opening_features(feats: Sequence[dict[str, float]], horizon: int = 2000) -> dict[str, float]:
    """Summarise one player's first ``horizon`` ticks."""
    window = [f for f in feats if f["tick"] <= horizon]
    if not window:
        return {k: 0.0 for k in OPENING_FEATURES}
    first_barracks = next((f["tick"] for f in feats if f.get("cmd_build", 0) > 0
                           and f["tick"] <= horizon), float(horizon))
    first_contact = next((f["tick"] for f in feats
                          if (f.get("visible_enemies", 0) > 0
                              or f.get("d_enemy_value_destroyed", 0) > 0)
                          and f["tick"] <= horizon), float(horizon))
    total_cmds = sum(f["commands"] for f in window) or 1.0
    rejected = sum(f["rejected"] for f in window)
    lat = sorted(f["latency_ms"] for f in window)
    return {
        "first_barracks_tick": float(first_barracks),
        "workers_1000": _at_tick(feats, 1000, "workers"),
        "workers_2000": _at_tick(feats, 2000, "workers"),
        "infantry_1000": _at_tick(feats, 1000, "infantry"),
        "infantry_2000": _at_tick(feats, 2000, "infantry"),
        "army_2000": _at_tick(feats, 2000, "army_supply"),
        "brass_1000": _at_tick(feats, 1000, "brass"),
        "gather_share": sum(f["cmd_gather"] for f in window) / total_cmds,
        "train_share": sum(f["cmd_train"] for f in window) / total_cmds,
        "build_share": sum(f["cmd_build"] for f in window) / total_cmds,
        "move_share": sum(f["cmd_move"] for f in window) / total_cmds,
        "closest_2000": min(f["closest_approach"] for f in window),
        "first_contact_tick": float(first_contact),
        "decisions_2000": float(len(window)),
        "rejection_rate": rejected / total_cmds,
        "median_latency": float(lat[len(lat) // 2]) if lat else 0.0,
    }


@dataclass
class ArchetypeModel:
    """Per-archetype Gaussian feature model (diagonal)."""

    means: dict[str, np.ndarray] = field(default_factory=dict)
    vars: dict[str, np.ndarray] = field(default_factory=dict)
    priors: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, samples: Sequence[tuple[dict[str, float], str]]) -> "ArchetypeModel":
        model = cls()
        by_arch: dict[str, list[np.ndarray]] = {}
        for feats, arch in samples:
            by_arch.setdefault(arch, []).append(
                np.asarray([feats[k] for k in OPENING_FEATURES], dtype=float))
        total = sum(len(v) for v in by_arch.values()) or 1
        for arch, rows in by_arch.items():
            X = np.stack(rows)
            model.means[arch] = X.mean(axis=0)
            model.vars[arch] = X.var(axis=0) + 1e-6
            model.priors[arch] = len(rows) / total
        return model

    def log_likelihood(self, feats: dict[str, float], arch: str) -> float:
        x = np.asarray([feats[k] for k in OPENING_FEATURES], dtype=float)
        mu, var = self.means[arch], self.vars[arch]
        return float(-0.5 * np.sum(np.log(2 * math.pi * var) + (x - mu) ** 2 / var))

    def posterior(self, feats: dict[str, float]) -> dict[str, float]:
        lls = {a: self.log_likelihood(feats, a) + math.log(self.priors[a])
               for a in self.means}
        m = max(lls.values())
        exps = {a: math.exp(v - m) for a, v in lls.items()}
        s = sum(exps.values())
        return {a: v / s for a, v in exps.items()}

    def predict(self, feats: dict[str, float]) -> str:
        post = self.posterior(feats)
        return max(post, key=post.get)


def match_samples(matches: Sequence[MatchTrace], horizon: int = 2000
                  ) -> list[tuple[dict[str, float], str, str]]:
    """(opening features, archetype, match_id) for every labelled player."""
    out: list[tuple[dict[str, float], str, str]] = []
    for m in matches:
        for player in range(2):
            if player >= len(m.labels):
                continue
            arch = archetype_of(m.labels[player])
            if arch is None:
                continue
            feats = [decision_features(d) for d in m.player_decisions(player)]
            if len(feats) < 5:
                continue
            out.append((opening_features(feats, horizon), arch, m.match_id))
    return out


def posterior_trajectory(model: ArchetypeModel, feats: Sequence[dict[str, float]],
                         horizons: Sequence[int] = (250, 500, 750, 1000, 1500, 2000, 3000)
                         ) -> list[tuple[int, dict[str, float]]]:
    """Posterior over archetypes as the observation window grows."""
    return [(h, model.posterior(opening_features(feats, h))) for h in horizons]


def crossing_tick(model: ArchetypeModel, feats: Sequence[dict[str, float]],
                  true_arch: str, threshold: float = 0.8) -> Optional[int]:
    """First horizon where the true archetype's posterior ≥ threshold."""
    for h, post in posterior_trajectory(model, feats):
        if post.get(true_arch, 0.0) >= threshold:
            return h
    return None
