"""Game-phase parcels for Neon Brass (the GPIP atlas, game-shaped).

The shared atlas is five phases. Boundaries are derived from trace
features, not hand-timed: a decision's parcel is a deterministic
function of its feature dict, and the PM-AR sessionizer running over
the same feature stream should find its boundaries where the parcel
changes — the adapter's built-in cross-check.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

PARCELS = ["opening_economy", "expansion", "skirmish", "siege", "retreat"]


def parcel_of(f: dict[str, float], prev: Optional[dict[str, float]] = None) -> str:
    """Classify one decision's game phase from its features.

    Priority: retreat (HQ threatened / bleeding value) > siege (big
    army at the enemy's door) > skirmish (contact) > expansion
    (barracks up, building) > opening_economy.
    """
    army = f.get("army_supply", 0.0)
    contact = (f.get("visible_enemies", 0.0) > 0
               or f.get("d_enemy_value_destroyed", 0.0) > 0
               or f.get("d_own_value_lost", 0.0) > 0)
    bleeding = f.get("d_own_value_lost", 0.0) > f.get("d_enemy_value_destroyed", 0.0)
    if f.get("threats_near_hq", 0.0) > 0 or (contact and bleeding and army < 6):
        return "retreat"
    at_door = f.get("closest_approach", 999.0) < 18.0
    if army >= 10 and (at_door or f.get("known_enemy_buildings", 0.0) > 0):
        return "siege"
    if contact:
        return "skirmish"
    if f.get("barracks", 0.0) >= 1:
        return "expansion"
    return "opening_economy"


def parcel_stream(features: Sequence[dict[str, float]]) -> list[str]:
    out: list[str] = []
    prev: Optional[dict[str, float]] = None
    for f in features:
        out.append(parcel_of(f, prev))
        prev = f
    return out


_FEATURE_KEYS = ["brass", "workers", "infantry", "army_supply", "barracks",
                 "visible_enemies", "threats_near_hq", "closest_approach",
                 "d_enemy_value_destroyed", "d_own_value_lost"]


def feature_vector(f: dict[str, float]) -> np.ndarray:
    """Normalised feature vector for sessionizer embeddings."""
    vals = []
    for k in _FEATURE_KEYS:
        v = float(f.get(k, 0.0))
        if k == "closest_approach":
            v = min(v, 90.0) / 90.0
        elif k in ("brass",):
            v = v / 2000.0
        elif k in ("d_enemy_value_destroyed", "d_own_value_lost"):
            v = min(v, 500.0) / 500.0
        else:
            v = v / 20.0
        vals.append(v)
    return np.asarray(vals, dtype=float)


def parcel_transitions(parcels: Sequence[str]) -> list[int]:
    """Indices where the parcel changes (ground truth for sessionizer checks)."""
    return [i for i in range(1, len(parcels)) if parcels[i] != parcels[i - 1]]
