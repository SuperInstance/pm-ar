"""Ledger: append-only profile snapshots with diff and rollback.

Every committed profile state is snapshotted immutably. Rollback
restores a prior snapshot *exactly* (the drift bench asserts byte-level
equality of the restored trait vector), and diffs make adaptation
auditable: what changed, when, and by how much. Snapshots export to
plain JSON so profiles survive backbone upgrades.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ..schemas.profile import UserProfile


@dataclass
class Snapshot:
    user_id: str
    version: int
    ts: float
    profile: dict[str, Any]
    reason: str = ""


@dataclass
class ProfileDiff:
    user_id: str
    from_version: int
    to_version: int
    trait_l2: float
    hypothesis_changes: dict[str, tuple[float, float]] = field(default_factory=dict)
    tau_delta: float = 0.0
    episodes_delta: int = 0


class Ledger:
    """Append-only versioned store of profile snapshots."""

    def __init__(self) -> None:
        self._snapshots: dict[str, list[Snapshot]] = {}

    def commit(self, profile: UserProfile, reason: str = "",
               ts: Optional[float] = None) -> Snapshot:
        snap = Snapshot(
            user_id=profile.user_id,
            version=profile.version,
            ts=ts if ts is not None else time.time(),
            profile=copy.deepcopy(profile.to_dict()),
            reason=reason,
        )
        self._snapshots.setdefault(profile.user_id, []).append(snap)
        return snap

    def history(self, user_id: str) -> list[Snapshot]:
        return list(self._snapshots.get(user_id, []))

    def get(self, user_id: str, version: int) -> Optional[Snapshot]:
        for snap in self._snapshots.get(user_id, []):
            if snap.version == version:
                return snap
        return None

    def latest(self, user_id: str) -> Optional[Snapshot]:
        hist = self._snapshots.get(user_id, [])
        return hist[-1] if hist else None

    def rollback(self, user_id: str, to_version: int) -> UserProfile:
        """Restore the profile exactly as of ``to_version``.

        The restored profile is a fresh object deep-copied from the
        snapshot; the ledger itself is not rewound (append-only), so a
        rollback is itself auditable as a new commit by the caller.
        """
        snap = self.get(user_id, to_version)
        if snap is None:
            raise KeyError(f"no snapshot v{to_version} for user {user_id!r}")
        return UserProfile.from_dict(copy.deepcopy(snap.profile))

    def diff(self, user_id: str, v_from: int, v_to: int) -> ProfileDiff:
        a = self.get(user_id, v_from)
        b = self.get(user_id, v_to)
        if a is None or b is None:
            raise KeyError(f"missing snapshot for diff {v_from}->{v_to}")
        pa, pb = a.profile, b.profile
        va = pa.get("trait_vector", [])
        vb = pb.get("trait_vector", [])
        l2 = float(sum((x - y) ** 2 for x, y in zip(va, vb)) ** 0.5)
        changes: dict[str, tuple[float, float]] = {}
        ha = pa.get("hypotheses", {})
        hb = pb.get("hypotheses", {})
        for hid in set(ha) | set(hb):
            wa = ha.get(hid, {}).get("posterior_weight", 0.0)
            wb = hb.get(hid, {}).get("posterior_weight", 0.0)
            if abs(wa - wb) > 1e-12:
                changes[hid] = (float(wa), float(wb))
        return ProfileDiff(
            user_id=user_id, from_version=v_from, to_version=v_to,
            trait_l2=l2, hypothesis_changes=changes,
            tau_delta=float(pb.get("tau_u", 0.0) - pa.get("tau_u", 0.0)),
            episodes_delta=int(pb.get("episodes", 0) - pa.get("episodes", 0)),
        )

    # -- export / import --------------------------------------------------------

    def export_json(self, user_id: Optional[str] = None) -> str:
        data = {
            uid: [vars(s) for s in snaps]
            for uid, snaps in self._snapshots.items()
            if user_id is None or uid == user_id
        }
        return json.dumps(data, sort_keys=True)

    def import_json(self, blob: str) -> None:
        data = json.loads(blob)
        for uid, snaps in data.items():
            self._snapshots[uid] = [Snapshot(**s) for s in snaps]
