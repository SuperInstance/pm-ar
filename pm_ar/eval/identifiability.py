"""Identifiability gate: can anonymised traces be attributed to a user?

Trains a nearest-centroid classifier over per-session feature vectors
and reports leave-one-session-out attribution accuracy against the
chance baseline. The PM-AR claim under test: identifiability *rises*
with multi-session history (traits are real) while task accuracy does
not degrade — the eval harness measures the first half here and the
utility half in :mod:`edit_distance`.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _standardise(X: np.ndarray, mu: Optional[np.ndarray] = None,
                 sd: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mu is None:
        mu = X.mean(axis=0)
    if sd is None:
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def nearest_centroid_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-class centroids on standardised features."""
    Xs, mu, sd = _standardise(X)
    classes = np.unique(y)
    centroids = np.stack([Xs[y == c].mean(axis=0) for c in classes])
    return centroids, classes, mu, sd


def nearest_centroid_predict(model: tuple, X: np.ndarray) -> np.ndarray:
    centroids, classes, mu, sd = model
    Xs, _, _ = _standardise(X, mu, sd)
    # Cosine similarity to class centroids.
    Cn = centroids / np.clip(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12, None)
    Xn = Xs / np.clip(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-12, None)
    return classes[np.argmax(Xn @ Cn.T, axis=1)]


def attribution_accuracy(features: Sequence[Sequence[float]],
                         labels: Sequence[str]) -> dict[str, float]:
    """Leave-one-out attribution accuracy vs. chance and majority baselines."""
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels)
    n = len(y)
    if n < 3:
        return {"accuracy": float("nan"), "chance": float("nan"),
                "majority": float("nan"), "n": float(n)}
    preds = np.empty(n, dtype=object)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        if len(np.unique(y[mask])) < 2:
            preds[i] = y[mask][0]
            continue
        model = nearest_centroid_fit(X[mask], y[mask])
        preds[i] = nearest_centroid_predict(model, X[i:i + 1])[0]
    acc = float(np.mean(preds == y))
    classes, counts = np.unique(y, return_counts=True)
    return {
        "accuracy": acc,
        "chance": 1.0 / len(classes),
        "majority": float(counts.max() / n),
        "n": float(n),
        "classes": float(len(classes)),
    }


def identifiability_curve(session_features: dict[str, list[list[float]]],
                          depths: Sequence[int] = (1, 2, 4, 8)) -> dict[int, dict[str, float]]:
    """Attribution accuracy as a function of sessions-per-user history.

    For each depth d, each user contributes their first d sessions
    averaged into one profile vector (training) and the (d+1)-th
    session as the held-out probe. Users without d+1 sessions are
    skipped at that depth.
    """
    out: dict[int, dict[str, float]] = {}
    for d in depths:
        feats, labels = [], []
        probes, probe_labels = [], []
        for user, sessions in session_features.items():
            if len(sessions) < d + 1:
                continue
            feats.append(np.mean(np.asarray(sessions[:d], dtype=float), axis=0))
            labels.append(user)
            probes.append(np.asarray(sessions[d], dtype=float))
            probe_labels.append(user)
        if len(set(labels)) < 2:
            continue
        model = nearest_centroid_fit(np.asarray(feats), np.asarray(labels))
        preds = nearest_centroid_predict(model, np.asarray(probes))
        acc = float(np.mean(preds == np.asarray(probe_labels)))
        out[d] = {"accuracy": acc, "chance": 1.0 / len(set(labels)),
                  "users": float(len(set(labels)))}
    return out
