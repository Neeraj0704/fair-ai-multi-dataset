from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from .metrics import collapse_sensitive, group_rates


def reweighing_weights(
    y: Iterable[int],
    sensitive: Iterable[object],
    privileged_value: str,
) -> np.ndarray:
    """Kamiran-Calders reweighing for binary label and binary sensitive group."""
    y_series = pd.Series(y).astype(int).reset_index(drop=True)
    group = collapse_sensitive(sensitive, privileged_value).reset_index(drop=True)
    n = len(y_series)
    weights = np.ones(n, dtype=float)

    for g in group.unique():
        for label in y_series.unique():
            joint = (group == g) & (y_series == label)
            joint_count = int(joint.sum())
            if joint_count == 0:
                continue
            expected = float((group == g).sum() * (y_series == label).sum()) / n
            weights[joint.to_numpy()] = expected / joint_count
    return weights


def _eo_objective(y_true, y_pred, sensitive_binary, privileged_value):
    rates = group_rates(y_true, y_pred, sensitive_binary, privileged_value)
    unpriv = rates["unprivileged"]
    priv = rates["privileged"]
    tpr_gap = abs(unpriv["tpr_high_risk"] - priv["tpr_high_risk"])
    fpr_gap = abs(unpriv["fpr_high_risk"] - priv["fpr_high_risk"])
    if np.isnan(tpr_gap):
        tpr_gap = 1.0
    if np.isnan(fpr_gap):
        fpr_gap = 1.0
    return tpr_gap + fpr_gap


def search_equalized_odds_thresholds(
    y_true: Iterable[int],
    scores: Iterable[float],
    sensitive: Iterable[object],
    privileged_value: str,
    thresholds: Iterable[float] | None = None,
    max_accuracy_drop: float = 0.05,
    min_positive_rate: float | None = None,
) -> dict[str, float]:
    """Find one threshold for the privileged group and one for all other groups."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    group = collapse_sensitive(sensitive, privileged_value).to_numpy()
    thresholds = list(thresholds if thresholds is not None else np.linspace(0.05, 0.95, 19))

    base_pred = (scores >= 0.5).astype(int)
    base_acc = accuracy_score(y_true, base_pred)
    base_positive_rate = float(np.mean(base_pred == 1))
    if min_positive_rate is None:
        min_positive_rate = max(0.01, base_positive_rate * 0.5)
    best = None

    for priv_thr, unpriv_thr in itertools.product(thresholds, thresholds):
        pred = np.where(
            group == "privileged",
            scores >= priv_thr,
            scores >= unpriv_thr,
        ).astype(int)
        acc = accuracy_score(y_true, pred)
        objective = _eo_objective(y_true, pred, group, "privileged")
        positive_rate = float(np.mean(pred == 1))
        valid = acc >= base_acc - max_accuracy_drop and positive_rate >= min_positive_rate
        candidate = {
            "privileged": float(priv_thr),
            "unprivileged": float(unpriv_thr),
            "accuracy": float(acc),
            "positive_rate": positive_rate,
            "objective": float(objective),
            "valid_accuracy": bool(valid),
        }
        sort_key = (
            0 if valid else 1,
            objective,
            -acc,
            abs(priv_thr - 0.5) + abs(unpriv_thr - 0.5),
        )
        if best is None or sort_key < best[0]:
            best = (sort_key, candidate)

    assert best is not None
    return best[1]


def apply_group_thresholds(
    scores: Iterable[float],
    sensitive: Iterable[object],
    privileged_value: str,
    thresholds: dict[str, float],
) -> np.ndarray:
    scores = np.asarray(scores).astype(float)
    group = collapse_sensitive(sensitive, privileged_value).to_numpy()
    priv_thr = thresholds.get("privileged", 0.5)
    unpriv_thr = thresholds.get("unprivileged", 0.5)
    return np.where(group == "privileged", scores >= priv_thr, scores >= unpriv_thr).astype(int)
