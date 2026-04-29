from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


EPS = 1e-12


def safe_rate(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return np.nan
    return numerator / denominator


def collapse_sensitive(values: Iterable[object], privileged_value: str) -> pd.Series:
    series = pd.Series(values).astype(str)
    return pd.Series(
        np.where(series == str(privileged_value), "privileged", "unprivileged"),
        index=series.index,
    )


def performance_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_high_risk": precision_score(y_true, y_pred, zero_division=0),
        "recall_high_risk": recall_score(y_true, y_pred, zero_division=0),
        "f1_high_risk": f1_score(y_true, y_pred, zero_division=0),
        "high_risk_rate": float(np.mean(y_pred == 1)),
    }


def group_rates(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    sensitive: Iterable[object],
    privileged_value: str,
) -> dict[str, dict[str, float]]:
    y_true = pd.Series(y_true).astype(int).reset_index(drop=True)
    y_pred = pd.Series(y_pred).astype(int).reset_index(drop=True)
    groups = collapse_sensitive(sensitive, privileged_value).reset_index(drop=True)
    out: dict[str, dict[str, float]] = {}

    for label in ["privileged", "unprivileged"]:
        mask = groups == label
        yt = y_true[mask]
        yp = y_pred[mask]
        n = len(yt)
        n_true_0 = int((yt == 0).sum())
        n_true_1 = int((yt == 1).sum())
        out[label] = {
            "n": float(n),
            "favorable_rate": safe_rate(float((yp == 0).sum()), n),
            "high_risk_rate": safe_rate(float((yp == 1).sum()), n),
            "tnr_favorable": safe_rate(float(((yt == 0) & (yp == 0)).sum()), n_true_0),
            "fnr_favorable": safe_rate(float(((yt == 1) & (yp == 0)).sum()), n_true_1),
            "tpr_high_risk": safe_rate(float(((yt == 1) & (yp == 1)).sum()), n_true_1),
            "fpr_high_risk": safe_rate(float(((yt == 0) & (yp == 1)).sum()), n_true_0),
        }
    return out


def fairness_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    sensitive: Iterable[object],
    privileged_value: str,
) -> dict[str, float]:
    rates = group_rates(y_true, y_pred, sensitive, privileged_value)
    unpriv = rates["unprivileged"]
    priv = rates["privileged"]

    favorable_priv = priv["favorable_rate"]
    favorable_unpriv = unpriv["favorable_rate"]
    tnr_diff = unpriv["tnr_favorable"] - priv["tnr_favorable"]
    fnr_diff = unpriv["fnr_favorable"] - priv["fnr_favorable"]

    return {
        "statistical_parity_diff_favorable": favorable_unpriv - favorable_priv,
        "disparate_impact_favorable": favorable_unpriv / (favorable_priv + EPS),
        "equal_opportunity_diff_favorable": tnr_diff,
        "average_odds_diff_favorable": np.nanmean([tnr_diff, fnr_diff]),
        "high_risk_rate_gap_unpriv_minus_priv": unpriv["high_risk_rate"] - priv["high_risk_rate"],
        "tpr_gap_high_risk_unpriv_minus_priv": unpriv["tpr_high_risk"] - priv["tpr_high_risk"],
        "fpr_gap_high_risk_unpriv_minus_priv": unpriv["fpr_high_risk"] - priv["fpr_high_risk"],
        "privileged_favorable_rate": favorable_priv,
        "unprivileged_favorable_rate": favorable_unpriv,
        "privileged_high_risk_rate": priv["high_risk_rate"],
        "unprivileged_high_risk_rate": unpriv["high_risk_rate"],
    }


def model_report_row(
    dataset: str,
    model: str,
    method: str,
    y_true: Iterable[int],
    y_pred: Iterable[int],
    sensitive: Iterable[object],
    privileged_value: str,
) -> dict[str, object]:
    row: dict[str, object] = {
        "dataset": dataset,
        "model": model,
        "method": method,
    }
    row.update(performance_metrics(y_true, y_pred))
    row.update(fairness_metrics(y_true, y_pred, sensitive, privileged_value))
    return row


def dataframe_report(
    dataset: str,
    predictions: dict[tuple[str, str], Iterable[int]],
    y_true: Iterable[int],
    sensitive: Iterable[object],
    privileged_value: str,
) -> pd.DataFrame:
    rows = []
    for (model, method), y_pred in predictions.items():
        rows.append(
            model_report_row(
                dataset=dataset,
                model=model,
                method=method,
                y_true=y_true,
                y_pred=y_pred,
                sensitive=sensitive,
                privileged_value=privileged_value,
            )
        )
    return pd.DataFrame(rows)

