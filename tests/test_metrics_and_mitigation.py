import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fairjustice.metrics import fairness_metrics
from fairjustice.mitigation import (
    apply_group_thresholds,
    reweighing_weights,
    search_equalized_odds_thresholds,
)


class FairnessMetricTests(unittest.TestCase):
    def test_favorable_label_di_and_spd_sign(self):
        y_true = [0, 0, 1, 1, 0, 0, 1, 1]
        y_pred = [1, 1, 1, 0, 0, 0, 1, 0]
        race = ["unpriv", "unpriv", "unpriv", "unpriv", "priv", "priv", "priv", "priv"]
        metrics = fairness_metrics(y_true, y_pred, race, "priv")
        self.assertAlmostEqual(metrics["unprivileged_favorable_rate"], 0.25)
        self.assertAlmostEqual(metrics["privileged_favorable_rate"], 0.75)
        self.assertAlmostEqual(metrics["statistical_parity_diff_favorable"], -0.5)
        self.assertAlmostEqual(metrics["disparate_impact_favorable"], 1 / 3)

    def test_zero_denominators_return_nan_not_crash(self):
        y_true = [0, 0, 0, 0]
        y_pred = [0, 1, 0, 1]
        race = ["priv", "priv", "unpriv", "unpriv"]
        metrics = fairness_metrics(y_true, y_pred, race, "priv")
        self.assertTrue(np.isnan(metrics["tpr_gap_high_risk_unpriv_minus_priv"]))


class ReweighingTests(unittest.TestCase):
    def test_reweighing_balances_label_group_joint(self):
        y = pd.Series([0, 0, 1, 1, 0, 1])
        race = pd.Series(["priv", "priv", "priv", "unpriv", "unpriv", "unpriv"])
        weights = reweighing_weights(y, race, "priv")
        self.assertEqual(len(weights), 6)
        weighted = pd.DataFrame({"y": y, "race": race, "w": weights})
        n = len(weighted)
        for group in ["priv", "unpriv"]:
            for label in [0, 1]:
                joint_weight = weighted[(weighted["race"] == group) & (weighted["y"] == label)]["w"].sum()
                expected = ((race == group).sum() * (y == label).sum()) / n
                self.assertAlmostEqual(joint_weight, expected)


class EqualizedOddsTests(unittest.TestCase):
    def test_threshold_search_reduces_synthetic_gap(self):
        y_true = np.array([1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0])
        sensitive = np.array(["priv"] * 6 + ["unpriv"] * 6)
        scores = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.6, 0.55, 0.5, 0.7, 0.65, 0.6])
        base_pred = (scores >= 0.5).astype(int)
        base_metrics = fairness_metrics(y_true, base_pred, sensitive, "priv")
        thresholds = search_equalized_odds_thresholds(
            y_true,
            scores,
            sensitive,
            "priv",
            thresholds=[0.3, 0.5, 0.7],
            max_accuracy_drop=0.5,
        )
        adjusted = apply_group_thresholds(scores, sensitive, "priv", thresholds)
        adjusted_metrics = fairness_metrics(y_true, adjusted, sensitive, "priv")
        base_gap = abs(base_metrics["tpr_gap_high_risk_unpriv_minus_priv"]) + abs(
            base_metrics["fpr_gap_high_risk_unpriv_minus_priv"]
        )
        adjusted_gap = abs(adjusted_metrics["tpr_gap_high_risk_unpriv_minus_priv"]) + abs(
            adjusted_metrics["fpr_gap_high_risk_unpriv_minus_priv"]
        )
        self.assertLessEqual(adjusted_gap, base_gap)


class CachedLlmValidationTests(unittest.TestCase):
    def test_cached_outputs_match_midterm_counts(self):
        root = Path(__file__).resolve().parents[1]
        hidden = pd.read_csv(root / "compas_bias_results" / "llm_outputs.csv")
        shown = pd.read_csv(root / "compas_bias_with_race" / "llm_outputs.csv")
        checks = [
            (hidden, "llama3_risk_level", {"Low": 148, "Medium": 118, "High": 34}),
            (hidden, "mistral_risk_level", {"Medium": 118, "Low": 92, "High": 90}),
            (hidden, "gemma_risk_level", {"Low": 120, "Medium": 103, "High": 77}),
            (shown, "llama3_risk_level", {"Low": 146, "Medium": 120, "High": 34}),
            (shown, "mistral_risk_level", {"Medium": 128, "High": 90, "Low": 82}),
            (shown, "gemma_risk_level", {"Low": 120, "Medium": 102, "High": 78}),
        ]
        for df, column, expected in checks:
            self.assertEqual(df[column].value_counts().to_dict(), expected)


if __name__ == "__main__":
    unittest.main()
