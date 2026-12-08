"""Automated Performance Regression Gate tests on trained CW2 artifacts."""

import json
import unittest

import joblib

from src.config import DATA_PATH, MODELS_DIR, REGRESSION_THRESHOLDS, REPORTS_DIR
from src.data_loader import chronological_split, load_clean_data, split_features_target
from src.evaluate import compute_metrics


class TestRegressionGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        summary_path = REPORTS_DIR / "evaluation_summary.json"
        model_path = MODELS_DIR / "champion_model.joblib"
        if not summary_path.exists() or not model_path.exists():
            raise unittest.SkipTest("Training artifacts not generated yet. Run `python -m src.train` first.")
        cls.summary = json.loads(summary_path.read_text(encoding="utf-8"))
        cls.champion = joblib.load(model_path)

    def test_regression_gate_passed(self):
        self.assertTrue(
            self.summary["regression_gate_passed"],
            msg=f"Regression gate failed: {self.summary.get('regression_gate_reasons')}",
        )

    def test_champion_meets_minimum_thresholds(self):
        m = self.summary["iteration_2"]["test_metrics"]
        self.assertGreaterEqual(m["roc_auc"], REGRESSION_THRESHOLDS["min_roc_auc"])
        self.assertGreaterEqual(m["pr_auc"], REGRESSION_THRESHOLDS["min_pr_auc"])
        self.assertGreaterEqual(m["f1"], REGRESSION_THRESHOLDS["min_f1"])

    def test_iteration_2_beats_iteration_1_f1_without_pr_auc_regression(self):
        m1 = self.summary["iteration_1"]["test_metrics"]
        m2 = self.summary["iteration_2"]["test_metrics"]
        self.assertGreater(m2["f1"], m1["f1"])
        self.assertGreaterEqual(m2["pr_auc"], m1["pr_auc"] - 0.01)

    def test_saved_champion_reproduces_recorded_test_metrics(self):
        df = load_clean_data(DATA_PATH)
        _, _, test_df = chronological_split(df)
        X_test, y_test = split_features_target(test_df)
        thresh = self.summary["metadata"]["decision_threshold"]
        probs = self.champion.predict_proba(X_test)[:, 1]
        recomputed = compute_metrics(y_test, probs, threshold=thresh)
        recorded = self.summary["iteration_2"]["test_metrics"]
        self.assertAlmostEqual(recomputed["roc_auc"], recorded["roc_auc"], places=4)
        self.assertAlmostEqual(recomputed["pr_auc"], recorded["pr_auc"], places=4)
        self.assertAlmostEqual(recomputed["f1"], recorded["f1"], places=4)


if __name__ == "__main__":
    unittest.main()
