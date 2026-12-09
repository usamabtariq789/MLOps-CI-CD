"""Unit and artifact tests for drift monitoring and Iteration 3 retraining."""

import json
import unittest

import numpy as np

from src.config import REPORTS_DIR
from src.monitor import compute_psi


class TestDriftMonitoring(unittest.TestCase):
    def test_psi_near_zero_for_identical_distribution(self):
        rng = np.random.default_rng(774)
        x = rng.normal(loc=50.0, scale=10.0, size=1000)
        self.assertLess(compute_psi(x, x), 0.01)

    def test_psi_detects_shifted_distribution(self):
        rng = np.random.default_rng(774)
        ref = rng.normal(loc=50.0, scale=10.0, size=1000)
        shifted = ref * 3.0 + 500.0
        self.assertGreaterEqual(compute_psi(ref, shifted), 0.20)

    def test_drift_report_detects_july_drift(self):
        report_path = REPORTS_DIR / "drift_report.json"
        if not report_path.exists():
            raise unittest.SkipTest("drift_report.json not generated yet.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(report["drift_detected"])
        self.assertGreater(len(report["drift_reasons"]), 0)

    def test_retraining_summary_exists_and_logged(self):
        retrain_path = REPORTS_DIR / "retraining_summary.json"
        if not retrain_path.exists():
            raise unittest.SkipTest("retraining_summary.json not generated yet.")
        summary = json.loads(retrain_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "completed")
        self.assertIn("iteration_3_july_holdout", summary)
        self.assertIn("mlflow_run_id", summary)


if __name__ == "__main__":
    unittest.main()
