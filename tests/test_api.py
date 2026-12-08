"""Unit and integration tests for the FastAPI prediction service."""

import unittest

from fastapi.testclient import TestClient

from src.api import app


LOW_RISK_COMMIT = {
    "gh_team_size": 5,
    "gh_num_commits_in_push": 1,
    "git_diff_src_churn": 25,
    "git_diff_test_churn": 40,
    "gh_diff_files_added": 0,
    "gh_diff_files_deleted": 0,
    "gh_diff_files_modified": 2,
    "gh_diff_tests_added": 2,
    "gh_sloc": 15000,
    "gh_test_lines_per_kloc": 600.0,
    "build_hour": 14,
    "project_fail_rate_last5": 0.0,
    "gh_is_pr": 0,
    "gh_by_core_team_member": 1,
    "is_weekend": 0,
    "is_night_build": 0,
    "prev_build_failed": 0,
    "test_churn_missing": 0,
    "branch_type": "master",
    "gh_lang": "python",
}

HIGH_RISK_COMMIT = {
    "gh_team_size": 35,
    "gh_num_commits_in_push": 12,
    "git_diff_src_churn": 4200,
    "git_diff_test_churn": 0,
    "gh_diff_files_added": 5,
    "gh_diff_files_deleted": 2,
    "gh_diff_files_modified": 38,
    "gh_diff_tests_added": 0,
    "gh_sloc": 120000,
    "gh_test_lines_per_kloc": 120.0,
    "build_hour": 3,
    "project_fail_rate_last5": 0.8,
    "gh_is_pr": 1,
    "gh_by_core_team_member": 0,
    "is_weekend": 1,
    "is_night_build": 1,
    "prev_build_failed": 1,
    "test_churn_missing": 0,
    "branch_type": "feature",
    "gh_lang": "ruby",
}


class TestPredictionAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])

    def test_model_info_endpoint(self):
        resp = self.client.get("/model-info")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("champion_name", body)

    def test_predict_low_vs_high_risk(self):
        r_low = self.client.post("/predict", json=LOW_RISK_COMMIT)
        r_high = self.client.post("/predict", json=HIGH_RISK_COMMIT)
        self.assertEqual(r_low.status_code, 200)
        self.assertEqual(r_high.status_code, 200)

        d_low = r_low.json()
        d_high = r_high.json()
        self.assertGreaterEqual(d_low["build_failed_probability"], 0.0)
        self.assertLessEqual(d_high["build_failed_probability"], 1.0)
        self.assertGreater(d_high["build_failed_probability"], d_low["build_failed_probability"])
        self.assertEqual(d_high["risk_level"], "HIGH")

    def test_predict_invalid_payload_returns_422(self):
        bad = dict(LOW_RISK_COMMIT)
        bad["git_diff_src_churn"] = -10
        bad["build_hour"] = 25
        resp = self.client.post("/predict", json=bad)
        self.assertEqual(resp.status_code, 422)

    def test_batch_predict(self):
        resp = self.client.post(
            "/predict/batch",
            json={"commits": [LOW_RISK_COMMIT, HIGH_RISK_COMMIT]},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["count"], 2)
        self.assertEqual(len(body["predictions"]), 2)


if __name__ == "__main__":
    unittest.main()
