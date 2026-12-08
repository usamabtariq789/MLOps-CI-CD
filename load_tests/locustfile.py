"""Locust load and stress test simulating concurrent CI webhook bursts."""

import os
import random
from typing import Any, Dict

from locust import HttpUser, between, task


def _random_commit_payload() -> Dict[str, Any]:
    hour = random.randint(0, 23)
    src_churn = random.choice([15, 60, 250, 900, 3500])
    test_churn = random.choice([0, 20, 120, 400])
    return {
        "gh_team_size": random.randint(2, 45),
        "gh_num_commits_in_push": random.randint(1, 10),
        "git_diff_src_churn": src_churn,
        "git_diff_test_churn": test_churn,
        "gh_diff_files_added": random.randint(0, 4),
        "gh_diff_files_deleted": random.randint(0, 2),
        "gh_diff_files_modified": random.randint(1, 20),
        "gh_diff_tests_added": random.randint(0, 3),
        "gh_sloc": random.randint(5000, 200000),
        "gh_test_lines_per_kloc": round(random.uniform(50.0, 900.0), 2),
        "build_hour": hour,
        "project_fail_rate_last5": round(random.choice([0.0, 0.2, 0.4, 0.6, 0.8]), 2),
        "gh_is_pr": random.choice([0, 1]),
        "gh_by_core_team_member": random.choice([0, 1]),
        "is_weekend": random.choice([0, 0, 0, 1]),
        "is_night_build": 1 if hour < 6 else 0,
        "prev_build_failed": random.choice([0, 0, 1]),
        "test_churn_missing": 0,
        "branch_type": random.choice(["master", "develop", "feature", "fix", "release"]),
        "gh_lang": random.choice(["ruby", "java", "python"]),
    }


class CIBaseUser(HttpUser):
    """Simulates CI/CD webhook callers requesting commit-time failure risk scores."""

    wait_time = between(0.1, 0.5)

    def on_start(self) -> None:
        self.headers: Dict[str, str] = {"Content-Type": "application/json"}
        api_key = os.getenv("API_KEY", "").strip()
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    @task(5)
    def predict_single(self) -> None:
        payload = _random_commit_payload()
        with self.client.post("/predict", json=payload, headers=self.headers, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"Expected 200, got {resp.status_code}")
                return
            data = resp.json()
            if "build_failed_probability" not in data:
                resp.failure("Missing 'build_failed_probability' in response JSON")

    @task(1)
    def predict_batch(self) -> None:
        payload = {"commits": [_random_commit_payload() for _ in range(5)]}
        with self.client.post("/predict/batch", json=payload, headers=self.headers, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"Expected 200, got {resp.status_code}")
                return
            data = resp.json()
            if data.get("count") != 5:
                resp.failure(f"Expected batch count=5, got {data.get('count')}")

    @task(1)
    def health_check(self) -> None:
        self.client.get("/health", headers=self.headers)
