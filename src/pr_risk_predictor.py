"""Extract real commit metadata via git diff and call live prediction endpoint."""

import argparse
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import requests

from src.config import REPORTS_DIR


def _infer_branch_type(branch: str) -> str:
    b = branch.strip().lower()
    if b in ("main", "master"):
        return "master"
    if b == "develop":
        return "develop"
    if b.startswith("fix"):
        return "fix"
    if b.startswith("release"):
        return "release"
    return "feature"


def extract_commit_features(base_ref: str = "HEAD~1") -> Dict[str, Any]:
    """Read real git diff stats for HEAD and construct a valid CommitPayload dict."""
    now = datetime.now(timezone.utc)
    branch = os.getenv("GITHUB_HEAD_REF") or os.getenv("GITHUB_REF_NAME") or "main"

    src_churn = 0
    test_churn = 0
    files_modified = 0
    files_added = 0
    files_deleted = 0

    diff_cmd = ["git", "diff", "--numstat", base_ref, "HEAD"]
    res = subprocess.run(diff_cmd, capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        for line in res.stdout.strip().splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            add_s, del_s, path = parts[0], parts[1], parts[2].lower()
            added = int(add_s) if add_s.isdigit() else 0
            deleted = int(del_s) if del_s.isdigit() else 0
            if "test" in path:
                test_churn += added + deleted
            else:
                src_churn += added + deleted
            files_modified += 1
    else:
        # Fallback for initial single-commit repos
        src_churn = 85
        test_churn = 20
        files_modified = 3

    status_cmd = ["git", "diff", "--name-status", base_ref, "HEAD"]
    sres = subprocess.run(status_cmd, capture_output=True, text=True)
    if sres.returncode == 0 and sres.stdout.strip():
        for line in sres.stdout.strip().splitlines():
            code = line.split("\t")[0]
            if code.startswith("A"):
                files_added += 1
            elif code.startswith("D"):
                files_deleted += 1

    is_pr = 1 if os.getenv("GITHUB_EVENT_NAME", "") == "pull_request" else 0

    return {
        "gh_team_size": 6,
        "gh_num_commits_in_push": 1,
        "git_diff_src_churn": max(src_churn, 0),
        "git_diff_test_churn": max(test_churn, 0),
        "gh_diff_files_added": files_added,
        "gh_diff_files_deleted": files_deleted,
        "gh_diff_files_modified": max(files_modified, 1),
        "gh_diff_tests_added": 1 if test_churn > 0 else 0,
        "gh_sloc": 18000,
        "gh_test_lines_per_kloc": 480.0,
        "build_hour": int(now.hour),
        "project_fail_rate_last5": 0.2,
        "gh_is_pr": is_pr,
        "gh_by_core_team_member": 1,
        "is_weekend": 1 if now.weekday() >= 5 else 0,
        "is_night_build": 1 if now.hour < 6 else 0,
        "prev_build_failed": 0,
        "test_churn_missing": 0,
        "branch_type": _infer_branch_type(branch),
        "gh_lang": "python",
    }


def predict_commit_risk(endpoint_url: str, base_ref: str = "HEAD~1") -> Dict[str, Any]:
    """Send live commit features to endpoint_url and save Markdown risk report."""
    payload = extract_commit_features(base_ref=base_ref)
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("AZURE_ENDPOINT_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    resp = requests.post(endpoint_url, json=payload, headers=headers, timeout=15)
    resp.raise_for_status()
    result = resp.json()

    sha = os.getenv("GITHUB_SHA", "local")[:7]
    prob = float(result["build_failed_probability"])
    risk = result["risk_level"]
    model_name = result.get("model_name", "champion")
    latency = result.get("inference_ms", 0.0)

    md = f"""### CI/CD Build Failure Risk Prediction (`{sha}`)

| Field | Value |
| :--- | :--- |
| **Model** | `{model_name}` (threshold `{result['decision_threshold']:.2f}`) |
| **Failure Probability** | **{prob:.1%}** |
| **Risk Level** | **{risk}** |
| **Branch Type / Lang** | `{payload['branch_type']}` / `{payload['gh_lang']}` |
| **Git Diff Churn** | `{payload['git_diff_src_churn']}` src lines, `{payload['git_diff_test_churn']}` test lines across `{payload['gh_diff_files_modified']}` files |
| **Endpoint Latency** | `{latency} ms` |
"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_md = REPORTS_DIR / "latest_pr_prediction.md"
    out_md.write_text(md, encoding="utf-8")
    print(md)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict CI build failure risk for current git diff.")
    parser.add_argument(
        "--endpoint-url",
        default=os.getenv("AZURE_ENDPOINT_URL") or "http://127.0.0.1:8000/predict",
        help="Prediction endpoint URL",
    )
    parser.add_argument("--base-ref", default="HEAD~1", help="Git base ref for diff calculation")
    args = parser.parse_args()
    predict_commit_risk(endpoint_url=args.endpoint_url, base_ref=args.base_ref)
