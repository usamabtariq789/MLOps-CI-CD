"""Sync MLflow runs to Azure ML Studio and deploy the Managed Online Endpoint."""

import json
import os
import shutil
from pathlib import Path

import mlflow
import requests
from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    CodeConfiguration,
    Environment,
    ManagedOnlineDeployment,
    ManagedOnlineEndpoint,
)
from azure.identity import DeviceCodeCredential

TENANT_ID = "6f0b9487-4fa8-42a8-aeb4-bf2e2c22d4e8"
SUBSCRIPTION_ID = "0a67c1c9-1a0b-409f-881f-bfb44b83bc77"
RESOURCE_GROUP = "rg-com774-cw2"
WORKSPACE_NAME = "mlw-com774-cw2"
ENDPOINT_NAME = "ci-build-predictor-usama"

CW2_ROOT = Path(__file__).resolve().parent.parent
AZUREML_DIR = Path(__file__).resolve().parent


def _sync_mlflow_runs(ml_client: MLClient) -> None:
    """Log Iteration 1, 2 & 3 summary metrics into Azure ML Jobs via MLflow."""
    ws = ml_client.workspaces.get(WORKSPACE_NAME)
    mlflow.set_tracking_uri(ws.mlflow_tracking_uri)
    mlflow.set_experiment("ci_cd_build_failure_prediction")

    eval_path = CW2_ROOT / "reports" / "evaluation_summary.json"
    if eval_path.exists():
        summary = json.loads(eval_path.read_text(encoding="utf-8"))
        with mlflow.start_run(run_name="iteration_1_baseline_logreg"):
            mlflow.log_params({"iteration": 1, "model_type": "logreg", "decision_threshold": 0.50})
            for k, v in summary["iteration_1"]["test_metrics"].items():
                mlflow.log_metric(f"test_{k}", float(v))

        with mlflow.start_run(run_name="iteration_2_logreg_balanced"):
            mlflow.log_params({
                "iteration": 2,
                "model_type": summary["metadata"]["model_type"],
                "decision_threshold": summary["metadata"]["decision_threshold"],
                "class_weight": "balanced",
            })
            for k, v in summary["iteration_2"]["test_metrics"].items():
                mlflow.log_metric(f"test_{k}", float(v))
            for png in ("iteration_comparison.png", "pr_curve.png", "confusion_matrix.png"):
                p = CW2_ROOT / "reports" / png
                if p.exists():
                    mlflow.log_artifact(str(p), artifact_path="plots")

    retrain_path = CW2_ROOT / "reports" / "retraining_summary.json"
    if retrain_path.exists():
        ret = json.loads(retrain_path.read_text(encoding="utf-8"))
        with mlflow.start_run(run_name="iteration_3_retrained_after_drift"):
            mlflow.log_params({
                "iteration": 3,
                "trigger": "drift_detected",
                "decision_threshold": ret["decision_threshold"],
            })
            for k, v in ret["iteration_3_july_holdout"].items():
                mlflow.log_metric(f"july_test_{k}", float(v))
            drift_html = CW2_ROOT / "reports" / "drift_report.html"
            if drift_html.exists():
                mlflow.log_artifact(str(drift_html), artifact_path="monitoring")

    print("Synced Iteration 1, 2 & 3 runs to Azure ML Studio Jobs.")


def _prepare_staging_dir() -> Path:
    """Copy only score.py and minimal src/ modules for fast endpoint upload."""
    stage_dir = AZUREML_DIR / "_deploy_code"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "src").mkdir(parents=True, exist_ok=True)
    shutil.copy2(AZUREML_DIR / "score.py", stage_dir / "score.py")
    for fname in ("__init__.py", "config.py", "pipeline.py"):
        shutil.copy2(CW2_ROOT / "src" / fname, stage_dir / "src" / fname)
    return stage_dir


def _device_code_prompt(verification_uri: str, user_code: str, expires_on) -> None:
    print("\n==========================================", flush=True)
    print("AZURE DEVICE LOGIN REQUIRED", flush=True)
    print(f"1. Open in your browser: {verification_uri}", flush=True)
    print(f"2. Enter code          : {user_code}", flush=True)
    print("==========================================\n", flush=True)


def main() -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    print("Requesting Azure device login code (Tariq-UB@ulster.ac.uk)...", flush=True)
    credential = DeviceCodeCredential(
        tenant_id=TENANT_ID,
        prompt_callback=_device_code_prompt,
    )
    ml_client = MLClient(
        credential=credential,
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME,
    )

    _sync_mlflow_runs(ml_client)

    stage_dir = _prepare_staging_dir()

    print(f"Creating/updating Managed Online Endpoint '{ENDPOINT_NAME}'...")
    endpoint = ManagedOnlineEndpoint(
        name=ENDPOINT_NAME,
        auth_mode="key",
        description="COM774 CW2 CI/CD Build Failure Predictor",
    )
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()

    print("Deploying 'blue' on Standard_DS2_v2 (this takes ~6-8 minutes)...")
    deployment = ManagedOnlineDeployment(
        name="blue",
        endpoint_name=ENDPOINT_NAME,
        model="azureml:ci-build-failure-predictor:1",
        code_configuration=CodeConfiguration(
            code=str(stage_dir),
            scoring_script="score.py",
        ),
        environment=Environment(
            conda_file=str(AZUREML_DIR / "conda_env.yml"),
            image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
        ),
        instance_type="Standard_DS2_v2",
        instance_count=1,
    )
    ml_client.online_deployments.begin_create_or_update(deployment).result()

    endpoint.traffic = {"blue": 100}
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()

    ep = ml_client.online_endpoints.get(ENDPOINT_NAME)
    keys = ml_client.online_endpoints.get_keys(ENDPOINT_NAME)

    print("\n=== Azure ML Endpoint Ready ===")
    print(f"Scoring URI : {ep.scoring_uri}")
    print(f"Primary Key : {keys.primary_key}")

    sample_payload = {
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
    resp = requests.post(
        ep.scoring_uri,
        json=sample_payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {keys.primary_key}",
        },
        timeout=30,
    )
    print(f"Smoke Test HTTP {resp.status_code}: {resp.text}")


if __name__ == "__main__":
    main()
