"""Register Data Assets (v1, v2, v3) and Champion Model in Microsoft Azure ML."""

import os
from pathlib import Path

from azure.ai.ml import MLClient
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Data, Model
from azure.identity import DefaultAzureCredential

CW2_ROOT = Path(__file__).resolve().parent.parent


def _require_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val:
        raise EnvironmentError(
            f"Missing environment variable '{name}'. Set AZURE_SUBSCRIPTION_ID, "
            "AZURE_RESOURCE_GROUP, and AZURE_ML_WORKSPACE before running."
        )
    return val


def setup_workspace_assets() -> None:
    sub_id = _require_env("AZURE_SUBSCRIPTION_ID")
    rg_name = _require_env("AZURE_RESOURCE_GROUP")
    ws_name = _require_env("AZURE_ML_WORKSPACE")

    ml_client = MLClient(
        DefaultAzureCredential(),
        subscription_id=sub_id,
        resource_group_name=rg_name,
        workspace_name=ws_name,
    )

    data_versions = [
        ("1", CW2_ROOT / "data" / "raw" / "ci_builds_raw.csv", "CW1 raw dirty CI build log (5,150 rows)"),
        ("2", CW2_ROOT / "data" / "processed" / "ci_builds_clean.csv", "CW1 cleaned CI build log (4,928 rows)"),
        ("3", CW2_ROOT / "data" / "processed" / "ci_builds_v3_combined.csv", "Combined Jan-Jul drifted dataset (5,928 rows)"),
    ]

    for ver, path, desc in data_versions:
        if not path.exists():
            print(f"Skipping v{ver} (not found): {path}")
            continue
        asset = Data(
            name="ci-builds-data",
            version=ver,
            description=desc,
            path=str(path),
            type=AssetTypes.URI_FILE,
        )
        registered = ml_client.data.create_or_update(asset)
        print(f"Registered Data Asset: {registered.name}:{registered.version}")

    model_dir = CW2_ROOT / "models"
    if (model_dir / "champion_model.joblib").exists():
        reg_model = ml_client.models.create_or_update(
            Model(
                name="ci-build-failure-predictor",
                path=str(model_dir),
                type=AssetTypes.CUSTOM_MODEL,
                description="COM774 CW2 CI/CD build failure prediction champion pipeline",
            )
        )
        print(f"Registered Model: {reg_model.name} (version {reg_model.version})")


if __name__ == "__main__":
    setup_workspace_assets()
