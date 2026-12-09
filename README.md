# COM774 Coursework 2 — CI/CD Build Failure Prediction (MLOps Pipeline)

Stage 1 foundation for **CW2**: modular leak-free training pipeline, chronological splits, MLflow experiment tracking (Iteration 1 vs. Iteration 2), automated `unittest` + Regression Gate suite, and Governance Model Card.

## Directory Structure
```text
cw2/
├── data/
│   ├── raw/                  # CW1 raw log & anomaly log
│   └── processed/            # CW1 cleaned dataset (ci_builds_clean.csv)
├── models/                   # Saved champion model, metadata & model_card.md
├── reports/                  # Evaluation JSON & comparison/PR/confusion plots
├── src/                      # Modular config, data_loader, pipeline, evaluate, train
├── tests/                    # Python unittest suite (data, pipeline, regression gate)
├── requirements.txt
└── README.md
```

## Setup
Run from inside `cw2/`:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run Training (Iteration 1 + Iteration 2 + MLflow + Regression Gate)
```powershell
.\.venv\Scripts\python.exe -m src.train
```

## Launch Local MLflow UI
```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```
Then open `http://127.0.0.1:5000` in your browser.

## Run Automated Tests & Regression Gate
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Run FastAPI Prediction Service Locally
```powershell
.\.venv\Scripts\uvicorn.exe src.api:app --reload --port 8000
```
Open `http://127.0.0.1:8000/docs` for interactive Swagger API docs.

## Run Containerised API with Docker Desktop
```powershell
docker compose up -d --build
```
Check health (`http://127.0.0.1:8000/health`) and stop when finished:
```powershell
docker compose down
```

## Postman API Testing
Import `postman/ci_build_failure_api.postman_collection.json` into Postman and run the collection against `http://localhost:8000` (or update `base_url` for Azure ML).

## Locust Load & Stress Testing
Interactive Web UI (open `http://127.0.0.1:8089`):
```powershell
.\.venv\Scripts\locust.exe -f load_tests/locustfile.py --host http://127.0.0.1:8000
```
Headless benchmark (20 users for 15 seconds):
```powershell
.\.venv\Scripts\locust.exe -f load_tests/locustfile.py --headless -u 20 -r 5 -t 15s --host http://127.0.0.1:8000 --csv=reports/locust_local
```

## Stage 3: Drift Monitoring & Iteration 3 Retraining
1. Simulate incoming drifted July 2026 builds (`1,000` rows):
```powershell
.\.venv\Scripts\python.exe -m src.simulate_july_batch
```
2. Run PSI + Kolmogorov-Smirnov drift detection (generates `reports/drift_report.html` and `reports/drift_report.json`):
```powershell
.\.venv\Scripts\python.exe -m src.monitor
```
3. Run drift-triggered Iteration 3 retraining (logs to MLflow and saves `models/retrained_v3_model.joblib`):
```powershell
.\.venv\Scripts\python.exe -m src.retrain
```

## Microsoft Azure ML Deployment (CLI v2 / SDK v2)
1. Log in and set defaults (`az login`, `az account set --subscription <SUB_ID>`):
```powershell
az ml data create -f azureml/data_asset_v2.yml -g <RESOURCE_GROUP> -w <WORKSPACE>
az ml model create --name ci-build-failure-predictor --path models --type custom_model -g <RESOURCE_GROUP> -w <WORKSPACE>
az ml online-endpoint create -f azureml/endpoint.yml -g <RESOURCE_GROUP> -w <WORKSPACE>
az ml online-deployment create -f azureml/deployment.yml --all-traffic -g <RESOURCE_GROUP> -w <WORKSPACE>
```
2. Or register Data Assets `v1`, `v2`, `v3` and the champion model via Python SDK:
```powershell
.\.venv\Scripts\python.exe azureml/setup_azureml.py
```

## GitHub Actions CI/CD & Live Commit Risk Prediction
`.github/workflows/ci_cd.yml` runs on every `push` / `pull_request` to `main`:
- Trains Iteration 1 & 2, runs the Regression Gate and `unittest` suite.
- Builds the Docker container (or calls `AZURE_ENDPOINT_URL` if set as a GitHub Secret) and posts real-time commit risk predictions to the GitHub Actions Summary and Pull Request comments.


