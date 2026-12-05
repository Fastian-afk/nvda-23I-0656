# NVDA Market Intelligence MLOps Rules (Roll No: 23I-0656)
- **Identity & Paths:** ROLL_NO="23I-0656", SYMBOL="NVDA", DATASET_PATH="data/nvda.csv" (mounted at /data/nvda.csv), EVIDENCE_PATH="evidence" (mounted at /evidence).
- **Mandatory Endpoints (Port 8000):** GET /health, GET /ready, GET /prediction/latest, GET /metrics, GET /agent/status.
- **Mandatory Prometheus Metrics:** nvda_predictions_total, nvda_data_validation_failures_total, nvda_drift_detected, nvda_model_retrains_total, nvda_prediction_latency_seconds, nvda_submission_failures_total.
- **Mandatory Files:** compose.yaml, .env.example, Dockerfile, dvc.yaml, PLAN.md, DECISIONS.md, challenge.md, prompts.jsonl, submission.json, Makefile, src/, tests/, monitoring/, evidence/.
- **Deployment & K8s:** Primary stack uses Docker Compose (compose.yaml). Optional bonus K8s manifests go in k8s/ using cluster kind-mlops-project (kind load docker-image <img:tag> --name mlops-project).
- **Security & Leakage:** Never use future rows/labels; never commit secrets or .env; keep training fast (<15s on CPU).
