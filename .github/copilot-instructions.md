# MLOps Lab Engineering Rules

- **Execution Speed:** Keep datasets lightweight and model training under 15 seconds so `dvc repro` and CI/CD pipelines complete rapidly.
- **Standard Ports (Single Source of Truth):**
  - FastAPI Inference Service: `8000` (must expose `/health` and Prometheus `/metrics` via `prometheus-fastapi-instrumentator`)
  - MLflow Tracking Server: `5000`
  - Prometheus: `9090`
  - Alertmanager: `9093`
  - Grafana: `3000`
- **DVC & MLflow:** Default to a local DVC remote (`/tmp/dvc-storage`) and local `mlruns` unless the lab specification explicitly mandates remote cloud storage.
- **Monitoring & Alerting:** Configure Prometheus `scrape_interval: 5s` and `evaluation_interval: 5s` so alerts fire quickly during live grading.
- **Containers & Kubernetes:** Use `python:3.11-slim` for Dockerfiles, pin dependencies in `requirements.txt`, and use `imagePullPolicy: IfNotPresent` in Kubernetes manifests when using local images.
- **Security:** Read all secrets (such as `SLACK_WEBHOOK_URL`) from environment variables; never hardcode credentials.
- **Kind Cluster Image Loading:** Active cluster is `kind-mlops-project`. Always run `kind load docker-image <image>:<tag> --name mlops-project` after `docker build` before applying Kubernetes manifests.
