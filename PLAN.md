# NVDA Market Intelligence — Initial Engineering Plan

**Student:** 23I-0656  
**Repository:** https://github.com/Fastian-afk/nvda-23I-0656  
**Container Registry:** ghcr.io/fastian-afk/nvda-23i-0656  
**Challenge:** NVDA Market Intelligence  
**Architecture:** Production-minded, containerized, autonomous MLOps platform

## 1. Objective

Build a reproducible, observable and autonomous machine-learning service that estimates the probability of NVIDIA (NVDA) closing higher on the next trading session.

The system must operate in two modes:

- **Offline:** Fully self-contained development and verification using the instructor-provided historical dataset. No instructor API requests.
- **Replay:** Autonomous polling, data validation, prediction, drift detection, retraining, model promotion/rejection, prediction submission and operational evidence delivery.

The implementation will prioritize correctness, reproducibility, reliability, security and observable behavior over unnecessary complexity.

## 2. Architecture

The platform will consist of the following components:

1. **Data engineering:** Extract NVDA from the supplied all-stocks dataset, normalize the required OHLCV schema, validate observations and maintain reproducible data snapshots.
2. **Feature engineering:** Generate causal technical features using only information available through the prediction date.
3. **Model training:** Train a CPU-efficient probabilistic classifier, calibrate probabilities and evaluate it using chronological out-of-sample validation.
4. **Experiment tracking:** Track real MLflow runs, model artifacts, data versions, evaluation metrics and promotion lineage.
5. **Data versioning:** Maintain DVC-managed v1 and v2 snapshots with reproducible retrieval.
6. **Prediction service:** Expose a FastAPI application on port 8000 with health, readiness, prediction, metrics and agent-status endpoints.
7. **Autonomous agent:** Implement a persistent decision-making state machine for offline operation and instructor replay.
8. **Model governance:** Detect drift, request retraining, evaluate candidates and automatically promote or reject models while preserving a working incumbent.
9. **Evidence management:** Persist predictions, operational traces, receipts, raw snapshots, model manifests and lifecycle records.
10. **Observability:** Export Prometheus metrics, provide Grafana dashboards and configure Alertmanager-to-Slack notifications.
11. **Infrastructure:** Package services using Docker Compose and provide Kubernetes Deployment, Service and HPA manifests.
12. **CI/CD:** Test, build and publish versioned container images to GitHub Container Registry.

## 3. Engineering Principles

- Strict chronological evaluation; never introduce future information into features or training decisions.
- Every prediction must be reproducible and traceable to its model and input data hashes.
- Never silently replace a working model with an inferior candidate.
- Every actionable drift event must trigger an automatic retraining attempt.
- Invalid data must result in safe handling or explicit abstention, never fabricated observations.
- Submission retries must preserve the exact original prediction payload.
- Offline execution must never contact the instructor API.
- Secrets must never be committed, logged or exposed through dashboards.
- Persistent state must survive container restarts.
- Documentation must describe actual tested behavior rather than intended functionality.

## 4. Implementation Sequence

### Phase 1 — Data and Machine Learning
- Establish project structure and initial architecture documentation.
- Ingest and normalize the historical dataset.
- Implement data validation and causal feature engineering.
- Create DVC v1 and v2 snapshots.
- Train and calibrate the initial model.
- Evaluate using walk-forward or equivalent chronological validation.
- Record genuine MLflow experiments.
- Generate the initial model manifest.

### Phase 2 — API and Autonomous Agent
- Implement all five required FastAPI endpoints.
- Export all six mandatory Prometheus metrics.
- Implement canonical SHA-256 hashing and persistent JSONL evidence.
- Build the offline and replay agent state machines.
- Implement PSI and rolling Brier drift detection.
- Implement automatic retraining and candidate quality gates.
- Demonstrate both promotion and rejection with fallback.
- Build a local instructor API mock and verify the complete replay lifecycle.

### Phase 3 — Infrastructure and Deployment
- Build the application Docker image.
- Implement persistent multi-service Docker Compose infrastructure.
- Configure MLflow, Prometheus, Alertmanager and Grafana.
- Demonstrate Slack alert delivery.
- Implement Kubernetes manifests and verify deployment on the existing Kind cluster.
- Prepare a separately deployable public cloud environment with persistent storage and HTTPS.

### Phase 4 — Verification and Submission
- Implement comprehensive automated tests.
- Configure GitHub Actions for testing and image publication.
- Publish the versioned image to GHCR.
- Complete submission metadata, prompt logs and individualized challenge documentation.
- Write a comprehensive rubric-aligned README.
- Perform a fresh-clone reproducibility test and end-to-end deployment verification.

## 5. Delivery Strategy

Each phase will produce a clean, independently verifiable Git commit.

The repository will preserve the initial plan and incremental implementation history.

The final deliverable must be independently cloneable and runnable using documented PowerShell commands and Docker Compose.

The public cloud deployment must remain available for at least seven consecutive days after successful deployment, subject to the selected hosting provider's availability and billing limits.

## 6. Definition of Done

The project is complete only when:

- The historical dataset is correctly filtered to NVDA.
- DVC v1 and v2 are reproducible.
- MLflow contains genuine training experiments and promotion lineage.
- The model passes leakage-safe chronological evaluation.
- All API endpoints and mandatory metrics work.
- Offline mode runs without external API access.
- Replay mode completes a full mock instructor session.
- Both model promotion and rejection/fallback are demonstrated.
- Predictions and operational evidence are durably persisted.
- Slack alert delivery is demonstrated.
- Docker Compose starts the complete platform.
- GitHub Actions successfully tests and publishes the container.
- Kubernetes manifests deploy successfully.
- The repository can be cloned and reproduced independently.
- A public cloud deployment is accessible through HTTPS and remains running for at least seven days.

**Initial plan status:** Architecture and implementation strategy recorded before development.