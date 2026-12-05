# NVDA Market Intelligence

**Student:** 23I-0656
**Problem:** Estimate the probability that NVDA closes higher on the next trading session.
**Primary local deployment:** Docker Compose
**Python:** 3.12

This repository implements a reproducible NVDA data and modeling pipeline, an
offline FastAPI service, instructor replay integration, SQLite/JSONL evidence,
Prometheus alerting, and Docker/Kubernetes deployment definitions. This
document distinguishes code that exists from behavior that has actually been
recorded or verified. In particular, do not treat configuration files or a
local mock replay as proof of a public deployment.

## Verification summary

| Area | Verified repository result | Evidence / qualification |
| --- | --- | --- |
| Phase 1 model | Calibrated Logistic Regression artifact, `nvda-v1`; calibrated test Brier `0.2544783454014337` on 188 samples | [`evidence/model_manifest.json`](evidence/model_manifest.json) |
| Phase 1 baseline | Uncalibrated test Brier `0.2530757954784317` on the same 188 samples | The uncalibrated model scored better on Brier and accuracy in this test; calibration did not improve every metric |
| Phase 2 candidate gate | Candidate Brier `0.24443703548502016` vs incumbent `0.25159786242535553`, 30 evaluation samples; promotion recorded | [`evidence/agent_events.jsonl`](evidence/agent_events.jsonl), event-2 and event-3 records |
| Phase 2 rejection | No rejected-candidate result is persisted in the checked-in event JSONL. The test suite checks rejection of an incumbent-identical model, but does not publish a separate rejection report | [`tests/test_phase2.py`](tests/test_phase2.py) |
| Replay receipts | Mock replay recorded HTTP 201 receipts for event-2 and event-3 | [`evidence/predictions.jsonl`](evidence/predictions.jsonl), [`evidence/agent_receipts.jsonl`](evidence/agent_receipts.jsonl); these are local mock receipts, not instructor-server receipts |
| Drift cooldown | SQLite-backed one-retrain-per-episode predicate has a persistence test. The historical replay JSONL itself includes repeated retrain requests for event-2/event-3, so it is not proof of no-thrashing under continuous injected drift | [`tests/test_phase4.py`](tests/test_phase4.py), [`src/agent/replay.py`](src/agent/replay.py) |
| Brier drift trigger | A 20-observation Brier helper exists, but the replay loop does not call it. Feature PSI is the active replay drift trigger | [`src/drift/brier.py`](src/drift/brier.py), [`src/agent/replay.py`](src/agent/replay.py) |
| Slack | Delivery recorded as `DELIVERED`, HTTP 200, to `#nvda-mlops-alerts` for `NVDADriftAlert` | [`evidence/slack_delivery.json`](evidence/slack_delivery.json); webhook value is redacted |
| Tests | 21 tests passed locally and in GitHub Actions (11 Phase 1, 8 Phase 2, 2 Phase 4 tests) | [Successful CI/CD run](https://github.com/Fastian-afk/nvda-23I-0656/actions/runs/47502423093) |
| Compose / Kubernetes | Compose file and Kubernetes manifests are present. Compose syntax has been checked; no successful full-stack or cluster deployment result is recorded here | [`compose.yaml`](compose.yaml), [`k8s/`](k8s/) |
| Public Cloud Deployment (Render URL) | LIVE | [https://nvda-23i-0656.onrender.com](https://nvda-23i-0656.onrender.com) — reported verified; this workspace's HTTP probe timed out, so it could not independently confirm the response |

### Important implementation and reproducibility gaps

These are called out rather than hidden behind architecture diagrams:

1. `src/drift/brier.py` calculates a Brier score only after 20 matured
   observations, but `ReplayAgent` never invokes it. `DRIFT_BRIER_THRESHOLD`
   and `DRIFT_MIN_MATURED_SAMPLES` appear in `.env.example` but are not consumed
   by the current replay code. Do not describe Brier performance drift as an
   active second trigger.
2. The persisted cooldown implementation is present and unit-tested across
   SQLite database instances. The checked-in mock replay records pre-existing
   retraining on both event-2 and event-3; no end-to-end continuous-skew run
   after the cooldown change is recorded.
3. There is no JSONL rejection event with candidate/incumbent Brier scores.
   The equal-model rejection test checks that the two scores are equal; it is
   not a persisted rejection experiment report.
4. `all_stocks_5yr.csv` is ignored by Git, while the DVC ingest stage references
   it. A fresh clone therefore cannot reproduce raw-data ingestion without
   separately obtaining that source file. The Docker image no longer depends
   on it.
5. The Dockerfile now copies the tracked normalized dataset and both model
   artifacts needed by offline startup, sets `DATASET_PATH` to `/app/data/nvda.csv`,
   and creates the writable runtime directories for `appuser`. If the baseline
   model is absent, startup trains a local baseline from the validated dataset.
   MLflow is imported only by the explicit model-training command, not the
   offline serving/retraining path. GitHub Actions successfully built and
   published the image for commit `d3227d1`; Docker Desktop is unavailable here,
   so a local container boot has not been verified.
6. Compose and Kubernetes mount `/evidence`, but `Runtime` remaps that exact
   environment path to a relative `evidence` directory. The declared volume
   may therefore not persist the JSONL output as intended. Verify/fix this
   before relying on volume-backed evidence retention.
7. The manual cloud workflow deploys a VM-based Compose/Caddy stack over SSH;
   it does not manage the live Render service. Seven-day uptime is not yet
   evidenced.

## 1. Project overview and architecture

### Problem formulation

For date `t`, the supervised label is `1` when `close(t+1) > close(t)` and `0`
otherwise; ties are DOWN. The last row has no known next-session label and is
excluded from supervised training. The service emits a probability, direction,
model/data hashes, dates, status, and a reason code when it must abstain.

### End-to-end dataflow

```mermaid
flowchart LR
    CSV["all_stocks_5yr.csv"] --> INGEST["Filter NVDA, normalize OHLCV"]
    INGEST --> VALIDATE["Schema, chronology, OHLCV validation"]
    VALIDATE --> DVC["DVC snapshots v1 / v2"]
    VALIDATE --> FEATURES["Causal features and next-session target"]
    FEATURES --> TRAIN["Chronological fit, calibration, evaluation"]
    TRAIN --> ARTIFACT["Model artifact, MLflow run, model manifest"]
    ARTIFACT --> API["FastAPI and SQLite runtime"]
    API --> EVIDENCE["Append-only JSONL evidence"]

    CONFIG["Instructor configuration modal"] --> REPLAY["Replay polling loop"]
    REPLAY --> SESSION["GET /v1/session"]
    SESSION --> BARS["GET /v1/bars"]
    BARS --> VALIDATE
    REPLAY --> PREDICT["Validate, PSI check, predict / retrain gate"]
    PREDICT --> SUBMIT["POST /v1/predictions"]
    PREDICT --> EVENTS["POST /v1/agent-events"]
    SUBMIT --> EVIDENCE
    EVENTS --> EVIDENCE

    API --> PROM["Prometheus scrape /metrics"]
    PROM --> ALERTS["Alert rules"]
    ALERTS --> AM["Alertmanager"]
    AM --> SLACK["Slack receiver"]
    PROM --> GRAFANA["Grafana provisioned dashboard"]

    API --> COMPOSE["Docker Compose"]
    API --> K8S["Kubernetes Deployment / Service / HPA"]
    CI["GitHub Actions: tests and image build/publish"] --> GHCR["GHCR"]
    GHCR --> CLOUD["Cloud deployment target"]
```

The diagram shows intended components and configured connections, not proof
that every deployment target is operational. The active replay loop currently
uses feature PSI; Brier performance drift is not wired into that loop.

### Repository map

| Path | Role |
| --- | --- |
| `src/data/`, `src/features/`, `src/models/` | Ingestion, validation, features, training, evaluation, and candidate gating |
| `src/agent/`, `src/api/`, `src/persistence/` | Offline/replay runtime, HTTP API, SQLite, and JSONL |
| `src/drift/`, `src/submission/` | PSI/Brier utilities, payload hashing, and instructor HTTP client |
| `data/`, `dvc.yaml`, `dvc.lock` | Normalized data, snapshots, and DVC stage graph |
| `models/`, `evidence/` | Model artifacts and checked-in evidence |
| `monitoring/`, `compose.yaml` | Prometheus, Alertmanager, Grafana, and local multi-service deployment |
| `k8s/` | Kubernetes app Deployment, Service, PVCs, configuration, and HPA |
| `.github/workflows/` | CI/image publishing and a manual VM-over-SSH deployment workflow |

## 2. Phase-by-phase methodology and results

### Phase 1 - Data validation, causal features, and baseline modeling

#### Input and validation

`src.data.ingestion` filters `Name == "NVDA"`, selects the canonical columns
`date, open, high, low, close, volume`, stably sorts by date, and writes
`data/nvda.csv`. The validator checks:

- exact column names and order, non-empty input, and no null values;
- ISO dates in ascending order with no duplicate dates;
- finite, positive OHLC prices and finite, non-negative integer volume;
- OHLC consistency: low <= open/close <= high.

Snapshot evidence records 1,259 rows in v2 (2013-02-08 through 2018-02-07)
and 755 rows in v1 (2013-02-08 through 2016-02-08). The final dataset SHA-256
is recorded in `evidence/snapshots.json` and `evidence/model_manifest.json`.

#### Causal features and target

`src.features.engineering` sorts by date and computes the following 17
features from current or prior observations:

- returns over 1, 2, 3, 5, and 10 sessions;
- rolling return standard deviations over 5, 10, and 20 sessions;
- 14-session RSI and normalized 14-session ATR;
- volume divided by the prior 20-session average, and volume percent change;
- close/rolling-mean ratios over 5, 10, and 20 sessions;
- high-low range divided by close and open-close return.

The target alone uses `close.shift(-1)`. The final row's target is set to
missing. Tests check that changing future rows does not alter an earlier row's
features, that duplicate/invalid inputs are rejected, and that the final
unlabeled row is omitted.

#### Chronological modeling

The trained model is `SimpleImputer(median) + StandardScaler +
LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)`,
with sigmoid calibration fitted on the next chronological segment. The code
partitions 1,238 supervised rows as follows:

| Segment | Rows | Date range |
| --- | ---: | --- |
| Base-model fit (60%) | 742 | 2013-03-11 to 2016-02-18 |
| Calibration (15%) | 185 | 2016-02-19 to 2016-11-09 |
| Reserved validation (10%) | 123 | 2016-11-10 to 2017-05-09 |
| Final test (remaining rows) | 188 | 2017-05-10 to 2018-02-06 |

The training code computes the validation slice but does not use it to tune
the final model. Reported evaluation metrics are from the final 188-row test
segment. The manifest's training cutoff is 2016-11-09.

#### Recorded model scores

Values below are copied from `evidence/model_manifest.json`; they are not
recomputed or rounded:

| Model | Brier | Accuracy | Balanced accuracy | ROC-AUC | Log loss | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sigmoid-calibrated | 0.2544783454014337 | 0.5319148936170213 | 0.507490419231216 | 0.4714899547090931 | 0.7022363832565813 | 188 |
| Uncalibrated baseline | 0.2530757954784317 | 0.5691489361702128 | 0.5465683428173267 | 0.528510045290907 | 0.7010866417311626 | 188 |

On this recorded test, the calibrated model did **not** outperform the
uncalibrated baseline on Brier score, accuracy, balanced accuracy, ROC-AUC, or
log loss. The manifest says the calibrated model artifact was promoted; that
status must not be interpreted as evidence that its test scores were better.

The DVC pipeline defines ingest, validation, snapshots, features, and training
stages. `evidence/snapshots.json` records both snapshot hashes. The manifest
records DVC revision `v2`, MLflow run ID
`7cb094df70e548a6b6b22f926aee0486`, model artifact/hash, and score details.
Training sets a local file-backed MLflow URI (`mlruns`); the Compose MLflow
service is a separate configured service and is not shown by this manifest to
be the tracking URI used for that run.

### Phase 2 - Drift, retraining, and promotion

#### Current drift implementation

Replay builds rolling feature values and calculates PSI against the local
reference data. `src.drift.psi` uses up to 10 quantile bins with underflow and
overflow edges and a small epsilon; it returns zero when reference data has
fewer than 100 values or current data fewer than 30. `ReplayAgent` triggers
feature drift when the maximum feature PSI is at least `0.20`. Invalid input
is recorded as a validation failure and abstention, not statistical drift.

The package also contains `matured_brier`, which needs 20 probability/outcome
pairs and calculates the last-20 mean Brier score. However, the replay code
does not call it, does not mature labels into that calculation, and does not
compare it with a reference threshold. The `.env.example` value
`DRIFT_BRIER_THRESHOLD=0.28` is not currently read by application code. Thus,
the active replay detector is PSI-only, not a two-layer PSI-plus-Brier trigger.

#### Persistent cooldown and candidate gate

The current replay agent stores `drift_episode_active` and
`drift_episode_retrain_attempted` in SQLite `runtime_state`. It permits one
attempt while drift remains active and resets the episode after an eligible
drift evaluation clears. The attempt flag is persisted before candidate
training, so a failed attempt is not retried until the episode clears.
`test_drift_retraining_is_limited_to_one_attempt_per_persistent_episode`
checks persistence through a second `Database` instance.

Candidate training requires at least 120 supervised rows and fits its
candidate on the first 85% of its eligible rows. The replay promotion gate
requires at least 30 evaluation rows, candidate Brier improvement of at least
`0.005`, candidate accuracy no more than `0.02` below incumbent accuracy, and
finite candidate probabilities in `[0, 1]` (incumbent probabilities must
also be finite). These thresholds are currently literals in code;
corresponding `.env.example` variables are documentation/config placeholders,
not runtime overrides.

#### Recorded replay gate values

The checked-in `agent_events.jsonl` records promoted candidates for event-2
and event-3 in two mock runs, with these same gate values:

| Candidate evaluation (30 rows) | Value |
| --- | ---: |
| Incumbent Brier | 0.25159786242535553 |
| Candidate Brier | 0.24443703548502016 |
| Absolute Brier improvement | 0.00716082694033537 |
| Incumbent accuracy | 0.6 |
| Candidate accuracy | 0.6333333333333333 |
| Gate result | Promoted |

The checked-in events contain no rejected candidate with a Brier result. The
test `test_promotion_gate_rejects_equal_incumbent_candidate` verifies that an
incumbent compared with itself is rejected and has equal candidate/incumbent
Brier scores. The matching 188-row manifest score is
`0.2544783454014337`; the test does not write a separate rejection result to
`evidence/agent_events.jsonl`.

The historical JSONL also contains a `RETRAIN_REQUESTED` event for both
event-2 and event-3 in each recorded run. Those logs establish that retraining
and promotion occurred, but they do not establish that the newer SQLite
cooldown prevented repeated attempts during continuous injected skew. No
post-change end-to-end skew/cooldown run is recorded.

SQLite provides unique prediction keys `(session_id, roll_no, event_id)`,
stores prediction payloads before submission, records attempts/receipts, and
has runtime-state and promotion-history tables. JSONL files provide a
human-readable append-only record.

### Phase 3 - Containers, observability, alerting, and Kubernetes

#### Docker and Compose definitions

The multi-stage Dockerfile uses Python 3.12 slim images, creates a non-root
runtime user, copies the tracked normalized dataset and the pointer-selected
serving model, and binds Uvicorn using `--port ${PORT:-8000}`. It creates
`/app/data`, `/app/models`, `/app/state`, and `/app/evidence` with ownership
assigned to `appuser:appgroup`. Offline startup bootstraps a baseline model from
the validated dataset if the baseline artifact is missing. Compose defines:

| Service | Exposed port | Persistence / health |
| --- | --- | --- |
| `nvda-app` | `8000:8000` | Named volumes for app evidence, state, and models; HTTP health check |
| `mlflow` | Internal 5000 | `mlflow_data` volume; HTTP health check |
| `prometheus` | Internal 9090 | `prometheus_data` volume; scrapes app every 5 seconds |
| `alertmanager` | Internal 9093 | `alertmanager_data` volume; uses `SLACK_WEBHOOK_URL` from Compose environment |
| `grafana` | `3000:3000` | `grafana_data` volume; provisioned Prometheus datasource/dashboard |

Compose also declares persistent volumes `app_evidence`, `app_state`,
`app_models`, `mlflow_data`, `prometheus_data`, `alertmanager_data`, and
`grafana_data`. The evidence-path remapping caveat above means the declared
app evidence volume should not yet be considered verified persistence.
Only `nvda-app` and `mlflow` have configured container health checks; the
Prometheus, Alertmanager, and Grafana services do not.

#### Monitoring and Slack evidence

Prometheus evaluates rules every 5 seconds. Configured rules cover data
validation failures, sustained feature drift, repeated submission failures,
application unavailability, and retraining failures. Alertmanager groups
alerts by alert name/severity and sends resolved notifications as well.
Grafana provisioning defines panels for predictions, abstentions, validation
failures, feature drift, retraining outcomes, latency, and submission
failures.

The application exports prediction counters by status, data-validation
failure count, a feature-drift gauge, retraining outcomes by label, prediction
latency histogram, and submission-failure count. These are the six metric
families referenced by the Prometheus rules/dashboard.

The redacted delivery record states:

- `status`: `DELIVERED`
- `channel`: `#nvda-mlops-alerts`
- `http_status`: `200`
- `alertname`: `NVDADriftAlert`
- `roll_no`: `23I-0656`
- `webhook_url`: `REDACTED`

See [`evidence/slack_delivery.json`](evidence/slack_delivery.json) for the
recorded UTC delivery time. No webhook URL is stored in this repository.

#### Kubernetes and cloud targets

`k8s/` contains a Namespace, ConfigMap, example Secret, app Deployment,
ClusterIP Service, PVCs for evidence/models, and an HPA targeting 70% average
CPU utilization with 1-3 replicas. Liveness/readiness probes call `/health`
and `/ready`. These manifests are present; no successful cluster rollout is
recorded in the evidence files.

`deploy/cloud/` contains a VM-oriented Compose/Caddy setup, and
`deploy-cloud.yml` is a manually dispatched SSH deployment workflow; neither
manages Render. The live Render URL is
[`https://nvda-23i-0656.onrender.com`](https://nvda-23i-0656.onrender.com).
GitHub Actions built and published the current image, and the offline startup
test verifies readiness without a pre-existing baseline artifact. An HTTP probe
from this workspace timed out, and seven-day uptime is not yet evidenced.

### Phase 4 - Replay dashboard, CI/CD, and verification

`GET /` serves a zero-dependency HTML/JavaScript dashboard with an
auto-opening setup modal. It accepts `MARKET_API_URL`, masked
`MARKET_API_TOKEN`, `SESSION_ID`, `POLL_SECONDS` (default 5), and `BARS_LIMIT`
(default 750). The backend strips trailing `/` and `/v1`, validates the
configuration, and returns a response without the token. The replay client
polls `/v1/session` and `/v1/bars`, then submits `/v1/predictions` and
`/v1/agent-events`. The dashboard refreshes `/agent/status`, `/ready`, and
`/prediction/latest` every 3 seconds and can reopen the modal.

The access token is represented as a `SecretStr` at the API boundary and is
held by the in-process replay client. It is not written by the configure route
to SQLite, JSONL, or a GET response. It must be re-entered after process
restart.

The local mock server returns HTTP 201 for new predictions and HTTP 200 for
an identical repeat; conflicting duplicates return 409. Tests verify this
idempotency behavior. The checked-in replay evidence contains HTTP 201
receipts for mock event-2 and event-3, with matching receipt IDs. These are
not receipts from a live instructor server.

`.github/workflows/ci-cd.yml` runs tests on pull requests and pushes to `main`,
builds the image, and has a GHCR publish job on pushes to `main`.
`.github/workflows/deploy-cloud.yml` is a separate manual SSH deployment
workflow. The repository files establish workflow configuration, not a
successful Actions run or successful image publication.

## 3. API reference

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/` | Dashboard and replay setup modal |
| GET | `/health` | Liveness response with roll number |
| GET | `/ready` | Serving-model readiness; returns 503 when not ready |
| GET | `/prediction/latest` | Most recent persisted prediction; 404 if none exists |
| GET | `/metrics` | Prometheus exposition format |
| GET | `/agent/status` | State, event/action, model, drift flag, last receipt; no token |
| POST | `/replay/configure` | Validate input, normalize API base URL, restart replay poller |

`POST /replay/configure` requires `market_api_url`, `market_api_token`, and
`session_id`; `poll_seconds` defaults to 5 and accepts 1-300; `bars_limit`
defaults to 750 and accepts 30-7500. A successful response includes status,
mode, normalized URL, session ID, and polling interval, but not the token.

## 4. Runbooks

### Local Python / offline mode

Run from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000/`. In offline mode no instructor API is required.
`DATA_MODE=offline` is the Compose default. To reproduce the DVC ingest stage,
provide the instructor raw CSV locally; it is ignored by Git and is not
available in a clean clone.

### Docker Compose

```powershell
docker compose config
docker compose up --build -d
docker compose ps
docker compose logs -f nvda-app
```

The intended local endpoints are `http://localhost:8000/` and Grafana at
`http://localhost:3000/`. `docker compose config` validates configuration
syntax only; it does not prove containers start. Docker Desktop was unavailable
in the verification environment, so the image build and container boot remain
unverified locally.

### Instructor replay

Open `/`, then enter the instructor-provided base URL, bearer token, session
ID, interval, and bars limit. The URL may include a trailing `/v1`; the backend
normalizes it. Do not put credentials in source, JSONL, `submission.json`, or
`.env.example`. The root `.gitignore` excludes `.env`; keep any local secrets
untracked and use a hosting secret manager in cloud environments.

## 5. Security and operational hygiene

- `.env` is ignored by Git; `.env.example` contains empty token/webhook values.
- Never commit a real bearer token or Slack webhook.
- The replay configuration response and GET status routes do not return the
  bearer token.
- `evidence/slack_delivery.json` records only `"webhook_url": "REDACTED"`.
- Do not expose MLflow, Prometheus, Alertmanager, or Grafana administrative
  interfaces publicly without authentication.
- The Render URL is recorded as LIVE; seven-day uptime still requires monitoring
  evidence.

## 6. Evidence index

| File | Contents |
| --- | --- |
| [`evidence/model_manifest.json`](evidence/model_manifest.json) | Model, hashes, DVC/MLflow identifiers, split metadata, and calibrated/baseline metrics |
| [`evidence/snapshots.json`](evidence/snapshots.json) | v1/v2 data snapshot row counts, date bounds, and hashes |
| [`evidence/predictions.jsonl`](evidence/predictions.jsonl) | Prediction payloads and HTTP submission outcomes; includes mock 201 receipts |
| [`evidence/agent_receipts.jsonl`](evidence/agent_receipts.jsonl) | Two mock prediction receipts, both HTTP 201 |
| [`evidence/agent_events.jsonl`](evidence/agent_events.jsonl) | Validation, drift, retraining, quality-gate, and promotion events |
| [`evidence/slack_delivery.json`](evidence/slack_delivery.json) | Redacted live Slack delivery proof |

No separate checked-in evaluation report or Brier-drift report was found; use
the evidence and limitations described above rather than assuming one exists.
