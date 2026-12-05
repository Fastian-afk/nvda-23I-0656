# NVDA Market Intelligence

An end-to-end MLOps project for predicting whether NVDA will close higher in
the next trading session. The project includes a reproducible data/model
pipeline, an offline FastAPI service, instructor replay integration, drift
monitoring, evidence persistence, and Docker Compose observability services.

**Student:** 23I-0656
**Python:** 3.12
**Primary local deployment:** Docker Compose

## What it does

- Extracts and validates NVDA OHLCV data from the supplied five-year stock CSV.
- Engineers causal features and evaluates probabilistic models chronologically.
- Tracks data and model artifacts using DVC and MLflow.
- Serves a local status dashboard and health, readiness, prediction, metrics,
  and agent-status endpoints.
- Runs offline without instructor credentials, or starts replay after an
  instructor server is configured in the dashboard.
- Persists operational state and evidence; exports Prometheus metrics for
  Prometheus, Alertmanager, and Grafana.
- Limits retraining to one attempt per continuous drift episode using SQLite
  state, without changing the configured drift or quality thresholds.

## Run locally

### Python

In PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000`. The replay configuration modal opens
automatically. Use offline mode for local verification; instructor replay
credentials are optional and are kept in process memory only.

### Docker Compose

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose config
docker compose up --build -d
docker compose ps
```

The application is available at `http://localhost:8000`; Grafana is at
`http://localhost:3000`. `.env` is ignored by Git. Never put credentials in
`.env.example`, evidence, or source control. Configure real integrations only
in a private local `.env` or the hosting provider's secret manager.

The same application image accepts the hosting platform's `PORT` environment
variable and defaults to port 8000. Compose explicitly binds local port 8000.

## Instructor replay

At `/`, enter the instructor API base URL, access token, session ID, polling
interval, and bars limit. Base URLs ending in `/v1` are normalized. The
configuration endpoint is `POST /replay/configure`; its response contains no
token. The background agent polls `/v1/session` and `/v1/bars`, validates
snapshots, checks drift, predicts, and submits events and predictions to the
configured server.

The token remains in memory for the lifetime of the process. It is not
persisted to SQLite or evidence JSONL and is not included in status endpoints.
After a process restart, configure replay again.

## API

| Route | Purpose |
| --- | --- |
| `GET /` | Dashboard and replay setup modal |
| `GET /health` | Liveness |
| `GET /ready` | Serving-model readiness |
| `GET /prediction/latest` | Most recent persisted prediction |
| `GET /metrics` | Prometheus metrics |
| `GET /agent/status` | Runtime state without credentials |
| `POST /replay/configure` | Validate and start/restart instructor replay |

## Tests and CI

Run the test suite with `.\.venv\Scripts\python.exe -m pytest -q`. GitHub
Actions runs the tests and builds the container; pushes to the default branch
publish the image to GitHub Container Registry when repository permissions
allow it.

## Verification status

Automated tests cover the offline API, replay configuration/token
non-disclosure, and persistent drift cooldown. Local
replay has previously been verified against the project mock server. Live
Slack delivery and a public cloud deployment are not claimed by this
repository's evidence; confirm those in the target environment before
submission.

See [LAB_SPEC.md](./LAB_SPEC.md), [PLAN.md](./PLAN.md), and
[DECISIONS.md](./DECISIONS.md) for the assignment requirements and engineering
decisions.
