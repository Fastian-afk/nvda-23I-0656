# NVDA Market Intelligence — Student Pack v2.0 (240-Minute Open Lab)

## Student & Environment Context
- **Roll Number:** `23I-0656` (preserve exact string)
- **Required GitHub Repo Name:** `nvda-23I-0656` (`https://github.com/Fastian-afk/nvda-23I-0656`)
- **Raw Provided File in Workspace:** `all_stocks_5yr.csv` (must filter/normalize to `data/nvda.csv` with exact columns `date,open,high,low,close,volume` for NVDA only)
- **Primary Deployment:** Docker Compose (`compose.yaml`) — must stay active unattended for 1 week during live replay; Kubernetes (`k8s/`) on `kind-mlops-project` included for +5 bonus marks.

## Required `.env.example` Contract
```env
ROLL_NO=23I-0656
DATA_MODE=offline
DATASET_PATH=/data/nvda.csv
MARKET_API_URL=
MARKET_API_TOKEN=
SESSION_ID=
POLL_SECONDS=5
BARS_LIMIT=750
EVIDENCE_PATH=/evidence
# Documented drift and quality-gate configuration
DRIFT_PSI_THRESHOLD=0.20
DRIFT_BRIER_THRESHOLD=0.28
DRIFT_MIN_MATURED_SAMPLES=20
MIN_RETRAIN_SAMPLES=120
PROMOTION_MIN_BRIER_IMPROVEMENT=0.005
SLACK_WEBHOOK_URL=