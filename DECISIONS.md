# Engineering Decisions — NVDA Market Intelligence

## 1. Model Family

**Decision:** Scikit-learn Logistic Regression with probability calibration.

Configuration:
- StandardScaler
- LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
- CalibratedClassifierCV using sigmoid calibration, with chronological calibration data
- CPU-only execution

Rationale:
- Lightweight and reliable in containers.
- Suitable for limited historical financial datasets.
- Produces interpretable probability estimates.
- Easy to retrain and serialize.
- Avoids unnecessary GPU and native-library dependencies.

The calibration procedure must not use random shuffled folds. Reserve a chronological calibration segment after the base-model fitting segment. Evaluate calibration on a later untouched chronological test segment.

A simple uncalibrated Logistic Regression baseline should also be evaluated.

## 2. Target Definition

For each trading date t:

y(t) = 1 if close(t+1) > close(t), otherwise 0.

Ties are DOWN.

The final observation has no known target and must not be included in supervised fitting.

The training cutoff must represent the latest observation date actually used, including target-label observations.

## 3. Feature Engineering

All features must be causal and calculated using current or historical observations only.

Initial feature set:

- Returns: 1, 2, 3, 5 and 10-session lagged returns.
- Rolling volatility: 5, 10 and 20-session standard deviations of returns.
- RSI: 14-session RSI.
- ATR: 14-session Average True Range, normalized by close.
- Volume ratio: current volume divided by a trailing 20-session average.
- Moving-average ratios: close relative to 5, 10 and 20-session moving averages.
- High-low range normalized by close.
- Open-close return.
- Volume percentage change.

Use explicit warm-up handling. Never backfill features using future observations.

## 4. Validation Strategy

Use expanding-window chronological walk-forward validation.

Recommended proportions:
- Initial fitting segment: approximately 60%.
- Calibration segment: approximately 15%.
- Model-selection/validation segment: approximately 10%.
- Final untouched chronological test segment: approximately 15%.

Implement actual date-based boundaries and verify them programmatically.

Report:
- Brier score.
- Accuracy.
- Balanced accuracy when both classes are present.
- ROC-AUC when mathematically defined.
- Log loss.
- Calibration diagnostics.
- Number of valid labeled samples.

Do not select a model based on training accuracy.

## 5. Drift Detection

### 5.1 Feature Distribution Drift

Method: Population Stability Index (PSI).

Compare a reference training distribution with a rolling recent distribution.

Use fixed reference quantile bins, including underflow and overflow bins.

Thresholds:
- PSI < 0.10: Normal.
- 0.10 <= PSI < 0.20: Warning.
- PSI >= 0.20: Actionable drift.

Aggregate feature drift using the maximum PSI across monitored features. Preserve individual feature statistics in evidence.

Minimum sample requirements:
- Reference: at least 100 valid observations.
- Current rolling window: at least 30 valid observations.

Use a small epsilon to avoid division by zero and undefined logarithms.

### 5.2 Predictive Performance Drift

Method: Rolling Brier score on matured predictions only.

Threshold:
- Minimum 20 matured predictions.
- Trigger if rolling Brier score is greater than the incumbent reference Brier score by at least 0.05 absolute.
- Require the condition on two consecutive eligible evaluations before triggering, unless a severe feature-drift condition already triggered retraining.

Never use unavailable or future labels.

### 5.3 Retraining Policy

Every actionable drift alert must automatically initiate a retraining attempt.

If insufficient valid labeled data exists:
- Record RETRAIN_REQUESTED.
- Record a blocked training attempt with INSUFFICIENT_DATA.
- Preserve the incumbent model.
- Retry automatically when sufficient labels mature.

Malformed input alone is a validation failure, not proof of statistical drift.

## 6. Candidate Promotion Gate

Promotion requires all the following:

1. Candidate training and calibration complete successfully.
2. At least 100 valid labeled observations are available for fitting.
3. At least 30 valid chronological observations are available for candidate evaluation.
4. Candidate evaluation is strictly chronological.
5. Candidate Brier score improves over incumbent Brier score by at least 0.005 absolute.
6. Candidate accuracy is not more than 0.02 below incumbent accuracy.
7. Candidate probability outputs are finite and within [0,1].
8. Candidate passes artifact loading and inference smoke tests.
9. No leakage or data-quality checks fail.

Use the same evaluation dates for incumbent and candidate comparisons.

If no valid incumbent evaluation baseline exists, require a documented minimum-quality baseline and valid probability calibration before allowing initial promotion.

A rejected candidate must never overwrite the incumbent model artifact or active model pointer.

Record candidate metrics, gate results, reason for rejection and incumbent artifact hash.

## 7. Model Versioning and Hashing

Each promoted model receives an immutable version identifier, such as:

nvda-v1
nvda-v2
nvda-v3

Calculate model SHA-256 from the exact serialized artifact bytes.

Canonical input hashing must follow the instructor's contract:

json.dumps(
    bars,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False
)

Calculate SHA-256 over the resulting UTF-8 bytes.

Sort received bars by date using stable sorting before canonical serialization. Preserve duplicate rows in the canonical raw input if present; validation must independently detect duplicates.

Do not hash a cleaned or silently repaired dataset in place of the originally received snapshot.

## 8. Idempotency and Persistent State

Decision: SQLite-backed transactional state store plus append-only JSONL evidence.

SQLite stores:
- Processed session/event identities.
- Exact pending prediction payloads.
- Submission attempts.
- Accepted receipts.
- Evidence delivery state.
- Model promotion history.
- Matured prediction outcomes.

Unique prediction key:

(session_id, roll_no, event_id)

Unique evidence key:

(session_id, roll_no, evidence_id)

Persist the exact prediction payload before attempting submission.

After a timeout, retry the identical payload. Never regenerate a prediction for an event with a pending or accepted payload.

JSONL files remain the human-readable audit trail; SQLite provides transactional state and restart safety.

## 9. Replay State Machine

States:
- STARTING
- READY
- WAITING
- PROCESSING
- SUBMITTING
- DEGRADED
- FINISHED

Poll at the server-advertised interval, using five seconds as the initial fallback.

Validate session identity, symbol, event identity and snapshot as-of date.

Respect server deadlines and retry rules.

Never predict on WAITING, CLOSED or FINISHED events.

For OPEN:
1. Fetch session.
2. Fetch authoritative bars.
3. Verify snapshot identity.
4. Persist original raw snapshot.
5. Validate observations.
6. Mature eligible previous predictions.
7. Calculate drift.
8. Trigger retraining when required.
9. Generate prediction or justified abstention.
10. Persist exact payload.
11. Submit within deadline.
12. Persist receipt.
13. Deliver operational evidence.

Continue polling during training where possible. Prediction submission must not be delayed by evidence delivery.

## 10. Prediction Contract

Use the exact instructor schema and field names.

- Roll number: string "23I-0656".
- Symbol: NVDA.
- Direction: UP if probability_up > 0.5, otherwise DOWN.
- Status: PREDICTED or ABSTAINED.
- Probability: finite number between zero and one.
- Hashes: lowercase SHA-256 hexadecimal.
- Target date: instructor-provided next_session.
- Training cutoff: actual latest date used during fitting, never after as_of.

Abstention reason codes:
- INVALID_DATA
- INSUFFICIENT_DATA
- MODEL_UNAVAILABLE
- DRIFT_UNSAFE

Do not abstain merely because probability is close to 0.5.

## 11. Evidence and Observability

Use append-only UTF-8 JSONL files:

- predictions.jsonl
- agent_events.jsonl
- agent_receipts.jsonl

Retain:
- Original raw snapshots.
- Model artifacts.
- Model manifests.
- Data hashes.
- DVC revisions.
- MLflow run IDs.
- Candidate evaluation results.
- Promotion and rejection evidence.
- Central submission receipts.

All evidence must be secret-free.

## 12. Deployment Strategy

Docker Compose is the primary deployment target.

Publish images to:

ghcr.io/fastian-afk/nvda-23i-0656

Use immutable version tags and the Git commit SHA as an additional image tag.

Use persistent named volumes for MLflow, Prometheus, Grafana and application evidence.

Kind is the bonus Kubernetes environment; do not confuse local Kind deployment with public cloud hosting.

For the seven-day public deployment, use a persistent Linux cloud VM running Docker Compose, with HTTPS through a reverse proxy such as Caddy.

Do not expose MLflow, Prometheus, Grafana or Alertmanager administrative interfaces publicly without authentication.

Use GitHub Actions deployment secrets for optional automated SSH deployment. Never commit private keys or webhook URLs.

## 13. DVC Reproducibility

Maintain two explicitly identified snapshots:
- v1: initial chronological development snapshot.
- v2: updated snapshot containing the expanded eligible historical data.

Record snapshot hashes and pipeline dependencies.

Ensure a fresh Git clone can reconstruct the data even if no private DVC remote is available. Include an appropriately sized, version-controlled bootstrap dataset or another genuinely accessible DVC remote.

Never claim that DVC data is downloadable unless retrieval has been tested from a clean clone.

## 14. Security and Failure Handling

- No credentials in source code.
- No credentials in JSONL logs.
- No secrets in Docker image layers.
- Strict timeout and retry policies.
- Respect HTTP 429 Retry-After.
- Never retry authentication, schema or identity failures blindly.
- Persist state before external side effects.
- Preserve incumbent model during retraining failure.
- Health and readiness must represent actual application state.
- Keep public deployment restricted to necessary endpoints.

## 15. Acceptance Philosophy

A requirement is complete only when:
- Its implementation exists.
- Its behavior is covered by an executable test.
- Its verification command succeeds.
- Its evidence is available.
- Its documentation matches actual behavior.

No fabricated experiment results, synthetic instructor receipts, fake cloud deployment claims or unverified success statements.