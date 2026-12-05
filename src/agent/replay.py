import json
import time
import threading
from datetime import datetime, timezone

import pandas as pd

from src.data.validation import validate_canonical_dataframe
from src.features.engineering import FEATURE_NAMES, generate_features
from src.models.loader import load_model, model_sha256
from src.models.promotion import candidate_gate, train_candidate
from src.submission.prediction import canonical_data_hash
from src.drift.psi import feature_psi
from src.drift.brier import matured_brier


class ReplayAgent:
    def __init__(self, client, database, jsonl_writer, state, metrics,
                 evidence_path, session_id: str | None = None,
                 bars_limit: int = 750):
        self.client = client
        self.database = database
        self.jsonl_writer = jsonl_writer
        self.state = state
        self.metrics = metrics
        self.evidence_path = evidence_path
        self.expected_session_id = session_id
        self.bars_limit = bars_limit
        self.running = True
        self.brier_checks = 0

    def should_retrain_for_drift(self, detected: bool) -> bool:
        active = self.database.get_runtime("drift_episode_active") == "true"
        attempted = self.database.get_runtime("drift_episode_retrain_attempted") == "true"
        if detected:
            if not active:
                self.database.set_runtime("drift_episode_active", "true")
                self.database.set_runtime("drift_episode_retrain_attempted", "false")
                attempted = False
            return not attempted
        if active:
            self.database.set_runtime("drift_episode_active", "false")
            self.database.set_runtime("drift_episode_retrain_attempted", "false")
        return False

    def log_event(self, session_id: str, event_id: str, action: str,
                  outcome: str, details: dict) -> dict:
        from pathlib import Path
        evidence_id = f"{session_id}:{event_id}:{action}"
        payload = {
            "schema_version": "1.0",
            "roll_no": "23I-0656",
            "session_id": session_id,
            "event_id": event_id,
            "evidence_id": evidence_id,
            "action": action,
            "outcome": outcome,
            "model_version": "nvda-v1",
            "details": details,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        with self.database.connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO evidence "
                "(session_id,roll_no,evidence_id,payload_json,sent,created_at) "
                "VALUES (?,?,?,?,0,?)",
                (session_id, "23I-0656", evidence_id, json.dumps(payload, sort_keys=True),
                 datetime.now(timezone.utc).isoformat()),
            )
        self.jsonl_writer.append("agent_events.jsonl", {
            "timestamp_utc": payload["timestamp_utc"],
            "roll_no": "23I-0656",
            "session_id": session_id,
            "event_id": event_id,
            "action": action,
            "outcome": outcome,
            "model_version": "nvda-v1",
            "details": details,
        })
        central_payload = payload
        if hasattr(self.client, "post_event"):
            threading.Thread(
                target=self._send_evidence,
                args=(session_id, event_id, central_payload),
                daemon=True,
            ).start()
        return payload

    def _send_evidence(self, session_id: str, event_id: str, payload: dict) -> None:
        try:
            response = self.client.post_event(payload)
            receipt = response.json() if 200 <= response.status_code < 300 else None
            if receipt:
                evidence_id = payload["evidence_id"]
                with self.database.connect() as connection:
                    connection.execute(
                        "INSERT OR IGNORE INTO evidence_receipts "
                        "(session_id,roll_no,evidence_id,receipt_id,payload_json,http_status,received_at) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (session_id, "23I-0656", evidence_id,
                         str(receipt.get("receipt_id")),
                         json.dumps(payload, sort_keys=True),
                         response.status_code,
                         datetime.now(timezone.utc).isoformat()),
                    )
        except Exception:
            return

    def poll_once(self) -> dict:
        session = self.client.get_session()
        session_id = session.get("session_id")
        state = session.get("state")
        event = session.get("event") or {}
        event_id = event.get("event_id")
        self.state.transition(state if state in ("WAITING", "OPEN", "CLOSED", "FINISHED") else "WAITING",
                              "POLL")
        if event_id:
            self.state.last_event_id = event_id
        if state == "FINISHED":
            self.state.transition("FINISHED", "STOP_NEW_PREDICTIONS")
            return session
        if state != "OPEN" or not event_id:
            self.state.transition("WAITING", "NO_OPEN_EVENT")
            return session

        start = time.monotonic()
        if self.expected_session_id and session_id != self.expected_session_id:
            self.state.transition("DEGRADED", "SESSION_ID_MISMATCH")
            return session

        bars_response = self.client.get_bars(limit=self.bars_limit)
        bars = bars_response.get("bars") if isinstance(bars_response, dict) else bars_response
        if bars is None:
            bars = []
        snapshot_id = bars_response.get("snapshot_id") if isinstance(bars_response, dict) else None
        raw_hash = canonical_data_hash(bars)

        frame = pd.DataFrame(bars)
        canonical = pd.DataFrame()
        if frame.empty or not set(["date", "open", "high", "low", "close", "volume"]).issubset(frame.columns):
            validation_errors = ["Required bar fields missing"]
        else:
            canonical = frame[["date", "open", "high", "low", "close", "volume"]].copy()
            try:
                canonical["date"] = pd.to_datetime(canonical["date"], format="%Y-%m-%d", errors="raise")
                canonical = canonical.sort_values("date", kind="stable")
                canonical["date"] = canonical["date"].dt.strftime("%Y-%m-%d")
            except Exception:
                validation_errors = ["Invalid ISO dates"]
            else:
                validation_errors = validate_canonical_dataframe(canonical).errors

        as_of = event.get("as_of")
        target_date = event.get("next_session")
        if session.get("symbol") != "NVDA" or event.get("symbol") != "NVDA":
            validation_errors.append("Identity mismatch")

        existing = self.database.get_prediction(session_id, "23I-0656", event_id)
        if existing:
            self.state.transition("READY", "REUSED_PENDING_OR_ACCEPTED_PAYLOAD")
            return session

        drift_detected = False
        drift_evaluated = False
        if not validation_errors:
            featured = generate_features(canonical)
            reference = pd.read_csv("data/nvda.csv")
            reference_features = generate_features(reference).dropna(subset=FEATURE_NAMES)
            current_features = featured.dropna(subset=FEATURE_NAMES)
            if len(current_features) >= 30:
                individual = feature_psi(reference_features, current_features, FEATURE_NAMES)
                drift_detected = max(individual.values()) >= 0.20
                drift_evaluated = True
                self.metrics["drift"].set(1 if drift_detected else 0)
                self.state.drift_detected = drift_detected
        else:
            for _ in validation_errors:
                self.metrics["validation_failures"].inc()

        action_details = {
            "snapshot_id": snapshot_id,
            "data_sha256": raw_hash,
            "validation_errors": validation_errors,
            "drift_detected": drift_detected,
        }
        self.log_event(session_id, event_id, "DRIFT_CHECK", "FAILED" if validation_errors else "PASS",
                       action_details)

        model_path = __import__("pathlib").Path("models/artifacts/nvda-v1.joblib")
        if not validation_errors:
            model = load_model(model_path)
            model_hash = model_sha256(model_path)
            sample = generate_features(canonical).dropna(subset=FEATURE_NAMES).tail(1)
            if sample.empty:
                probability = None
                reason = "INSUFFICIENT_DATA"
                status = "ABSTAINED"
                direction = None
            else:
                probability = float(model.predict_proba(sample[FEATURE_NAMES])[0, 1])
                status = "PREDICTED"
                direction = "UP" if probability > 0.5 else "DOWN"
                reason = None
        else:
            model_hash = model_sha256(model_path)
            probability = None
            status = "ABSTAINED"
            direction = None
            reason = "INVALID_DATA"

        import json as json_module
        with open("evidence/model_manifest.json", "r", encoding="utf-8") as handle:
            manifest_trained_through = json_module.load(handle).get("training_cutoff", as_of)
        payload = {
            "schema_version": "1.0",
            "roll_no": "23I-0656",
            "session_id": session_id,
            "event_id": event_id,
            "symbol": "NVDA",
            "as_of": as_of,
            "target_date": target_date,
            "status": status,
            "direction": direction,
            "probability_up": probability,
            "model_version": "nvda-v1",
            "model_sha256": model_hash,
            "trained_through": min(str(manifest_trained_through), str(as_of)),
            "data_sha256": raw_hash,
            "drift_detected": drift_detected,
            "reason_code": reason,
        }
        accepted_payload_hash = canonical_data_hash(bars) or ""
        self.database.persist_prediction(session_id, "23I-0656", event_id,
                                         payload, accepted_payload_hash, status)
        self.jsonl_writer.append("predictions.jsonl", {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "roll_no": "23I-0656",
            "session_id": session_id,
            "event_id": event_id,
            "attempt_no": 1,
            "payload": payload,
            "http_status": None,
            "receipt": None,
            "error": None,
        })
        self.metrics["predictions"].labels(status=status).inc()
        self.metrics["latency"].observe(time.monotonic() - start)

        if drift_evaluated and self.should_retrain_for_drift(drift_detected):
            self.database.set_runtime("drift_episode_retrain_attempted", "true")
            self.log_event(session_id, event_id, "RETRAIN_REQUESTED", "STARTED",
                           {"reason": "ACTIONABLE_FEATURE_DRIFT"})
            try:
                candidate, candidate_hash, details = train_candidate(
                    generate_features(pd.concat(
                        [pd.read_csv("data/nvda.csv"), canonical],
                        ignore_index=True,
                    ).drop_duplicates("date", keep="last"))
                )
                evaluation = generate_features(canonical).dropna(subset=FEATURE_NAMES + ["target"]).tail(30)
                if len(evaluation) < 30:
                    raise ValueError("INSUFFICIENT_DATA")
                incumbent = load_model(model_path)
                gate = candidate_gate(candidate, incumbent, evaluation[FEATURE_NAMES],
                                      evaluation["target"].to_numpy(), model_hash)
                self.log_event(session_id, event_id, "QUALITY_CHECK",
                               "PASS" if gate["promoted"] else "REJECT",
                               gate)
                if gate["promoted"]:
                    immutable = __import__("pathlib").Path("models/artifacts/nvda-v1-candidate.joblib")
                    __import__("joblib").dump(candidate, immutable)
                    __import__("pathlib").Path("models/model-pointer.txt").write_text(
                        immutable.as_posix(), encoding="utf-8"
                    )
                    self.log_event(session_id, event_id, "PROMOTE", "PASS",
                                   {"candidate_sha256": candidate_hash, "gate": gate})
                    self.metrics["retrains"].labels(outcome="promoted").inc()
                else:
                    self.log_event(session_id, event_id, "REJECT", "PASS",
                                   {"reason": "PROMOTION_GATE_FAILED", "gate": gate})
                    self.metrics["retrains"].labels(outcome="rejected").inc()
            except Exception as exc:
                self.log_event(session_id, event_id, "ERROR", "FAILED",
                               {"stage": "RETRAIN", "error": str(exc)})
                self.metrics["retrains"].labels(outcome="failed").inc()

        # Submit immediately; evidence is persisted independently above.
        self.state.transition("SUBMITTING", "POST_PREDICTION")
        row = self.database.get_prediction(session_id, "23I-0656", event_id)
        payload_to_send = json.loads(row["payload_json"])
        attempt_no = row["attempt_no"] + 1
        try:
            response = self.client.post_prediction(payload_to_send)
            receipt = None
            if 200 <= response.status_code < 300:
                receipt = response.json()
                receipt_id = receipt.get("receipt_id") or receipt.get("id")
                self.database.record_attempt(session_id, "23I-0656", event_id,
                                             attempt_no, payload_to_send,
                                             response.status_code, receipt, None)
                self.database.record_receipt(session_id, "23I-0656", event_id,
                                             str(receipt_id), payload_to_send,
                                             response.status_code)
                self.database.mark_accepted(session_id, "23I-0656", event_id)
                self.state.last_receipt_id = str(receipt_id)
                self.state.transition("READY", "PREDICTION_ACCEPTED")
                self.jsonl_writer.append("agent_receipts.jsonl", {
                    "payload": payload_to_send,
                    "http_status": response.status_code,
                    "receipt": receipt,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "error": None,
                })
                self.jsonl_writer.append("predictions.jsonl", {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "roll_no": "23I-0656",
                    "session_id": session_id,
                    "event_id": event_id,
                    "attempt_no": attempt_no,
                    "payload": payload_to_send,
                    "http_status": response.status_code,
                    "receipt": receipt,
                    "error": None,
                })
            else:
                error = f"HTTP {response.status_code}"
                self.database.record_attempt(session_id, "23I-0656", event_id,
                                             attempt_no, payload_to_send,
                                             response.status_code, None, error)
                self.metrics["submission_failures"].inc()
        except Exception as exc:
            self.database.record_attempt(session_id, "23I-0656", event_id,
                                         attempt_no, payload_to_send,
                                         None, None, str(exc))
            self.metrics["submission_failures"].inc()
        return session
