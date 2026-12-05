import os
import threading
import time
from pathlib import Path

import joblib
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from src.agent.state_machine import ReplayStateMachine
from src.agent.offline import run_offline
from src.agent.replay import ReplayAgent
from src.models.loader import load_model
from src.persistence.database import Database
from src.persistence.jsonl import JsonlWriter
from src.submission.client import ReplayClient


class Runtime:
    def __init__(self):
        self.database = Database(Path("state/runtime.sqlite"))
        evidence_path = Path(os.getenv("EVIDENCE_PATH", "evidence"))
        if evidence_path.as_posix() == "/evidence":
            evidence_path = Path("evidence")
        self.jsonl = JsonlWriter(evidence_path)
        self.state = ReplayStateMachine()
        self.model_version = "nvda-v1"
        self.ready = False
        self.thread: threading.Thread | None = None
        self.registry = CollectorRegistry()
        self.metrics = {
            "predictions": Counter(
                "nvda_predictions_total", "Accepted prediction records",
                ["status"], registry=self.registry,
            ),
            "validation_failures": Counter(
                "nvda_data_validation_failures_total", "Data validation failures",
                registry=self.registry,
            ),
            "drift": Gauge(
                "nvda_drift_detected", "Current actionable drift state",
                registry=self.registry,
            ),
            "retrains": Counter(
                "nvda_model_retrains_total", "Model retraining outcomes",
                ["outcome"], registry=self.registry,
            ),
            "latency": Histogram(
                "nvda_prediction_latency_seconds", "Prediction event processing latency",
                registry=self.registry,
            ),
            "submission_failures": Counter(
                "nvda_submission_failures_total", "Prediction submission failures",
                registry=self.registry,
            ),
        }
        self.ready = self.load_serving_model()

    def load_serving_model(self) -> bool:
        pointer = Path("models/model-pointer.txt")
        candidate = pointer.read_text(encoding="utf-8").strip() if pointer.exists() else ""
        path = Path(candidate) if candidate else Path("models/artifacts/nvda-v1.joblib")
        try:
            load_model(path)
            if candidate:
                self.model_version = "nvda-v2"
            return True
        except Exception:
            return False

    def start(self) -> None:
        mode = os.getenv("DATA_MODE", "offline")
        if mode == "offline":
            result = run_offline(self.database, self.jsonl, self.metrics)
            self.ready = result.get("status") != "INVALID_DATA"
            self.ready = self.load_serving_model()
            if self.ready:
                self.database.set_runtime("offline_status", "READY")
            self.state.transition("READY", "OFFLINE_RUN_COMPLETE")
        elif mode == "replay":
            base_url = os.getenv("MARKET_API_URL", "")
            token = os.getenv("MARKET_API_TOKEN", "")
            if not base_url:
                self.state.transition("DEGRADED", "MARKET_API_URL_MISSING")
                return
            client = ReplayClient(base_url, token)
            agent = ReplayAgent(
                client, self.database, self.jsonl, self.state, self.metrics,
                Path(os.getenv("EVIDENCE_PATH", "evidence")),
            )
            self.thread = threading.Thread(target=self._poll_loop,
                                           args=(agent,), daemon=True)
            self.thread.start()

    def _poll_loop(self, agent: ReplayAgent) -> None:
        while agent.running:
            try:
                session = agent.poll_once()
                interval = session.get("poll_seconds", 5)
            except Exception as exc:
                self.state.transition("DEGRADED", f"POLL_ERROR:{type(exc).__name__}")
                self.database.set_runtime("last_poll_error", str(exc))
                interval = 5
            time.sleep(max(1, int(interval)))
