import logging
import os
import threading
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import joblib
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from src.agent.state_machine import ReplayStateMachine
from src.agent.offline import run_offline
from src.agent.replay import ReplayAgent
from src.config import get_dataset_path
from src.models.loader import initialize_baseline_model, load_model
from src.persistence.database import Database
from src.persistence.jsonl import JsonlWriter
from src.submission.client import ReplayClient


logger = logging.getLogger(__name__)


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
        self.agent: ReplayAgent | None = None
        self.mode = os.getenv("DATA_MODE", "offline")
        self.market_api_url = ""
        self.session_id = ""
        self.poll_seconds = int(os.getenv("POLL_SECONDS", "5"))
        self.bars_limit = int(os.getenv("BARS_LIMIT", "750"))
        self._agent_lock = threading.Lock()
        self._stop_event = threading.Event()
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
        baseline = Path("models/artifacts/nvda-v1.joblib")
        path = baseline
        try:
            candidate = pointer.read_text(encoding="utf-8").strip() if pointer.exists() else ""
            if self.mode == "offline" and not baseline.is_file():
                initialize_baseline_model(get_dataset_path(), baseline)
            path = Path(candidate) if candidate else baseline
            if not path.is_file():
                path = baseline if baseline.is_file() else initialize_baseline_model(
                    get_dataset_path(), baseline
                )
                if candidate:
                    pointer.write_text(path.as_posix(), encoding="utf-8")
            load_model(path)
        except Exception:
            logger.exception("Could not load serving model from %s", path)
            return False
        self.model_version = "nvda-v2" if path != baseline else "nvda-v1"
        return True

    def start(self) -> None:
        mode = self.mode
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
            self.configure_replay(
                base_url, token, os.getenv("SESSION_ID", ""),
                self.poll_seconds, self.bars_limit,
            )

    @staticmethod
    def normalize_market_api_url(value: str) -> str:
        parts = urlsplit(value.strip())
        if (
            parts.scheme not in ("http", "https")
            or not parts.netloc
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
        ):
            raise ValueError("MARKET_API_URL must be an absolute HTTP(S) URL")
        path = parts.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3].rstrip("/")
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))

    def configure_replay(self, market_api_url: str, market_api_token: str,
                         session_id: str, poll_seconds: int = 5,
                         bars_limit: int = 750) -> None:
        normalized_url = self.normalize_market_api_url(market_api_url)
        if not market_api_token.strip():
            raise ValueError("MARKET_API_TOKEN is required")
        if len(market_api_token) > 4096:
            raise ValueError("MARKET_API_TOKEN exceeds 4096 characters")
        if not session_id.strip():
            raise ValueError("SESSION_ID is required")
        if not 1 <= poll_seconds <= 300:
            raise ValueError("POLL_SECONDS must be between 1 and 300")
        if not 30 <= bars_limit <= 7500:
            raise ValueError("BARS_LIMIT must be between 30 and 7500")

        with self._agent_lock:
            if self.agent is not None:
                self.agent.running = False
            self._stop_event.set()
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=20)
                if self.thread.is_alive():
                    raise RuntimeError("The previous replay poller did not stop")
            self._stop_event = threading.Event()
            self.mode = "replay"
            self.market_api_url = normalized_url
            self.session_id = session_id.strip()
            self.poll_seconds = poll_seconds
            self.bars_limit = bars_limit
            client = ReplayClient(normalized_url, market_api_token)
            self.agent = ReplayAgent(
                client, self.database, self.jsonl, self.state, self.metrics,
                Path(os.getenv("EVIDENCE_PATH", "evidence")),
                session_id=self.session_id,
                bars_limit=bars_limit,
            )
            self.thread = threading.Thread(
                target=self._poll_loop,
                args=(self.agent, self._stop_event),
                daemon=True,
                name="nvda-replay-agent",
            )
            self.state.transition("STARTING", "REPLAY_CONFIGURED")
            self.thread.start()

    def _poll_loop(self, agent: ReplayAgent, stop_event: threading.Event) -> None:
        while agent.running and not stop_event.is_set():
            try:
                session = agent.poll_once()
                interval = session.get("poll_seconds", self.poll_seconds)
            except Exception as exc:
                self.state.transition("DEGRADED", f"POLL_ERROR:{type(exc).__name__}")
                self.database.set_runtime("last_poll_error", str(exc))
                interval = self.poll_seconds or 5
            stop_event.wait(max(1, int(interval)))
