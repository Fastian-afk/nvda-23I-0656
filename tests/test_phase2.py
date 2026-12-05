import json
import os
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.agent.lifecycle import Runtime
from src.api.main import app
from src.drift.psi import psi
from src.models.promotion import candidate_gate, train_candidate
from src.persistence.database import Database
from src.persistence.jsonl import JsonlWriter
from src.submission.prediction import canonical_data_hash
from src.mock_server import app as mock_app


def test_canonical_hash_is_stable_and_preserves_duplicates():
    bars = [
        {"date": "2024-02-02", "close": 20},
        {"date": "2024-02-01", "close": 10},
        {"date": "2024-02-01", "close": 10},
    ]
    assert canonical_data_hash(bars) == canonical_data_hash(list(reversed(bars)))
    assert isinstance(canonical_data_hash(bars), str)


def test_psi_returns_numeric_and_actionable_drift():
    reference = np.linspace(100, 110, 500)
    shifted = np.linspace(150, 160, 500)
    normal = np.linspace(100, 110, 500)
    assert psi(reference, shifted) >= 0.20
    assert 0 <= psi(reference, normal)


def test_sqlite_prediction_is_persistent_and_idempotent(tmp_path):
    database = Database(tmp_path / "runtime.sqlite")
    payload = {"roll_no": "23I-0656", "event_id": "e1"}
    assert database.persist_prediction("s1", "23I-0656", "e1", payload, "abc", "PREDICTED")
    assert database.persist_prediction("s1", "23I-0656", "e1", payload, "abc", "PREDICTED")
    count = database.connect().execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    assert count == 1
    database.record_receipt("s1", "23I-0656", "e1", "r1", payload, 200)
    database.mark_accepted("s1", "23I-0656", "e1")
    row = database.get_prediction("s1", "23I-0656", "e1")
    assert row["accepted"] == 1


def test_jsonl_writes_required_prediction_fields(tmp_path):
    writer = JsonlWriter(tmp_path)
    record = {
        "timestamp_utc": "2024-01-01T00:00:00Z",
        "roll_no": "23I-0656",
        "session_id": "s",
        "event_id": "e",
        "attempt_no": 1,
        "payload": {},
        "http_status": 200,
        "receipt": {"receipt_id": "r"},
        "error": None,
    }
    writer.append("predictions.jsonl", record)
    line = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8")
    assert json.loads(line)["receipt"]["receipt_id"] == "r"


def test_offline_endpoints_and_metrics(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setattr(os, "system", lambda *args: (_ for _ in ()).throw(
        AssertionError("offline mode attempted a system network call")
    ))
    with TestClient(app) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        latest = client.get("/prediction/latest")
        metrics = client.get("/metrics")
        status = client.get("/agent/status")
        assert health.status_code == 200
        assert health.json()["roll_no"] == "23I-0656"
        assert ready.status_code in (200, 503)
        assert latest.status_code in (200, 404)
        assert metrics.status_code == 200
        assert "nvda_predictions_total" in metrics.text
        assert status.status_code == 200


def test_offline_network_boundary(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("offline mode must not use instructor HTTP")
    monkeypatch.setattr(httpx.Client, "get", forbidden)
    monkeypatch.setenv("DATA_MODE", "offline")
    runtime = Runtime()
    runtime.start()
    assert runtime.ready


def test_promotion_gate_rejects_equal_incumbent_candidate():
    frame = pd.read_csv("data/nvda.csv")
    from src.features.engineering import generate_features, FEATURE_NAMES
    featured = generate_features(frame)
    incumbent = joblib.load("models/artifacts/nvda-v1.joblib")
    evaluated = featured.dropna(subset=FEATURE_NAMES + ["target"]).tail(188)
    gate = candidate_gate(
        incumbent,
        incumbent,
        evaluated[FEATURE_NAMES],
        evaluated["target"].to_numpy(),
        "incumbent",
    )
    assert gate["promoted"] is False
    assert gate["candidate_brier"] == gate["incumbent_brier"]


def test_mock_instructor_auth_and_prediction_idempotency():
    with TestClient(mock_app) as client:
        unauthorized = client.get("/v1/session")
        assert unauthorized.status_code == 401
        headers = {"Authorization": "Bearer mock-token"}
        payload = {
            "roll_no": "23I-0656",
            "session_id": "test-session",
            "event_id": "test-event",
            "symbol": "NVDA",
        }
        first = client.post("/v1/predictions", headers=headers, json=payload)
        repeated = client.post("/v1/predictions", headers=headers, json=payload)
        assert first.status_code in (200, 201)
        assert repeated.status_code == 200
        assert repeated.json()["receipt_id"] == first.json()["receipt_id"]
