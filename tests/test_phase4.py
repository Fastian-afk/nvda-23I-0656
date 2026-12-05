from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agent.lifecycle import Runtime
from src.agent.replay import ReplayAgent
from src.agent.state_machine import ReplayStateMachine
from src.api.routes import create_router
from src.persistence.database import Database
from src.persistence.jsonl import JsonlWriter


def test_replay_configuration_normalizes_url_and_keeps_token_private(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "evidence"))
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv(
        "DATASET_PATH",
        str(Path(__file__).resolve().parents[1] / "data" / "nvda.csv"),
    )
    monkeypatch.setattr(Runtime, "_poll_loop", lambda self, agent, event: None)
    active_model = Path("models/artifacts/nvda-v1-candidate.joblib")
    active_model.parent.mkdir(parents=True)
    active_model.write_bytes(
        (Path(__file__).resolve().parents[1] / active_model).read_bytes()
    )
    Path("models/model-pointer.txt").write_text(active_model.as_posix(), encoding="utf-8")
    runtime = Runtime()
    assert runtime.ready
    assert runtime.model_version == "nvda-v2"
    assert Path("models/artifacts/nvda-v1.joblib").is_file()
    runtime.start()
    assert runtime.ready
    assert runtime.state.state == "READY"
    app = FastAPI()
    app.include_router(create_router(runtime))
    token = "test-token-that-must-not-leak"

    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        response = client.post(
            "/replay/configure",
            json={
                "market_api_url": "https://market.example/v1/",
                "market_api_token": token,
                "session_id": "session-123",
            },
        )
        assert response.status_code == 200
        assert response.json() == {
            "status": "configured",
            "mode": "replay",
            "market_api_url": "https://market.example",
            "session_id": "session-123",
            "poll_seconds": 5,
        }
        assert runtime.mode == "replay"
        assert runtime.agent.client.token == token
        assert token not in response.text
        assert token not in client.get("/agent/status").text
        dashboard = client.get("/")
        assert dashboard.status_code == 200
        assert 'id="overlay" class="overlay"' in dashboard.text
        assert token not in dashboard.text
        oversized = "private-token-" * 400
        rejected = client.post(
            "/replay/configure",
            json={
                "market_api_url": "https://market.example/v1",
                "market_api_token": oversized,
                "session_id": "session-123",
            },
        )
        assert rejected.status_code == 422
        assert oversized not in rejected.text

    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert token.encode() not in path.read_bytes()


def test_drift_retraining_is_limited_to_one_attempt_per_persistent_episode(
    tmp_path,
):
    database = Database(tmp_path / "runtime.sqlite")
    agent = ReplayAgent(
        client=None,
        database=database,
        jsonl_writer=JsonlWriter(tmp_path / "evidence"),
        state=ReplayStateMachine(),
        metrics={},
        evidence_path=tmp_path / "evidence",
    )

    assert agent.should_retrain_for_drift(True)
    database.set_runtime("drift_episode_retrain_attempted", "true")
    database_again = Database(tmp_path / "runtime.sqlite")
    restarted_agent = ReplayAgent(
        client=None,
        database=database_again,
        jsonl_writer=JsonlWriter(tmp_path / "evidence"),
        state=ReplayStateMachine(),
        metrics={},
        evidence_path=tmp_path / "evidence",
    )
    assert not restarted_agent.should_retrain_for_drift(True)
    assert not restarted_agent.should_retrain_for_drift(False)
    assert restarted_agent.should_retrain_for_drift(True)
