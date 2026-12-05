import json
from fastapi import APIRouter, HTTPException, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from src.api.schemas import HealthResponse, ReadyResponse


def create_router(runtime) -> APIRouter:
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse)
    def health():
        return {"status": "alive", "roll_no": "23I-0656"}

    @router.get("/ready", response_model=ReadyResponse)
    def ready():
        if not runtime.ready:
            raise HTTPException(status_code=503, detail="Serving model is not ready")
        return {"ready": True, "model_version": runtime.model_version}

    @router.get("/prediction/latest")
    def latest_prediction():
        row = runtime.database.get_latest_prediction()
        if row is None:
            raise HTTPException(status_code=404, detail="No prediction exists")
        return json.loads(row["payload_json"])

    @router.get("/metrics")
    def metrics():
        return Response(generate_latest(runtime.registry), media_type=CONTENT_TYPE_LATEST)

    @router.get("/agent/status")
    def agent_status():
        return {
            "roll_no": "23I-0656",
            "last_event_id": runtime.state.last_event_id,
            "state": runtime.state.state,
            "last_action": runtime.state.last_action,
            "model_version": runtime.model_version,
            "drift_detected": runtime.state.drift_detected,
            "last_receipt_id": runtime.state.last_receipt_id,
        }

    return router
