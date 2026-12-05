from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    roll_no: str


class ReadyResponse(BaseModel):
    ready: bool
    model_version: str | None


class PredictionEnvelope(BaseModel):
    schema_version: str = "1.0"
    roll_no: str
    session_id: str
    event_id: str
    symbol: str = "NVDA"
    as_of: str
    target_date: str
    status: Literal["PREDICTED", "ABSTAINED"]
    direction: Literal["UP", "DOWN"] | None
    probability_up: float | None
    model_version: str
    model_sha256: str
    trained_through: str
    data_sha256: str | None
    drift_detected: bool
    reason_code: Literal["INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"] | None
