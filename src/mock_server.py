import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
import uvicorn


app = FastAPI(title="Local NVDA Mock Instructor")
DATA = pd.read_csv("data/nvda.csv")
prediction_store: dict[tuple, dict] = {}
evidence_receipts: dict[str, dict] = {}
poll_index = 0
scenario = os.getenv("MOCK_SCENARIO", "full")


def authenticate(authorization: str | None) -> None:
    if authorization != "Bearer mock-token":
        raise HTTPException(status_code=401, detail="Invalid bearer token")


@app.get("/v1/session")
def session(authorization: str | None = Header(default=None)):
    authenticate(authorization)
    global poll_index
    poll_index += 1
    if poll_index == 1:
        state = "WAITING"
        event = None
    elif poll_index <= 3:
        state = "OPEN"
        event = {
            "event_id": f"event-{poll_index}",
            "symbol": "NVDA",
            "as_of": "2018-02-06",
            "next_session": "2018-02-07",
            "deadline": datetime.now(timezone.utc).isoformat(),
        }
    elif poll_index == 4:
        state = "CLOSED"
        event = {"event_id": "event-3", "symbol": "NVDA",
                 "as_of": "2018-02-06", "next_session": "2018-02-07"}
    else:
        state = "FINISHED"
        event = None
    return {
        "session_id": "mock-session",
        "symbol": "NVDA",
        "state": state,
        "event": event,
        "poll_seconds": 2,
        "snapshot_id": "snapshot-2018-02-06",
    }


@app.get("/v1/bars")
def bars(limit: int = 750, authorization: str | None = Header(default=None)):
    authenticate(authorization)
    frame = DATA.tail(limit).copy()
    records = frame.to_dict(orient="records")
    for row in records:
        row["date"] = str(row["date"])
        row["open"] = float(row["open"])
        row["high"] = float(row["high"])
        row["low"] = float(row["low"])
        row["close"] = float(row["close"])
        row["volume"] = int(row["volume"])
    if scenario == "malformed" and poll_index in (2, 3):
        records[-1]["high"] = -1
    if scenario == "drift" and poll_index >= 2:
        for row in records[-30:]:
            row["volume"] = int(row["volume"] * 3)
    return {
        "session_id": "mock-session",
        "snapshot_id": "snapshot-2018-02-06",
        "as_of": "2018-02-06",
        "symbol": "NVDA",
        "bars": records,
    }


@app.post("/v1/predictions")
async def predictions(request: Request, authorization: str | None = Header(default=None)):
    authenticate(authorization)
    payload = await request.json()
    key = (payload.get("session_id"), payload.get("roll_no"), payload.get("event_id"))
    if payload.get("symbol") != "NVDA":
        return JSONResponse(status_code=422, content={"error": "INVALID_SYMBOL"})
    if key in prediction_store:
        existing = prediction_store[key]
        if existing["payload"] != payload:
            return JSONResponse(status_code=409, content={"error": "CONFLICTING_DUPLICATE"})
        return JSONResponse(status_code=200, content=existing["receipt"])
    if scenario == "transient" and poll_index == 2:
        return JSONResponse(status_code=503, content={"error": "TRANSIENT"})
    receipt = {
        "receipt_id": f"receipt-{payload['event_id']}",
        "accepted": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    prediction_store[key] = {"payload": payload, "receipt": receipt}
    return JSONResponse(status_code=201, content=receipt)


@app.post("/v1/agent-events")
async def agent_events(request: Request, authorization: str | None = Header(default=None)):
    authenticate(authorization)
    payload = await request.json()
    evidence_id = payload.get("evidence_id")
    if evidence_id in evidence_receipts:
        return evidence_receipts[evidence_id]
    receipt = {
        "receipt_id": f"evidence-{evidence_id}",
        "accepted": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    evidence_receipts[evidence_id] = receipt
    return receipt


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8001)


if __name__ == "__main__":
    main()
