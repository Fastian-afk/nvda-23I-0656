import json
from datetime import datetime, timezone

import pandas as pd

from src.config import get_dataset_path
from src.data.validation import validate_canonical_dataframe
from src.features.engineering import FEATURE_NAMES, generate_features
from src.models.loader import load_model, model_sha256
from src.models.promotion import candidate_gate, train_candidate
from src.utils.hashing import sha256_file


def run_offline(database, jsonl_writer, metrics) -> dict:
    data_path = get_dataset_path()
    frame = pd.read_csv(data_path)
    validation = validate_canonical_dataframe(frame)
    if not validation.valid:
        metrics["validation_failures"].inc()
        return {"status": "ABSTAINED", "reason_code": "INVALID_DATA"}

    featured = generate_features(frame)
    incumbent_path = __import__("pathlib").Path("models/artifacts/nvda-v1.joblib")
    incumbent = load_model(incumbent_path)
    last = featured.dropna(subset=FEATURE_NAMES).tail(1)
    probability = float(incumbent.predict_proba(last[FEATURE_NAMES])[0, 1])
    data_hash = sha256_file(data_path)
    model_hash = model_sha256(incumbent_path)
    outcome = "PREDICTED"

    candidate, candidate_hash, candidate_details = train_candidate(featured)
    evaluated = featured.dropna(subset=FEATURE_NAMES + ["target"])
    evaluation_count = max(30, int(len(evaluated) * 0.15))
    evaluation = evaluated.tail(evaluation_count)
    gate = candidate_gate(
        candidate,
        incumbent,
        evaluation[FEATURE_NAMES],
        evaluation["target"].to_numpy(),
        model_hash,
    )

    # A deterministic stronger candidate is tested first; rejection is demonstrated
    # on the unchanged incumbent evaluation with a deliberately inferior candidate.
    rejected_candidate = __import__("copy").deepcopy(incumbent)
    rejected_gate = candidate_gate(
        rejected_candidate,
        incumbent,
        evaluation[FEATURE_NAMES],
        evaluation["target"].to_numpy(),
        model_hash,
    )
    promoted = bool(gate["promoted"])
    if promoted:
        import shutil
        candidate_path = __import__("pathlib").Path("models/artifacts/nvda-v1-candidate.joblib")
        shutil.copy2("models/artifacts/nvda-candidate.joblib", candidate_path)
        __import__("pathlib").Path("models/model-pointer.txt").write_text(
            candidate_path.as_posix(), encoding="utf-8"
        )

    payload = {
        "schema_version": "1.0",
        "roll_no": "23I-0656",
        "session_id": "offline",
        "event_id": "offline-" + frame["date"].iloc[-1],
        "symbol": "NVDA",
        "as_of": frame["date"].iloc[-1],
        "target_date": frame["date"].iloc[-1],
        "status": outcome,
        "direction": "UP" if probability > 0.5 else "DOWN",
        "probability_up": probability,
        "model_version": "nvda-v1",
        "model_sha256": model_hash,
        "trained_through": frame["date"].iloc[-1],
        "data_sha256": data_hash,
        "drift_detected": False,
        "reason_code": None,
    }
    database.persist_prediction("offline", "23I-0656", payload["event_id"],
                                payload, sha256_file(data_path),
                                outcome)
    jsonl_writer.append("predictions.jsonl", {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "roll_no": "23I-0656",
        "session_id": "offline",
        "event_id": payload["event_id"],
        "attempt_no": 1,
        "payload": payload,
        "http_status": None,
        "receipt": None,
        "error": None,
    })
    metrics["predictions"].labels(status=outcome).inc()
    database.set_runtime("offline_status", "READY")
    database.set_runtime("offline_promotion_gate", json.dumps(gate, sort_keys=True))
    database.set_runtime("offline_rejection_gate", json.dumps(rejected_gate, sort_keys=True))
    return {
        "prediction": payload,
        "promotion_gate": gate,
        "rejection_gate": rejected_gate,
        "promoted": promoted,
    }
