import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.engineering import FEATURE_NAMES, supervised_dataset
from src.models.evaluate import evaluate_predictions
from src.utils.hashing import sha256_file


def chronological_segments(count: int) -> dict[str, tuple[int, int]]:
    fit_end = int(count * 0.60)
    calibration_end = fit_end + int(count * 0.15)
    validation_end = calibration_end + int(count * 0.10)
    return {
        "fit": (0, fit_end),
        "calibration": (fit_end, calibration_end),
        "validation": (calibration_end, validation_end),
        "test": (validation_end, count),
    }


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])


def train() -> dict:
    import mlflow

    frame = pd.read_csv("data/nvda.csv")
    features, target = supervised_dataset(frame)
    segments = chronological_segments(len(features))
    if any(end - start < 20 for start, end in segments.values()):
        raise RuntimeError("Insufficient supervised samples for chronological validation")

    fit_start, fit_end = segments["fit"]
    cal_start, cal_end = segments["calibration"]
    val_start, val_end = segments["validation"]
    test_start, test_end = segments["test"]

    X = features[FEATURE_NAMES].astype(float)
    y = target
    base = build_pipeline()
    base.fit(X.iloc[fit_start:fit_end], y.iloc[fit_start:fit_end])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calibrated = CalibratedClassifierCV(
            estimator=base,
            method="sigmoid",
            cv="prefit",
            n_jobs=1,
        )
        calibrated.fit(X.iloc[cal_start:cal_end], y.iloc[cal_start:cal_end])

    X_test = X.iloc[test_start:test_end]
    y_test = y.iloc[test_start:test_end]
    base_prob = base.predict_proba(X_test)[:, 1]
    calibrated_prob = calibrated.predict_proba(X_test)[:, 1]
    base_metrics = evaluate_predictions(y_test, base_prob)
    calibrated_metrics = evaluate_predictions(y_test, calibrated_prob)

    Path("models/artifacts").mkdir(parents=True, exist_ok=True)
    artifact_path = Path("models/artifacts/nvda-v1.joblib")
    joblib.dump(calibrated, artifact_path)
    model_hash = sha256_file(artifact_path)

    dataset_hash = sha256_file(Path("data/nvda.csv"))
    mlflow.set_tracking_uri("file:" + str(Path("mlruns").resolve()))
    mlflow.set_experiment("nvda-phase1")
    with mlflow.start_run() as run:
        mlflow.log_params({
            "model_family": "LogisticRegression+sigmoid calibration",
            "max_iter": 2000,
            "class_weight": "balanced",
            "random_state": 42,
            "dataset_version": "v2",
        })
        mlflow.log_metrics({
            "brier_score": calibrated_metrics.brier_score,
            "accuracy": calibrated_metrics.accuracy,
            "balanced_accuracy": calibrated_metrics.balanced_accuracy,
            "log_loss": calibrated_metrics.log_loss,
            "baseline_brier_score": base_metrics.brier_score,
            "baseline_accuracy": base_metrics.accuracy,
        })
        mlflow.log_param("feature_names", json.dumps(FEATURE_NAMES))
        mlflow.log_param("dataset_sha256", dataset_hash)
        mlflow.log_param("training_start", features.iloc[fit_start]["date"])
        mlflow.log_param("training_end", features.iloc[fit_end - 1]["date"])
        mlflow.log_param("calibration_start", features.iloc[cal_start]["date"])
        mlflow.log_param("calibration_end", features.iloc[cal_end - 1]["date"])
        mlflow.log_param("evaluation_start", features.iloc[test_start]["date"])
        mlflow.log_param("evaluation_end", features.iloc[test_end - 1]["date"])
        mlflow.log_param("training_sample_count", fit_end - fit_start)
        mlflow.log_param("evaluation_sample_count", test_end - test_start)
        mlflow.log_artifact(str(artifact_path))
        run_id = run.info.run_id

    manifest = {
        "roll_no": "23I-0656",
        "symbol": "NVDA",
        "model_version": "nvda-v1",
        "model_family": "StandardScaler+LogisticRegression+sigmoid calibration",
        "model_artifact": "models/artifacts/nvda-v1.joblib",
        "model_sha256": model_hash,
        "dataset_sha256": dataset_hash,
        "dvc_revision": "v2",
        "mlflow_run_id": run_id,
        "training_cutoff": features.iloc[cal_end - 1]["date"],
        "training_sample_count": fit_end - fit_start,
        "calibration_sample_count": cal_end - cal_start,
        "evaluation_metrics": {
            "calibrated": calibrated_metrics.__dict__,
            "uncalibrated_baseline": base_metrics.__dict__,
        },
        "feature_names": FEATURE_NAMES,
        "calibration": {
            "method": "sigmoid",
            "chronological": True,
            "start": features.iloc[cal_start]["date"],
            "end": features.iloc[cal_end - 1]["date"],
        },
        "creation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "promotion_status": "promoted",
    }
    Path("evidence").mkdir(parents=True, exist_ok=True)
    manifest_path = Path("evidence/model_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
