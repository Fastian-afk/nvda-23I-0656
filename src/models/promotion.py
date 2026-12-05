import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss

from src.features.engineering import FEATURE_NAMES
from src.models.train import build_pipeline
from src.models.loader import model_sha256


def train_candidate(frames: pd.DataFrame) -> tuple[object, str, dict]:
    supervised = frames.dropna(subset=FEATURE_NAMES + ["target"]).copy()
    if len(supervised) < 120:
        raise ValueError("INSUFFICIENT_DATA")
    split = int(len(supervised) * 0.85)
    X = supervised[FEATURE_NAMES].astype(float)
    y = supervised["target"].astype(int)
    model = build_pipeline()
    model.fit(X.iloc[:split], y.iloc[:split])
    candidate_path = Path("models/artifacts/nvda-candidate.joblib")
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, candidate_path)
    return model, model_sha256(candidate_path), {
        "fit_samples": split,
        "evaluation_samples": len(supervised) - split,
        "training_cutoff": supervised.iloc[split - 1]["date"],
    }


def candidate_gate(candidate, incumbent, X_eval: pd.DataFrame, y_eval: np.ndarray,
                   incumbent_sha256: str) -> dict:
    candidate_prob = candidate.predict_proba(X_eval)[:, 1]
    incumbent_prob = incumbent.predict_proba(X_eval)[:, 1]
    candidate_brier = brier_score_loss(y_eval, candidate_prob)
    incumbent_brier = brier_score_loss(y_eval, incumbent_prob)
    candidate_accuracy = accuracy_score(y_eval, candidate_prob > 0.5)
    incumbent_accuracy = accuracy_score(y_eval, incumbent_prob > 0.5)
    gate = {
        "candidate_brier": float(candidate_brier),
        "incumbent_brier": float(incumbent_brier),
        "candidate_accuracy": float(candidate_accuracy),
        "incumbent_accuracy": float(incumbent_accuracy),
        "brier_improved": bool(candidate_brier <= incumbent_brier - 0.005),
        "accuracy_not_degraded": bool(candidate_accuracy >= incumbent_accuracy - 0.02),
        "probabilities_valid": bool(
            np.isfinite(candidate_prob).all()
            and np.isfinite(incumbent_prob).all()
            and ((candidate_prob >= 0) & (candidate_prob <= 1)).all()
        ),
        "candidate_samples": len(y_eval),
    }
    gate["promoted"] = (
        len(y_eval) >= 30
        and gate["brier_improved"]
        and gate["accuracy_not_degraded"]
        and gate["probabilities_valid"]
    )
    gate["incumbent_sha256"] = incumbent_sha256
    return gate
