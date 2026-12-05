from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


@dataclass
class EvaluationMetrics:
    brier_score: float
    accuracy: float
    balanced_accuracy: float
    roc_auc: float | None
    log_loss: float
    sample_count: int


def evaluate_predictions(y_true, probabilities) -> EvaluationMetrics:
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities > 0.5).astype(int)
    roc_auc = None
    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, probabilities))
    return EvaluationMetrics(
        brier_score=float(brier_score_loss(y_true, probabilities)),
        accuracy=float(accuracy_score(y_true, predictions)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, predictions)),
        roc_auc=roc_auc,
        log_loss=float(log_loss(y_true, np.clip(probabilities, 1e-15, 1 - 1e-15), labels=[0, 1])),
        sample_count=len(y_true),
    )


def main() -> None:
    print("Evaluation metrics are reported by src.models.train.")
