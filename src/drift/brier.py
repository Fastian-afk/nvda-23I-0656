import numpy as np


def matured_brier(probabilities: list[float], outcomes: list[int]) -> float | None:
    if len(probabilities) < 20 or len(probabilities) != len(outcomes):
        return None
    probability = np.asarray(probabilities[-20:], dtype=float)
    outcome = np.asarray(outcomes[-20:], dtype=int)
    return float(np.mean((probability - outcome) ** 2))
