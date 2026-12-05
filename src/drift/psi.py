import numpy as np
import pandas as pd


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) < 100 or len(current) < 30:
        return 0.0
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]
    ref = (ref_counts + 1e-6) / (ref_counts.sum() + 1e-6 * len(ref_counts))
    cur = (cur_counts + 1e-6) / (cur_counts.sum() + 1e-6 * len(cur_counts))
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def feature_psi(reference: pd.DataFrame, current: pd.DataFrame,
                features: list[str]) -> dict[str, float]:
    return {
        feature: psi(reference[feature].to_numpy(), current[feature].to_numpy())
        for feature in features
    }
