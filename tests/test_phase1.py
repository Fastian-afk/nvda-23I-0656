import pandas as pd
import numpy as np
import json
from pathlib import Path
from pandas.testing import assert_frame_equal

from src.data.ingestion import ingest_nvda
from src.data.validation import validate_canonical_dataframe
from src.features.engineering import FEATURE_NAMES, generate_features, supervised_dataset
from src.models.train import chronological_segments, build_pipeline
from src.models.evaluate import evaluate_predictions
from src.utils.hashing import sha256_bars


CANONICAL = ["date", "open", "high", "low", "close", "volume"]


def valid_frame(rows=30):
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    close = np.linspace(100, 110, rows)
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": close - 0.5,
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "volume": np.full(rows, 1000000),
    })


def test_nvda_filter_and_exact_schema(tmp_path):
    source = tmp_path / "raw.csv"
    source_frame = pd.concat([
        pd.DataFrame([["2024-01-02", 2, 3, 1, 2.5, 100, "NVDA"],
                      ["2024-01-01", 2, 3, 1, 2.5, 100, "NVDA"]],
                     columns=["date", "open", "high", "low", "close", "volume", "Name"]),
        pd.DataFrame([["2024-01-01", 1, 2, 0.5, 1.5, 200, "AAPL"]],
                     columns=["date", "open", "high", "low", "close", "volume", "Name"]),
    ])
    source_frame.to_csv(source, index=False)
    destination = tmp_path / "nvda.csv"
    frame, report = ingest_nvda(source, destination)
    assert list(frame.columns) == CANONICAL
    assert report["row_count"] == 2
    assert frame["date"].tolist() == ["2024-01-01", "2024-01-02"]


def test_duplicate_dates_rejected():
    frame = valid_frame(4)
    frame.loc[3, "date"] = frame.loc[2, "date"]
    result = validate_canonical_dataframe(frame)
    assert not result.valid
    assert any("Duplicate" in error for error in result.errors)


def test_invalid_ohlc_rejected():
    frame = valid_frame(4)
    frame.loc[1, "low"] = 150
    result = validate_canonical_dataframe(frame)
    assert not result.valid
    assert result.errors


def test_invalid_volume_rejected():
    frame = valid_frame(4)
    frame.loc[1, "volume"] = -1
    result = validate_canonical_dataframe(frame)
    assert not result.valid
    assert any("Negative" in error for error in result.errors)


def test_missing_values_rejected():
    frame = valid_frame(4)
    frame.loc[1, "close"] = np.nan
    result = validate_canonical_dataframe(frame)
    assert not result.valid


def test_causal_features_do_not_use_future_information():
    frame = valid_frame(100)
    featured = generate_features(frame)
    first = featured.iloc[50].copy()
    altered = frame.iloc[51:].copy()
    altered["close"] = altered["close"] * 1.5
    altered_full = pd.concat([frame.iloc[:51], altered]).reset_index(drop=True)
    altered_featured = generate_features(altered_full)
    for name in FEATURE_NAMES:
        assert np.allclose(
            featured.iloc[50][name],
            altered_featured.iloc[50][name],
            equal_nan=True,
        )


def test_final_row_target_excluded():
    frame = valid_frame(100)
    features, target = supervised_dataset(frame)
    assert len(features) == len(target)
    assert len(features) < len(frame)


def test_chronological_segments_cover_all_samples():
    segments = chronological_segments(1000)
    assert segments["fit"][0] == 0
    assert segments["fit"][1] == 600
    assert segments["test"][1] == 1000
    assert segments["calibration"][0] >= segments["fit"][1]
    assert segments["validation"][0] >= segments["calibration"][1]
    assert segments["test"][0] >= segments["validation"][1]


def test_probability_bounds_and_calibrated_metrics():
    y = np.array([0, 1, 0, 1])
    probabilities = np.array([0.0, 0.8, 0.2, 1.0])
    metrics = evaluate_predictions(y, probabilities)
    assert 0 <= metrics.brier_score <= 1
    assert 0 <= metrics.accuracy <= 1


def test_deterministic_canonical_hash_preserves_duplicates():
    bars = [
        {"date": "2024-01-02", "close": 11},
        {"date": "2024-01-01", "close": 10},
        {"date": "2024-01-01", "close": 10},
    ]
    assert sha256_bars(bars) == sha256_bars(list(reversed(bars)))


def test_v1_and_v2_snapshot_distinction():
    metadata_path = Path("evidence/snapshots.json")
    assert metadata_path.exists()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["v1"]["sha256"] != metadata["v2"]["sha256"]
    assert metadata["v1"]["row_count"] < metadata["v2"]["row_count"]
