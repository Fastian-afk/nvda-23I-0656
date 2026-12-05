from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "return_1", "return_2", "return_3", "return_5", "return_10",
    "volatility_5", "volatility_10", "volatility_20",
    "rsi_14", "atr_14_ratio", "volume_ratio_20",
    "ma_ratio_5", "ma_ratio_10", "ma_ratio_20",
    "high_low_ratio", "open_close_return", "volume_pct_change",
]


def generate_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.sort_values("date", kind="stable").copy()
    close = data["close"].astype(float)
    previous_close = close.shift(1)
    returns = close.pct_change()

    for lag in (1, 2, 3, 5, 10):
        data[f"return_{lag}"] = close.pct_change(periods=lag)
    for window in (5, 10, 20):
        data[f"volatility_{window}"] = returns.rolling(window).std(ddof=0)

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    average_gain = gains.rolling(14, min_periods=14).mean()
    average_loss = losses.rolling(14, min_periods=14).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    data["rsi_14"] = 100 - (100 / (1 + relative_strength))

    high = data["high"].astype(float)
    low = data["low"].astype(float)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    data["atr_14_ratio"] = true_range.rolling(14, min_periods=14).mean() / close

    volume = data["volume"].astype(float)
    data["volume_ratio_20"] = volume / volume.shift(1).rolling(20).mean()
    for window in (5, 10, 20):
        data[f"ma_ratio_{window}"] = close / close.rolling(window).mean()
    data["high_low_ratio"] = (high - low) / close
    data["open_close_return"] = (
        close / data["open"].astype(float)
    ) - 1
    data["volume_pct_change"] = volume.pct_change()

    data["target"] = (close.shift(-1) > close).astype("float")
    data.loc[len(data) - 1, "target"] = np.nan
    return data


def supervised_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    featured = generate_features(frame)
    supervised = featured.dropna(subset=FEATURE_NAMES + ["target"]).copy()
    return supervised[["date"] + FEATURE_NAMES], supervised["target"].astype(int)


def main() -> None:
    frame = pd.read_csv("data/nvda.csv")
    featured = generate_features(frame)
    destination = Path("data/processed")
    destination.mkdir(parents=True, exist_ok=True)
    featured.to_csv(destination / "nvda_features.csv", index=False)
    print(
        {
            "row_count": len(featured),
            "supervised_row_count": int(featured[FEATURE_NAMES + ["target"]].notna().all(axis=1).sum()),
            "feature_count": len(FEATURE_NAMES),
        }
    )


if __name__ == "__main__":
    main()
