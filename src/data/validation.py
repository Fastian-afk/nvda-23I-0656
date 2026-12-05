from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CANONICAL_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    row_count: int = 0


def validate_canonical_dataframe(frame: pd.DataFrame) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    if list(frame.columns) != CANONICAL_COLUMNS:
        errors.append(
            f"Expected columns {CANONICAL_COLUMNS}, found {list(frame.columns)}"
        )
    if frame.empty:
        errors.append("Dataset contains no rows")
    if frame.isna().any().any():
        errors.extend(
            f"Missing values in column {column}"
            for column in frame.columns
            if frame[column].isna().any()
        )

    if "date" in frame:
        parsed = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
        if parsed.isna().any():
            errors.append("Invalid ISO dates found")
        if not parsed.is_monotonic_increasing:
            errors.append("Dates are not in ascending chronological order")
        if parsed.duplicated().any():
            errors.append("Duplicate dates found")

    for column in ("open", "high", "low", "close"):
        if column not in frame:
            continue
        try:
            values = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError):
            errors.append(f"Non-numeric values in {column}")
            continue
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            errors.append(f"Non-finite values in {column}")
        if (values <= 0).any():
            errors.append(f"Non-positive prices in {column}")

    if {"low", "open", "high", "close"}.issubset(frame.columns):
        if (frame["low"] > frame["open"]).any():
            errors.append("Low exceeds open")
        if (frame["open"] > frame["high"]).any():
            errors.append("Open exceeds high")
        if (frame["low"] > frame["close"]).any():
            errors.append("Low exceeds close")
        if (frame["close"] > frame["high"]).any():
            errors.append("Close exceeds high")

    if "volume" in frame:
        try:
            volume = pd.to_numeric(frame["volume"], errors="raise")
            if not np.isfinite(volume.to_numpy(dtype=float)).all():
                errors.append("Non-finite volume values")
            if (volume < 0).any():
                errors.append("Negative volume values")
            if not ((volume % 1) == 0).all():
                errors.append("Volume contains non-integer values")
        except (TypeError, ValueError):
            errors.append("Non-numeric volume values")

    return ValidationResult(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        row_count=len(frame),
    )


def validate_csv(path: Path) -> ValidationResult:
    frame = pd.read_csv(path)
    return validate_canonical_dataframe(frame)


def main() -> None:
    result = validate_csv(Path("data/nvda.csv"))
    print(
        {"valid": result.valid, "row_count": result.row_count,
         "errors": result.errors, "warnings": result.warnings}
    )
    if not result.valid:
        raise SystemExit("data/nvda.csv failed validation")


if __name__ == "__main__":
    main()
