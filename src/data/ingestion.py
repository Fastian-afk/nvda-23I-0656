import json
from pathlib import Path

import pandas as pd

from src.data.validation import CANONICAL_COLUMNS, validate_canonical_dataframe
from src.utils.hashing import sha256_file


def ingest_nvda(source: Path, destination: Path) -> tuple[pd.DataFrame, dict]:
    source_frame = pd.read_csv(source)
    if "Name" not in source_frame.columns:
        raise ValueError("Source CSV does not contain Name column")
    nvda = source_frame.loc[source_frame["Name"] == "NVDA"].copy()
    nvda = nvda[CANONICAL_COLUMNS].copy()
    nvda["date"] = pd.to_datetime(nvda["date"], format="%Y-%m-%d", errors="raise")
    nvda = nvda.sort_values("date", kind="stable")
    nvda["date"] = nvda["date"].dt.strftime("%Y-%m-%d")

    result = validate_canonical_dataframe(nvda)
    report = {
        "source": str(source),
        "destination": str(destination),
        "symbol": "NVDA",
        "row_count": len(nvda),
        "valid": result.valid,
        "errors": result.errors,
        "warnings": result.warnings,
    }
    if not result.valid:
        raise ValueError(json.dumps(report, sort_keys=True))

    destination.parent.mkdir(parents=True, exist_ok=True)
    nvda.to_csv(destination, index=False, columns=CANONICAL_COLUMNS)
    report["sha256"] = sha256_file(destination)
    return nvda, report


def main() -> None:
    nvda, report = ingest_nvda(
        Path("all_stocks_5yr.csv"),
        Path("data/nvda.csv"),
    )
    print(json.dumps(report, sort_keys=True))
    print(f"Ingested {len(nvda)} NVDA rows")


if __name__ == "__main__":
    main()
