import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_snapshots(
    full_dataset: Path = Path("data/nvda.csv"),
    snapshot_dir: Path = Path("data/snapshots"),
) -> dict:
    frame = pd.read_csv(full_dataset)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    frame = frame.sort_values("date", kind="stable")

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    v1_count = int(len(frame) * 0.60)
    v1 = frame.iloc[:v1_count].copy()
    v2 = frame.copy()
    v1_path = snapshot_dir / "nvda-v1.csv"
    v2_path = snapshot_dir / "nvda-v2.csv"
    v1.to_csv(v1_path, index=False)
    v2.to_csv(v2_path, index=False)

    metadata = {
        "v1": {
            "path": str(v1_path),
            "row_count": len(v1),
            "start_date": v1["date"].iloc[0].strftime("%Y-%m-%d"),
            "end_date": v1["date"].iloc[-1].strftime("%Y-%m-%d"),
            "sha256": sha256(v1_path),
        },
        "v2": {
            "path": str(v2_path),
            "row_count": len(v2),
            "start_date": v2["date"].iloc[0].strftime("%Y-%m-%d"),
            "end_date": v2["date"].iloc[-1].strftime("%Y-%m-%d"),
            "sha256": sha256(v2_path),
        },
    }
    output = Path("evidence")
    output.mkdir(parents=True, exist_ok=True)
    (output / "snapshots.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


if __name__ == "__main__":
    print(json.dumps(create_snapshots(), indent=2))
