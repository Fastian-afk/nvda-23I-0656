import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    roll_no: str = "23I-0656"
    symbol: str = "NVDA"
    root: Path = Path(__file__).resolve().parents[1]
    raw_dataset: Path = root / "all_stocks_5yr.csv"
    normalized_dataset: Path = root / "data" / "nvda.csv"
    processed_dir: Path = root / "data" / "processed"
    artifacts_dir: Path = root / "models" / "artifacts"
    evidence_dir: Path = root / "evidence"
    mlflow_uri: str = "file:" + str(root / "mlruns")


def get_dataset_path() -> Path:
    configured_path = os.getenv("DATASET_PATH")
    return Path(configured_path) if configured_path else ProjectConfig().normalized_dataset
