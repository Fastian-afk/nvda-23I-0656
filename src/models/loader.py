import hashlib
from pathlib import Path

import joblib
import pandas as pd

from src.config import get_dataset_path
from src.data.validation import validate_canonical_dataframe
from src.features.engineering import FEATURE_NAMES, supervised_dataset


def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def model_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize_baseline_model(dataset_path: Path, artifact_path: Path) -> Path:
    from src.models.train import build_pipeline

    frame = pd.read_csv(dataset_path)
    validation = validate_canonical_dataframe(frame)
    if not validation.valid:
        raise ValueError("Cannot initialize baseline model from invalid dataset")

    features, target = supervised_dataset(frame)
    split = int(len(target) * 0.85)
    if split < 2 or target.iloc[:split].nunique() < 2:
        raise ValueError("Insufficient labeled data to initialize baseline model")

    model = build_pipeline()
    model.fit(features[FEATURE_NAMES].iloc[:split], target.iloc[:split])
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_path)
    return artifact_path
