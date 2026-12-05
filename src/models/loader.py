import hashlib
from pathlib import Path

import joblib


def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def model_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
