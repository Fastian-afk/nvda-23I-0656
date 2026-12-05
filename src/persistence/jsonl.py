import json
from pathlib import Path
from typing import Any


class JsonlWriter:
    def __init__(self, evidence_path: Path):
        self.evidence_path = evidence_path
        evidence_path.mkdir(parents=True, exist_ok=True)

    def append(self, filename: str, record: dict[str, Any]) -> None:
        path = self.evidence_path / filename
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False))
            handle.write("\n")
            handle.flush()
