import json
from typing import Iterable


def canonical_data_hash(raw_bars: Iterable[dict]) -> str | None:
    bars = list(raw_bars)
    try:
        bars.sort(key=lambda bar: bar["date"])
        payload = json.dumps(
            bars,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (KeyError, TypeError, ValueError):
        return None
    import hashlib
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
