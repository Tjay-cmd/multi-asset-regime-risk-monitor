from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def load_or_fetch_ohlcv(
    symbol: str,
    asset_type: str,
    start: str,
    interval: str,
    fetcher: Callable[[], pd.DataFrame],
    ttl_minutes: int = 60,
    force_refresh: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load OHLCV data from local cache or fetch and persist it."""
    cache_path = cache_file_path(symbol, asset_type, start, interval, cache_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if not force_refresh and is_cache_fresh(cache_path, ttl_minutes):
        data = pd.read_parquet(cache_path)
        return data, {
            "source": "cache",
            "path": str(cache_path),
            "age_minutes": cache_age_minutes(cache_path),
        }

    data = fetcher()
    data.to_parquet(cache_path, index=False)
    return data, {
        "source": "api",
        "path": str(cache_path),
        "age_minutes": 0.0,
    }


def cache_file_path(
    symbol: str,
    asset_type: str,
    start: str,
    interval: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path:
    key = "__".join([asset_type, symbol, start, interval])
    safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
    return cache_dir / f"{safe_key}.parquet"


def is_cache_fresh(path: Path, ttl_minutes: int) -> bool:
    if ttl_minutes <= 0 or not path.exists():
        return False
    return datetime.now(timezone.utc) - _modified_at(path) <= timedelta(minutes=ttl_minutes)


def cache_age_minutes(path: Path) -> float | None:
    if not path.exists():
        return None
    age = datetime.now(timezone.utc) - _modified_at(path)
    return round(age.total_seconds() / 60, 2)


def _modified_at(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
