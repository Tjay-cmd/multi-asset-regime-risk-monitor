from __future__ import annotations

import pandas as pd

from market_regime_monitor.data.cache import load_or_fetch_ohlcv


def test_load_or_fetch_ohlcv_reuses_fresh_cache(tmp_path) -> None:
    calls = {"count": 0}

    def fetcher() -> pd.DataFrame:
        calls["count"] += 1
        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC"),
                "open": [1.0, 2.0],
                "high": [1.5, 2.5],
                "low": [0.5, 1.5],
                "close": [1.2, 2.2],
                "volume": [100, 200],
                "symbol": ["TEST", "TEST"],
                "asset_type": ["stock", "stock"],
            }
        )

    first, first_info = load_or_fetch_ohlcv(
        "TEST",
        "stock",
        "2024-01-01",
        "1d",
        fetcher,
        ttl_minutes=60,
        cache_dir=tmp_path,
    )
    second, second_info = load_or_fetch_ohlcv(
        "TEST",
        "stock",
        "2024-01-01",
        "1d",
        fetcher,
        ttl_minutes=60,
        cache_dir=tmp_path,
    )

    assert calls["count"] == 1
    assert first_info["source"] == "api"
    assert second_info["source"] == "cache"
    pd.testing.assert_frame_equal(first, second)
