from __future__ import annotations

import pandas as pd

import market_regime_monitor.data.loaders as loaders
from market_regime_monitor.data import normalize_ohlcv
from market_regime_monitor.data.loaders import OHLCV_COLUMNS


def test_normalize_ohlcv_returns_common_schema() -> None:
    raw = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=3, freq="D"),
            "Open": [10, 11, 12],
            "High": [11, 12, 13],
            "Low": [9, 10, 11],
            "Close": [10.5, 11.5, 12.5],
            "Volume": [100, 120, 130],
        }
    )

    result = normalize_ohlcv(raw, symbol="TEST", asset_type="stock")

    assert list(result.columns) == OHLCV_COLUMNS
    assert result["symbol"].iloc[0] == "TEST"
    assert result["asset_type"].iloc[0] == "stock"
    assert str(result["timestamp"].dt.tz) == "UTC"


def test_load_crypto_ohlcv_paginates_batches(monkeypatch) -> None:
    class FakeExchange:
        def __init__(self, _config):
            self.calls = 0

        def fetch_ohlcv(self, symbol, timeframe, since, limit):
            self.calls += 1
            if self.calls == 1:
                return [
                    [since, 1, 2, 0.5, 1.5, 100],
                    [since + 86_400_000, 2, 3, 1.5, 2.5, 200],
                ]
            return [
                [since, 3, 4, 2.5, 3.5, 300],
            ]

    class FakeCcxt:
        binance = FakeExchange

    monkeypatch.setitem(__import__("sys").modules, "ccxt", FakeCcxt)

    result = loaders.load_crypto_ohlcv("BTC/USDT", since="2024-01-01", limit=2, max_requests=5)

    assert len(result) == 3
    assert result["timestamp"].max() == pd.Timestamp("2024-01-02 00:00:00.001000+0000", tz="UTC")
