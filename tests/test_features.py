from __future__ import annotations

import pandas as pd

from market_regime_monitor.features import add_market_features


def test_add_market_features_creates_expected_columns() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=80, freq="D", tz="UTC"),
            "open": range(100, 180),
            "high": range(101, 181),
            "low": range(99, 179),
            "close": range(100, 180),
            "volume": [1000 + i for i in range(80)],
            "symbol": "TEST",
            "asset_type": "stock",
        }
    )

    result = add_market_features(data)

    expected = {
        "log_return",
        "rolling_volatility",
        "drawdown",
        "momentum",
        "ma_distance",
        "trend_strength",
        "volatility_percentile",
    }
    assert expected.issubset(result.columns)
    assert result["drawdown"].max() <= 0
