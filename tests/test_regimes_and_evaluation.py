from __future__ import annotations

import pandas as pd

from market_regime_monitor.evaluation import (
    alert_impact_summary,
    regime_stability_summary,
    validate_no_future_columns,
)
from market_regime_monitor.features import add_market_features
from market_regime_monitor.models import add_baseline_regimes


def _sample_dataset() -> pd.DataFrame:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=90, freq="D", tz="UTC"),
            "open": [100 + i * 0.5 for i in range(90)],
            "high": [101 + i * 0.5 for i in range(90)],
            "low": [99 + i * 0.5 for i in range(90)],
            "close": [100 + i * 0.5 for i in range(90)],
            "volume": [1000 + i for i in range(90)],
            "symbol": "TEST",
            "asset_type": "stock",
        }
    )
    return add_baseline_regimes(add_market_features(data))


def test_baseline_regimes_and_stability_summary() -> None:
    result = _sample_dataset()
    summary = regime_stability_summary(result)

    assert "risk_regime" in result.columns
    assert summary.loc[0, "symbol"] == "TEST"
    assert summary.loc[0, "observations"] == 90


def test_alert_impact_summary_returns_risk_lift() -> None:
    result = _sample_dataset()
    summary = alert_impact_summary(result)

    assert "risk_lift" in summary.columns
    assert summary.loc[0, "symbol"] == "TEST"


def test_validate_no_future_columns_flags_leakage_names() -> None:
    data = pd.DataFrame({"close": [1, 2], "future_return": [0.1, 0.2]})
    assert validate_no_future_columns(data) == ["future_return"]
