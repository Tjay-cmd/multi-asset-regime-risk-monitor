from __future__ import annotations

import pandas as pd

from market_regime_monitor.data import load_crypto_ohlcv, load_stock_ohlcv
from market_regime_monitor.features import add_market_features
from market_regime_monitor.models import add_baseline_regimes, add_change_points, add_kmeans_regimes


def load_asset_data(
    symbol: str,
    asset_type: str,
    start: str = "2022-01-01",
    interval: str = "1d",
) -> pd.DataFrame:
    if asset_type == "crypto":
        return load_crypto_ohlcv(symbol=symbol, timeframe=interval, since=start)
    if asset_type == "stock":
        return load_stock_ohlcv(symbol=symbol, start=start, interval=interval)
    raise ValueError(f"Unsupported asset type: {asset_type}")


def build_regime_dataset(data: pd.DataFrame, include_optional_models: bool = True) -> pd.DataFrame:
    features = add_market_features(data)
    regimes = add_baseline_regimes(features)

    if include_optional_models:
        regimes = add_kmeans_regimes(regimes)
        regimes = add_change_points(regimes)
    else:
        regimes["change_point"] = False
        regimes["kmeans_regime"] = pd.NA

    return regimes
