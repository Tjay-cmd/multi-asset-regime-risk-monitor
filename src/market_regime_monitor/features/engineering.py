from __future__ import annotations

import numpy as np
import pandas as pd


def add_market_features(
    data: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 60,
    annualization_factor: int = 252,
) -> pd.DataFrame:
    """Add statistical features used for market regime detection."""
    required = {"timestamp", "open", "high", "low", "close", "volume", "symbol", "asset_type"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    frame = data.sort_values(["symbol", "timestamp"]).copy()
    grouped = frame.groupby("symbol", group_keys=False)

    frame["log_return"] = grouped["close"].transform(lambda s: np.log(s / s.shift(1)))
    frame["simple_return"] = grouped["close"].pct_change()
    frame["rolling_volatility"] = grouped["log_return"].transform(
        lambda s: s.rolling(short_window, min_periods=max(5, short_window // 4)).std()
        * np.sqrt(annualization_factor)
    )
    frame["rolling_volume_mean"] = grouped["volume"].transform(
        lambda s: s.rolling(short_window, min_periods=max(5, short_window // 4)).mean()
    )
    frame["volume_zscore"] = grouped["volume"].transform(
        lambda s: _rolling_zscore(s, window=short_window)
    )

    frame["rolling_high"] = grouped["close"].cummax()
    frame["drawdown"] = frame["close"] / frame["rolling_high"] - 1

    frame["short_ma"] = grouped["close"].transform(
        lambda s: s.rolling(short_window, min_periods=max(5, short_window // 4)).mean()
    )
    frame["long_ma"] = grouped["close"].transform(
        lambda s: s.rolling(long_window, min_periods=max(10, long_window // 4)).mean()
    )
    frame["ma_distance"] = frame["close"] / frame["short_ma"] - 1
    frame["trend_strength"] = frame["short_ma"] / frame["long_ma"] - 1
    frame["momentum"] = grouped["close"].pct_change(short_window)
    frame["range_pct"] = (frame["high"] - frame["low"]) / frame["close"]
    frame["volatility_percentile"] = grouped["rolling_volatility"].transform(
        lambda s: s.rank(pct=True)
    )

    return frame.drop(columns=["rolling_high"])


def latest_feature_snapshot(data: pd.DataFrame, symbol: str) -> dict[str, float | str]:
    """Return a compact latest-row snapshot for reporting and AI explanations."""
    symbol_data = data[data["symbol"] == symbol].dropna(subset=["close"])
    if symbol_data.empty:
        raise ValueError(f"No rows available for symbol {symbol}")

    latest = symbol_data.iloc[-1]
    fields = [
        "symbol",
        "asset_type",
        "timestamp",
        "close",
        "rolling_volatility",
        "drawdown",
        "momentum",
        "trend_strength",
        "ma_distance",
        "volume_zscore",
        "volatility_percentile",
    ]
    snapshot = {field: latest.get(field) for field in fields if field in latest.index}
    if "timestamp" in snapshot:
        snapshot["timestamp"] = str(snapshot["timestamp"])
    return snapshot


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    rolling_mean = series.rolling(window, min_periods=max(5, window // 4)).mean()
    rolling_std = series.rolling(window, min_periods=max(5, window // 4)).std()
    return (series - rolling_mean) / rolling_std.replace(0, np.nan)
