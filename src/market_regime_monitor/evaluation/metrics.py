from __future__ import annotations

import pandas as pd


def regime_stability_summary(data: pd.DataFrame, regime_col: str = "risk_regime") -> pd.DataFrame:
    """Summarize how often regimes change for each symbol."""
    required = {"symbol", "timestamp", regime_col}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required stability columns: {sorted(missing)}")

    rows = []
    for symbol, group in data.sort_values(["symbol", "timestamp"]).groupby("symbol"):
        regimes = group[regime_col].dropna()
        changes = regimes.ne(regimes.shift(1)).sum()
        rows.append(
            {
                "symbol": symbol,
                "observations": int(len(group)),
                "unique_regimes": int(regimes.nunique()),
                "regime_changes": int(max(changes - 1, 0)),
                "change_rate": float(max(changes - 1, 0) / max(len(regimes), 1)),
                "latest_regime": regimes.iloc[-1] if not regimes.empty else "unknown",
            }
        )
    return pd.DataFrame(rows)


def alert_impact_summary(
    data: pd.DataFrame,
    alert_col: str = "regime_changed",
    horizon: int = 5,
) -> pd.DataFrame:
    """Measure future realized volatility after alert and non-alert periods."""
    required = {"symbol", "timestamp", "log_return", alert_col}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required alert impact columns: {sorted(missing)}")

    frame = data.sort_values(["symbol", "timestamp"]).copy()
    frame["future_realized_volatility"] = frame.groupby("symbol")["log_return"].transform(
        lambda s: s.shift(-1).rolling(horizon, min_periods=2).std().shift(-(horizon - 1))
    )

    rows = []
    for symbol, group in frame.groupby("symbol"):
        alert_values = group.loc[group[alert_col].fillna(False), "future_realized_volatility"].dropna()
        non_alert_values = group.loc[~group[alert_col].fillna(False), "future_realized_volatility"].dropna()
        rows.append(
            {
                "symbol": symbol,
                "alerts": int(group[alert_col].fillna(False).sum()),
                "avg_future_vol_after_alert": _safe_mean(alert_values),
                "avg_future_vol_without_alert": _safe_mean(non_alert_values),
                "risk_lift": _safe_mean(alert_values) - _safe_mean(non_alert_values),
            }
        )
    return pd.DataFrame(rows)


def validate_no_future_columns(data: pd.DataFrame) -> list[str]:
    """Return columns that look like future target leakage features."""
    suspicious_keywords = ["future", "target", "label_next", "next_return", "forward"]
    return [
        column
        for column in data.columns
        if any(keyword in column.lower() for keyword in suspicious_keywords)
    ]


def _safe_mean(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    return float(series.mean())
