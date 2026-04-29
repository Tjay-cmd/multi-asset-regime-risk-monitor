from __future__ import annotations

import numpy as np
import pandas as pd


def add_baseline_regimes(data: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable volatility, trend, drawdown, and composite regime labels."""
    frame = data.copy()
    required = {"symbol", "rolling_volatility", "trend_strength", "drawdown"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required regime columns: {sorted(missing)}")

    frame["volatility_regime"] = frame.groupby("symbol", group_keys=False)[
        "rolling_volatility"
    ].transform(_volatility_bucket)
    frame["trend_regime"] = np.select(
        [
            frame["trend_strength"] > 0.03,
            frame["trend_strength"] < -0.03,
        ],
        ["bullish", "bearish"],
        default="sideways",
    )
    frame["drawdown_regime"] = np.select(
        [
            frame["drawdown"] <= -0.20,
            frame["drawdown"] <= -0.10,
            frame["drawdown"] <= -0.05,
        ],
        ["severe_drawdown", "elevated_drawdown", "mild_drawdown"],
        default="normal",
    )
    frame["risk_regime"] = frame.apply(_compose_risk_regime, axis=1)
    frame["regime_changed"] = (
        frame.sort_values(["symbol", "timestamp"])
        .groupby("symbol")["risk_regime"]
        .transform(lambda s: s.ne(s.shift(1)))
    )
    return frame


def add_kmeans_regimes(
    data: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> pd.DataFrame:
    """Add optional KMeans cluster regimes when scikit-learn is available."""
    frame = data.copy()
    feature_cols = [
        "rolling_volatility",
        "drawdown",
        "momentum",
        "trend_strength",
        "ma_distance",
        "volume_zscore",
    ]
    available = [col for col in feature_cols if col in frame.columns]
    model_data = frame[available].replace([np.inf, -np.inf], np.nan).dropna()

    frame["kmeans_regime"] = pd.NA
    if model_data.empty or len(model_data) < n_clusters:
        return frame

    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return frame

    scaler = StandardScaler()
    scaled = scaler.fit_transform(model_data)
    labels = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto").fit_predict(scaled)
    frame.loc[model_data.index, "kmeans_regime"] = [f"cluster_{label}" for label in labels]
    return frame


def add_change_points(
    data: pd.DataFrame,
    column: str = "rolling_volatility",
    penalty: float = 5.0,
) -> pd.DataFrame:
    """Add optional change-point markers using ruptures when available."""
    frame = data.sort_values(["symbol", "timestamp"]).copy()
    frame["change_point"] = False

    try:
        import ruptures as rpt
    except ImportError:
        return frame

    for symbol, group in frame.groupby("symbol"):
        signal = group[column].replace([np.inf, -np.inf], np.nan).dropna()
        if len(signal) < 30:
            continue

        model = rpt.Pelt(model="rbf").fit(signal.to_numpy())
        change_indices = model.predict(pen=penalty)
        valid_indices = [idx for idx in change_indices if idx < len(signal)]
        marker_index = signal.iloc[valid_indices].index if valid_indices else []
        frame.loc[marker_index, "change_point"] = True

    return frame


def _volatility_bucket(series: pd.Series) -> pd.Series:
    low = series.quantile(0.33)
    high = series.quantile(0.66)
    return pd.Series(
        np.select(
            [series <= low, series >= high],
            ["low_volatility", "high_volatility"],
            default="medium_volatility",
        ),
        index=series.index,
    )


def _compose_risk_regime(row: pd.Series) -> str:
    if pd.isna(row.get("rolling_volatility")):
        return "insufficient_data"
    if row["drawdown_regime"] in {"severe_drawdown", "elevated_drawdown"}:
        return f"{row['drawdown_regime']}_{row['volatility_regime']}"
    if row["volatility_regime"] == "high_volatility":
        return f"high_risk_{row['trend_regime']}"
    if row["volatility_regime"] == "low_volatility" and row["trend_regime"] == "bullish":
        return "calm_bullish"
    if row["volatility_regime"] == "low_volatility" and row["trend_regime"] == "sideways":
        return "calm_sideways"
    return f"{row['volatility_regime']}_{row['trend_regime']}"
