from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

import pandas as pd

AssetType = Literal["crypto", "stock"]
OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "symbol", "asset_type"]


def normalize_ohlcv(data: pd.DataFrame, symbol: str, asset_type: AssetType) -> pd.DataFrame:
    """Normalize market data from different providers into one OHLCV schema."""
    if data.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    frame = data.copy()

    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [str(col[0]).lower() for col in frame.columns]
    else:
        frame.columns = [str(col).lower() for col in frame.columns]

    if "timestamp" not in frame.columns:
        frame = frame.reset_index()
        frame.columns = [str(col).lower() for col in frame.columns]

    timestamp_col = _find_first_existing(frame, ["timestamp", "date", "datetime", "index"])
    rename_map = {
        timestamp_col: "timestamp",
        _find_first_existing(frame, ["open"]): "open",
        _find_first_existing(frame, ["high"]): "high",
        _find_first_existing(frame, ["low"]): "low",
        _find_first_existing(frame, ["close", "adj close"]): "close",
        _find_first_existing(frame, ["volume"]): "volume",
    }
    rename_map = {old: new for old, new in rename_map.items() if old is not None}
    frame = frame.rename(columns=rename_map)

    missing = {"timestamp", "open", "high", "low", "close", "volume"} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns for {symbol}: {sorted(missing)}")

    frame = frame[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)

    numeric_cols = ["open", "high", "low", "close", "volume"]
    for column in numeric_cols:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["symbol"] = symbol
    frame["asset_type"] = asset_type
    frame = frame.dropna(subset=["timestamp", "open", "high", "low", "close"])
    frame = frame.sort_values("timestamp").drop_duplicates(subset=["timestamp"])

    return frame[OHLCV_COLUMNS].reset_index(drop=True)


def load_stock_ohlcv(
    symbol: str,
    start: str = "2022-01-01",
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Load free stock, ETF, or JSE data through yfinance."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    data = ticker.history(start=start, end=end, interval=interval, auto_adjust=False)
    return normalize_ohlcv(data, symbol=symbol, asset_type="stock")


def load_crypto_ohlcv(
    symbol: str,
    exchange_id: str = "binance",
    timeframe: str = "1d",
    since: str = "2022-01-01",
    limit: int = 1000,
    max_requests: int = 10,
) -> pd.DataFrame:
    """Load free public crypto OHLCV data through ccxt, paginating to the latest candle."""
    import ccxt

    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})
    since_ms = _to_milliseconds(since)
    rows = []

    for _ in range(max_requests):
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
        if not batch:
            break

        rows.extend(batch)
        last_timestamp = batch[-1][0]
        next_since = last_timestamp + 1

        if next_since <= since_ms or len(batch) < limit:
            break

        since_ms = next_since

    data = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ms", utc=True)
    return normalize_ohlcv(data, symbol=symbol, asset_type="crypto")


def _find_first_existing(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    columns = set(frame.columns)
    return next((candidate for candidate in candidates if candidate in columns), None)


def _to_milliseconds(value: str) -> int:
    parsed = datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)
