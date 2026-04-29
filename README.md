# Multi-Asset Regime Risk Monitor

A portfolio-grade Python project for monitoring market regimes across crypto, ETFs, and South African/JSE stocks.

The project focuses on risk monitoring rather than trade signals. It ingests free market data, engineers statistical features, labels current market regimes, evaluates alert usefulness, and uses OpenRouter to generate business-friendly summaries.

## What It Answers

- What regime is an asset currently in?
- Is volatility low, medium, or high?
- Is the trend bullish, bearish, or sideways?
- Are drawdowns becoming risky?
- What changed recently, and how can it be explained clearly?

## Initial Assets

Crypto:
- `BTC/USDT`
- `ETH/USDT`
- `SOL/USDT`

Stocks and ETFs:
- `SPY`
- `QQQ`
- `NPN.JO`
- `SOL.JO`
- `SBK.JO`
- `MTN.JO`

## Tech Stack

- Python 3.14
- `pandas`, `numpy`
- `yfinance` for stocks/JSE/ETFs
- `ccxt` for free public crypto OHLCV data
- `scikit-learn` for optional clustering
- `ruptures` for optional change-point detection if your Python/Windows setup can build it
- `plotly` and `streamlit` for the dashboard
- `pytest` for tests
- OpenRouter for AI-generated risk summaries

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
pip install -r requirements.txt
```

If you want optional change-point detection with `ruptures`, install:

```powershell
pip install -r requirements-optional.txt
```

On Windows with Python 3.14 this may require Microsoft C++ Build Tools.

Copy `.env.example` to `.env` and add your OpenRouter key:

```powershell
Copy-Item .env.example .env
```

Do not commit `.env`.

## Run The Dashboard

```powershell
streamlit run app.py
```

Dashboard features:
- polished glass-style analytics interface with professional metric cards
- single-asset price and regime charts
- regime stability and future-risk-after-alert evaluation
- portfolio comparison across selected crypto, ETF, and JSE symbols
- curated market presets for crypto, US tech/ETFs, JSE, and mixed global risk
- structured AI risk analyst reports through OpenRouter
- downloadable Markdown reports for asset and portfolio risk analysis
- local API response caching in `data/cache/`
- optional dashboard auto-refresh for near-live monitoring
- historical regime timeline overlays on price charts

## Screenshots

### Price Regime Timeline

![Price chart with regime timeline](reports/screenshots/image.png)

### Portfolio Risk Ranking

![Portfolio risk ranking](reports/screenshots/image%20copy.png)

### Portfolio AI Risk Report

![Portfolio AI risk report overview](reports/screenshots/image%20copy%202.png)

![Portfolio AI risk report details](reports/screenshots/image%20copy%203.png)

### Asset AI Risk Report

![Asset AI risk report overview](reports/screenshots/image%20copy%204.png)

![Asset AI risk report details](reports/screenshots/image%20copy%205.png)

## Run Tests

```powershell
pytest
```

## AI Usage

The AI layer uses OpenRouter for:
- current regime summaries
- risk explanations
- business analyst interpretation

The model can be configured with `OPENROUTER_MODEL`. A low-cost DeepSeek model is used as the default placeholder.

AI is not used to predict prices directly. It explains structured model outputs and metrics.

## Live Market Notes

The current dashboard can refresh from free APIs when Streamlit reruns. Local market data is cached in `data/cache/`, and the cache TTL can be configured from the sidebar. This is suitable for daily, hourly, or near-live monitoring depending on the selected interval and API limits.

For consistent near-live monitoring, the project can be extended with:
- scheduled refreshes from the dashboard sidebar
- API caching to avoid rate-limit problems
- exchange websocket streams for crypto
- periodic snapshots for JSE/stock data, depending on data availability

Free APIs are best treated as delayed or best-effort data sources, not production trading feeds.

## Disclaimer

This project is for education, analytics, and portfolio demonstration only. It is not financial advice, investment advice, or a trading system.
