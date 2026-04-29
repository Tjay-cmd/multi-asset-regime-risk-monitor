from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from market_regime_monitor.ai import OpenRouterClient, build_regime_summary_prompt
from market_regime_monitor.config import DEFAULT_CRYPTO_SYMBOLS, DEFAULT_STOCK_SYMBOLS, load_settings
from market_regime_monitor.data import load_or_fetch_ohlcv
from market_regime_monitor.evaluation import alert_impact_summary, regime_stability_summary
from market_regime_monitor.features.engineering import latest_feature_snapshot
from market_regime_monitor.pipeline import build_regime_dataset, load_asset_data


st.set_page_config(page_title="Multi-Asset Regime Risk Monitor", layout="wide")

CHART_TEMPLATE = "plotly_dark"
CHART_BG = "rgba(0,0,0,0)"
RISK_COLORS = {
    "severe": "#EF4444",
    "elevated": "#F97316",
    "high": "#F59E0B",
    "medium": "#3B82F6",
    "low": "#10B981",
    "calm": "#22C55E",
    "insufficient": "#94A3B8",
    "default": "#60A5FA",
}
MARKET_PRESETS = {
    "Mixed Global Risk": {
        "asset_type": "crypto",
        "focus_symbol": "BTC/USDT",
        "crypto": ["BTC/USDT", "ETH/USDT"],
        "stocks": ["SPY", "QQQ", "NPN.JO", "SOL.JO"],
    },
    "Crypto Majors": {
        "asset_type": "crypto",
        "focus_symbol": "BTC/USDT",
        "crypto": ["BTC/USDT", "ETH/USDT", "SOL/USDT"],
        "stocks": [],
    },
    "US Tech And ETFs": {
        "asset_type": "stock",
        "focus_symbol": "QQQ",
        "crypto": [],
        "stocks": ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA"],
    },
    "South Africa And JSE": {
        "asset_type": "stock",
        "focus_symbol": "NPN.JO",
        "crypto": [],
        "stocks": ["NPN.JO", "SOL.JO", "SBK.JO", "MTN.JO", "AGL.JO", "FSR.JO"],
    },
}


def main() -> None:
    _inject_custom_css()

    with st.sidebar:
        _render_sidebar_brand()
        st.markdown('<div class="sidebar-section-label">Universe</div>', unsafe_allow_html=True)
        preset_name = st.selectbox("Market preset", list(MARKET_PRESETS))
        preset = MARKET_PRESETS[preset_name]
        asset_type = st.selectbox(
            "Asset type",
            ["crypto", "stock"],
            index=["crypto", "stock"].index(preset["asset_type"]),
        )
        default_symbols = DEFAULT_CRYPTO_SYMBOLS if asset_type == "crypto" else DEFAULT_STOCK_SYMBOLS
        preset_symbols = preset["crypto"] if asset_type == "crypto" else preset["stocks"]
        symbol_options = _unique(default_symbols + preset_symbols)
        symbol = st.selectbox(
            "Symbol",
            symbol_options,
            index=_default_index(symbol_options, str(preset["focus_symbol"])),
        )
        start = st.text_input("Start date", "2022-01-01")
        interval = st.selectbox("Interval", ["1d", "1h"] if asset_type == "crypto" else ["1d", "1wk", "1mo"])
        st.markdown('<div class="sidebar-section-label">Signal Layers</div>', unsafe_allow_html=True)
        include_optional_models = st.checkbox("Include optional ML/change-point models", value=True)
        generate_ai = st.checkbox("Enable AI report tools", value=True)
        show_regime_timeline = st.checkbox("Show regime timeline overlay", value=True)
        with st.expander("Live monitoring", expanded=False):
            enable_auto_refresh = st.checkbox("Auto-refresh dashboard", value=False)
            refresh_seconds = st.number_input("Refresh interval seconds", min_value=30, max_value=3600, value=300, step=30)
            cache_ttl_minutes = st.number_input("Local cache TTL minutes", min_value=1, max_value=1440, value=60, step=5)
            force_refresh = st.button("Force fresh API fetch")
        with st.expander("Portfolio comparison", expanded=False):
            crypto_options = _unique(DEFAULT_CRYPTO_SYMBOLS + preset["crypto"])
            stock_options = _unique(DEFAULT_STOCK_SYMBOLS + preset["stocks"])
            portfolio_crypto = st.multiselect(
                "Crypto symbols",
                crypto_options,
                default=[symbol for symbol in preset["crypto"] if symbol in crypto_options],
            )
            portfolio_stocks = st.multiselect(
                "Stock/JSE symbols",
                stock_options,
                default=[symbol for symbol in preset["stocks"] if symbol in stock_options],
            )
            load_portfolio = st.checkbox("Load portfolio comparison", value=True)
        st.markdown(
            """
            <div class="sidebar-footer">
                <div class="sidebar-footer-title">Project Mode</div>
                <div>Portfolio demo · risk monitoring · not financial advice</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if enable_auto_refresh:
        _schedule_auto_refresh(int(refresh_seconds))
        st.caption(f"Auto-refresh enabled: every {int(refresh_seconds)} seconds.")

    try:
        raw, cache_info = get_data(
            symbol,
            asset_type,
            start,
            interval,
            int(cache_ttl_minutes),
            force_refresh,
        )
        dataset = build_regime_dataset(raw, include_optional_models=include_optional_models)
    except Exception as exc:
        st.error(f"Could not load or process data: {exc}")
        st.info("Try a different symbol, interval, or start date. Crypto data can also fail if an exchange blocks a request.")
        return

    latest = dataset.dropna(subset=["close"]).iloc[-1]
    _render_hero(
        symbol=symbol,
        preset_name=preset_name,
        asset_type=asset_type,
        cache_info=cache_info,
        auto_refresh_enabled=enable_auto_refresh,
        refresh_seconds=int(refresh_seconds),
    )
    _render_metric_cards(latest)

    price_tab, regime_tab, evaluation_tab, portfolio_tab, ai_tab = st.tabs(
        ["Price", "Regimes", "Evaluation", "Portfolio", "AI Report"]
    )

    with price_tab:
        st.plotly_chart(_price_chart(dataset, symbol, show_regime_timeline), use_container_width=True)
        st.dataframe(dataset.tail(20), use_container_width=True)

    with regime_tab:
        st.plotly_chart(_regime_chart(dataset, symbol), use_container_width=True)
        st.write("Latest regime labels")
        st.json(
            {
                "volatility_regime": latest.get("volatility_regime"),
                "trend_regime": latest.get("trend_regime"),
                "drawdown_regime": latest.get("drawdown_regime"),
                "risk_regime": latest.get("risk_regime"),
                "kmeans_regime": latest.get("kmeans_regime"),
            }
        )

    with evaluation_tab:
        stability = regime_stability_summary(dataset)
        impact = alert_impact_summary(dataset)
        st.subheader("Regime Stability")
        st.dataframe(stability, use_container_width=True)
        st.subheader("Future Risk After Alerts")
        st.dataframe(impact, use_container_width=True)

    with portfolio_tab:
        st.subheader("Portfolio Regime Comparison")
        st.caption("Uses daily data across selected crypto, ETF, and JSE symbols for a side-by-side risk view.")

        if load_portfolio:
            portfolio_dataset, errors = get_portfolio_dataset(
                tuple(portfolio_crypto),
                tuple(portfolio_stocks),
                start,
                include_optional_models,
                int(cache_ttl_minutes),
                force_refresh,
            )
            if errors:
                st.warning("Some symbols could not be loaded.")
                st.json(errors)

            if portfolio_dataset.empty:
                st.info("No portfolio data loaded. Select symbols and check that the APIs are reachable.")
            else:
                portfolio_summary = build_portfolio_summary(portfolio_dataset)
                st.dataframe(portfolio_summary, use_container_width=True)
                st.plotly_chart(_portfolio_risk_chart(portfolio_summary), use_container_width=True)

                if generate_ai:
                    portfolio_prompt = build_regime_summary_prompt(
                        {"scope": "portfolio", "symbols": portfolio_summary["symbol"].tolist()},
                        {"portfolio_summary": portfolio_summary.to_dict(orient="records")},
                    )
                    st.subheader("AI Portfolio Risk Report")
                    if st.button("Generate portfolio AI report"):
                        with st.spinner("Generating portfolio risk report..."):
                            st.session_state["portfolio_ai_report"] = generate_cached_ai_report(portfolio_prompt)
                            st.session_state["portfolio_ai_prompt"] = portfolio_prompt

                    portfolio_result = (
                        st.session_state.get("portfolio_ai_report")
                        if st.session_state.get("portfolio_ai_prompt") == portfolio_prompt
                        else None
                    )
                    if portfolio_result:
                        st.write(portfolio_result.content)
                        st.caption(f"Model: {portfolio_result.model} | API used: {portfolio_result.used_api}")
                        portfolio_report = build_markdown_report(
                            title="Portfolio Risk Analyst Report",
                            subject=preset_name,
                            report=portfolio_result.content,
                            inputs={
                                "symbols": portfolio_summary["symbol"].tolist(),
                                "generated_at": _now_utc(),
                                "model": portfolio_result.model,
                            },
                        )
                        st.download_button(
                            "Download portfolio report",
                            data=portfolio_report,
                            file_name=_safe_filename(f"portfolio_{preset_name}_risk_report.md"),
                            mime="text/markdown",
                        )
                    else:
                        st.info("Click the button to generate a portfolio AI report. Results are cached for faster reruns.")
        else:
            st.info("Enable 'Load portfolio comparison' in the sidebar to compare multiple assets.")

    with ai_tab:
        snapshot = latest_feature_snapshot(dataset, symbol)
        metrics = {
            "stability": regime_stability_summary(dataset).to_dict(orient="records"),
            "alert_impact": alert_impact_summary(dataset).to_dict(orient="records"),
            "latest_risk_regime": latest.get("risk_regime"),
        }
        prompt = build_regime_summary_prompt(snapshot, metrics)
        st.subheader("Structured AI Input")
        st.code(prompt, language="json")

        if generate_ai:
            st.subheader("AI Risk Analyst Report")
            if st.button("Generate asset AI report"):
                with st.spinner("Generating asset risk report..."):
                    st.session_state["asset_ai_report"] = generate_cached_ai_report(prompt)
                    st.session_state["asset_ai_prompt"] = prompt

            result = (
                st.session_state.get("asset_ai_report")
                if st.session_state.get("asset_ai_prompt") == prompt
                else None
            )
            if result:
                st.write(result.content)
                st.caption(f"Model: {result.model} | API used: {result.used_api}")
                asset_report = build_markdown_report(
                    title="Asset Risk Analyst Report",
                    subject=symbol,
                    report=result.content,
                    inputs={
                        "snapshot": snapshot,
                        "metrics": metrics,
                        "generated_at": _now_utc(),
                        "model": result.model,
                    },
                )
                st.download_button(
                    "Download asset report",
                    data=asset_report,
                    file_name=_safe_filename(f"{symbol}_risk_report.md"),
                    mime="text/markdown",
                )
            else:
                st.info("Click the button to generate an AI report. Results are cached for faster reruns.")
        else:
            st.info("Enable AI report tools in the sidebar to call OpenRouter.")


@st.cache_data(show_spinner=False, ttl=30)
def get_data(
    symbol: str,
    asset_type: str,
    start: str,
    interval: str,
    cache_ttl_minutes: int,
    force_refresh: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    return load_or_fetch_ohlcv(
        symbol=symbol,
        asset_type=asset_type,
        start=start,
        interval=interval,
        ttl_minutes=cache_ttl_minutes,
        force_refresh=force_refresh,
        fetcher=lambda: load_asset_data(symbol=symbol, asset_type=asset_type, start=start, interval=interval),
    )


@st.cache_data(show_spinner=False)
def get_portfolio_dataset(
    crypto_symbols: tuple[str, ...],
    stock_symbols: tuple[str, ...],
    start: str,
    include_optional_models: bool,
    cache_ttl_minutes: int,
    force_refresh: bool,
) -> tuple[pd.DataFrame, dict[str, str]]:
    datasets = []
    errors = {}

    for crypto_symbol in crypto_symbols:
        try:
            raw, _ = load_or_fetch_ohlcv(
                symbol=crypto_symbol,
                asset_type="crypto",
                start=start,
                interval="1d",
                ttl_minutes=cache_ttl_minutes,
                force_refresh=force_refresh,
                fetcher=lambda crypto_symbol=crypto_symbol: load_asset_data(
                    symbol=crypto_symbol,
                    asset_type="crypto",
                    start=start,
                    interval="1d",
                ),
            )
            datasets.append(build_regime_dataset(raw, include_optional_models=include_optional_models))
        except Exception as exc:
            errors[crypto_symbol] = str(exc)

    for stock_symbol in stock_symbols:
        try:
            raw, _ = load_or_fetch_ohlcv(
                symbol=stock_symbol,
                asset_type="stock",
                start=start,
                interval="1d",
                ttl_minutes=cache_ttl_minutes,
                force_refresh=force_refresh,
                fetcher=lambda stock_symbol=stock_symbol: load_asset_data(
                    symbol=stock_symbol,
                    asset_type="stock",
                    start=start,
                    interval="1d",
                ),
            )
            datasets.append(build_regime_dataset(raw, include_optional_models=include_optional_models))
        except Exception as exc:
            errors[stock_symbol] = str(exc)

    if not datasets:
        return pd.DataFrame(), errors

    return pd.concat(datasets, ignore_index=True), errors


@st.cache_data(show_spinner=False, ttl=900)
def generate_cached_ai_report(prompt: str):
    settings = load_settings()
    return OpenRouterClient(settings).generate(prompt)


def build_portfolio_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    stability = regime_stability_summary(data).set_index("symbol")
    impact = alert_impact_summary(data).set_index("symbol")

    for symbol, group in data.sort_values(["symbol", "timestamp"]).groupby("symbol"):
        latest = group.dropna(subset=["close"]).iloc[-1]
        rows.append(
            {
                "symbol": symbol,
                "asset_type": latest.get("asset_type"),
                "latest_close": latest.get("close"),
                "risk_regime": latest.get("risk_regime"),
                "volatility_regime": latest.get("volatility_regime"),
                "trend_regime": latest.get("trend_regime"),
                "drawdown_regime": latest.get("drawdown_regime"),
                "rolling_volatility": latest.get("rolling_volatility"),
                "drawdown": latest.get("drawdown"),
                "momentum": latest.get("momentum"),
                "regime_changes": stability.loc[symbol, "regime_changes"] if symbol in stability.index else 0,
                "alert_risk_lift": impact.loc[symbol, "risk_lift"] if symbol in impact.index else 0.0,
            }
        )

    summary = pd.DataFrame(rows)
    return summary.sort_values(
        ["rolling_volatility", "drawdown"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)


def build_markdown_report(
    title: str,
    subject: str,
    report: str,
    inputs: dict[str, object],
) -> str:
    metadata = "\n".join(f"- **{key}:** {value}" for key, value in inputs.items())
    return f"""# {title}

## Subject
{subject}

## Report
{report}

## Metadata
{metadata}

## Disclaimer
This report is generated for educational market risk analytics only. It is not financial advice.
"""


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --bg: #070B16;
            --panel: rgba(15, 23, 42, 0.72);
            --panel-strong: rgba(15, 23, 42, 0.92);
            --border: rgba(148, 163, 184, 0.18);
            --muted: #94A3B8;
            --text: #E5EEF9;
            --accent: #38BDF8;
            --accent-2: #A78BFA;
            --danger: #F97316;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 12%, rgba(56, 189, 248, 0.16), transparent 30%),
                radial-gradient(circle at 85% 8%, rgba(167, 139, 250, 0.16), transparent 28%),
                linear-gradient(135deg, #050816 0%, #0B1020 48%, #050816 100%);
            color: var(--text);
        }

        section[data-testid="stSidebar"] {
            background:
                radial-gradient(circle at 20% 0%, rgba(56, 189, 248, 0.14), transparent 34%),
                linear-gradient(180deg, rgba(15, 23, 42, 0.98), rgba(2, 6, 23, 0.98));
            border-right: 1px solid var(--border);
            box-shadow: 18px 0 60px rgba(0, 0, 0, 0.25);
        }

        section[data-testid="stSidebar"] > div {
            padding-top: 1.2rem;
        }

        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] label {
            color: #CBD5E1;
        }

        section[data-testid="stSidebar"] label {
            font-size: 0.78rem;
            font-weight: 750;
            letter-spacing: 0.02em;
        }

        .sidebar-brand {
            position: relative;
            overflow: hidden;
            padding: 18px 16px;
            margin: 0 0 18px;
            border: 1px solid rgba(125, 211, 252, 0.18);
            border-radius: 24px;
            background:
                linear-gradient(145deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.58)),
                radial-gradient(circle at top right, rgba(56, 189, 248, 0.20), transparent 40%);
            box-shadow:
                0 18px 45px rgba(0, 0, 0, 0.28),
                inset 0 1px 0 rgba(255, 255, 255, 0.07);
        }

        .sidebar-brand-mark {
            width: 44px;
            height: 44px;
            display: grid;
            place-items: center;
            border-radius: 16px;
            color: #E0F2FE;
            font-size: 1.15rem;
            font-weight: 850;
            background: linear-gradient(135deg, #0EA5E9, #7C3AED);
            box-shadow: 0 14px 30px rgba(14, 165, 233, 0.28);
            margin-bottom: 13px;
        }

        .sidebar-brand-kicker {
            color: #7DD3FC;
            font-size: 0.68rem;
            font-weight: 850;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            margin-bottom: 5px;
        }

        .sidebar-brand-title {
            color: #F8FAFC;
            font-size: 1.12rem;
            line-height: 1.1;
            font-weight: 850;
            letter-spacing: -0.04em;
        }

        .sidebar-brand-subtitle {
            color: #94A3B8;
            margin-top: 8px;
            font-size: 0.78rem;
            line-height: 1.45;
        }

        .sidebar-section-label {
            margin: 18px 0 8px;
            color: #7DD3FC;
            font-size: 0.70rem;
            font-weight: 850;
            letter-spacing: 0.16em;
            text-transform: uppercase;
        }

        .sidebar-footer {
            margin-top: 18px;
            padding: 13px 14px;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 18px;
            background: rgba(15, 23, 42, 0.54);
            color: #94A3B8;
            font-size: 0.75rem;
            line-height: 1.4;
        }

        .sidebar-footer-title {
            color: #E2E8F0;
            font-weight: 800;
            margin-bottom: 4px;
        }

        div[data-testid="stSelectbox"] > div,
        div[data-testid="stTextInput"] > div,
        div[data-testid="stNumberInput"] > div,
        div[data-baseweb="select"] > div {
            border-radius: 14px;
        }

        section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
        section[data-testid="stSidebar"] input {
            background-color: rgba(2, 6, 23, 0.62);
            border-color: rgba(148, 163, 184, 0.15);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
        }

        section[data-testid="stSidebar"] div[data-testid="stExpander"] {
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 18px;
            background: rgba(15, 23, 42, 0.48);
            overflow: hidden;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
        }

        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary {
            font-weight: 800;
            color: #E2E8F0;
        }

        section[data-testid="stSidebar"] div[data-testid="stCheckbox"] {
            padding: 3px 0;
        }

        section[data-testid="stSidebar"] div.stButton > button {
            width: 100%;
        }

        .main .block-container {
            max-width: 1280px;
            padding-top: 2.1rem;
            padding-bottom: 4rem;
        }

        .hero-card {
            position: relative;
            overflow: hidden;
            padding: 34px 34px 30px;
            border: 1px solid var(--border);
            border-radius: 30px;
            background:
                linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(15, 23, 42, 0.58)),
                radial-gradient(circle at 82% 22%, rgba(56, 189, 248, 0.22), transparent 34%);
            box-shadow:
                0 30px 100px rgba(0, 0, 0, 0.42),
                inset 0 1px 0 rgba(255, 255, 255, 0.08);
            margin-bottom: 22px;
        }

        .hero-card::after {
            content: "";
            position: absolute;
            inset: auto -15% -55% 40%;
            height: 220px;
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.20), rgba(167, 139, 250, 0.18));
            filter: blur(48px);
            transform: rotate(-10deg);
        }

        .hero-eyebrow {
            color: #7DD3FC;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }

        .hero-title {
            color: #F8FAFC;
            font-size: clamp(2.15rem, 5vw, 4.2rem);
            font-weight: 850;
            letter-spacing: -0.06em;
            line-height: 0.95;
            margin: 0;
        }

        .hero-subtitle {
            color: #B6C4D6;
            max-width: 760px;
            margin-top: 18px;
            font-size: 1rem;
            line-height: 1.65;
        }

        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 22px;
        }

        .chip {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 12px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.62);
            color: #DCE9F9;
            font-size: 0.82rem;
            backdrop-filter: blur(14px);
        }

        .chip-dot {
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: var(--accent);
            box-shadow: 0 0 18px var(--accent);
        }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 16px;
            margin: 18px 0 24px;
        }

        .metric-card {
            position: relative;
            padding: 20px 20px 18px;
            min-height: 126px;
            border-radius: 24px;
            border: 1px solid var(--border);
            background:
                linear-gradient(155deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.46)),
                radial-gradient(circle at top right, rgba(56, 189, 248, 0.14), transparent 36%);
            box-shadow:
                0 20px 55px rgba(0, 0, 0, 0.30),
                inset 0 1px 0 rgba(255, 255, 255, 0.07);
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .metric-value {
            color: #F8FAFC;
            margin-top: 12px;
            font-size: 1.62rem;
            line-height: 1.1;
            font-weight: 800;
            letter-spacing: -0.04em;
            word-break: break-word;
        }

        .metric-note {
            color: #9FB0C6;
            margin-top: 9px;
            font-size: 0.78rem;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(15, 23, 42, 0.38);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 7px;
            margin-bottom: 20px;
        }

        div[data-testid="stTabs"] button {
            border-radius: 13px;
            padding: 9px 16px;
        }

        div[data-testid="stTabs"] button[aria-selected="true"] {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.18), rgba(167, 139, 250, 0.18));
            color: #F8FAFC;
            box-shadow: inset 0 0 0 1px rgba(125, 211, 252, 0.22);
        }

        div[data-testid="stPlotlyChart"],
        div[data-testid="stDataFrame"],
        div[data-testid="stJson"],
        div[data-testid="stCodeBlock"] {
            border: 1px solid var(--border);
            border-radius: 24px;
            background: rgba(15, 23, 42, 0.44);
            box-shadow: 0 18px 55px rgba(0, 0, 0, 0.26);
            padding: 10px;
        }

        div.stButton > button,
        div[data-testid="stDownloadButton"] > button {
            border: 1px solid rgba(125, 211, 252, 0.36);
            border-radius: 14px;
            background: linear-gradient(135deg, #0EA5E9, #7C3AED);
            color: white;
            font-weight: 750;
            box-shadow: 0 15px 35px rgba(14, 165, 233, 0.22);
        }

        div.stButton > button:hover,
        div[data-testid="stDownloadButton"] > button:hover {
            border-color: rgba(255, 255, 255, 0.48);
            transform: translateY(-1px);
        }

        @media (max-width: 980px) {
            .metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 620px) {
            .metric-grid {
                grid-template-columns: 1fr;
            }

            .hero-card {
                padding: 26px 22px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar_brand() -> None:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-mark">R</div>
            <div class="sidebar-brand-kicker">Regime Lab</div>
            <div class="sidebar-brand-title">Market Risk Console</div>
            <div class="sidebar-brand-subtitle">
                Configure universe, signal layers, live refresh, and portfolio views.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_hero(
    symbol: str,
    preset_name: str,
    asset_type: str,
    cache_info: dict[str, object],
    auto_refresh_enabled: bool,
    refresh_seconds: int,
) -> None:
    refresh_label = f"Auto-refresh {refresh_seconds}s" if auto_refresh_enabled else "Manual refresh"
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">Market Regime Intelligence</div>
            <h1 class="hero-title">Multi-Asset Regime Risk Monitor</h1>
            <div class="hero-subtitle">
                A portfolio-grade dashboard for statistical market regimes, risk monitoring,
                portfolio comparison, and AI-assisted risk interpretation.
            </div>
            <div class="chip-row">
                <span class="chip"><span class="chip-dot"></span>{symbol}</span>
                <span class="chip">{preset_name}</span>
                <span class="chip">{asset_type.title()} Universe</span>
                <span class="chip">Data: {cache_info["source"]} · {cache_info["age_minutes"]} min cache age</span>
                <span class="chip">{refresh_label}</span>
                <span class="chip">Educational · Not financial advice</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_cards(latest: pd.Series) -> None:
    cards = [
        ("Latest Close", f"{latest['close']:,.2f}", "Most recent normalized OHLCV close"),
        ("Risk Regime", str(latest["risk_regime"]), "Composite volatility, trend, and drawdown state"),
        ("Volatility", _format_pct(latest.get("rolling_volatility")), "Annualized rolling volatility estimate"),
        ("Drawdown", _format_pct(latest.get("drawdown")), "Distance from latest rolling peak"),
    ]
    cards_html = "".join(
        (
            '<div class="metric-card">'
            f'<div class="metric-label">{escape(label)}</div>'
            f'<div class="metric-value">{escape(value)}</div>'
            f'<div class="metric-note">{escape(note)}</div>'
            "</div>"
        )
        for label, value, note in cards
    )
    st.markdown(f'<div class="metric-grid">{cards_html}</div>', unsafe_allow_html=True)


def _price_chart(data: pd.DataFrame, symbol: str, show_regime_timeline: bool = True) -> go.Figure:
    fig = go.Figure()
    if show_regime_timeline and "risk_regime" in data.columns:
        _add_regime_timeline(fig, data)

    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["close"],
            name=f"{symbol} close",
            mode="lines",
            line={"color": "#60A5FA", "width": 2.5},
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Close: %{y:,.2f}<extra></extra>",
        )
    )
    change_points = data[data.get("change_point", False) == True]
    if not change_points.empty:
        fig.add_trace(
            go.Scatter(
                x=change_points["timestamp"],
                y=change_points["close"],
                name="Change points",
                mode="markers",
                marker={"color": "#F97316", "size": 10, "symbol": "diamond"},
                hovertemplate="<b>Change point</b><br>%{x|%Y-%m-%d}<br>Close: %{y:,.2f}<extra></extra>",
            )
        )
    _apply_chart_layout(fig, title=f"{symbol} Price", xaxis_title="Date", yaxis_title="Close")
    return fig


def _add_regime_timeline(fig: go.Figure, data: pd.DataFrame) -> None:
    timeline = data[["timestamp", "risk_regime"]].dropna().sort_values("timestamp").copy()
    if timeline.empty:
        return

    timeline["segment"] = timeline["risk_regime"].ne(timeline["risk_regime"].shift()).cumsum()
    segments = timeline.groupby("segment", sort=True)

    for _, segment in segments:
        regime = segment["risk_regime"].iloc[0]
        start = segment["timestamp"].iloc[0]
        end = segment["timestamp"].iloc[-1]
        if start == end:
            continue

        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor=_hex_to_rgba(_risk_color(regime), 0.12),
            opacity=1,
            layer="below",
            line_width=0,
        )


def _regime_chart(data: pd.DataFrame, symbol: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["rolling_volatility"],
            name="Rolling volatility",
            mode="lines",
            line={"color": "#38BDF8", "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Volatility: %{y:.2%}<extra></extra>",
        )
    )
    alert_data = data[data["regime_changed"].fillna(False)]
    fig.add_trace(
        go.Scatter(
            x=alert_data["timestamp"],
            y=alert_data["rolling_volatility"],
            name="Regime changes",
            mode="markers",
            marker={"color": "#F97316", "size": 9, "symbol": "circle"},
            hovertemplate="<b>Regime change</b><br>%{x|%Y-%m-%d}<br>Volatility: %{y:.2%}<extra></extra>",
        )
    )
    _apply_chart_layout(
        fig,
        title=f"{symbol} Volatility And Regime Changes",
        xaxis_title="Date",
        yaxis_title="Rolling volatility",
    )
    return fig


def _portfolio_risk_chart(summary: pd.DataFrame) -> go.Figure:
    chart_data = summary.sort_values("rolling_volatility", ascending=True).copy()
    chart_data["risk_color"] = chart_data["risk_regime"].map(_risk_color)
    chart_data["volatility_label"] = chart_data["rolling_volatility"].map(lambda value: f"{value:.1%}")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=chart_data["rolling_volatility"],
            y=chart_data["symbol"],
            name="Rolling volatility",
            orientation="h",
            text=chart_data["volatility_label"],
            textposition="outside",
            marker={
                "color": chart_data["risk_color"],
                "line": {"color": "rgba(255,255,255,0.25)", "width": 1},
            },
            customdata=chart_data[
                ["risk_regime", "trend_regime", "drawdown", "momentum", "regime_changes"]
            ],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Volatility: %{x:.2%}<br>"
                "Risk regime: %{customdata[0]}<br>"
                "Trend: %{customdata[1]}<br>"
                "Drawdown: %{customdata[2]:.2%}<br>"
                "Momentum: %{customdata[3]:.2%}<br>"
                "Regime changes: %{customdata[4]}<extra></extra>"
            ),
        )
    )
    max_volatility = chart_data["rolling_volatility"].max()
    fig.update_xaxes(range=[0, max_volatility * 1.18 if pd.notna(max_volatility) else 1])
    _apply_chart_layout(
        fig,
        title="Portfolio Risk Ranking By Rolling Volatility",
        xaxis_title="Rolling volatility",
        yaxis_title="Symbol",
        height=max(420, 70 * len(chart_data)),
    )
    return fig


def _format_pct(value: object) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _default_index(options: list[str], desired: str) -> int:
    if desired in options:
        return options.index(desired)
    return 0


def _safe_filename(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"_", "-", "."} else "_" for char in value)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _schedule_auto_refresh(refresh_seconds: int) -> None:
    milliseconds = max(refresh_seconds, 30) * 1000
    components.html(
        f"""
        <script>
        const refreshMs = {milliseconds};
        setTimeout(() => window.parent.location.reload(), refreshMs);
        </script>
        """,
        height=0,
    )


def _risk_color(regime: object) -> str:
    text = str(regime).lower()
    if "severe" in text:
        return RISK_COLORS["severe"]
    if "elevated" in text:
        return RISK_COLORS["elevated"]
    if "high" in text:
        return RISK_COLORS["high"]
    if "medium" in text:
        return RISK_COLORS["medium"]
    if "low" in text:
        return RISK_COLORS["low"]
    if "calm" in text:
        return RISK_COLORS["calm"]
    if "insufficient" in text:
        return RISK_COLORS["insufficient"]
    return RISK_COLORS["default"]


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    color = hex_color.lstrip("#")
    red = int(color[0:2], 16)
    green = int(color[2:4], 16)
    blue = int(color[4:6], 16)
    return f"rgba({red}, {green}, {blue}, {alpha})"


def _apply_chart_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 460,
) -> None:
    fig.update_layout(
        template=CHART_TEMPLATE,
        title={"text": title, "x": 0.02, "xanchor": "left"},
        height=height,
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        margin={"l": 20, "r": 40, "t": 70, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        hovermode="x unified",
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        font={"size": 13},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.18)", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)


if __name__ == "__main__":
    main()
