from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_app_module():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    spec = importlib.util.spec_from_file_location("regime_monitor_app", app_path)
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dashboard_module_imports() -> None:
    module = _load_app_module()

    assert hasattr(module, "main")


def test_build_portfolio_summary_returns_latest_metrics() -> None:
    module = _load_app_module()

    import pandas as pd

    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC").tolist() * 2,
            "symbol": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
            "asset_type": ["stock", "stock", "stock", "crypto", "crypto", "crypto"],
            "close": [10, 11, 12, 20, 21, 19],
            "log_return": [0.0, 0.1, 0.09, 0.0, 0.05, -0.1],
            "risk_regime": ["calm", "calm", "high_risk", "calm", "high_risk", "high_risk"],
            "volatility_regime": ["low", "low", "high", "low", "high", "high"],
            "trend_regime": ["sideways", "bullish", "bullish", "sideways", "bullish", "bearish"],
            "drawdown_regime": ["normal", "normal", "normal", "normal", "normal", "mild_drawdown"],
            "rolling_volatility": [0.1, 0.2, 0.3, 0.1, 0.4, 0.5],
            "drawdown": [0.0, 0.0, 0.0, 0.0, 0.0, -0.1],
            "momentum": [0.0, 0.1, 0.2, 0.0, 0.05, -0.05],
            "regime_changed": [True, False, True, True, True, False],
        }
    )

    summary = module.build_portfolio_summary(data)

    assert set(summary["symbol"]) == {"AAA", "BBB"}
    assert "alert_risk_lift" in summary.columns


def test_markdown_report_and_preset_helpers() -> None:
    module = _load_app_module()

    report = module.build_markdown_report(
        title="Asset Risk Analyst Report",
        subject="BTC/USDT",
        report="Risk appears elevated.",
        inputs={"model": "deepseek/deepseek-chat"},
    )

    assert "Asset Risk Analyst Report" in report
    assert "BTC/USDT" in report
    assert "not financial advice" in report
    assert module._safe_filename("BTC/USDT risk report.md") == "BTC_USDT_risk_report.md"
    assert module._default_index(["SPY", "QQQ"], "QQQ") == 1
    assert module._unique(["SPY", "SPY", "QQQ"]) == ["SPY", "QQQ"]
