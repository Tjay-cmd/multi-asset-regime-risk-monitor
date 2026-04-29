from __future__ import annotations

from market_regime_monitor.ai import OpenRouterClient, build_regime_summary_prompt
from market_regime_monitor.config import Settings


def test_ai_prompt_builder_includes_project_context() -> None:
    regime_prompt = build_regime_summary_prompt(
        {"symbol": "BTC/USDT", "risk_regime": "high_risk_bullish"},
        {"risk_lift": 0.02},
    )

    assert "BTC/USDT" in regime_prompt
    assert "risk analyst report" in regime_prompt
    assert "What to monitor next" in regime_prompt
    assert "financial advice" in regime_prompt


def test_openrouter_client_missing_key_falls_back_without_api_call() -> None:
    settings = Settings(
        openrouter_api_key=None,
        openrouter_model="deepseek/deepseek-chat",
        openrouter_site_url="http://localhost:8501",
        openrouter_app_name="test",
    )
    result = OpenRouterClient(settings).generate("hello")

    assert result.used_api is False
    assert "OPENROUTER_API_KEY" in result.content
