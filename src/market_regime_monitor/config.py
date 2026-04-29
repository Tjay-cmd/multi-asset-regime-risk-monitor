from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


DEFAULT_CRYPTO_SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
DEFAULT_STOCK_SYMBOLS = ["SPY", "QQQ", "NPN.JO", "SOL.JO", "SBK.JO", "MTN.JO"]


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str | None
    openrouter_model: str
    openrouter_site_url: str
    openrouter_app_name: str


def load_settings() -> Settings:
    load_dotenv()

    return Settings(
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_model=os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat"),
        openrouter_site_url=os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501"),
        openrouter_app_name=os.getenv(
            "OPENROUTER_APP_NAME",
            "Multi-Asset Regime Risk Monitor",
        ),
    )
