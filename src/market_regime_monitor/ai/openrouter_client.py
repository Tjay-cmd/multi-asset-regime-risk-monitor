from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import requests

from market_regime_monitor.config import Settings

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass(frozen=True)
class AIResult:
    content: str
    model: str
    used_api: bool


class OpenRouterClient:
    """Small OpenRouter wrapper for report generation."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def is_configured(self) -> bool:
        return bool(self.settings.openrouter_api_key)

    def generate(self, prompt: str, temperature: float = 0.2) -> AIResult:
        if not self.settings.openrouter_api_key:
            return AIResult(
                content=(
                    "AI summary unavailable because OPENROUTER_API_KEY is not set. "
                    "Add it to your local .env file to enable report generation."
                ),
                model=self.settings.openrouter_model,
                used_api=False,
            )

        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.settings.openrouter_site_url,
            "X-Title": self.settings.openrouter_app_name,
        }
        payload = {
            "model": self.settings.openrouter_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a market risk analyst. Explain statistical market regime "
                        "outputs clearly. Do not provide financial advice or trading instructions."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
        }

        response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=45)
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        return AIResult(content=content, model=self.settings.openrouter_model, used_api=True)


def build_regime_summary_prompt(snapshot: dict[str, Any], metrics: dict[str, Any] | None = None) -> str:
    """Build a structured risk analyst report prompt from model outputs."""
    payload = {
        "task": "Write a structured market risk analyst report from the current regime outputs.",
        "snapshot": _json_ready(snapshot),
        "metrics": _json_ready(metrics or {}),
        "report_sections": [
            "Executive risk readout",
            "Current regime interpretation",
            "Key statistical drivers",
            "Regime-change and alert context",
            "Limitations and data caveats",
            "What to monitor next",
        ],
        "requirements": [
            "Keep it concise and business-friendly.",
            "Use the provided structured numbers; do not invent missing data.",
            "Explain whether risk appears low, moderate, or elevated.",
            "Mention the main statistical drivers behind the regime.",
            "Include a clear limitation or caveat.",
            "Do not provide financial advice, buy advice, sell advice, or hold advice.",
        ],
    }
    return json.dumps(payload, indent=2)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value
