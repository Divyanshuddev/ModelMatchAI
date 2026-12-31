"""Provider-agnostic OpenAI-compatible AI client (OpenRouter, OpenAI, custom endpoints).

Strictly separated from model metadata retrieval and from deterministic scoring.
Never logs API keys, authorization headers, or raw user secrets.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from app.core.ai_config import AISettings, get_ai_settings

logger = logging.getLogger("modelmatch.ai_provider")


class AIProviderError(RuntimeError):
    """Safe, sanitized error raised when the configured AI provider fails."""


def _build_headers(cfg: AISettings) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {cfg.effective_api_key}",
        "Content-Type": "application/json",
    }
    if cfg.ai_provider.strip().lower() == "openrouter":
        headers["X-Title"] = "ModelMatch AI"
    return headers


def call_chat_completion(
    messages: list[dict[str, str]],
    *,
    json_mode: bool = False,
    settings: AISettings | None = None,
) -> str | None:
    """Invoke the configured OpenAI-compatible chat completions endpoint with retries.

    Returns the assistant message text, or None if AI is disabled/unconfigured.
    Raises AIProviderError on network/HTTP/schema failure when fallback is disabled.
    """
    cfg = settings or get_ai_settings()
    if not cfg.is_configured:
        return None

    payload: dict[str, Any] = {
        "model": cfg.effective_model,
        "temperature": cfg.ai_temperature,
        "max_tokens": cfg.ai_max_tokens,
        "messages": messages,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    attempts = max(1, cfg.ai_max_retries + 1)
    last_err: str | None = None

    for attempt in range(attempts):
        try:
            with httpx.Client(timeout=cfg.ai_timeout_seconds) as client:
                resp = client.post(
                    cfg.chat_completions_url,
                    headers=_build_headers(cfg),
                    json=payload,
                )
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                content = (choices[0].get("message") or {}).get("content") if choices else None
                if isinstance(content, str) and content.strip():
                    return content.strip()
                last_err = "Empty completion payload"
                break

            if resp.status_code in (401, 403):
                last_err = f"AI provider rejected credentials (HTTP {resp.status_code})"
                break

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                delay = min(4.0, 0.4 * (2**attempt))
                logger.warning(
                    "AI provider transient status=%s provider=%s attempt=%d/%d; retrying in %.2fs",
                    resp.status_code,
                    cfg.ai_provider,
                    attempt + 1,
                    attempts,
                    delay,
                )
                time.sleep(delay)
                continue

            last_err = f"AI provider returned HTTP {resp.status_code}"
            break
        except httpx.TimeoutException:
            last_err = "AI provider timed out"
            if attempt < attempts - 1:
                time.sleep(min(2.0, 0.3 * (2**attempt)))
                continue
            break
        except httpx.RequestError as exc:
            last_err = f"AI provider request error ({type(exc).__name__})"
            if attempt < attempts - 1:
                time.sleep(min(2.0, 0.3 * (2**attempt)))
                continue
            break
        except (ValueError, KeyError, IndexError, TypeError):
            last_err = "AI provider returned malformed response"
            break

    logger.warning("AI call failed provider=%s reason=%s", cfg.ai_provider, last_err)
    if cfg.ai_fallback_enabled:
        return None
    raise AIProviderError(last_err or "AI provider failed")
