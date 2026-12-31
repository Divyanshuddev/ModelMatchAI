"""Centralized AI agent / inference provider configuration.

Controls ONLY the internal AI model used by ModelMatchAI to assist with
natural-language requirement parsing and readable explanations.
Completely separate from user-entered models being compared and from
external metadata retrieval (OpenRouter catalog / Hugging Face cards).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


class AISettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(ROOT_DIR / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    ai_enabled: bool = Field(default=False, alias="AI_ENABLED")
    ai_provider: str = Field(default="openrouter", alias="AI_PROVIDER")
    ai_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        alias="AI_BASE_URL",
    )
    ai_api_key: str | None = Field(default=None, alias="AI_API_KEY")
    ai_model: str | None = Field(default=None, alias="AI_MODEL")
    ai_temperature: float = Field(default=0.1, ge=0.0, le=2.0, alias="AI_TEMPERATURE")
    ai_max_tokens: int = Field(default=2048, ge=64, le=16384, alias="AI_MAX_TOKENS")
    ai_timeout_seconds: float = Field(default=30.0, gt=1.0, le=120.0, alias="AI_TIMEOUT_SECONDS")
    ai_max_retries: int = Field(default=2, ge=0, le=5, alias="AI_MAX_RETRIES")
    ai_fallback_enabled: bool = Field(default=True, alias="AI_FALLBACK_ENABLED")

    # Optional legacy aliases so older .env files keep working seamlessly
    optional_llm_api_key: str | None = Field(default=None, alias="OPTIONAL_LLM_API_KEY")
    optional_llm_base_url: str | None = Field(default=None, alias="OPTIONAL_LLM_BASE_URL")
    optional_llm_model: str | None = Field(default=None, alias="OPTIONAL_LLM_MODEL")

    @property
    def effective_api_key(self) -> str | None:
        val = (self.ai_api_key or self.optional_llm_api_key or "").strip()
        return val or None

    @property
    def effective_base_url(self) -> str:
        val = (self.ai_base_url or self.optional_llm_base_url or "").strip()
        return val.rstrip("/")

    @property
    def effective_model(self) -> str | None:
        val = (self.ai_model or self.optional_llm_model or "").strip()
        return val or None

    @property
    def is_explicitly_enabled(self) -> bool:
        # Backward compat: if legacy OPTIONAL_LLM_* are all populated, treat as enabled
        if self.ai_enabled:
            return True
        return bool(self.optional_llm_api_key and self.optional_llm_base_url and self.optional_llm_model)

    @property
    def has_valid_base_url(self) -> bool:
        parsed = urlparse(self.effective_base_url)
        return parsed.scheme in ("https", "http") and bool(parsed.netloc)

    @property
    def is_configured(self) -> bool:
        return bool(
            self.is_explicitly_enabled
            and self.effective_api_key
            and self.effective_model
            and self.has_valid_base_url
        )

    @property
    def chat_completions_url(self) -> str:
        return f"{self.effective_base_url}/chat/completions"

    @property
    def requirement_prompt_path(self) -> Path:
        return PROMPTS_DIR / "requirement_extractor.txt"

    @property
    def explainer_prompt_path(self) -> Path:
        return PROMPTS_DIR / "comparison_explainer.txt"


@lru_cache(maxsize=1)
def get_ai_settings() -> AISettings:
    return AISettings()
