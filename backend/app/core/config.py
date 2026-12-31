from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]
logger = logging.getLogger("modelmatch.config")


def normalize_psycopg_url(url: str) -> str:
    """Normalize postgres:// or postgresql:// URLs to SQLAlchemy psycopg3 dialect."""
    raw = url.strip()
    if raw.startswith("postgres://"):
        raw = "postgresql+psycopg://" + raw[len("postgres://") :]
    elif raw.startswith("postgresql://") and "+psycopg" not in raw:
        raw = "postgresql+psycopg://" + raw[len("postgresql://") :]
    return raw


def ensure_ssl_for_remote_postgres(url: str) -> str:
    """Ensure sslmode=require is present for remote Neon/cloud PostgreSQL URLs."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host or host in ("localhost", "127.0.0.1", "::1"):
        return url
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if "sslmode" not in query:
        query["sslmode"] = "require"
        return urlunparse(parsed._replace(query=urlencode(query)))
    return url


def _normalize_origin(origin: str) -> str:
    return origin.strip().rstrip("/")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(ROOT_DIR / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = Field(default="ModelMatchAI", alias="APP_NAME")
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    app_env: str = Field(default="development", alias="APP_ENV")
    environment: str | None = Field(default=None, alias="ENVIRONMENT")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Database (Neon PostgreSQL pooled runtime + direct migration URL)
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/modelmatch",
        alias="DATABASE_URL",
    )
    direct_database_url: str | None = Field(default=None, alias="DIRECT_DATABASE_URL")
    database_url_unpooled: str | None = Field(default=None, alias="DATABASE_URL_UNPOOLED")

    # CORS & public URLs
    frontend_url: str | None = Field(default=None, alias="FRONTEND_URL")
    allowed_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="ALLOWED_ORIGINS",
    )

    # External metadata providers (separate from internal AI inference)
    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )
    huggingface_token: str | None = Field(default=None, alias="HUGGINGFACE_TOKEN")
    huggingface_base_url: str = Field(
        default="https://huggingface.co",
        alias="HUGGINGFACE_BASE_URL",
    )

    # Caching, timeouts, retries & abuse protection
    model_cache_ttl_seconds: int = Field(default=86400, ge=60, alias="MODEL_CACHE_TTL_SECONDS")
    model_cache_ttl_hours: int | None = Field(default=None, alias="MODEL_CACHE_TTL_HOURS")
    external_api_timeout_seconds: float = Field(default=20.0, gt=0.5, le=120.0, alias="EXTERNAL_API_TIMEOUT_SECONDS")
    external_api_max_retries: int = Field(default=2, ge=0, le=5, alias="EXTERNAL_API_MAX_RETRIES")
    rate_limit_per_minute: int = Field(default=120, ge=0, alias="RATE_LIMIT_PER_MINUTE")
    ai_rate_limit_per_minute: int = Field(default=30, ge=0, alias="AI_RATE_LIMIT_PER_MINUTE")

    @model_validator(mode="after")
    def _validate_environment(self) -> Settings:
        env = self.effective_env
        if env == "production":
            if self.debug:
                raise ValueError("DEBUG must be false when APP_ENV=production.")
            if "*" in self.cors_origins:
                raise ValueError("Wildcard '*' in ALLOWED_ORIGINS is forbidden in production.")
            db_norm = self.runtime_database_url
            if db_norm.startswith("sqlite"):
                raise ValueError("SQLite DATABASE_URL is not permitted in production; use Neon PostgreSQL.")
            if not (db_norm.startswith("postgresql+psycopg://") or db_norm.startswith("postgresql://")):
                raise ValueError("DATABASE_URL must be a valid PostgreSQL connection string in production.")
        return self

    @property
    def effective_env(self) -> str:
        # Backward compatibility with legacy ENVIRONMENT variable
        val = (self.environment or self.app_env or "development").strip().lower()
        return val

    @property
    def is_production(self) -> bool:
        return self.effective_env == "production"

    @property
    def cache_ttl_seconds(self) -> int:
        if self.model_cache_ttl_hours is not None and self.model_cache_ttl_hours > 0:
            # Prefer explicit MODEL_CACHE_TTL_HOURS only when MODEL_CACHE_TTL_SECONDS wasn't overridden
            if "model_cache_ttl_seconds" not in self.model_fields_set:
                return int(self.model_cache_ttl_hours) * 3600
        return int(self.model_cache_ttl_seconds)

    @property
    def runtime_database_url(self) -> str:
        url = normalize_psycopg_url(self.database_url)
        if url.startswith("postgresql+psycopg://"):
            url = ensure_ssl_for_remote_postgres(url)
        return url

    @property
    def migration_database_url(self) -> str:
        raw = self.direct_database_url or self.database_url_unpooled or self.database_url
        url = normalize_psycopg_url(raw)
        if url.startswith("postgresql+psycopg://"):
            url = ensure_ssl_for_remote_postgres(url)
        return url

    @property
    def openrouter_models_url(self) -> str:
        return self.openrouter_base_url.rstrip("/") + "/models"

    @property
    def hf_api_models_base(self) -> str:
        return self.huggingface_base_url.rstrip("/") + "/api/models"

    @property
    def cors_origins(self) -> list[str]:
        items: list[str] = []
        seen: set[str] = set()
        if self.frontend_url:
            cleaned = _normalize_origin(self.frontend_url)
            if cleaned and cleaned not in seen:
                items.append(cleaned)
                seen.add(cleaned)
        for raw in self.allowed_origins.split(","):
            cleaned = _normalize_origin(raw)
            if cleaned and cleaned not in seen:
                items.append(cleaned)
                seen.add(cleaned)
        return items

    @property
    def llm_enabled(self) -> bool:
        from app.core.ai_config import get_ai_settings

        return get_ai_settings().is_configured


def validate_startup_config() -> list[str]:
    """Validate runtime configuration safely without logging secret values."""
    settings = get_settings()
    from app.core.ai_config import get_ai_settings

    ai = get_ai_settings()
    warnings: list[str] = []

    if settings.is_production:
        host = (urlparse(settings.runtime_database_url).hostname or "").lower()
        if host in ("localhost", "127.0.0.1", ""):
            warnings.append("DATABASE_URL points to localhost in production.")
        if not settings.cors_origins:
            warnings.append("No ALLOWED_ORIGINS or FRONTEND_URL configured in production.")

    if ai.ai_enabled and not ai.is_configured:
        msg = "AI_ENABLED=true but AI_API_KEY, AI_BASE_URL, or AI_MODEL is missing; falling back to deterministic engine."
        if not ai.ai_fallback_enabled:
            raise ValueError(msg.replace("; falling back to deterministic engine.", "."))
        warnings.append(msg)

    for w in warnings:
        logger.warning(w)
    return warnings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
