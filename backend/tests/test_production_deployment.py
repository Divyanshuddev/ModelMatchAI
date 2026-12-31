"""Production deployment, configuration, CORS, AI provider fallback, and health tests.

Zero paid API calls are made — all external HTTP calls are mocked cleanly.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.ai_config import AISettings
from app.core.config import Settings, ensure_ssl_for_remote_postgres, normalize_psycopg_url
from app.main import app
from app.services import ai_provider, requirement_agent, resolver


def test_neon_database_url_normalization_and_ssl() -> None:
    assert normalize_psycopg_url("postgres://u:p@host/db").startswith("postgresql+psycopg://")
    assert normalize_psycopg_url("postgresql://u:p@host/db").startswith("postgresql+psycopg://")
    neon = ensure_ssl_for_remote_postgres(
        "postgresql+psycopg://u:p@ep-cool-pooler.us-east-1.aws.neon.tech/neondb"
    )
    assert "sslmode=require" in neon
    local = ensure_ssl_for_remote_postgres("postgresql+psycopg://postgres:postgres@localhost:5432/db")
    assert "sslmode=" not in local


def test_production_config_validation_rejects_unsafe_settings() -> None:
    with pytest.raises(ValueError, match="Wildcard"):
        Settings(
            APP_ENV="production",
            DEBUG=False,
            ALLOWED_ORIGINS="*",
            DATABASE_URL="postgresql+psycopg://u:p@host.neon.tech/db?sslmode=require",
            _env_file=None,
        )
    with pytest.raises(ValueError, match="DEBUG"):
        Settings(
            APP_ENV="production",
            DEBUG=True,
            ALLOWED_ORIGINS="https://modelmatchai.vercel.app",
            DATABASE_URL="postgresql+psycopg://u:p@host.neon.tech/db?sslmode=require",
            _env_file=None,
        )
    with pytest.raises(ValueError, match="SQLite"):
        Settings(
            APP_ENV="production",
            DEBUG=False,
            ALLOWED_ORIGINS="https://modelmatchai.vercel.app",
            DATABASE_URL="sqlite:///./local.db",
            _env_file=None,
        )

    s = Settings(
        APP_ENV="production",
        DEBUG=False,
        FRONTEND_URL="https://modelmatchai.vercel.app/",
        ALLOWED_ORIGINS="https://modelmatchai.vercel.app/, https://custom.example.com/",
        DATABASE_URL="postgresql://u:p@ep-x-pooler.neon.tech/db",
        _env_file=None,
    )
    assert s.cors_origins == ["https://modelmatchai.vercel.app", "https://custom.example.com"]
    assert "sslmode=require" in s.runtime_database_url
    assert s.cache_ttl_seconds == 86400


def test_health_endpoint_healthy_and_db_failure_no_secret_leak(monkeypatch) -> None:
    client = TestClient(app)

    # Healthy path
    r_ok = client.get("/api/v1/health")
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["status"] == "healthy"
    assert "environment" in body
    assert body["database_connected"] is True
    assert "password" not in str(body).lower()
    assert "postgresql" not in str(body).lower()

    # Simulated database outage -> 503 degraded without exposing secrets/errors
    monkeypatch.setattr("app.api.routes.check_db_health", lambda: (False, "OperationalError"))
    r_down = client.get("/api/v1/health")
    assert r_down.status_code == 503
    down_body = r_down.json()
    assert down_body["status"] == "degraded"
    assert down_body["database_connected"] is False
    assert "postgresql" not in str(down_body).lower()
    assert "OperationalError" not in str(down_body)


def test_cors_preflight_allows_configured_origin_and_blocks_unknown() -> None:
    client = TestClient(app)
    r_allowed = client.options(
        "/api/v1/models/compare",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert r_allowed.status_code == 200
    assert r_allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"

    r_blocked = client.options(
        "/api/v1/models/compare",
        headers={
            "Origin": "https://evil.example.org",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in r_blocked.headers


def test_ai_disabled_and_missing_credentials_fallback() -> None:
    cfg_off = AISettings(AI_ENABLED=False, AI_API_KEY="sk-test", AI_MODEL="openai/gpt-4o-mini", _env_file=None)
    assert cfg_off.is_configured is False
    assert requirement_agent.extract_structured_requirements_with_ai("coding model", settings=cfg_off) is None

    cfg_missing = AISettings(AI_ENABLED=True, AI_API_KEY="", AI_MODEL="openai/gpt-4o-mini", _env_file=None)
    assert cfg_missing.is_configured is False
    assert requirement_agent.extract_structured_requirements_with_ai("coding model", settings=cfg_missing) is None


def test_ai_mocked_success_prompt_loading_and_fallback_scenarios(monkeypatch) -> None:
    cfg = AISettings(
        AI_ENABLED=True,
        AI_PROVIDER="openrouter",
        AI_BASE_URL="https://openrouter.ai/api/v1",
        AI_API_KEY="sk-mock-only",
        AI_MODEL="openai/gpt-4o-mini",
        AI_MAX_RETRIES=1,
        AI_FALLBACK_ENABLED=True,
        _env_file=None,
    )
    assert cfg.is_configured is True
    assert cfg.requirement_prompt_path.exists()
    assert cfg.explainer_prompt_path.exists()

    # 1. Valid mocked JSON response
    class _FakeResp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        resp_factory = None

        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url: str, headers: dict, json: dict):
            return self.resp_factory(url, headers, json)

    monkeypatch.setattr(ai_provider.httpx, "Client", _FakeClient)

    _FakeClient.resp_factory = staticmethod(
        lambda _u, _h, _j: _FakeResp(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"requirements":[{"field":"context_window","operator":">=","value":2000000,"unit":"tokens","priority":"mandatory","category":"technical","original_text":"2M tokens","confidence":0.95}],"all_mandatory":true,"conflicts":[]}'
                        }
                    }
                ]
            },
        )
    )
    ok = requirement_agent.extract_structured_requirements_with_ai("minimum 2M tokens", settings=cfg)
    assert ok is not None
    assert ok.all_mandatory is True
    assert ok.requirements[0].field == "context_window"
    assert ok.requirements[0].value == 2_000_000

    # 2. Invalid credentials (HTTP 401) -> safe None fallback
    _FakeClient.resp_factory = staticmethod(lambda _u, _h, _j: _FakeResp(401, {"error": "invalid key"}))
    assert requirement_agent.extract_structured_requirements_with_ai("coding", settings=cfg) is None

    # 3. Malformed JSON -> Pydantic rejects and falls back safely to None
    _FakeClient.resp_factory = staticmethod(
        lambda _u, _h, _j: _FakeResp(200, {"choices": [{"message": {"content": "{not valid json"}}]})
    )
    assert requirement_agent.extract_structured_requirements_with_ai("coding", settings=cfg) is None

    # 4. Timeout -> safe None fallback when AI_FALLBACK_ENABLED=true
    def _timeout(_u, _h, _j):
        raise httpx.TimeoutException("timed out")

    _FakeClient.resp_factory = staticmethod(_timeout)
    assert requirement_agent.extract_structured_requirements_with_ai("coding", settings=cfg) is None

    # 5. Timeout with AI_FALLBACK_ENABLED=false -> raises sanitized AIProviderError (no API key leaked)
    cfg_strict = cfg.model_copy(update={"ai_fallback_enabled": False, "ai_max_retries": 0})
    with pytest.raises(ai_provider.AIProviderError) as exc_info:
        requirement_agent.extract_structured_requirements_with_ai("coding", settings=cfg_strict)
    assert "sk-mock-only" not in str(exc_info.value)


def test_external_provider_timeout_fails_gracefully(monkeypatch) -> None:
    resolver._or_cache = None

    class _TimeoutClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, _url: str):
            raise httpx.TimeoutException("external timeout")

    monkeypatch.setattr(resolver.httpx, "Client", _TimeoutClient)
    assert resolver._fetch_openrouter_catalog() == []
    assert resolver._fetch_hf_model("openai/gpt-4") is None
