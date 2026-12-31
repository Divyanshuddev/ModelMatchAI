from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.core.config import get_settings, validate_startup_config
from app.database.session import engine

settings = get_settings()


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        return json.dumps(payload, ensure_ascii=False)


def _configure_logging() -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        root.addHandler(handler)
    elif settings.is_production:
        for h in root.handlers:
            h.setFormatter(_JsonFormatter())


_configure_logging()
logger = logging.getLogger("modelmatch.app")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    validate_startup_config()
    logger.info(
        "ModelMatchAI API starting (env=%s, ai_configured=%s, cors_origins_count=%d)",
        settings.effective_env,
        settings.llm_enabled,
        len(settings.cors_origins),
    )
    yield
    engine.dispose()
    logger.info("ModelMatchAI API shut down cleanly.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Minimal, evidence-based AI model comparison and personalized ranking API. No auth, no fabricated scores.",
    docs_url="/docs" if not settings.is_production else "/docs",
    redoc_url="/redoc" if not settings.is_production else None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization"],
    max_age=600,
)

# Per-IP sliding-window rate limiter (tighter cap for AI-backed analysis routes)
_rl_lock = threading.Lock()
_rl_buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    # Behind Render proxy, prefer first X-Forwarded-For hop when present
    xff = request.headers.get("x-forwarded-for")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith(settings.api_prefix) and not path.endswith("/health"):
        ip = _client_ip(request)
        if ip != "testclient":
            is_ai_route = settings.llm_enabled and (
                path.endswith("/requirements/analyze")
                or path.endswith("/models/compare")
                or path.endswith("/models/recommend")
            )
            limit = settings.ai_rate_limit_per_minute if is_ai_route else settings.rate_limit_per_minute
            if limit > 0:
                bucket_key = (ip, "ai" if is_ai_route else "api")
                now = time.monotonic()
                cutoff = now - 60.0
                with _rl_lock:
                    q = _rl_buckets[bucket_key]
                    while q and q[0] < cutoff:
                        q.popleft()
                    if len(q) >= limit:
                        return JSONResponse(
                            status_code=429,
                            content={"detail": "Rate limit exceeded. Please retry shortly."},
                            headers={"Retry-After": "60"},
                        )
                    q.append(now)
    return await call_next(request)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    # Never leak credentials, SQL, or stack traces to API callers
    logger.error("Unhandled exception (%s)", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred while processing the request."},
    )


app.include_router(api_router, prefix=settings.api_prefix)


@app.get("/")
def root() -> dict[str, str]:
    return {"name": settings.app_name, "health": f"{settings.api_prefix}/health", "docs": "/docs"}
