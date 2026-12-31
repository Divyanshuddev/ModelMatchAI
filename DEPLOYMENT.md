# ModelMatch AI — Production Deployment Guide

Deploy ModelMatch AI without Docker across **GitHub**, **Neon PostgreSQL**, **Render** (FastAPI backend), and **Vercel** (Next.js frontend).

No authentication, no payment systems, and no paid AI key is required.

---

## PART A — GitHub

1. Initialize and verify ignored secrets before committing:
   ```bash
   git status --short
   ```
   Confirm that `.env`, `.env.local`, `backend/.env`, `frontend/.env.local`, `.venv/`, `node_modules/`, and `.next/` are **not** staged. Only template files (`.env.example`, `backend/.env.example`, `frontend/.env.example`, `frontend/.env.local.example`) should be committed.
2. Double-check no credentials exist in tracked files:
   ```bash
   git grep -E "sk-or-|npg_|postgres://[^P]|hf_[A-Za-z0-9]{10}" || echo "Clean"
   ```
3. Commit and push to your private or public GitHub repository (`main` branch).

---

## PART B — Neon PostgreSQL

1. Create a project in [Neon](https://console.neon.tech) (PostgreSQL 17 recommended).
2. Copy **both** connection strings from the Neon Connect panel:
   - **Pooled connection string** (hostname contains `-pooler`) → use for `DATABASE_URL`.
     The backend automatically normalizes `postgres://`/`postgresql://` to `postgresql+psycopg://`, adds `sslmode=require` on remote hosts, and sets `prepare_threshold=None` for PgBouncer compatibility.
   - **Direct (unpooled) connection string** → use for `DIRECT_DATABASE_URL` (used by Alembic migrations).
3. Run Alembic migrations and the idempotent seed script locally against your Neon database (since Render Free Web Services do not provide a pre-deploy shell job):
   ```bash
   cd backend
   uv sync --frozen
   DATABASE_URL="<POOLED_URL>" DIRECT_DATABASE_URL="<DIRECT_URL>" uv run alembic upgrade head
   DATABASE_URL="<POOLED_URL>" DIRECT_DATABASE_URL="<DIRECT_URL>" uv run python scripts/seed.py
   ```
   - `alembic upgrade head` is non-destructive and never wipes existing rows.
   - `scripts/seed.py` is idempotent and safe to re-run.
   - On Render, you can also open the Service Shell (paid plans) or run migrations from your laptop/CI with `DIRECT_DATABASE_URL` set.
4. Test database connectivity:
   ```bash
   cd backend
   DATABASE_URL="<POOLED_URL>" uv run python -c "from app.database.session import check_db_health; print(check_db_health())"
   ```
   Expected output: `(True, None)`.

---

## PART C — Render (Backend Web Service)

You can deploy either via the included Blueprint (`render.yaml` at repo root) or manually:

### Manual settings
- **Service Type:** Web Service
- **Root Directory:** `backend`
- **Runtime:** Python (`3.12.9` via `backend/.python-version` and `render.yaml`)
- **Plan:** Free (no extra Render PostgreSQL database is provisioned — Neon is used)
- **Build Command:** `uv sync --frozen --no-dev`
- **Start Command:** `uv run --no-sync uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/api/v1/health`
- **Auto-Deploy:** Enabled on push

### Verify deployed API
```bash
curl -sS https://modelmatchai-api.onrender.com/api/v1/health
```
Expected response (HTTP `200`):
```json
{
  "status": "healthy",
  "environment": "production",
  "version": "1.0.0",
  "database_connected": true,
  "models_count": 10,
  "ai_enabled": false,
  "llm_extraction_enabled": false
}
```
If the database is unreachable, the endpoint returns HTTP `503` with `"status": "degraded"` and never exposes connection strings or exception details.

### Optional Scheduled Metadata Refresh
Run `cd backend && uv run --no-sync python scripts/refresh_models.py` from a Render Cron Job or GitHub Actions schedule to keep cached OpenRouter metadata fresh.

---

## PART D — Vercel (Frontend)

1. Import your GitHub repository in [Vercel](https://vercel.com/new).
2. Configure:
   - **Root Directory:** `frontend`
   - **Framework Preset:** `Next.js`
   - **Package Manager:** `pnpm` (detected from `frontend/pnpm-lock.yaml`)
   - **Install Command:** `pnpm install --frozen-lockfile`
   - **Build Command:** `pnpm build`
   - **Output Directory:** Default (`.next`)
3. Add **Vercel environment variables** (never put secrets in `NEXT_PUBLIC_*`):
   - `NEXT_PUBLIC_API_URL` = `https://<your-render-service>.onrender.com` *(with or without `/api/v1`; duplicate prefixes are stripped automatically, and production builds refuse to fall back to `localhost`)*
   - `NEXT_PUBLIC_SITE_URL` = `https://<your-vercel-app>.vercel.app`
4. Deploy.

---

## PART E — Internal AI Agent Configuration (Optional)

ModelMatch AI strictly separates:
1. **Internal AI analysis model** — optional assistant that extracts structured user preferences and writes plain-text explanations (`backend/app/core/ai_config.py`).
2. **User-entered comparison models** — the models visitors compare.

The internal AI model can **never** invent benchmarks/specs/pricing, override mandatory eligibility checks, compute final scores, or favor itself. When `AI_ENABLED=false` or the provider fails/times out/returns invalid JSON, the deterministic engine handles everything automatically.

| Task | Exact Location |
|---|---|
| AI settings class | `backend/app/core/ai_config.py` |
| OpenAI-compatible HTTP client | `backend/app/services/ai_provider.py` |
| Requirement extraction & explainer agent | `backend/app/services/requirement_agent.py` |
| Extraction system prompt | `backend/app/prompts/requirement_extractor.txt` |
| Explanation system prompt | `backend/app/prompts/comparison_explainer.txt` |
| Where to put `AI_API_KEY` | Render Dashboard → Environment Variables (or local `backend/.env`) |
| Where to change model/provider | `AI_PROVIDER`, `AI_BASE_URL`, `AI_MODEL` in Render / `backend/.env` (no code changes needed) |

### Setup with OpenRouter
1. Create a key at [OpenRouter Keys](https://openrouter.ai/keys).
2. Copy an available model ID (e.g., `openai/gpt-4o-mini` or `google/gemini-2.0-flash-001`).
3. Set in Render Environment Variables:
   - `AI_ENABLED=true`
   - `AI_PROVIDER=openrouter`
   - `AI_BASE_URL=https://openrouter.ai/api/v1`
   - `AI_MODEL=<chosen-model-id>`
   - `AI_API_KEY=<your-openrouter-key>`
   - `AI_FALLBACK_ENABLED=true`
4. Redeploy Render, then check `/api/v1/health`: `"ai_enabled": true`.
5. To verify fallback, temporarily test with an invalid key (or `AI_ENABLED=false`) — comparisons still succeed deterministically.

---

## PART F — Final Integration & CORS

1. Set on Render:
   - `FRONTEND_URL=https://modelmatchai.vercel.app`
   - `ALLOWED_ORIGINS=https://modelmatchai.vercel.app`
   *(No trailing slashes; wildcard `*` is rejected at startup when `APP_ENV=production`.)*
2. **Adding a custom domain:** add it comma-separated to `ALLOWED_ORIGINS` (e.g. `https://modelmatchai.vercel.app,https://www.yourdomain.com`) and update `NEXT_PUBLIC_SITE_URL` on Vercel. Redeploy both services.
3. **Authorizing Vercel preview deployments:** add specific preview origin URLs to `ALLOWED_ORIGINS` only while testing (avoid wildcards). Note: CORS protects browsers only; backend rate limiting (`RATE_LIMIT_PER_MINUTE`, `AI_RATE_LIMIT_PER_MINUTE`) protects against abuse.
4. End-to-end verification:
   - Open the Vercel site on desktop and mobile.
   - Run a comparison with 2+ models (expect initial Render free-tier cold start up to ~30–60s; the frontend shows loading progress and retries transient `502`/`503`/`504` responses once).
   - Check browser DevTools → Network & Console for zero CORS/mixed-content errors.
   - Re-run the same model pair to confirm PostgreSQL caching works.

---

## Environment Variable Reference

### 1. Vercel Environment Variables (Frontend)
| Variable | Purpose | Example | Required | Secret/Public | Default | Obtain From | Configure In | Redeploy? |
|---|---|---|---|---|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | Backend base URL (no localhost fallback in prod) | `https://modelmatchai-api.onrender.com` | Required | Public | None in prod (`http://localhost:8000` in dev) | Render service URL | Vercel | Yes |
| `NEXT_PUBLIC_SITE_URL` | Canonical frontend URL | `https://modelmatchai.vercel.app` | Recommended | Public | None | Vercel domain | Vercel | Yes |

### 2. Render Environment Variables (Core Backend)
| Variable | Purpose | Example | Required | Secret/Public | Default | Obtain From | Configure In | Redeploy? |
|---|---|---|---|---|---|---|---|---|
| `APP_NAME` | API display name | `ModelMatchAI` | Optional | Public | `ModelMatchAI` | Choose | Render / `.env` | Yes |
| `APP_ENV` | Runtime mode (`development` / `production`) | `production` | Required | Public | `development` | Choose | Render / `.env` | Yes |
| `DEBUG` | Must be `false` in production | `false` | Required | Public | `false` | Choose | Render / `.env` | Yes |
| `LOG_LEVEL` | Structured log verbosity | `INFO` | Optional | Public | `INFO` | Choose | Render / `.env` | Yes |
| `FRONTEND_URL` | Primary allowed frontend origin | `https://modelmatchai.vercel.app` | Required | Public | None | Vercel | Render / `.env` | Yes |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins (no `*` in prod) | `https://modelmatchai.vercel.app` | Required | Public | `http://localhost:3000,http://127.0.0.1:3000` | Vercel / custom domain | Render / `.env` | Yes |
| `RATE_LIMIT_PER_MINUTE` | Per-IP API req/min limit (`0` disables) | `120` | Optional | Public | `120` | Choose | Render / `.env` | Yes |
| `AI_RATE_LIMIT_PER_MINUTE` | Stricter per-IP cap when AI is enabled | `30` | Optional | Public | `30` | Choose | Render / `.env` | Yes |

### 3. Database Configuration Variables (Neon PostgreSQL)
| Variable | Purpose | Example | Required | Secret/Public | Default | Obtain From | Configure In | Redeploy? |
|---|---|---|---|---|---|---|---|---|
| `DATABASE_URL` | Pooled Neon runtime connection URL | `postgresql+psycopg://user:pass@host-pooler.../db?sslmode=require` | Required | Secret | Local Postgres | Neon Connect (Pooled) | Render / `.env` | Yes |
| `DIRECT_DATABASE_URL` | Direct Neon URL for Alembic migrations | `postgresql+psycopg://user:pass@host.../db?sslmode=require` | Recommended | Secret | Falls back to `DATABASE_URL` | Neon Connect (Direct) | Render / local migration env | Yes |

### 4. AI Agent Configuration Variables (Internal Analysis Model)
| Variable | Purpose | Example | Required | Secret/Public | Default | Obtain From | Configure In | Redeploy? |
|---|---|---|---|---|---|---|---|---|
| `AI_ENABLED` | Toggle internal AI extraction/explanation | `false` | Optional | Public | `false` | Choose | Render / `.env` | Yes |
| `AI_PROVIDER` | Label (`openrouter`, `openai`, `custom`) | `openrouter` | Optional | Public | `openrouter` | Choose | Render / `.env` | Yes |
| `AI_BASE_URL` | OpenAI-compatible API base URL | `https://openrouter.ai/api/v1` | Optional | Public | `https://openrouter.ai/api/v1` | Provider docs | Render / `.env` | Yes |
| `AI_API_KEY` | Private key for internal AI model | `sk-or-v1-...` | If `AI_ENABLED=true` | Secret | Empty | OpenRouter / provider | Render / `.env` | Yes |
| `AI_MODEL` | Model identifier for internal analysis | `openai/gpt-4o-mini` | If `AI_ENABLED=true` | Public | Empty | Provider model list | Render / `.env` | Yes |
| `AI_TEMPERATURE` | Sampling temperature (`0.0–2.0`) | `0.1` | Optional | Public | `0.1` | Choose | Render / `.env` | Yes |
| `AI_MAX_TOKENS` | Max completion tokens | `2048` | Optional | Public | `2048` | Choose | Render / `.env` | Yes |
| `AI_TIMEOUT_SECONDS` | HTTP timeout for AI calls | `30` | Optional | Public | `30` | Choose | Render / `.env` | Yes |
| `AI_MAX_RETRIES` | Transient error retry count | `2` | Optional | Public | `2` | Choose | Render / `.env` | Yes |
| `AI_FALLBACK_ENABLED` | Fall back deterministically on failure | `true` | Optional | Public | `true` | Choose | Render / `.env` | Yes |

### 5. External Data Provider Variables (Metadata Retrieval Only)
| Variable | Purpose | Example | Required | Secret/Public | Default | Obtain From | Configure In | Redeploy? |
|---|---|---|---|---|---|---|---|---|
| `OPENROUTER_API_KEY` | Optional key for OpenRouter catalog requests | `sk-or-v1-...` | Optional | Secret | Empty (public endpoint works) | OpenRouter | Render / `.env` | Yes |
| `OPENROUTER_BASE_URL` | OpenRouter API base URL | `https://openrouter.ai/api/v1` | Optional | Public | `https://openrouter.ai/api/v1` | OpenRouter | Render / `.env` | Yes |
| `HUGGINGFACE_TOKEN` | Optional HF token for higher rate limits | `hf_...` | Optional | Secret | Empty (public cards work) | Hugging Face settings | Render / `.env` | Yes |
| `HUGGINGFACE_BASE_URL` | Hugging Face base URL | `https://huggingface.co` | Optional | Public | `https://huggingface.co` | Hugging Face | Render / `.env` | Yes |
| `MODEL_CACHE_TTL_SECONDS` | PostgreSQL model metadata TTL | `86400` | Optional | Public | `86400` | Choose | Render / `.env` | Yes |
| `EXTERNAL_API_TIMEOUT_SECONDS` | Timeout for catalog/card HTTP requests | `20` | Optional | Public | `20` | Choose | Render / `.env` | Yes |
| `EXTERNAL_API_MAX_RETRIES` | Retries for transient 429/5xx metadata fetches | `2` | Optional | Public | `2` | Choose | Render / `.env` | Yes |

*(Note: `GITHUB_TOKEN` is intentionally omitted because ModelMatch AI does not query authenticated GitHub API endpoints at runtime.)*

### 6. Local Development Commands
```bash
# Backend
cd backend
cp .env.example .env          # fill DATABASE_URL / DIRECT_DATABASE_URL
uv sync --frozen
uv run alembic upgrade head
uv run python scripts/seed.py
uv run uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend
cp .env.local.example .env.local
pnpm install --frozen-lockfile
pnpm dev
```
