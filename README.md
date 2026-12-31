# ModelMatch AI

> Find the best AI model for your work.

Minimal, evidence-based AI model comparison platform inspired by NanoReview. Describe your requirements in plain English, paste any 2 to 10 AI model names (no dropdowns, no drag-and-drop), and receive a transparent, dynamically weighted ranking backed by verified public data.

## Core Principles

- **Zero accounts or clutter:** No login, signup, subscriptions, payments, ads, or chatbots.
- **No fabricated data:** Unknown capabilities, pricing, measured speeds, and benchmark scores remain explicitly `Unknown` / `Unavailable` and never receive fake credit.
- **Dynamic personalized ranking:** The same models shift rank when your priorities change (coding vs. low cost vs. math reasoning vs. 8GB RAM offline execution).
- **Safe live identification:** Checks internal PostgreSQL cache first, then safely queries the public OpenRouter catalog and strict `owner/repo` Hugging Face model cards — never fetching arbitrary user-entered URLs.
- **Privacy by default:** Raw requirement text is not permanently stored on the server. Recent comparisons live only in browser `localStorage`, and share links omit your free-text prompt.

## Architecture

- `frontend/` — Next.js 15 App Router, React 19, TypeScript (strict), Tailwind CSS v4, Recharts, Lucide React (`pnpm`).
- `backend/` — FastAPI, Pydantic v2, SQLAlchemy 2.x, Alembic, PostgreSQL (`psycopg` v3), HTTPX, RapidFuzz, Pytest (`uv`).
- `data/` — Verified initial seed catalog (`data/models_seed.json`).
- `docs/deployment.md` — Deployment guide for Vercel, Render, and Neon PostgreSQL.

## Local Setup (Ubuntu)

### 1. Environment variables

Copy `.env.example` to `.env` and fill in your PostgreSQL connection strings:

```bash
cp .env.example .env
```

Create `frontend/.env.local`:

```bash
echo "NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1" > frontend/.env.local
```

> Optional LLM extraction variables (`OPTIONAL_LLM_API_KEY`, `OPTIONAL_LLM_BASE_URL`, `OPTIONAL_LLM_MODEL`) are completely optional and disabled by default. Core functionality works deterministically without any paid API key.

### 2. Backend

```bash
cd backend
uv sync
uv run alembic upgrade head
uv run python scripts/seed.py
uv run uvicorn app.main:app --reload
```

API docs: `http://localhost:8000/docs`  
Health endpoint: `http://localhost:8000/api/v1/health`

To refresh cached metadata from the public OpenRouter catalog (supports `--dry-run`):

```bash
uv run python scripts/refresh_models.py --dry-run
uv run python scripts/refresh_models.py
```

### 3. Frontend

```bash
cd frontend
pnpm install
pnpm dev
```

Open `http://localhost:3000`.

## Running Checks & Tests

```bash
# Backend lint + tests (12 real-world scenarios + API endpoints)
cd backend
uv run ruff check app scripts tests
uv run pytest -v

# Frontend typecheck + production build
cd ../frontend
pnpm exec tsc --noEmit
pnpm build
```

## API Endpoints

- `GET  /api/v1/health`
- `POST /api/v1/requirements/analyze`
- `POST /api/v1/models/identify`
- `POST /api/v1/models/resolve`
- `POST /api/v1/models/compare`
- `POST /api/v1/models/recommend`
- `GET  /api/v1/models/{slug}`
- `GET  /api/v1/models/{slug}/benchmarks`
- `GET  /api/v1/models/{slug}/sources`

See [docs/deployment.md](./docs/deployment.md) for Vercel, Render, and Neon deployment steps.
