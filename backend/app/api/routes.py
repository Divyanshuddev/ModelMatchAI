from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.session import check_db_health, get_db
from app.models import Model
from app.schemas.api import (
    CompareRequest,
    CompareResponse,
    HealthResponse,
    ModelOut,
    ModelsIdentifyRequest,
    RequirementAnalysisOut,
    RequirementsAnalyzeRequest,
    ResolvedModelOut,
)
from app.services.ranker import build_comparison_response
from app.services.requirements import analyze_requirements
from app.services.resolver import (
    dedupe_model_inputs,
    get_model_by_slug,
    resolve_models_batch,
    serialize_model,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(response: Response, db: Session = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    ok, _ = check_db_health()
    cnt = db.scalar(select(func.count(Model.id))) if ok else 0
    if not ok:
        response.status_code = 503
    return HealthResponse(
        status="healthy" if ok else "degraded",
        environment=settings.effective_env,
        version=settings.app_version,
        database_connected=ok,
        models_count=cnt or 0,
        ai_enabled=settings.llm_enabled,
        llm_extraction_enabled=settings.llm_enabled,
    )


@router.post("/requirements/analyze", response_model=RequirementAnalysisOut, tags=["Analysis"])
def post_requirements_analyze(payload: RequirementsAnalyzeRequest) -> RequirementAnalysisOut:
    return analyze_requirements(payload.text)


@router.post("/models/identify", response_model=list[ResolvedModelOut], tags=["Models"])
def post_models_identify(payload: ModelsIdentifyRequest, db: Session = Depends(get_db)) -> list[ResolvedModelOut]:
    kept, _ = dedupe_model_inputs(payload.models)
    return resolve_models_batch(db, kept, allow_live_lookup=payload.allow_live_lookup)


@router.post("/models/resolve", response_model=list[ResolvedModelOut], tags=["Models"])
def post_models_resolve(payload: ModelsIdentifyRequest, db: Session = Depends(get_db)) -> list[ResolvedModelOut]:
    kept, _ = dedupe_model_inputs(payload.models)
    return resolve_models_batch(db, kept, allow_live_lookup=payload.allow_live_lookup)


@router.post("/models/compare", response_model=CompareResponse, tags=["Comparison"])
def post_models_compare(payload: CompareRequest, db: Session = Depends(get_db)) -> CompareResponse:
    kept, dupes = dedupe_model_inputs(payload.models)
    if len(kept) < 2:
        raise HTTPException(status_code=400, detail="Please enter at least 2 distinct AI model names to compare.")
    req = analyze_requirements(payload.requirements or "General purpose comparison", override_tags=payload.editable_tags)
    resolved = resolve_models_batch(db, kept, allow_live_lookup=payload.allow_live_lookup)
    return build_comparison_response(req, resolved, dupes)


@router.post("/models/recommend", response_model=CompareResponse, tags=["Comparison"])
def post_models_recommend(payload: CompareRequest, db: Session = Depends(get_db)) -> CompareResponse:
    return post_models_compare(payload, db)


@router.get("/models/{slug}", response_model=ModelOut, tags=["Models"])
def get_model(slug: str, db: Session = Depends(get_db)) -> ModelOut:
    m = get_model_by_slug(db, slug)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model '{slug}' not found.")
    return serialize_model(m)


@router.get("/models/{slug}/benchmarks", tags=["Models"])
def get_model_benchmarks(slug: str, db: Session = Depends(get_db)) -> list[dict]:
    m = get_model_by_slug(db, slug)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model '{slug}' not found.")
    return serialize_model(m).benchmarks


@router.get("/models/{slug}/sources", tags=["Models"])
def get_model_sources(slug: str, db: Session = Depends(get_db)) -> list[dict]:
    m = get_model_by_slug(db, slug)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model '{slug}' not found.")
    return serialize_model(m).sources
