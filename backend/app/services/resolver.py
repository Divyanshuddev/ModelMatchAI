"""Automatic AI model identifier with safe concurrent live lookup & PostgreSQL caching."""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from rapidfuzz import fuzz
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import get_settings
from app.models import (
    Benchmark,
    BenchmarkResult,
    Model,
    ModelAlias,
    ModelCapability,
    ModelPricing,
    ModelProviderLink,
    ModelSource,
    Provider,
    VerificationHistory,
)
from app.schemas.api import ModelCandidateOut, ModelOut, ResolvedModelOut

HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}/[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
PARAM_SIZE_RE = re.compile(r"(?:^|[:\-_\s])(\d+(?:\.\d+)?)\s*([bm])(?:$|[:\-_\s])", re.IGNORECASE)
ACTIVE_PARAM_RE = re.compile(r"(?:^|[:\-_\s])A(\d+(?:\.\d+)?)\s*B(?:$|[:\-_\s])", re.IGNORECASE)
OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
HF_API_BASE = "https://huggingface.co/api/models"
METADATA_SCHEMA_VERSION = 3

DESIGN_ARENA_CODING_CATS = {
    "codecategories",
    "website",
    "gamedev",
    "uicomponent",
    "dataviz",
    "3d",
}

DESIGN_ARENA_AGENTIC_CATS = {
    "fullstack",
    "webapps",
    "mobileapps",
    "androidnative",
    "codetovideo",
    "spreadsheet",
}

DESIGN_ARENA_LABELS = {
    "codecategories": "Code Categories",
    "website": "Website",
    "fullstack": "Fullstack",
    "webapps": "Web Apps",
    "mobileapps": "Mobile Apps",
    "androidnative": "Android Native",
    "gamedev": "Game Dev",
    "uicomponent": "UI Components",
    "dataviz": "Data Viz",
    "3d": "3D",
    "codetovideo": "Code to Video",
    "pdf": "PDF",
    "python-pptxslides": "Python PPTX Slides",
    "spreadsheet": "Spreadsheet",
    "svg": "SVG",
    "asciiart": "ASCII Art",
}

AA_INDEX_MAP: dict[str, tuple[str, str]] = {
    "intelligence_index": ("Artificial Analysis Intelligence Index", "reasoning"),
    "coding_index": ("Artificial Analysis Coding Index", "coding"),
    "coding_agent_index": ("Artificial Analysis Coding Agent Index", "agentic"),
    "agentic_index": ("Artificial Analysis Agentic Index", "agentic"),
    "engineering_index": ("Artificial Analysis Engineering Index", "engineering"),
    "finance_and_accounting_index": ("Artificial Analysis Finance & Accounting Index", "domain"),
    "strategy_and_ops_index": ("Artificial Analysis Strategy & Ops Index", "domain"),
    "legal_index": ("Artificial Analysis Legal Index", "domain"),
    "healthcare_and_medical_index": ("Artificial Analysis Healthcare Index", "domain"),
    "economics_index": ("Artificial Analysis Economics Index", "domain"),
    "cyber_index": ("Artificial Analysis Cyber Index", "domain"),
    "openness_index": ("Artificial Analysis Openness Index", "openness"),
    "multilingual_index": ("Artificial Analysis Multilingual Index", "multilingual"),
    "decision_index": ("Artificial Analysis Decision Index", "reasoning"),
}

_or_lock = threading.Lock()
_or_cache: tuple[float, list[dict[str, Any]]] | None = None
_OR_TTL = 6 * 3600


def clean_model_name(raw: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f]+", " ", raw.strip())[:220].strip()


def norm_key(raw: str) -> str:
    s = clean_model_name(raw).lower().replace("_", "-").replace(" ", "-")
    return re.sub(r"-+", "-", s).strip("-")


def slugify(raw: str) -> str:
    s = norm_key(raw).replace("/", "-").replace(":", "-").replace(".", "-")
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9-]+", "-", s)).strip("-")[:150] or "model"


def is_url_like(raw: str) -> bool:
    low = raw.lower()
    return "://" in low or ".." in low or "?" in low or "#" in low or low.startswith("http")


def dedupe_model_inputs(raw_models: list[str]) -> tuple[list[str], list[str]]:
    seen: set[str] = set()
    kept: list[str] = []
    dupes: list[str] = []
    for raw in raw_models:
        cleaned = clean_model_name(raw)
        if not cleaned:
            continue
        k = norm_key(cleaned)
        if k in seen:
            dupes.append(cleaned)
        else:
            seen.add(k)
            kept.append(cleaned)
    return kept[:10], dupes


def _model_opts() -> list[Any]:
    return [
        selectinload(Model.aliases),
        selectinload(Model.capabilities),
        selectinload(Model.provider_links).selectinload(ModelProviderLink.provider),
        selectinload(Model.pricing_entries),
        selectinload(Model.benchmark_results).selectinload(BenchmarkResult.benchmark),
        selectinload(Model.sources),
    ]


def _needs_schema_refresh(m: Model, now: datetime) -> bool:
    if m.source_origin == "curated_seed":
        return False
    extra = m.extra or {}
    if int(extra.get("metadata_schema_version") or 0) < METADATA_SCHEMA_VERSION:
        return True
    if m.cache_expires_at is None or m.cache_expires_at <= now:
        return True
    return False


def _classify_pricing_type(m: Model, primary_price: ModelPricing | None) -> str:
    """Distinguish free hosted API, free open-weight, local execution, and paid inference accurately."""
    has_hosted = any(not pl.provider.is_local for pl in m.provider_links)
    has_local = any(pl.provider.is_local for pl in m.provider_links) or m.local_available == "supported"
    if primary_price is not None:
        in_p = primary_price.input_cost_per_m
        out_p = primary_price.output_cost_per_m
        if in_p == 0.0 and out_p == 0.0:
            if has_hosted and ":free" in m.canonical_id.lower():
                return "free_hosted_api"
            if has_hosted:
                return "free_hosted_api"
            if has_local:
                return "local_execution"
        if in_p is not None and out_p is not None and (in_p > 0.0 or out_p > 0.0):
            return "paid_inference"
    if m.open_weight == "supported" and not has_hosted:
        return "free_open_weight" if m.local_available != "supported" else "local_execution"
    return "unknown"


def _build_field_evidence(m: Model, primary_price: ModelPricing | None) -> dict[str, dict[str, Any]]:
    src_url = m.sources[0].source_url if m.sources else m.official_url
    src_name = m.sources[0].title if m.sources else m.source_origin
    checked = m.last_verified_at.isoformat() if m.last_verified_at else None
    ev: dict[str, dict[str, Any]] = {}
    def put(field: str, method: str, provider: str | None = None, url: str | None = None, name: str | None = None) -> None:
        ev[field] = {
            "source_url": url or src_url,
            "source_name": name or src_name,
            "verified_at": checked,
            "version": m.version or m.canonical_id,
            "provider": provider or m.source_origin,
            "verification_status": m.verification_status,
            "method": method,
        }
    if m.context_window is not None:
        put("context_window", "provider_catalog_spec")
    if m.max_output_tokens is not None:
        put("max_output_tokens", "provider_catalog_spec")
    if m.input_modalities:
        put("input_modalities", "provider_catalog_spec")
    if m.output_modalities:
        put("output_modalities", "provider_catalog_spec")
    if primary_price is not None:
        put("pricing", "provider_pricing_api", provider=primary_price.provider_label, url=primary_price.source_url or src_url)
    if m.license_name:
        hf_src = next((s.source_url for s in m.sources if "huggingface.co" in s.source_url), None)
        put("license_name", "model_card", url=hf_src or src_url, name="Hugging Face Model Card" if hf_src else src_name)
    if m.parameter_count_billions is not None:
        hf_src = next((s.source_url for s in m.sources if "huggingface.co" in s.source_url), None)
        put("parameter_count_billions", "safetensors_or_model_card", url=hf_src or src_url)
    if m.local_available != "unknown":
        put("local_available", "catalog_or_open_weight_inference")
    if m.estimated_ram_gb is not None:
        put("estimated_ram_gb", "estimated_4bit_quant_footprint")
    for cap in m.capabilities:
        if cap.status != "unknown":
            put(cap.capability_key, "provider_parameter_or_modality_flag")
    return ev


def serialize_model(m: Model) -> ModelOut:
    primary_price = m.pricing_entries[0] if m.pricing_entries else None
    extra = m.extra or {}
    now = datetime.now(UTC)
    is_stale = bool(m.cache_expires_at and m.cache_expires_at <= now)
    return ModelOut(
        slug=m.slug,
        name=m.name,
        canonical_id=m.canonical_id,
        developer=m.developer,
        family=m.family,
        release_date=m.release_date,
        version=m.version,
        license_name=m.license_name,
        open_weight=m.open_weight,
        parameter_count_billions=m.parameter_count_billions,
        parameter_count_label=m.parameter_count_label,
        architecture=m.architecture,
        tokenizer=extra.get("tokenizer"),
        knowledge_cutoff=extra.get("knowledge_cutoff"),
        hugging_face_id=extra.get("hugging_face_id"),
        reasoning_config=dict(extra.get("reasoning_config") or {}),
        context_window=m.context_window,
        max_output_tokens=m.max_output_tokens,
        input_modalities=list(m.input_modalities or []),
        output_modalities=list(m.output_modalities or []),
        local_available=m.local_available,
        quantization_options=list(m.quantization_options or []),
        estimated_ram_gb=m.estimated_ram_gb,
        estimated_vram_gb=m.estimated_vram_gb,
        cpu_compatible=m.cpu_compatible,
        gpu_required=m.gpu_required,
        inference_engines=list(m.inference_engines or []),
        measured_tokens_per_sec=m.measured_tokens_per_sec,
        capabilities={c.capability_key: c.status for c in m.capabilities},
        input_cost_per_m=primary_price.input_cost_per_m if primary_price else None,
        output_cost_per_m=primary_price.output_cost_per_m if primary_price else None,
        cached_input_cost_per_m=primary_price.cached_input_cost_per_m if primary_price else None,
        pricing_overrides=list(extra.get("pricing_overrides") or []),
        pricing_type=_classify_pricing_type(m, primary_price),
        field_evidence=_build_field_evidence(m, primary_price),
        stale_data=is_stale,
        free_tier=primary_price.free_tier if primary_price else False,
        providers=[
            {
                "slug": pl.provider.slug,
                "name": pl.provider.name,
                "provider_model_id": pl.provider_model_id,
                "supports_tool_calling": pl.supports_tool_calling,
                "supports_streaming": pl.supports_streaming,
                "is_local": pl.provider.is_local,
            }
            for pl in m.provider_links
        ],
        benchmarks=[
            {
                "name": br.benchmark.name,
                "slug": br.benchmark.slug,
                "category": br.benchmark.category,
                "score": br.score,
                "unit": br.unit,
                "source_type": br.source_type,
                "eval_notes": br.eval_notes,
                "test_date": br.test_date.isoformat() if br.test_date else None,
                "source_url": br.source_url,
            }
            for br in m.benchmark_results
        ],
        sources=[
            {
                "url": s.source_url,
                "type": s.source_type,
                "title": s.title,
                "last_checked_at": s.last_checked_at.isoformat() if s.last_checked_at else None,
            }
            for s in m.sources
        ],
        limitations=list(m.limitations or []),
        best_use_case=m.best_use_case,
        description=m.description,
        official_url=m.official_url,
        source_origin=m.source_origin,
        verification_status=m.verification_status,
        last_verified_at=m.last_verified_at,
    )


def get_model_by_slug(db: Session, slug: str) -> Model | None:
    return db.scalar(select(Model).where(Model.slug == slug).options(*_model_opts()))


def _fetch_openrouter_catalog() -> list[dict[str, Any]]:
    global _or_cache
    now = time.monotonic()
    with _or_lock:
        if _or_cache and now - _or_cache[0] < _OR_TTL:
            return _or_cache[1]
    settings = get_settings()
    url = settings.openrouter_models_url
    headers = {"User-Agent": "ModelMatchAI/1.0"}
    if settings.openrouter_api_key:
        headers["Authorization"] = f"Bearer {settings.openrouter_api_key}"
    attempts = max(1, settings.external_api_max_retries + 1)
    timeout = settings.external_api_timeout_seconds
    for attempt in range(attempts):
        try:
            with httpx.Client(timeout=timeout, headers=headers) as client:
                r = client.get(url)
                if r.status_code == 200:
                    data = r.json().get("data", [])
                    if isinstance(data, list):
                        with _or_lock:
                            _or_cache = (now, data)
                        return data
                if r.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                    time.sleep(min(2.0, 0.35 * (2**attempt)))
                    continue
                return []
        except Exception:
            if attempt < attempts - 1:
                time.sleep(min(2.0, 0.25 * (2**attempt)))
                continue
            return []
    return []


def _fetch_hf_model(repo_id: str) -> dict[str, Any] | None:
    if not HF_REPO_RE.match(repo_id):
        return None
    settings = get_settings()
    base = settings.hf_api_models_base
    headers = {"User-Agent": "ModelMatchAI/1.0"}
    if settings.huggingface_token:
        headers["Authorization"] = f"Bearer {settings.huggingface_token}"
    attempts = max(1, settings.external_api_max_retries + 1)
    timeout = settings.external_api_timeout_seconds
    for attempt in range(attempts):
        try:
            with httpx.Client(timeout=timeout, headers=headers) as client:
                r = client.get(f"{base}/{repo_id}")
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                return None
        except Exception:
            if attempt < attempts - 1:
                time.sleep(min(2.0, 0.2 * (2**attempt)))
                continue
            return None
    return None


def _format_override_notes(overrides: list[dict[str, Any]]) -> str | None:
    if not overrides:
        return None
    # Summarize unique discounted tiers transparently
    tiers: list[str] = []
    seen_rates: set[tuple[Any, Any, Any]] = set()
    for ov in overrides:
        try:
            in_p = round(float(ov["prompt"]) * 1_000_000, 4) if ov.get("prompt") is not None else None
            out_p = round(float(ov["completion"]) * 1_000_000, 4) if ov.get("completion") is not None else None
            cache_p = round(float(ov["input_cache_read"]) * 1_000_000, 4) if ov.get("input_cache_read") is not None else None
        except (ValueError, TypeError):
            continue
        key = (in_p, out_p, cache_p)
        if key in seen_rates:
            continue
        seen_rates.add(key)
        days = ov.get("utc_days") or []
        day_str = ", ".join(d[:3].title() for d in days) if days else "Scheduled UTC"
        window = ""
        if ov.get("utc_start") is not None and ov.get("utc_end") is not None:
            window = f" {ov['utc_start']}-{ov['utc_end']}"
        parts = []
        if in_p is not None:
            parts.append(f"${in_p:g} in")
        if out_p is not None:
            parts.append(f"${out_p:g} out")
        if cache_p is not None:
            parts.append(f"${cache_p:g} cached")
        tiers.append(f"{day_str}{window}: {' / '.join(parts)} per 1M")
    return "Pricing overrides — " + "; ".join(tiers[:3]) if tiers else None


def _extract_param_info(repo_or_name: str, hf_raw: dict[str, Any] | None) -> tuple[float | None, str | None]:
    param_b: float | None = None
    if hf_raw:
        safe = (hf_raw.get("safetensors") or {}).get("total")
        if isinstance(safe, (int, float)) and safe > 0:
            param_b = round(float(safe) / 1e9, 1)
    if param_b is None:
        pm = PARAM_SIZE_RE.search(repo_or_name)
        if pm:
            val = float(pm.group(1))
            param_b = val if pm.group(2).upper() == "B" else round(val / 1000.0, 4)
    active_m = ACTIVE_PARAM_RE.search(repo_or_name)
    if param_b is None:
        return None, None
    label = f"{param_b:g}B"
    if active_m:
        label = f"{param_b:g}B total (A{active_m.group(1)}B active)"
    return param_b, label


def _extract_architecture(description: str, arch_obj: dict[str, Any], hf_raw: dict[str, Any] | None) -> str | None:
    low = description.lower()
    hf_cfg = (hf_raw or {}).get("config") or {}
    model_type = hf_cfg.get("model_type")
    hf_archs = hf_cfg.get("architectures") or []
    parts: list[str] = []
    if "mixture-of-experts" in low or "mixture of experts" in low or re.search(r"\bmoe\b", low):
        parts.append("Mixture-of-Experts (MoE)")
    elif "dense" in low:
        parts.append("Dense transformer")
    if isinstance(hf_archs, list) and hf_archs:
        parts.append(str(hf_archs[0]))
    elif model_type:
        parts.append(str(model_type))
    if not parts and arch_obj.get("tokenizer"):
        if "image" in (arch_obj.get("input_modalities") or []):
            parts.append("Multimodal transformer")
    return " · ".join(parts) if parts else None


def _derive_best_use_case(description: str, in_mods: list[str], params: set[str], has_coding_bench: bool) -> str:
    low = description.lower()
    tags: list[str] = []
    if any(w in low for w in ("coding agent", "coding agents", "agentic coding", "code generation")):
        tags.append("Agentic coding")
    elif has_coding_bench or "coding" in low or "code " in low:
        tags.append("Coding")
    if "computer use" in low:
        tags.append("computer use")
    if "function calling" in low or "tools" in params or "parallel_tool_calls" in params:
        tags.append("tool calling")
    if "reasoning" in params or "include_reasoning" in params:
        tags.append("reasoning")
    if "image" in in_mods:
        tags.append("multimodal")
    if not tags:
        return "Unspecified"
    s = ", ".join(tags[:4])
    return s[0].upper() + s[1:]


def _infer_family(display_name: str, canonical_id: str) -> str | None:
    # Strip trailing variant/date tags cleanly (e.g. "1214", "480B A35B", "(free)")
    clean = re.sub(r"\s*\([^)]*\)\s*", " ", display_name).strip()
    parts = clean.split()
    if len(parts) >= 2:
        return " ".join(parts[:2])
    if "/" in canonical_id:
        return canonical_id.split("/", 1)[1].split("-", 1)[0]
    return clean or None


def _upsert_benchmark(
    db: Session,
    bench_cache: dict[str, Benchmark],
    m: Model,
    slug: str,
    name: str,
    category: str,
    unit: str,
    score: float,
    source_type: str,
    eval_notes: str | None,
    source_url: str,
) -> None:
    bobj = bench_cache.get(slug)
    if bobj is None:
        bobj = db.scalar(select(Benchmark).where(Benchmark.slug == slug))
        if bobj is None:
            bobj = Benchmark(
                slug=slug,
                name=name,
                category=category,
                metric_unit=unit,
                higher_is_better=True,
                official_url=source_url,
            )
            db.add(bobj)
            db.flush()
        else:
            bobj.name = name
            bobj.category = category
            bobj.metric_unit = unit
        bench_cache[slug] = bobj

    existing_br = next(
        (br for br in m.benchmark_results if br.benchmark_id == bobj.id and br.source_type == source_type),
        None,
    )
    if existing_br is None:
        m.benchmark_results.append(
            BenchmarkResult(
                benchmark_id=bobj.id,
                benchmark=bobj,
                score=score,
                unit=unit,
                source_type=source_type,
                eval_notes=eval_notes,
                source_url=source_url,
            )
        )
    else:
        existing_br.score = score
        existing_br.unit = unit
        existing_br.eval_notes = eval_notes
        existing_br.source_url = source_url


def _classify_specialized_benchmark(name: str) -> tuple[str, str] | None:
    """Classify known math, competitive programming, scientific reasoning, vision, and coding benchmarks.

    Preserves versioned slugs (e.g. aime-2025 vs aime-2024, ocrbench-v2 vs ocrbench) so
    incompatible versions or evaluation configurations are never mixed.
    """
    low = name.lower().strip()
    if any(k in low for k in ("aime", "math-500", "math 500", "math500", "hmmt", "frontiermath", "putnam", "olympiadbench", "gsm8k")):
        return "math", slugify(low)
    if any(k in low for k in ("livecodebench", "codeforces", "ioi", "usaco", "apps")):
        return "competitive_programming", slugify(low)
    if any(k in low for k in ("gpqa diamond", "gpqa-diamond", "gpqa", "supergpqa", "humanity's last exam", "scicode")):
        return "scientific_reasoning", slugify(low)
    if any(
        k in low
        for k in (
            "mmmu-pro",
            "mmmu pro",
            "mmmu",
            "mathvista",
            "mathvision",
            "ocrbench",
            "chartqa",
            "docvqa",
            "infovqa",
            "textvqa",
            "screenspot",
            "refcoco",
            "visual grounding",
        )
    ):
        return "vision", slugify(low)
    if any(k in low for k in ("swe-bench", "swe bench", "aider polyglot", "humaneval")):
        return "coding", slugify(low)
    if any(k in low for k in ("bfcl", "berkeley function calling", "tau-bench", "tool-use")):
        return "tool_calling", slugify(low)
    if any(k in low for k in ("longbench", "ruler", "needle in a haystack")):
        return "context", slugify(low)
    if any(k in low for k in ("ifeval", "instruction following")):
        return "instruction_following", slugify(low)
    if any(k in low for k in ("terminal-bench", "swe-sweep", "osworld")):
        return "agentic", slugify(low)
    return None


def _parse_hf_model_index_benchmarks(
    db: Session,
    bench_cache: dict[str, Benchmark],
    m: Model,
    hf_raw: dict[str, Any] | None,
    hf_url: str | None,
) -> None:
    """Extract genuine published benchmark scores from Hugging Face cardData.model-index if present."""
    if not hf_raw or not hf_url:
        return
    model_index = (hf_raw.get("cardData") or {}).get("model-index")
    if not isinstance(model_index, list):
        return
    for item in model_index:
        if not isinstance(item, dict):
            continue
        for res in item.get("results") or []:
            if not isinstance(res, dict):
                continue
            ds_name = str((res.get("dataset") or {}).get("name") or "").strip()
            for metric in res.get("metrics") or []:
                if not isinstance(metric, dict):
                    continue
                val = metric.get("value")
                if not isinstance(val, (int, float)):
                    continue
                m_type = str(metric.get("type") or metric.get("name") or "").strip()
                label = f"{ds_name} ({m_type})" if (ds_name and m_type and m_type.lower() not in ds_name.lower()) else (ds_name or m_type)
                classified = _classify_specialized_benchmark(label)
                if not classified:
                    continue
                bcat, bslug = classified
                unit = "%" if (0.0 <= float(val) <= 100.0 and "elo" not in m_type.lower()) else " pts"
                _upsert_benchmark(
                    db=db,
                    bench_cache=bench_cache,
                    m=m,
                    slug=f"hf-{bslug}",
                    name=label,
                    category=bcat,
                    unit=unit,
                    score=float(val),
                    source_type="official_vendor",
                    eval_notes=f"Published in Hugging Face model-index ({m_type or 'reported'}).",
                    source_url=hf_url,
                )


def _persist_or_entry(
    db: Session,
    raw: dict[str, Any],
    user_input: str,
    hf_raw: dict[str, Any] | None = None,
) -> Model:
    mid = str(raw.get("id", "")).strip()
    slug = slugify(mid)
    now = datetime.now(UTC)
    existing = get_model_by_slug(db, slug)
    if existing and not _needs_schema_refresh(existing, now):
        return existing

    name_full = str(raw.get("name", mid))
    if ":" in name_full:
        dev = name_full.split(":", 1)[0].strip()
        display_name = name_full.split(":", 1)[1].strip()
    else:
        dev = mid.split("/", 1)[0].replace("-", " ").title() if "/" in mid else None
        display_name = name_full

    arch_obj = raw.get("architecture") or {}
    modality = str(arch_obj.get("modality") or "")
    in_mods = list(arch_obj.get("input_modalities") or []) or ["text"]
    out_mods = list(arch_obj.get("output_modalities") or []) or ["text"]
    if not arch_obj.get("input_modalities") and "->" in modality:
        lpart, rpart = modality.split("->", 1)
        in_mods = [x.strip() for x in lpart.split("+") if x.strip()]
        out_mods = [x.strip() for x in rpart.split("+") if x.strip()]

    params = set(raw.get("supported_parameters") or [])
    ctx = raw.get("context_length") if isinstance(raw.get("context_length"), int) else None
    max_out = (raw.get("top_provider") or {}).get("max_completion_tokens")
    max_out = max_out if isinstance(max_out, int) else None

    pr = raw.get("pricing") or {}
    in_cost = out_cost = cached_cost = None
    try:
        if pr.get("prompt") is not None:
            in_cost = round(float(pr["prompt"]) * 1_000_000, 6)
        if pr.get("completion") is not None:
            out_cost = round(float(pr["completion"]) * 1_000_000, 6)
        if pr.get("input_cache_read") is not None:
            cached_cost = round(float(pr["input_cache_read"]) * 1_000_000, 6)
    except (ValueError, TypeError):
        pass

    raw_overrides = pr.get("overrides") if isinstance(pr.get("overrides"), list) else []
    parsed_overrides: list[dict[str, Any]] = []
    for ov in raw_overrides:
        if not isinstance(ov, dict):
            continue
        item: dict[str, Any] = {
            "utc_days": ov.get("utc_days") or [],
            "utc_start": ov.get("utc_start"),
            "utc_end": ov.get("utc_end"),
        }
        for fk, tk in (("prompt", "input_cost_per_m"), ("completion", "output_cost_per_m"), ("input_cache_read", "cached_input_cost_per_m")):
            if ov.get(fk) is not None:
                try:
                    item[tk] = round(float(ov[fk]) * 1_000_000, 6)
                except (ValueError, TypeError):
                    pass
        parsed_overrides.append(item)

    is_open = raw.get("is_open_weight")
    open_weight = "supported" if is_open is True else ("not_supported" if is_open is False else "unknown")
    hf_id = str(raw.get("hugging_face_id") or "").strip() or None
    if hf_id and not HF_REPO_RE.match(hf_id):
        hf_id = None

    desc = str(raw.get("description") or "").strip()
    param_b, param_label = _extract_param_info(f"{hf_id or ''} {display_name} {mid}", hf_raw)
    lic = None
    if hf_raw:
        raw_lic = (hf_raw.get("cardData") or {}).get("license")
        if isinstance(raw_lic, list):
            lic = ", ".join(str(x) for x in raw_lic)
        elif raw_lic:
            lic = str(raw_lic)
    if not lic and open_weight == "not_supported":
        lic = "Proprietary"

    arch_label = _extract_architecture(desc, arch_obj, hf_raw)
    canonical_slug_url = f"https://openrouter.ai/{mid}"
    hf_url = f"https://huggingface.co/{hf_id}" if hf_id else None

    m = existing or Model(slug=slug)
    if existing is None:
        db.add(m)
    m.name = display_name
    m.canonical_id = mid
    m.developer = dev
    m.family = m.family or _infer_family(display_name, mid)
    if raw.get("canonical_slug") and raw["canonical_slug"] != mid:
        m.version = str(raw["canonical_slug"]).split("/")[-1]
    m.open_weight = open_weight
    if lic:
        m.license_name = lic
    if param_b is not None:
        m.parameter_count_billions = param_b
        m.parameter_count_label = param_label
    if arch_label:
        m.architecture = arch_label
    m.context_window = ctx
    m.max_output_tokens = max_out
    m.input_modalities = in_mods
    m.output_modalities = out_mods
    if open_weight == "supported":
        m.local_available = "config_dependent"
        if param_b is not None:
            # Conservative 4-bit quantized footprint estimate (weights + KV/runtime overhead)
            m.estimated_ram_gb = round(param_b * 0.65 + 4.0, 1)
            m.estimated_vram_gb = round(param_b * 0.6 + 4.0, 1)
            if param_b > 100:
                m.cpu_compatible = "not_supported"
                m.gpu_required = "supported"
                m.quantization_options = ["4-bit / FP8 multi-GPU (server-class hardware)"]
                m.inference_engines = ["vLLM", "SGLang"]
            elif param_b > 24:
                m.cpu_compatible = "partial"
                m.gpu_required = "config_dependent"
                m.quantization_options = ["GGUF Q4_K_M / AWQ / FP8"]
                m.inference_engines = ["vLLM", "Ollama", "llama.cpp"]
            else:
                m.cpu_compatible = "supported"
                m.gpu_required = "not_supported"
                m.quantization_options = ["GGUF Q4_K_M", "GGUF Q8_0"]
                m.inference_engines = ["Ollama", "LM Studio", "vLLM", "llama.cpp"]
    elif open_weight == "not_supported":
        m.local_available = "not_supported"
        m.cpu_compatible = "not_applicable"
        m.gpu_required = "not_applicable"
        m.inference_engines = ["Cloud API"]

    m.description = desc[:600] or None
    m.official_url = hf_url or canonical_slug_url
    m.source_origin = "openrouter_live"
    m.last_verified_at = now
    m.cache_expires_at = now + timedelta(seconds=get_settings().cache_ttl_seconds)

    extra = dict(m.extra or {})
    extra.update(
        {
            "metadata_schema_version": METADATA_SCHEMA_VERSION,
            "hugging_face_id": hf_id,
            "tokenizer": arch_obj.get("tokenizer"),
            "instruct_type": arch_obj.get("instruct_type"),
            "knowledge_cutoff": raw.get("knowledge_cutoff"),
            "reasoning_config": dict(raw.get("reasoning") or {}),
            "pricing_overrides": parsed_overrides,
            "openrouter_created": raw.get("created"),
            "openrouter_canonical_slug": raw.get("canonical_slug"),
        }
    )
    m.extra = extra
    db.flush()

    # Aliases
    al_set = {a.normalized_alias for a in m.aliases}
    for al in (mid, display_name, user_input, raw.get("canonical_slug"), hf_id):
        if not al:
            continue
        na = norm_key(str(al))
        if na and na not in al_set:
            m.aliases.append(ModelAlias(alias=str(al), normalized_alias=na, alias_type="live"))
            al_set.add(na)

    # Capabilities (ONLY verified parameter/modality flags — never invent coding/debugging/math!)
    has_image = "image" in in_mods
    has_video_or_audio = ("video" in in_mods) or ("audio" in in_mods)
    cap_map = {
        "tool_calling": "supported" if ("tools" in params or "tool_choice" in params) else "unknown",
        "function_calling": "supported" if "tools" in params else "unknown",
        "structured_output": "supported" if ("structured_outputs" in params or "response_format" in params) else "unknown",
        "reasoning": "supported" if ("reasoning" in params or "include_reasoning" in params) else "unknown",
        "vision": "supported" if has_image else ("not_supported" if in_mods else "unknown"),
        "multimedia": "supported" if (has_image and has_video_or_audio) else ("partial" if has_image else ("not_supported" if in_mods else "unknown")),
        "image_generation": "supported" if "image" in out_mods else ("not_supported" if out_mods else "unknown"),
        "long_context": "supported" if (ctx and ctx >= 100_000) else ("partial" if (ctx and ctx >= 32_000) else "unknown"),
        "streaming": "supported",
    }
    ex_caps = {c.capability_key: c for c in m.capabilities}
    for k, v in cap_map.items():
        if k in ex_caps:
            if ex_caps[k].status == "unknown" or v != "unknown":
                ex_caps[k].status = v
        else:
            m.capabilities.append(ModelCapability(capability_key=k, status=v))

    # Pricing (upsert OpenRouter Live row so stale prices/notes refresh!)
    override_note = _format_override_notes(raw_overrides)
    if in_cost is not None or out_cost is not None:
        existing_pr = next((p for p in m.pricing_entries if p.provider_label == "OpenRouter Live"), None)
        if existing_pr is None:
            m.pricing_entries.append(
                ModelPricing(
                    provider_label="OpenRouter Live",
                    input_cost_per_m=in_cost,
                    output_cost_per_m=out_cost,
                    cached_input_cost_per_m=cached_cost,
                    free_tier=(in_cost == 0 and out_cost == 0),
                    source_url=OPENROUTER_URL,
                    notes=override_note,
                )
            )
        else:
            existing_pr.input_cost_per_m = in_cost
            existing_pr.output_cost_per_m = out_cost
            existing_pr.cached_input_cost_per_m = cached_cost
            existing_pr.free_tier = (in_cost == 0 and out_cost == 0)
            existing_pr.notes = override_note

    # Benchmarks from OpenRouter live payload (DesignArena & Artificial Analysis)
    bench_cache: dict[str, Benchmark] = {}
    has_coding_bench = False
    raw_benches = raw.get("benchmarks")
    if isinstance(raw_benches, dict):
        da_list = raw_benches.get("design_arena")
        if isinstance(da_list, list):
            for entry in da_list:
                if not isinstance(entry, dict) or not isinstance(entry.get("elo"), (int, float)):
                    continue
                arena = str(entry.get("arena") or "models").strip().lower()
                cat = str(entry.get("category") or "").strip().lower()
                if not cat:
                    continue
                bslug = f"design-arena-{slugify(arena)}-{slugify(cat)}"
                if arena == "agents" and cat in DESIGN_ARENA_AGENTIC_CATS:
                    bcat = "agentic"
                elif arena == "models" and cat in ("image", "imageediting", "graphicdesign", "logo"):
                    bcat = "image_generation"
                elif arena == "models" and cat in DESIGN_ARENA_CODING_CATS:
                    bcat = "coding"
                else:
                    bcat = "general"
                if bcat in ("coding", "agentic"):
                    has_coding_bench = True
                pretty_cat = DESIGN_ARENA_LABELS.get(cat, cat.replace("-", " ").title())
                bname = f"DesignArena ({arena.title()} · {pretty_cat})"
                notes_parts = []
                if entry.get("rank") is not None:
                    notes_parts.append(f"Rank #{entry['rank']}")
                if entry.get("win_rate") is not None:
                    notes_parts.append(f"win rate {entry['win_rate']}%")
                _upsert_benchmark(
                    db=db,
                    bench_cache=bench_cache,
                    m=m,
                    slug=bslug,
                    name=bname,
                    category=bcat,
                    unit=" Elo",
                    score=float(entry["elo"]),
                    source_type="independent",
                    eval_notes=", ".join(notes_parts) or None,
                    source_url=canonical_slug_url,
                )

        aa_obj = raw_benches.get("artificial_analysis")
        if isinstance(aa_obj, dict):
            for key, (label, bcat) in AA_INDEX_MAP.items():
                val = aa_obj.get(key)
                if not isinstance(val, (int, float)):
                    continue
                if bcat == "coding":
                    has_coding_bench = True
                _upsert_benchmark(
                    db=db,
                    bench_cache=bench_cache,
                    m=m,
                    slug=f"aa-{slugify(key)}",
                    name=label,
                    category=bcat,
                    unit=" idx",
                    score=float(val),
                    source_type="independent",
                    eval_notes="Artificial Analysis index via OpenRouter catalog",
                    source_url=OPENROUTER_URL,
                )

    # Also check Hugging Face cardData.model-index for AIME / MATH-500 / LiveCodeBench / GPQA Diamond
    _parse_hf_model_index_benchmarks(db, bench_cache, m, hf_raw, hf_url)

    m.best_use_case = _derive_best_use_case(desc, in_mods, params, has_coding_bench)
    lims: list[str] = []
    if open_weight == "not_supported":
        lims.append("Proprietary cloud-only model (cannot run locally).")
    elif param_b is not None and param_b > 100:
        lims.append(f"Large ~{param_b:g}B open-weight model requires multi-GPU server hardware for self-hosting.")
    if "image" not in in_mods:
        lims.append("Text-only input (no native image/vision support).")
    m.limitations = lims
    m.verification_status = "verified" if (ctx and (has_coding_bench or lic or in_cost is not None)) else "partial"

    # Sources
    s_map = {s.source_url: s for s in m.sources}
    if OPENROUTER_URL not in s_map:
        m.sources.append(ModelSource(source_url=OPENROUTER_URL, source_type="official_api", title="OpenRouter Live Catalog", last_checked_at=now))
    else:
        s_map[OPENROUTER_URL].last_checked_at = now
    if canonical_slug_url not in s_map:
        m.sources.append(ModelSource(source_url=canonical_slug_url, source_type="official_docs", title=f"OpenRouter — {display_name}", last_checked_at=now))
    if hf_url:
        if hf_url not in s_map:
            m.sources.append(ModelSource(source_url=hf_url, source_type="model_card", title=f"Hugging Face — {hf_id}", last_checked_at=now))
        else:
            s_map[hf_url].last_checked_at = now

    prov_or = db.scalar(select(Provider).where(Provider.slug == "openrouter"))
    if prov_or and not any(pl.provider_id == prov_or.id for pl in m.provider_links):
        m.provider_links.append(ModelProviderLink(provider_id=prov_or.id, provider_model_id=mid, supports_tool_calling=cap_map["tool_calling"], supports_streaming="supported"))
    db.add(VerificationHistory(model=m, checked_at=now, checked_by="openrouter_live_v2", summary=f"Live lookup v2 for {mid} (HF enriched={hf_raw is not None}, benchmarks={len(m.benchmark_results)})."))
    db.commit()
    return get_model_by_slug(db, slug) or m


def _persist_hf_entry(db: Session, raw: dict[str, Any], repo_id: str) -> Model:
    slug = slugify(repo_id)
    now = datetime.now(UTC)
    existing = get_model_by_slug(db, slug)
    if existing and not _needs_schema_refresh(existing, now):
        return existing

    param_b, param_label = _extract_param_info(repo_id, raw)
    lic = (raw.get("cardData") or {}).get("license")
    if isinstance(lic, list):
        lic = ", ".join(str(x) for x in lic)
    arch_label = _extract_architecture("", {}, raw)

    m = existing or Model(slug=slug)
    if existing is None:
        db.add(m)
    m.name = repo_id.split("/", 1)[1].replace("-", " ")
    m.canonical_id = repo_id
    m.developer = repo_id.split("/", 1)[0]
    m.open_weight = "supported"
    m.local_available = "config_dependent"
    m.parameter_count_billions = param_b
    m.parameter_count_label = param_label
    m.license_name = str(lic) if lic else None
    if arch_label:
        m.architecture = arch_label
    if param_b:
        m.estimated_ram_gb = max(4.0, round(param_b * 0.65 + 4.0, 1))
        m.estimated_vram_gb = max(4.0, round(param_b * 0.6 + 4.0, 1))
        m.cpu_compatible = "supported" if param_b <= 8 else ("partial" if param_b <= 24 else "not_supported")
        m.gpu_required = "not_supported" if param_b <= 8 else ("config_dependent" if param_b <= 100 else "supported")
    m.limitations = ["Retrieved from Hugging Face API; verify context window, benchmarks, and tool-calling reliability on the model card."]
    m.official_url = f"https://huggingface.co/{repo_id}"
    m.source_origin = "huggingface_live"
    m.verification_status = "partial"
    m.last_verified_at = now
    m.cache_expires_at = now + timedelta(seconds=get_settings().cache_ttl_seconds)
    extra = dict(m.extra or {})
    extra.update({"metadata_schema_version": METADATA_SCHEMA_VERSION, "hugging_face_id": repo_id})
    m.extra = extra
    db.flush()

    na = norm_key(repo_id)
    if not any(a.normalized_alias == na for a in m.aliases):
        m.aliases.append(ModelAlias(alias=repo_id, normalized_alias=na, alias_type="hf_repo"))
    hf_url = f"https://huggingface.co/{repo_id}"
    if not any(s.source_url == hf_url for s in m.sources):
        m.sources.append(ModelSource(source_url=hf_url, source_type="model_card", title="Hugging Face Model API", last_checked_at=now))
    db.add(VerificationHistory(model=m, checked_at=now, checked_by="huggingface_live_v2", summary=f"Live lookup v2 for {repo_id}."))
    db.commit()
    return get_model_by_slug(db, slug) or m


def _find_exact_db_model(db_models: list[Model], raw_name: str) -> Model | None:
    nk = norm_key(raw_name)
    sl = slugify(raw_name)
    hits = [
        m
        for m in db_models
        if norm_key(m.canonical_id) == nk
        or norm_key(m.name) == nk
        or m.slug == sl
        or any(norm_key(a.alias) == nk for a in m.aliases)
    ]
    return hits[0] if len(hits) == 1 else None


def resolve_single_model(
    db: Session,
    raw_name: str,
    db_models: list[Model],
    or_catalog: list[dict[str, Any]],
    allow_live_lookup: bool = True,
    prefetched_hf: dict[str, dict[str, Any] | None] | None = None,
) -> ResolvedModelOut:
    cleaned = clean_model_name(raw_name)
    nk = norm_key(cleaned)
    now = datetime.now(UTC)

    if is_url_like(cleaned):
        return ResolvedModelOut(
            input_name=cleaned,
            normalized_name=nk,
            status="insufficient_info",
            notice="Insufficient verified information for this model. URLs are not fetched directly for safety.",
        )

    # 1. Exact / alias match in internal DB (refresh if stale v1 live entry and live lookup enabled)
    exact = [
        m
        for m in db_models
        if norm_key(m.canonical_id) == nk
        or norm_key(m.name) == nk
        or m.slug == slugify(cleaned)
        or any(norm_key(a.alias) == nk for a in m.aliases)
    ]
    if len(exact) == 1:
        hit = exact[0]
        if allow_live_lookup and or_catalog and _needs_schema_refresh(hit, now):
            or_hits = [
                it
                for it in or_catalog
                if norm_key(str(it.get("id", ""))) == norm_key(hit.canonical_id)
                or norm_key(str(it.get("id", ""))) == nk
            ]
            if len(or_hits) == 1:
                hf_id = str(or_hits[0].get("hugging_face_id") or "").strip()
                hf_raw = prefetched_hf.get(hf_id) if (prefetched_hf is not None and hf_id) else None
                saved = _persist_or_entry(db, or_hits[0], cleaned, hf_raw=hf_raw)
                db_models[db_models.index(hit)] = saved
                hit = saved
        return ResolvedModelOut(
            input_name=cleaned,
            normalized_name=nk,
            status="identified",
            model=serialize_model(hit),
        )
    if len(exact) > 1:
        return ResolvedModelOut(
            input_name=cleaned,
            normalized_name=nk,
            status="ambiguous",
            candidates=[ModelCandidateOut(slug=m.slug, name=m.name, canonical_id=m.canonical_id, developer=m.developer, score=100.0) for m in exact[:5]],
            notice="Multiple models match this identifier. Confirm the exact version.",
        )

    # 2. Live OpenRouter catalog exact match (already pre-fetched!)
    if allow_live_lookup and or_catalog:
        or_hits = [
            it
            for it in or_catalog
            if norm_key(str(it.get("id", ""))) == nk
            or norm_key(str(it.get("name", "")).split(":")[-1]) == nk
        ]
        if len(or_hits) == 1:
            hf_id = str(or_hits[0].get("hugging_face_id") or "").strip()
            hf_raw = prefetched_hf.get(hf_id) if (prefetched_hf is not None and hf_id) else None
            saved = _persist_or_entry(db, or_hits[0], cleaned, hf_raw=hf_raw)
            if not any(x.id == saved.id for x in db_models):
                db_models.append(saved)
            return ResolvedModelOut(
                input_name=cleaned,
                normalized_name=nk,
                status="identified",
                model=serialize_model(saved),
            )
        if len(or_hits) > 1:
            return ResolvedModelOut(
                input_name=cleaned,
                normalized_name=nk,
                status="ambiguous",
                candidates=[
                    ModelCandidateOut(slug=slugify(str(it["id"])), name=str(it.get("name", it["id"])), canonical_id=str(it["id"]), score=100.0)
                    for it in or_hits[:5]
                ],
                notice="Multiple live catalog matches found.",
            )

    # 3. Live Hugging Face lookup ONLY for strict owner/repo syntax (pre-fetched concurrently in batch)
    if allow_live_lookup and HF_REPO_RE.match(cleaned):
        hf = prefetched_hf.get(cleaned) if prefetched_hf is not None else _fetch_hf_model(cleaned)
        if hf:
            saved = _persist_hf_entry(db, hf, cleaned)
            if not any(x.id == saved.id for x in db_models):
                db_models.append(saved)
            return ResolvedModelOut(
                input_name=cleaned,
                normalized_name=nk,
                status="identified",
                model=serialize_model(saved),
            )

    # 4. Fuzzy match inside internal DB
    fuzzy: list[tuple[float, Model]] = []
    for m in db_models:
        cands = [m.name, m.canonical_id, *[a.alias for a in m.aliases]]
        best = max(fuzz.WRatio(nk, norm_key(c)) for c in cands)
        if best >= 80.0:
            fuzzy.append((best, m))
    fuzzy.sort(key=lambda p: -p[0])
    if fuzzy:
        if fuzzy[0][0] >= 92.0 and (len(fuzzy) == 1 or fuzzy[0][0] - fuzzy[1][0] >= 12.0):
            return ResolvedModelOut(
                input_name=cleaned,
                normalized_name=nk,
                status="identified",
                model=serialize_model(fuzzy[0][1]),
            )
        return ResolvedModelOut(
            input_name=cleaned,
            normalized_name=nk,
            status="ambiguous",
            candidates=[ModelCandidateOut(slug=m.slug, name=m.name, canonical_id=m.canonical_id, developer=m.developer, score=round(s, 1)) for s, m in fuzzy[:5]],
            notice="Ambiguous model name — confirm one of these possible matches.",
        )

    return ResolvedModelOut(
        input_name=cleaned,
        normalized_name=nk,
        status="insufficient_info",
        notice="Insufficient verified information for this model.",
    )


def resolve_models_batch(db: Session, raw_models: list[str], allow_live_lookup: bool = True) -> list[ResolvedModelOut]:
    db_models = list(db.scalars(select(Model).options(*_model_opts())).unique().all())
    or_catalog: list[dict[str, Any]] = []
    prefetched_hf: dict[str, dict[str, Any] | None] = {}
    now = datetime.now(UTC)

    if allow_live_lookup:
        needs_lookup = []
        for rm in raw_models:
            if is_url_like(rm):
                continue
            hit = _find_exact_db_model(db_models, rm)
            if hit is None or _needs_schema_refresh(hit, now):
                needs_lookup.append((clean_model_name(rm), hit))

        if needs_lookup:
            with ThreadPoolExecutor(max_workers=6) as executor:
                or_future = executor.submit(_fetch_openrouter_catalog)
                or_catalog = or_future.result()

                # Gather HF repos to fetch concurrently (from OpenRouter hugging_face_id OR strict direct HF syntax)
                hf_repos: set[str] = set()
                for cleaned, hit in needs_lookup:
                    nk = norm_key(cleaned)
                    target_id = norm_key(hit.canonical_id) if hit else nk
                    or_hits = [
                        it
                        for it in or_catalog
                        if norm_key(str(it.get("id", ""))) == target_id
                        or norm_key(str(it.get("id", ""))) == nk
                        or norm_key(str(it.get("name", "")).split(":")[-1]) == nk
                    ]
                    if len(or_hits) == 1:
                        hf_id = str(or_hits[0].get("hugging_face_id") or "").strip()
                        if hf_id and HF_REPO_RE.match(hf_id):
                            hf_repos.add(hf_id)
                    elif hit is None and HF_REPO_RE.match(cleaned):
                        hf_repos.add(cleaned)

                hf_futures = {repo: executor.submit(_fetch_hf_model, repo) for repo in hf_repos}
                for repo, fut in hf_futures.items():
                    prefetched_hf[repo] = fut.result()

    # Persist any live metadata sequentially on the main thread (SQLAlchemy Session isn't thread-safe)
    return [
        resolve_single_model(
            db,
            name,
            db_models,
            or_catalog,
            allow_live_lookup=allow_live_lookup,
            prefetched_hf=prefetched_hf,
        )
        for name in raw_models
    ]
