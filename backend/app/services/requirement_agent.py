"""Internal AI requirement extraction & explanation agent with deterministic fallback.

Design guarantees:
- Loads editable system prompts from backend/app/prompts/*.txt.
- Validates structured outputs strictly via Pydantic.
- Never invents model specs, benchmarks, or pricing.
- Never overrides deterministic eligibility checks or mathematical scoring.
- Never favors the internal AI model/provider over user-entered models.
- Falls back silently to deterministic mode on disabled/missing/invalid/timeout responses.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.core.ai_config import AISettings, get_ai_settings
from app.services.ai_provider import call_chat_completion

logger = logging.getLogger("modelmatch.requirement_agent")

_ALLOWED_PRIORITIES = {
    "mandatory",
    "high_priority",
    "preferred",
    "low_priority",
    "irrelevant",
    "prohibited",
    "unspecified",
}


class ExtractedAIRequirement(BaseModel):
    field: str
    operator: str = ">="
    value: Any = True
    unit: str = ""
    priority: str = "preferred"
    category: str = "technical"
    original_text: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class AIExtractionResult(BaseModel):
    requirements: list[ExtractedAIRequirement] = Field(default_factory=list)
    all_mandatory: bool = False
    conflicts: list[str] = Field(default_factory=list)


@lru_cache(maxsize=8)
def _read_prompt_file(path_str: str) -> str:
    p = Path(path_str)
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return ""


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def extract_structured_requirements_with_ai(
    text: str,
    *,
    settings: AISettings | None = None,
) -> AIExtractionResult | None:
    """Call the configured internal AI agent to extract structured user requirements.

    Returns a validated AIExtractionResult, or None to trigger deterministic fallback.
    """
    cfg = settings or get_ai_settings()
    if not cfg.is_configured:
        return None

    system_prompt = _read_prompt_file(str(cfg.requirement_prompt_path)) or (
        "Extract ONLY user-stated requirements as valid JSON. Never invent model specifications or benchmarks."
    )
    raw = call_chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        json_mode=True,
        settings=cfg,
    )
    if not raw:
        return None

    try:
        parsed = AIExtractionResult.model_validate_json(_strip_json_fences(raw))
        # Sanitize priorities strictly to allowed enum values
        cleaned: list[ExtractedAIRequirement] = []
        for req in parsed.requirements:
            prio = req.priority.strip().lower()
            if prio not in _ALLOWED_PRIORITIES:
                prio = "preferred"
            cleaned.append(req.model_copy(update={"priority": prio}))
        return AIExtractionResult(
            requirements=cleaned,
            all_mandatory=parsed.all_mandatory,
            conflicts=parsed.conflicts[:10],
        )
    except Exception as exc:
        logger.warning("AI extraction output failed Pydantic validation (%s); using deterministic fallback.", type(exc).__name__)
        return None


def generate_comparison_explanation_with_ai(
    deterministic_summary_payload: dict[str, Any],
    *,
    settings: AISettings | None = None,
) -> str | None:
    """Optional narrative explainer grounded strictly in deterministic comparison facts.

    Returns plain text explanation or None to keep the deterministic summary intact.
    """
    cfg = settings or get_ai_settings()
    if not cfg.is_configured:
        return None

    system_prompt = _read_prompt_file(str(cfg.explainer_prompt_path)) or (
        "Summarize ONLY the supplied verified comparison facts neutrally in 2-4 sentences. Never invent scores or specs."
    )
    compact = json.dumps(deterministic_summary_payload, ensure_ascii=False, default=str)[:6000]
    raw = call_chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Verified comparison facts:\n{compact}"},
        ],
        json_mode=False,
        settings=cfg,
    )
    if not raw or len(raw) > 1200:
        return None
    return raw.strip()
