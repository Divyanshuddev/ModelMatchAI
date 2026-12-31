"""Backward-compatible wrapper delegating to the centralized requirement agent."""

from __future__ import annotations

from app.services.requirement_agent import (
    AIExtractionResult,
    ExtractedAIRequirement,
    extract_structured_requirements_with_ai,
)

_LLMStructuredRequirement = ExtractedAIRequirement
_LLMExtractionPayload = AIExtractionResult


def extract_with_optional_llm(text: str) -> AIExtractionResult | None:
    """Return validated structured requirements from the configured AI agent, or None."""
    return extract_structured_requirements_with_ai(text)
