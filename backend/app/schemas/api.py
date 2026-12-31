from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

PriorityLevel = Literal["must_have", "high", "preferred", "excluded"]
DispositionLevel = Literal[
    "required",
    "high",
    "preferred",
    "conditional",
    "low",
    "irrelevant",
    "prohibited",
]
RequirementState = Literal[
    "mandatory",
    "high_priority",
    "preferred",
    "low_priority",
    "irrelevant",
    "prohibited",
    "unspecified",
]


class ExtractedRequirementOut(BaseModel):
    key: str
    label: str
    category: str
    priority: PriorityLevel
    disposition: DispositionLevel = "preferred"
    state: RequirementState = "preferred"
    weight_multiplier: float = 1.0
    source_phrase: str | None = None
    reason: str | None = None


class StructuredRequirementOut(BaseModel):
    field: str
    operator: str = "=="
    value: Any = True
    unit: str = ""
    priority: RequirementState = "preferred"
    category: str = "technical"
    original_text: str = ""
    confidence: float = 1.0
    source: Literal["explicit", "inferred", "llm_validated"] = "explicit"


class ConstraintCheckOut(BaseModel):
    field: str
    requirement: str
    operator: str = "=="
    required_value: Any = None
    actual_value: Any = None
    difference: str | None = None
    status: Literal["PASS", "FAIL", "UNKNOWN"]
    source: str | None = None
    reason: str | None = None


class RequirementAnalysisOut(BaseModel):
    original_text: str
    use_cases: list[str]
    tags: list[ExtractedRequirementOut]
    structured_requirements: list[StructuredRequirementOut] = Field(default_factory=list)
    requirement_states: dict[str, RequirementState] = Field(default_factory=dict)
    exclusive_focus: bool = False
    all_mandatory: bool = False
    interpretation_confidence: float = 1.0
    dynamic_weights: dict[str, float]
    constraints: dict[str, Any]
    detected_ram_gb: float | None = None
    requires_local: bool = False
    requires_free_only: bool = False
    requires_low_cost: bool = False
    requires_vision: bool = False
    requires_multimedia: bool = False
    requires_image_generation: bool = False
    requires_tool_calling: bool = False
    requires_agentic: bool = False
    requires_long_context: bool = False
    requires_math_reasoning: bool = False
    requires_competitive_programming: bool = False
    requires_scientific_reasoning: bool = False
    requires_speed: bool = False
    primary_criteria: list[str] = Field(default_factory=list)
    workload_profile: dict[str, Any] = Field(default_factory=dict)
    detected_preferences: dict[str, Any] = Field(default_factory=dict)
    conflicting_notes: list[str] = Field(default_factory=list)
    mode: Literal["deterministic", "deterministic_plus_llm"] = "deterministic"


class ModelOut(BaseModel):
    slug: str
    name: str
    canonical_id: str
    developer: str | None = None
    family: str | None = None
    release_date: date | None = None
    version: str | None = None
    license_name: str | None = None
    open_weight: str = "unknown"
    parameter_count_billions: float | None = None
    parameter_count_label: str | None = None
    architecture: str | None = None
    tokenizer: str | None = None
    knowledge_cutoff: str | None = None
    hugging_face_id: str | None = None
    reasoning_config: dict[str, Any] = Field(default_factory=dict)
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_modalities: list[str] = Field(default_factory=list)
    output_modalities: list[str] = Field(default_factory=list)
    local_available: str = "unknown"
    quantization_options: list[str] = Field(default_factory=list)
    estimated_ram_gb: float | None = None
    estimated_vram_gb: float | None = None
    cpu_compatible: str = "unknown"
    gpu_required: str = "unknown"
    inference_engines: list[str] = Field(default_factory=list)
    measured_tokens_per_sec: float | None = None
    capabilities: dict[str, str] = Field(default_factory=dict)
    input_cost_per_m: float | None = None
    output_cost_per_m: float | None = None
    cached_input_cost_per_m: float | None = None
    pricing_overrides: list[dict[str, Any]] = Field(default_factory=list)
    pricing_type: str = "unknown"
    field_evidence: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stale_data: bool = False
    free_tier: bool = False
    providers: list[dict[str, Any]] = Field(default_factory=list)
    benchmarks: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    best_use_case: str | None = None
    description: str | None = None
    official_url: str | None = None
    source_origin: str = "curated_seed"
    verification_status: str = "partial"
    last_verified_at: datetime | None = None


class ModelCandidateOut(BaseModel):
    slug: str
    name: str
    canonical_id: str
    developer: str | None = None
    score: float


class ResolvedModelOut(BaseModel):
    input_name: str
    normalized_name: str
    status: Literal["identified", "ambiguous", "insufficient_info"]
    model: ModelOut | None = None
    candidates: list[ModelCandidateOut] = Field(default_factory=list)
    notice: str | None = None


class RankedModelOut(BaseModel):
    rank: int
    input_name: str
    resolved_status: str
    model: ModelOut | None = None
    match_score: float | None = None
    observed_compatibility: float | None = None
    confirmed_satisfaction: float | None = None
    evidence_coverage: float
    overall_evidence_coverage: float = 0.0
    shared_evidence_coverage: float = 0.0
    shared_metrics_performance: float | None = None
    missing_primary_evidence: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low", "insufficient"]
    eligibility_confidence: Literal["high", "medium", "low", "insufficient"] = "insufficient"
    performance_confidence: Literal["high", "medium", "low", "insufficient"] = "insufficient"
    eligibility_status: Literal["eligible", "needs_verification", "ineligible"] = "eligible"
    eligible: bool = True
    eligibility_note: str | None = None
    constraint_checks: list[ConstraintCheckOut] = Field(default_factory=list)
    failed_constraints: list[ConstraintCheckOut] = Field(default_factory=list)
    unknown_constraints: list[ConstraintCheckOut] = Field(default_factory=list)
    possible_satisfaction_range: dict[str, Any] | None = None
    criterion_scores: dict[str, float | None] = Field(default_factory=dict)
    criterion_evidence: dict[str, str] = Field(default_factory=dict)
    criterion_notes: dict[str, str] = Field(default_factory=dict)
    score_contributions: list[dict[str, Any]] = Field(default_factory=list)
    benchmark_mappings: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    indirect_evidence_notes: list[str] = Field(default_factory=list)
    calculation_breakdown: dict[str, Any] = Field(default_factory=dict)
    effective_cost_per_workload: float | None = None
    cost_per_1m_equivalent: float | None = None
    offpeak_cost_per_workload: float | None = None
    cost_calculation_notes: str | None = None
    advantages: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unverified_requirements: list[str] = Field(default_factory=list)
    unverified_primary_requirements: list[str] = Field(default_factory=list)
    mandatory_failures: list[str] = Field(default_factory=list)
    best_use_case: str
    main_weakness: str
    why_lower: str | None = None


class ComparisonSectionOut(BaseModel):
    id: str
    title: str
    rows: list[dict[str, Any]]


class AlternativeWinnerOut(BaseModel):
    category: str
    label: str
    model_name: str
    reason: str


class CompareRequest(BaseModel):
    requirements: str = Field(default="", max_length=2500)
    models: list[str] = Field(min_length=2, max_length=15)
    editable_tags: list[ExtractedRequirementOut] | None = None
    allow_live_lookup: bool = True


class CompareResponse(BaseModel):
    analyzed_requirements: RequirementAnalysisOut
    identified_models: list[ResolvedModelOut]
    rankings: list[RankedModelOut]
    recommended: RankedModelOut | None = None
    recommendation_status: Literal["definitive", "provisional", "single_eligible", "insufficient", "insufficient_evidence"] = "insufficient"
    result_state: Literal[
        "multiple_eligible",
        "single_eligible",
        "zero_eligible",
        "insufficient_verification",
        "insufficient_performance_evidence",
        "conflicting_requirements",
        "unknown_model",
    ] = "multiple_eligible"
    only_eligible_model: bool = False
    eligible_count: int = 0
    needs_verification_count: int = 0
    ineligible_count: int = 0
    failed_requirement_details: list[dict[str, Any]] = Field(default_factory=list)
    explanation_details: dict[str, Any] = Field(default_factory=dict)
    evidence_gate_triggered: bool = False
    evidence_gate_message: str | None = None
    recommended_benchmarks: list[str] = Field(default_factory=list)
    recommendation_summary: str
    final_verdict: str
    alternative_winners: list[AlternativeWinnerOut]
    comparison_sections: list[ComparisonSectionOut]
    weights_used: dict[str, float]
    comparable_benchmarks: list[str] = Field(default_factory=list)
    scoring_methodology: dict[str, Any] = Field(default_factory=dict)
    duplicates_removed: list[str]
    insufficient_evidence_warning: str | None = None
    progress_steps: list[str]
    generated_at: datetime


class RequirementsAnalyzeRequest(BaseModel):
    text: str = Field(min_length=2, max_length=2500)


class ModelsIdentifyRequest(BaseModel):
    models: list[str] = Field(min_length=1, max_length=10)
    allow_live_lookup: bool = True


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    environment: str
    version: str
    database_connected: bool
    models_count: int
    ai_enabled: bool
    llm_extraction_enabled: bool
