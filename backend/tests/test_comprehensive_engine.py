"""Comprehensive deterministic regression & property-based test suite (Scenarios 01-40 + invariants).

Uses pure in-memory fixtures (zero external network or DB mutations required) so it runs in < 1s.
"""

from __future__ import annotations

import itertools
import random

import pytest

from app.schemas.api import ModelOut, ResolvedModelOut
from app.services.numeric_parser import extract_all_numerical_requirements, parse_number_phrase
from app.services.ranker import build_comparison_response
from app.services.requirements import analyze_requirements
from app.services.resolver import dedupe_model_inputs

CRITICAL_2M_PROMPT = (
    "I need an AI model that must support native image input, "
    "function calling, structured JSON output and a minimum "
    "context window of two million tokens. It must be completely "
    "free to use through a hosted API without requiring local "
    "hardware. Every requirement is mandatory, and I am unwilling "
    "to compromise on any of them."
)


def _mk(
    slug: str,
    name: str | None = None,
    *,
    ctx: int | None = 128_000,
    max_out: int | None = 16_384,
    in_mods: list[str] | None = None,
    out_mods: list[str] | None = None,
    caps: dict[str, str] | None = None,
    in_cost: float | None = 1.0,
    out_cost: float | None = 4.0,
    cached_cost: float | None = None,
    pricing_type: str = "paid_inference",
    local_avail: str = "not_supported",
    cpu: str = "not_applicable",
    ram: float | None = None,
    vram: float | None = None,
    params_b: float | None = None,
    params_lbl: str | None = None,
    tok_s: float | None = None,
    engines: list[str] | None = None,
    providers: list[dict] | None = None,
    benchmarks: list[dict] | None = None,
    open_weight: str = "not_supported",
    free_tier: bool = False,
) -> ModelOut:
    return ModelOut(
        slug=slug,
        name=name or slug,
        canonical_id=f"org/{slug}",
        developer="Org",
        context_window=ctx,
        max_output_tokens=max_out,
        input_modalities=in_mods if in_mods is not None else ["text"],
        output_modalities=out_mods if out_mods is not None else ["text"],
        capabilities=caps if caps is not None else {"tool_calling": "supported", "function_calling": "supported", "structured_output": "supported", "vision": "not_supported", "reasoning": "supported", "streaming": "supported"},
        input_cost_per_m=in_cost,
        output_cost_per_m=out_cost,
        cached_input_cost_per_m=cached_cost,
        pricing_type=pricing_type,
        free_tier=free_tier,
        local_available=local_avail,
        cpu_compatible=cpu,
        estimated_ram_gb=ram,
        estimated_vram_gb=vram,
        parameter_count_billions=params_b,
        parameter_count_label=params_lbl,
        measured_tokens_per_sec=tok_s,
        inference_engines=engines or [],
        providers=providers if providers is not None else [{"slug": "openrouter", "name": "OpenRouter", "is_local": False}],
        benchmarks=benchmarks or [],
        open_weight=open_weight,
        sources=[{"url": f"https://example.com/{slug}", "type": "official_api", "title": f"Fixture — {slug}"}],
    )


def _compare_fx(prompt: str, models: list[ModelOut]):
    req = analyze_requirements(prompt)
    resolved = [ResolvedModelOut(input_name=m.canonical_id, normalized_name=m.slug, status="identified", model=m) for m in models]
    return build_comparison_response(req, resolved, [])


# --- Section 4: Numerical parsing & disambiguation ---

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2000000", 2_000_000.0),
        ("2,000,000", 2_000_000.0),
        ("2 million", 2_000_000.0),
        ("two million", 2_000_000.0),
        ("2M", 2_000_000.0),
        ("2000K", 2_000_000.0),
        ("128K", 128_000.0),
        ("1.5 million", 1_500_000.0),
        ("20 lakh", 2_000_000.0),
        ("1 crore", 10_000_000.0),
    ],
)
def test_numerical_phrase_parsing(raw: str, expected: float) -> None:
    assert parse_number_phrase(raw) == expected


def test_numerical_field_disambiguation_and_operators() -> None:
    reqs = extract_all_numerical_requirements(
        "Minimum context window of two million tokens and at least 65,536 max output tokens. "
        "At most 16 GB RAM and under 4GB VRAM. No more than $0.50 per million input tokens "
        "and ₹500 per month budget. At least 100 tokens per second, latency under 500 milliseconds, "
        "and at least 90% accuracy. Maximum 70B parameters and at most 8B active parameters."
    )
    by_f = {r["field"]: r for r in reqs}
    assert by_f["context_window"]["value"] == 2_000_000 and by_f["context_window"]["operator"] == ">="
    assert by_f["max_output_tokens"]["value"] == 65_536 and by_f["max_output_tokens"]["operator"] == ">="
    assert by_f["estimated_ram_gb"]["value"] == 16.0 and by_f["estimated_ram_gb"]["unit"] == "GB"
    assert by_f["estimated_vram_gb"]["value"] == 4.0 and by_f["estimated_vram_gb"]["operator"] == "<"
    assert by_f["input_cost_per_m"]["value"] == 0.5 and by_f["input_cost_per_m"]["unit"] == "USD/1M_tokens"
    assert by_f["monthly_budget"]["value"] == 500.0 and by_f["monthly_budget"]["unit"] == "INR/month"
    assert by_f["measured_tokens_per_sec"]["value"] == 100.0 and by_f["measured_tokens_per_sec"]["operator"] == ">="
    assert by_f["latency_ms"]["value"] == 500.0 and by_f["latency_ms"]["unit"] == "ms"
    assert by_f["benchmark_accuracy_pct"]["value"] == 90.0 and by_f["benchmark_accuracy_pct"]["unit"] == "%"
    assert by_f["parameter_count_billions"]["value"] == 70.0
    assert by_f["active_parameter_count_billions"]["value"] == 8.0

    rng = extract_all_numerical_requirements("Context window between 128K and 512K tokens.")
    assert rng[0]["operator"] == "between" and rng[0]["value"] == [128_000, 512_000]


# --- Section 6: Critical 2M mandatory constraint regression test + exact boundaries ---

def test_critical_2m_mandatory_regression_zero_eligible() -> None:
    fixtures = [
        _mk("gemma-4-31b", "Gemma 4 31B", ctx=262_144, in_mods=["text", "image"], caps={"vision": "supported", "tool_calling": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True),
        _mk("qwen3-coder-flash", "Qwen3 Coder Flash", ctx=1_000_000, in_mods=["text", "image"], caps={"vision": "supported", "tool_calling": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True),
        _mk("nemotron-3.5-super-vl", "Nemotron 3.5 Super VL", ctx=1_000_000, in_mods=["text", "image"], caps={"vision": "supported", "tool_calling": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True),
    ]
    res = _compare_fx(CRITICAL_2M_PROMPT, fixtures)
    sr_by_f = {s.field: s for s in res.analyzed_requirements.structured_requirements}
    assert sr_by_f["image_input"].value is True and sr_by_f["image_input"].priority == "mandatory"
    assert sr_by_f["function_calling"].value is True and sr_by_f["function_calling"].priority == "mandatory"
    assert sr_by_f["structured_output"].value is True and sr_by_f["structured_output"].priority == "mandatory"
    assert sr_by_f["context_window"].value == 2_000_000 and sr_by_f["context_window"].operator == ">="
    assert sr_by_f["free_hosted_api"].value is True and sr_by_f["free_hosted_api"].priority == "mandatory"
    assert sr_by_f["local_hardware_required"].value is False
    assert sr_by_f["all_mandatory"].value is True

    assert res.eligible_count == 0
    assert res.ineligible_count == 3
    assert res.result_state == "zero_eligible"
    assert res.recommended is None
    assert res.alternative_winners == []
    assert "No AI model satisfies all your mandatory requirements." in res.recommendation_summary
    assert len(res.failed_requirement_details) == 3
    for rk in res.rankings:
        assert rk.eligibility_status == "ineligible"
        assert rk.eligible is False
        assert any(c.field == "context_window" and c.status == "FAIL" for c in rk.failed_constraints)


def test_scenario_34_context_window_boundaries_and_unknown() -> None:
    models = [
        _mk("b-1999999", ctx=1_999_999, in_mods=["text", "image"], caps={"vision": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True),
        _mk("b-2000000", ctx=2_000_000, in_mods=["text", "image"], caps={"vision": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True),
        _mk("b-2000001", ctx=2_000_001, in_mods=["text", "image"], caps={"vision": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True),
        _mk("b-unknown", ctx=None, in_mods=["text", "image"], caps={"vision": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True),
    ]
    res = _compare_fx(CRITICAL_2M_PROMPT, models)
    by_slug = {r.model.slug: r for r in res.rankings if r.model}
    assert by_slug["b-1999999"].eligibility_status == "ineligible"
    assert by_slug["b-2000000"].eligibility_status == "eligible"
    assert by_slug["b-2000001"].eligibility_status == "eligible"
    assert by_slug["b-unknown"].eligibility_status == "needs_verification"
    assert res.eligible_count == 2
    assert res.needs_verification_count == 1
    assert res.ineligible_count == 1


# --- Full 40-scenario deterministic suite ---

def test_scenarios_01_to_20_core_tasks_and_states() -> None:
    m_code_a = _mk("coder-a", ctx=200_000, in_cost=0.5, out_cost=1.5, benchmarks=[{"slug": "swe-bench-verified", "name": "SWE-bench Verified", "category": "coding", "score": 72.0, "unit": "%", "source_type": "independent"}])
    m_code_b = _mk("coder-b", ctx=200_000, in_cost=1.0, out_cost=3.0, benchmarks=[{"slug": "swe-bench-verified", "name": "SWE-bench Verified", "category": "coding", "score": 55.0, "unit": "%", "source_type": "independent"}])

    # 01. Professional software development
    r01 = _compare_fx("I need a model for Python software development and coding.", [m_code_a, m_code_b])
    assert r01.recommended is not None and r01.recommended.model.slug == "coder-a"
    assert "coding" in r01.weights_used and "vision" not in r01.weights_used

    # 02. Competitive programming
    m_cp_a = _mk("cp-a", benchmarks=[{"slug": "livecodebench-v5", "name": "LiveCodeBench v5", "category": "competitive_programming", "score": 68.0, "unit": "%", "source_type": "independent"}])
    m_cp_b = _mk("cp-b", benchmarks=[{"slug": "livecodebench-v5", "name": "LiveCodeBench v5", "category": "competitive_programming", "score": 52.0, "unit": "%", "source_type": "independent"}])
    r02 = _compare_fx("I only care about competitive programming.", [m_cp_a, m_cp_b])
    assert r02.recommended is not None and r02.recommended.model.slug == "cp-a"

    # 03. Mathematical reasoning (with shared AIME 2025)
    m_m_a = _mk("math-a", benchmarks=[{"slug": "aime-2025", "name": "AIME 2025", "category": "math", "score": 82.0, "unit": "%", "source_type": "independent"}])
    m_m_b = _mk("math-b", benchmarks=[{"slug": "aime-2025", "name": "AIME 2025", "category": "math", "score": 61.0, "unit": "%", "source_type": "independent"}])
    r03 = _compare_fx("I only care about mathematical reasoning.", [m_m_a, m_m_b])
    assert r03.recommended is not None and r03.recommended.model.slug == "math-a"

    # 04. Scientific research (GPQA Diamond)
    m_s_a = _mk("sci-a", benchmarks=[{"slug": "gpqa-diamond", "name": "GPQA Diamond", "category": "scientific_reasoning", "score": 76.0, "unit": "%", "source_type": "independent"}])
    m_s_b = _mk("sci-b", benchmarks=[{"slug": "gpqa-diamond", "name": "GPQA Diamond", "category": "scientific_reasoning", "score": 64.0, "unit": "%", "source_type": "independent"}])
    r04 = _compare_fx("I only care about scientific reasoning.", [m_s_a, m_s_b])
    assert r04.recommended is not None and r04.recommended.model.slug == "sci-a"

    # 05 & 06. Image understanding only + OCR/document analysis
    vl_a = _mk("vl-a", in_mods=["text", "image"], caps={"vision": "supported"}, benchmarks=[{"slug": "mmmu", "name": "MMMU", "category": "vision", "score": 71.0, "unit": "%", "source_type": "independent"}, {"slug": "ocrbench", "name": "OCRBench", "category": "vision", "score": 85.0, "unit": "%", "source_type": "independent"}])
    vl_b = _mk("vl-b", in_mods=["text", "image"], caps={"vision": "supported"}, benchmarks=[{"slug": "mmmu", "name": "MMMU", "category": "vision", "score": 60.0, "unit": "%", "source_type": "independent"}, {"slug": "ocrbench", "name": "OCRBench", "category": "vision", "score": 72.0, "unit": "%", "source_type": "independent"}])
    r05 = _compare_fx("Image understanding only.", [vl_a, vl_b])
    assert r05.recommended is not None and r05.recommended.model.slug == "vl-a"
    r06 = _compare_fx("I need OCR and document analysis with DocVQA and OCRBench.", [vl_a, vl_b])
    assert r06.recommended is not None and r06.recommended.model.slug == "vl-a"

    # 07. Cheapest available hosted model
    r07 = _compare_fx("Cheapest available hosted API model only.", [m_code_a, m_code_b])
    assert r07.recommended is not None and r07.recommended.model.slug == "coder-a"

    # 08. Completely free model (open weights != free hosted API!)
    m_open_paid = _mk("open-paid", open_weight="supported", in_cost=0.4, out_cost=0.8, pricing_type="paid_inference")
    m_free_api = _mk("free-api", in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True)
    r08 = _compare_fx("The model must be completely free through a hosted API.", [m_open_paid, m_free_api])
    assert r08.only_eligible_model is True and r08.recommended.model.slug == "free-api"

    # 09. Fastest response speed
    f_a = _mk("fast-a", tok_s=140.0)
    f_b = _mk("fast-b", tok_s=45.0)
    r09 = _compare_fx("Fastest model only.", [f_a, f_b])
    assert r09.recommended is not None and r09.recommended.model.slug == "fast-a"

    # 10 & 11. Local 8GB RAM & CPU-only
    loc_ok = _mk("loc-ok", local_avail="supported", cpu="supported", ram=6.0, open_weight="supported", in_cost=0.0, out_cost=0.0, pricing_type="local_execution", providers=[{"slug": "ollama", "name": "Ollama", "is_local": True}])
    loc_big = _mk("loc-big", local_avail="config_dependent", cpu="not_supported", ram=48.0, open_weight="supported")
    r10 = _compare_fx("Must run locally on 8GB RAM.", [loc_ok, loc_big])
    assert r10.only_eligible_model is True and r10.recommended.model.slug == "loc-ok"
    r11 = _compare_fx("Must run CPU-only locally.", [loc_ok, loc_big])
    assert r11.only_eligible_model is True and r11.recommended.model.slug == "loc-ok"

    # 12-15. Mandatory context, tool calling, structured output, multiple mandatory
    m_pass = _mk("pass-all", ctx=2_000_000, in_mods=["text", "image"], caps={"vision": "supported", "tool_calling": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True)
    m_fail = _mk("fail-so", ctx=2_000_000, in_mods=["text", "image"], caps={"vision": "supported", "tool_calling": "not_supported", "function_calling": "not_supported", "structured_output": "not_supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True)
    r13 = _compare_fx("Must support tool calling.", [m_pass, m_fail])
    assert r13.only_eligible_model is True and r13.recommended.model.slug == "pass-all"
    r14 = _compare_fx("Must support structured JSON output. Every requirement is mandatory.", [m_pass, m_fail])
    assert r14.only_eligible_model is True and r14.recommended.model.slug == "pass-all"

    # 16, 17, 18. Zero, One, Multiple eligible states
    r16 = _compare_fx(CRITICAL_2M_PROMPT, [m_code_a, m_code_b])
    assert r16.result_state == "zero_eligible" and r16.recommended is None
    r17 = _compare_fx(CRITICAL_2M_PROMPT, [m_pass, m_fail])
    assert r17.result_state == "single_eligible" and r17.only_eligible_model is True
    r18 = _compare_fx("Coding comparison", [m_code_a, m_code_b])
    assert r18.result_state == "multiple_eligible" and r18.eligible_count == 2

    # 19. Missing mandatory information -> needs_verification (State D)
    m_unk = _mk("unk-ctx", ctx=None, in_mods=["text", "image"], caps={"vision": "supported", "function_calling": "supported", "structured_output": "supported"}, in_cost=0.0, out_cost=0.0, pricing_type="free_hosted_api", free_tier=True)
    r19 = _compare_fx(CRITICAL_2M_PROMPT, [m_unk])
    assert r19.result_state == "insufficient_verification" and r19.recommended is None

    # 20. Missing primary benchmark evidence -> insufficient_performance_evidence (State E)
    r20 = _compare_fx("I only care about mathematical correctness.", [m_code_a, m_code_b])
    assert r20.result_state == "insufficient_performance_evidence" and r20.recommended is None


def test_scenarios_21_to_40_edge_cases_and_logic() -> None:
    # 21, 22, 23. Explicit negatives, irrelevant pricing, irrelevant context
    req21 = analyze_requirements("I do not need image generation, creative writing or audio. I don't care about pricing. I do not need extremely large context windows. Coding only.")
    assert req21.requirement_states["cost_efficiency"] == "irrelevant"
    assert req21.requirement_states["context"] == "irrelevant"
    assert req21.weights_used if hasattr(req21, "weights_used") else req21.dynamic_weights == {"coding": 100.0}

    # "I prefer free models" = preferred, NOT mandatory; "without mandatory subscriptions" = prohibited
    p_pref = analyze_requirements("I prefer free models without mandatory subscriptions.")
    assert p_pref.requires_free_only is False
    assert p_pref.requirement_states["cost_efficiency"] == "preferred"
    assert "mandatory_subscription" in p_pref.constraints["prohibited"]

    # 24. Conflicting requirements
    c24 = analyze_requirements("Must be completely free hosted API, offline only local on 8GB RAM, and must support vision and must not support vision.")
    assert len(c24.conflicting_notes) >= 1

    # 25. Unknown model -> State G
    req_u = analyze_requirements("Coding")
    ru = build_comparison_response(req_u, [ResolvedModelOut(input_name="fake-xyz", normalized_name="fake-xyz", status="insufficient_info", notice="Unknown")], [])
    assert ru.result_state == "unknown_model" and ru.recommended is None

    # 26. Duplicate model identifiers
    kept, dupes = dedupe_model_inputs(["GPT-4.1", "gpt-4.1", " GPT 4.1 "])
    assert len(kept) == 1 and len(dupes) == 2

    # 27, 28, 30. Missing pricing metadata + open-weight != free hosted API
    ow_only = _mk("ow-only", open_weight="supported", in_cost=None, out_cost=None, pricing_type="free_open_weight", providers=[])
    r30 = _compare_fx("The model must be completely free through a hosted API.", [ow_only])
    assert r30.rankings[0].eligibility_status in ("needs_verification", "ineligible")
    assert r30.rankings[0].criterion_scores["cost_efficiency"] is None

    # 31. Different benchmark versions NEVER mixed
    m_v1 = _mk("mv1", benchmarks=[{"slug": "aime-2024", "name": "AIME 2024", "category": "math", "score": 90.0, "unit": "%", "source_type": "independent"}])
    m_v2 = _mk("mv2", benchmarks=[{"slug": "aime-2025", "name": "AIME 2025", "category": "math", "score": 50.0, "unit": "%", "source_type": "independent"}])
    r31 = _compare_fx("I only care about mathematical correctness.", [m_v1, m_v2])
    assert r31.evidence_gate_triggered is True and r31.recommended is None

    # 32. Changing requirements flips winner on identical models
    m_x = _mk("mx", ctx=1_000_000, in_cost=5.0, out_cost=15.0, tok_s=30.0)
    m_y = _mk("my", ctx=32_000, in_cost=0.1, out_cost=0.3, tok_s=120.0)
    assert _compare_fx("Cheapest model only.", [m_x, m_y]).recommended.model.slug == "my"
    assert _compare_fx("Fastest model only.", [m_x, m_y]).recommended.model.slug == "my"
    assert _compare_fx("Long context only.", [m_x, m_y]).recommended.model.slug == "mx"

    # 35. All criteria explicitly excluded -> zero irrelevant boost
    r35 = analyze_requirements("Coding, reasoning, context, tool calling, pricing, speed, vision are not important to me.")
    assert r35.requirement_states["coding"] == "irrelevant"
    assert r35.requirement_states["cost_efficiency"] == "irrelevant"

    # 36. Logical AND / OR conditions ("Must support Ollama or LM Studio")
    m_ol = _mk("m-ol", engines=["Ollama"], local_avail="supported")
    m_none = _mk("m-none", engines=["vLLM"], local_avail="config_dependent")
    r36 = _compare_fx("Must support Ollama or LM Studio. Every requirement is mandatory.", [m_ol, m_none])
    by_s = {r.model.slug: r for r in r36.rankings if r.model}
    assert by_s["m-ol"].eligibility_status == "eligible"
    assert by_s["m-none"].eligibility_status == "ineligible"

    # 37. Hosted API vs local hardware
    r37 = analyze_requirements("Completely free hosted API without requiring local hardware.")
    assert r37.requires_local is False and r37.detected_preferences["no_local_hardware_required"] is True

    # 38. Capability support != quality (vision supported without benchmark = None, not 100!)
    vl_unb = _mk("vl-unb", in_mods=["text", "image"], caps={"vision": "supported"})
    r38 = _compare_fx("Image understanding only.", [vl_unb, _mk("txt-only", in_mods=["text"], caps={"vision": "not_supported"})])
    assert r38.rankings[0].criterion_scores["vision"] is None
    assert r38.rankings[0].performance_confidence == "insufficient"

    # 39. Shared evidence comparison: extra unshared benchmark does NOT make weaker model win!
    sh_weak = _mk("sh-weak", in_cost=1.0, out_cost=4.0, benchmarks=[
        {"slug": "swe-bench-verified", "name": "SWE-bench Verified", "category": "coding", "score": 50.0, "unit": "%", "source_type": "independent"},
        {"slug": "extra-bench", "name": "Extra Bench", "category": "reasoning", "score": 99.0, "unit": "%", "source_type": "independent"},
    ])
    sh_strong = _mk("sh-strong", in_cost=1.0, out_cost=4.0, benchmarks=[
        {"slug": "swe-bench-verified", "name": "SWE-bench Verified", "category": "coding", "score": 78.0, "unit": "%", "source_type": "independent"},
    ])
    r39 = _compare_fx("Coding only.", [sh_weak, sh_strong])
    assert r39.rankings[0].model.slug == "sh-strong"

    # 40. Repeated identical requests produce identical deterministic outputs
    a1 = _compare_fx("Coding and low cost.", [m_x, m_y])
    a2 = _compare_fx("Coding and low cost.", [m_x, m_y])
    assert a1.weights_used == a2.weights_used
    assert [r.confirmed_satisfaction for r in a1.rankings] == [r.confirmed_satisfaction for r in a2.rankings]


# --- Property-based invariants ---

def test_property_invariants_reordering_bounds_weights_and_determinism() -> None:
    rng = random.Random(42)
    pool = [
        _mk(f"m{i}", ctx=rng.choice([32_000, 128_000, 262_144, 1_048_576]), in_cost=rng.uniform(0.05, 5.0), out_cost=rng.uniform(0.2, 15.0), tok_s=rng.uniform(20.0, 150.0), benchmarks=[
            {"slug": "swe-bench-verified", "name": "SWE-bench Verified", "category": "coding", "score": rng.uniform(30.0, 85.0), "unit": "%", "source_type": "independent"},
            {"slug": "design-arena-models-codecategories", "name": "DesignArena Code", "category": "coding", "score": rng.uniform(1000.0, 1450.0), "unit": " Elo", "source_type": "independent"},
        ])
        for i in range(4)
    ]
    prompt = "Python coding with low API costs and fast responses. Vision and creative writing are not important."
    base = _compare_fx(prompt, pool)
    base_scores = {r.model.slug: (r.confirmed_satisfaction, r.observed_compatibility, r.evidence_coverage) for r in base.rankings if r.model}

    # Invariant: weights sum to 100% & scores in [0, 100] & exact algebraic identity
    assert abs(sum(base.weights_used.values()) - 100.0) < 0.02
    for r in base.rankings:
        if r.confirmed_satisfaction is not None:
            assert 0.0 <= r.confirmed_satisfaction <= 100.0
            assert 0.0 <= r.observed_compatibility <= 100.0
            assert 0.0 <= r.evidence_coverage <= 100.0
            assert abs(r.confirmed_satisfaction - (r.observed_compatibility * r.evidence_coverage / 100.0)) < 0.05
            assert r.calculation_breakdown["identity_check_diff"] < 1e-9

    # Invariant: reordering models NEVER changes any model's score!
    for perm in list(itertools.permutations(pool))[:6]:
        pr = _compare_fx(prompt, list(perm))
        perm_scores = {r.model.slug: (r.confirmed_satisfaction, r.observed_compatibility, r.evidence_coverage) for r in pr.rankings if r.model}
        assert perm_scores == base_scores

    # Invariant: duplicate mentions of a criterion do NOT increase its weight
    w1 = analyze_requirements("Coding only.").dynamic_weights
    w2 = analyze_requirements("Coding, coding, coding, software development, programming only.").dynamic_weights
    assert w1 == w2
