"""Automated test suite covering all 12 real-world ModelMatch AI scenarios & API endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.services import resolver
from app.services.requirements import analyze_requirements

client = TestClient(app)


def _compare(requirements: str, models: list[str], allow_live: bool = False) -> dict:
    resp = client.post(
        "/api/v1/models/compare",
        json={"requirements": requirements, "models": models, "allow_live_lookup": allow_live},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_health_and_model_detail_endpoints() -> None:
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "healthy"
    assert "environment" in body
    assert body["database_connected"] is True
    assert body["models_count"] >= 10

    detail = client.get("/api/v1/models/google-gemini-2-5-pro")
    assert detail.status_code == 200
    assert detail.json()["canonical_id"] == "google/gemini-2.5-pro"

    benches = client.get("/api/v1/models/google-gemini-2-5-pro/benchmarks")
    assert benches.status_code == 200
    assert len(benches.json()) >= 1
    assert benches.json()[0]["name"] == "Aider Polyglot Benchmark"

    sources = client.get("/api/v1/models/google-gemini-2-5-pro/sources")
    assert sources.status_code == 200
    assert len(sources.json()) >= 1

    missing = client.get("/api/v1/models/does-not-exist-xyz")
    assert missing.status_code == 404


def test_scenario_01_best_coding_model() -> None:
    # Gemini 2.5 Pro has verified Aider Polyglot 83.1% + full reasoning/debugging/1M ctx
    data = _compare(
        "I am a Python developer building FastAPI apps who needs coding, debugging, large repositories, and tool calling.",
        ["GPT-4.1", "Gemini 2.5 Pro", "qwen2.5-coder:1.5b"],
    )
    top = data["rankings"][0]
    assert top["model"]["canonical_id"] == "google/gemini-2.5-pro"
    assert data["recommended"] is not None
    assert data["weights_used"]["coding"] > 20
    # qwen2.5-coder:1.5b should rank lowest for complex coding/debugging
    assert data["rankings"][-1]["model"]["canonical_id"] == "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def test_scenario_02_cheapest_suitable_model() -> None:
    data = _compare(
        "I need the cheapest affordable low-cost model for daily usage and coding.",
        ["Claude Sonnet 4.5", "DeepSeek V3", "GPT-4.1"],
    )
    top = data["rankings"][0]
    assert top["model"]["canonical_id"] == "deepseek/deepseek-chat"
    assert any(w["category"] == "budget" for w in data["alternative_winners"])


def test_scenario_03_mathematical_reasoning() -> None:
    data = _compare(
        "I need a model for mathematics, calculus proofs, and deep logical reasoning.",
        ["Claude Sonnet 4.5", "qwen2.5-coder:7b", "Mistral Small 3.1 24B"],
    )
    assert data["weights_used"]["math"] > 0
    assert data["weights_used"]["reasoning"] > 0
    assert data["rankings"][0]["model"]["canonical_id"] == "anthropic/claude-sonnet-4.5"


def test_scenario_04_local_model_8gb_ram_laptop() -> None:
    data = _compare(
        "I need a model that runs locally offline on my 8GB RAM laptop with zero API cost.",
        ["GPT-4.1", "meta-llama/Llama-3.3-70B-Instruct", "qwen2.5-coder:7b"],
    )
    top = data["rankings"][0]
    assert top["model"]["canonical_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert top["mandatory_failures"] == []

    # Cloud-only and 48GB Llama 3.3 70B must carry mandatory failure explanations
    by_id = {r["model"]["canonical_id"]: r for r in data["rankings"] if r["model"]}
    assert by_id["openai/gpt-4.1"]["mandatory_failures"]
    assert by_id["meta-llama/Llama-3.3-70B-Instruct"]["mandatory_failures"]
    assert any(w["category"] == "local" for w in data["alternative_winners"])


def test_scenario_05_autonomous_ai_agents() -> None:
    data = _compare(
        "I am building autonomous AI agents with tool calling, function calling, and reasoning.",
        ["Claude Sonnet 4.6", "qwen2.5-coder:1.5b", "Mistral Small 3.1 24B"],
    )
    assert data["rankings"][0]["model"]["canonical_id"] == "anthropic/claude-sonnet-4.6"
    assert any(w["category"] == "tools" for w in data["alternative_winners"])


def test_scenario_06_unknown_model_and_ssrf_url_rejection() -> None:
    data = _compare(
        "Coding comparison",
        ["GPT-4.1", "TotallyFakeModelXYZ-9999", "https://evil.example.com/model.json"],
        allow_live=False,
    )
    statuses = {it["input_name"]: it for it in data["identified_models"]}
    assert statuses["TotallyFakeModelXYZ-9999"]["status"] == "insufficient_info"
    assert "Insufficient verified information" in statuses["TotallyFakeModelXYZ-9999"]["notice"]
    assert statuses["https://evil.example.com/model.json"]["status"] == "insufficient_info"
    assert "URLs are not fetched" in statuses["https://evil.example.com/model.json"]["notice"]
    # Known model still ranks first cleanly
    assert data["rankings"][0]["model"]["canonical_id"] == "openai/gpt-4.1"


def test_scenario_07_duplicate_model_names_removed() -> None:
    data = _compare(
        "General purpose comparison",
        ["GPT-4.1", " gpt-4.1 ", "DeepSeek V3", "DEEPSEEK_V3"],
    )
    assert len(data["identified_models"]) == 2
    assert len(data["duplicates_removed"]) == 2


def test_scenario_08_compare_ten_models() -> None:
    ten_models = [
        "GPT-4.1",
        "GPT-4.1 Mini",
        "Claude Sonnet 4.5",
        "Claude Sonnet 4.6",
        "Gemini 2.5 Pro",
        "DeepSeek V3",
        "qwen2.5-coder:7b",
        "qwen2.5-coder:1.5b",
        "meta-llama/Llama-3.3-70B-Instruct",
        "mistralai/mistral-small-3.1-24b-instruct",
    ]
    data = _compare("Coding and debugging across large repositories", ten_models)
    assert len(data["identified_models"]) == 10
    assert len(data["rankings"]) == 10
    assert all(r["model"] is not None for r in data["rankings"])


def test_scenario_09_changing_requirements_flips_rankings() -> None:
    pair = ["Claude Sonnet 4.5", "DeepSeek V3", "qwen2.5-coder:7b"]

    math_res = _compare("Mathematics proofs and deep logical reasoning with high accuracy.", pair)
    cheap_res = _compare("Cheapest ultra low-cost daily usage API model.", pair)
    local_res = _compare("Must run locally offline on an 8GB RAM laptop with free only $0 cost.", pair)

    assert math_res["rankings"][0]["model"]["canonical_id"] == "anthropic/claude-sonnet-4.5"
    assert cheap_res["rankings"][0]["model"]["canonical_id"] == "deepseek/deepseek-chat"
    assert local_res["rankings"][0]["model"]["canonical_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"


def test_scenario_10_external_services_unavailable_graceful(monkeypatch) -> None:
    def boom_or() -> list[dict]:
        return []

    def boom_hf(_repo: str) -> None:
        return None

    monkeypatch.setattr(resolver, "_fetch_openrouter_catalog", boom_or)
    monkeypatch.setattr(resolver, "_fetch_hf_model", boom_hf)

    data = _compare(
        "Coding comparison",
        ["GPT-4.1", "nonexistent-org/nonexistent-model-xyz"],
        allow_live=True,
    )
    assert data["rankings"][0]["model"]["canonical_id"] == "openai/gpt-4.1"
    unknown = next(it for it in data["identified_models"] if "nonexistent" in it["input_name"])
    assert unknown["status"] == "insufficient_info"


def test_scenario_11_incomplete_benchmark_evidence_never_fabricated() -> None:
    data = _compare("General coding", ["GPT-4.1", "DeepSeek V3"])
    bench_sec = next(s for s in data["comparison_sections"] if s["id"] == "benchmarks")
    assert bench_sec["rows"][0]["values"] == [
        "Verified benchmark data unavailable",
        "Verified benchmark data unavailable",
    ]
    assert bench_sec["rows"][0]["best_indices"] == []
    # Speed is never fabricated either
    for r in data["rankings"]:
        assert r["criterion_scores"]["speed"] is None


def test_scenario_12_conflicting_requirements_flagged() -> None:
    res = analyze_requirements(
        "I need a free only model with high accuracy and long context for large repositories on my 8GB RAM laptop."
    )
    assert len(res.conflicting_notes) >= 1

    cmp_data = _compare(
        "Offline only free only model for my 8GB RAM laptop that supports image understanding.",
        ["GPT-4.1", "qwen2.5-coder:7b"],
    )
    # GPT-4.1 fails offline/local; qwen2.5-coder:7b is text-only (fails vision)
    assert cmp_data["recommended"] is None
    assert cmp_data["insufficient_evidence_warning"] is not None
    assert all(r["mandatory_failures"] for r in cmp_data["rankings"] if r["model"])


def test_recommend_identify_resolve_and_analyze_endpoints() -> None:
    a = client.post("/api/v1/requirements/analyze", json={"text": "Fast cheap Python coding without vision"})
    assert a.status_code == 200
    tags = {t["key"]: t["priority"] for t in a.json()["tags"]}
    assert tags["vision"] == "excluded"

    ident = client.post("/api/v1/models/identify", json={"models": ["GPT-4.1", "qwen2.5-coder:7b"], "allow_live_lookup": False})
    assert ident.status_code == 200
    assert len(ident.json()) == 2

    resv = client.post("/api/v1/models/resolve", json={"models": ["DeepSeek V3"], "allow_live_lookup": False})
    assert resv.status_code == 200
    assert resv.json()[0]["status"] == "identified"

    rec = client.post(
        "/api/v1/models/recommend",
        json={"requirements": "Coding", "models": ["GPT-4.1", "DeepSeek V3"], "allow_live_lookup": False},
    )
    assert rec.status_code == 200
    assert "recommended" in rec.json()

    too_few = client.post("/api/v1/models/compare", json={"requirements": "Coding", "models": ["GPT-4.1", "gpt-4.1"]})
    assert too_few.status_code == 400


# --- Regression tests for original user prompt, resolver enrichment, continuous cost, and preference shifts ---

ORIGINAL_USER_PROMPT = (
    "I am building full-stack web applications with Python, FastAPI, Next.js, and PostgreSQL. "
    "I need a model that can understand large codebases, generate production-ready code, "
    "debug complex errors, implement new features and optimize existing applications. "
    "It should support tool calling, terminal execution through AI agents, multi-step reasoning "
    "and long-context conversations. I prefer high coding accuracy, fast responses, minimal "
    "hallucinations and low API costs. My main priority is coding performance and autonomous problem-solving."
)

MOCK_OR_CATALOG = [
    {
        "id": "qwen/qwen3-coder",
        "canonical_slug": "qwen/qwen3-coder-480b-a35b-07-25",
        "hugging_face_id": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
        "is_open_weight": True,
        "name": "Qwen: Qwen3 Coder 480B A35B",
        "description": "Mixture-of-Experts (MoE) code generation model optimized for agentic coding and function calling.",
        "context_length": 262144,
        "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"], "tokenizer": "Qwen3"},
        "pricing": {"prompt": "0.0000003", "completion": "0.000001", "input_cache_read": "0.0000001"},
        "top_provider": {"context_length": 262144, "max_completion_tokens": 65536},
        "supported_parameters": ["response_format", "structured_outputs", "tool_choice", "tools"],
        "knowledge_cutoff": "2025-06-30",
        "benchmarks": {
            "design_arena": [
                {"arena": "models", "category": "codecategories", "elo": 1184, "win_rate": 61.3, "rank": 111},
                {"arena": "models", "category": "website", "elo": 1196, "win_rate": 61.4, "rank": 111},
                {"arena": "models", "category": "gamedev", "elo": 1039, "win_rate": 59.3, "rank": 122},
            ],
            "artificial_analysis": {"openness_index": 44, "coding_agent_index": None},
        },
    },
    {
        "id": "deepseek/deepseek-v4.1-flash-1214",
        "canonical_slug": "deepseek/deepseek-v4.1-flash-20261214",
        "hugging_face_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "is_open_weight": True,
        "name": "DeepSeek: DeepSeek V4.1 Flash 1214",
        "description": "Update for coding agents and computer use with parallel tool calls.",
        "context_length": 1048576,
        "architecture": {"modality": "text+image->text", "input_modalities": ["text", "image"], "output_modalities": ["text"], "tokenizer": "DeepSeek"},
        "pricing": {
            "prompt": "0.0000003",
            "completion": "0.0000012",
            "input_cache_read": "0.000000006",
            "overrides": [
                {"utc_days": ["saturday", "sunday"], "prompt": "0.00000015", "completion": "0.0000006", "input_cache_read": "0.000000003"},
            ],
        },
        "top_provider": {"context_length": 1048576, "max_completion_tokens": 393216},
        "supported_parameters": ["include_reasoning", "parallel_tool_calls", "reasoning", "response_format", "structured_outputs", "tool_choice", "tools"],
        "reasoning": {"mandatory": False, "default_enabled": True, "supported_efforts": ["max", "high", "low", "none"], "default_effort": "high"},
        "benchmarks": {
            "design_arena": [
                {"arena": "models", "category": "codecategories", "elo": 1383, "win_rate": 55.8, "rank": 19},
                {"arena": "models", "category": "website", "elo": 1364, "win_rate": 57.3, "rank": 17},
                {"arena": "models", "category": "gamedev", "elo": 1302, "win_rate": 53.6, "rank": 18},
            ],
            "artificial_analysis": {"intelligence_index": 40, "coding_agent_index": 49, "openness_index": 44},
        },
    },
]

MOCK_HF_CARDS = {
    "Qwen/Qwen3-Coder-480B-A35B-Instruct": {"cardData": {"license": "apache-2.0"}, "safetensors": {"total": 480154875392}},
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": {"cardData": {"license": "mit"}, "safetensors": {"total": 763205315794}},
}


def test_requirements_extraction_natural_language_and_negations() -> None:
    res = analyze_requirements(ORIGINAL_USER_PROMPT)
    by_key = {t.key: t for t in res.tags}
    assert "cost_efficiency" in by_key
    assert "long_context" in by_key
    assert "high_accuracy" in by_key
    assert "code_generation" in by_key
    assert "speed" in by_key
    assert by_key["software_development"].priority == "high"
    assert by_key["ai_agents"].priority == "high"
    assert res.requires_low_cost is True
    assert res.dynamic_weights["cost_efficiency"] >= 10.0
    assert res.workload_profile["cached_input_share"] >= 0.5

    neg = analyze_requirements("Python coding with long-context and cost-effective pricing; speed doesn't matter and no vision.")
    neg_by_key = {t.key: t.priority for t in neg.tags}
    assert neg_by_key["speed"] == "excluded"
    assert neg_by_key["vision"] == "excluded"
    assert "speed" not in neg.dynamic_weights
    assert "vision" not in neg.dynamic_weights
    assert neg_by_key["long_context"] != "excluded"
    assert neg_by_key["cost_efficiency"] != "excluded"


def test_regression_original_prompt_two_models_enriched_and_honest(monkeypatch) -> None:
    # Force refresh on cached live records so the mocked v2 OpenRouter + HF payloads are exercised
    monkeypatch.setattr(resolver, "_fetch_openrouter_catalog", lambda: MOCK_OR_CATALOG)
    monkeypatch.setattr(resolver, "_fetch_hf_model", lambda repo: MOCK_HF_CARDS.get(repo))
    monkeypatch.setattr(resolver, "_needs_schema_refresh", lambda m, _now: m.source_origin != "curated_seed")

    data = _compare(
        ORIGINAL_USER_PROMPT,
        ["qwen/qwen3-coder", "deepseek/deepseek-v4.1-flash-1214"],
        allow_live=True,
    )

    by_id = {r["model"]["canonical_id"]: r for r in data["rankings"] if r["model"]}
    ds = by_id["deepseek/deepseek-v4.1-flash-1214"]
    qw = by_id["qwen/qwen3-coder"]

    # Enriched OpenRouter + HF metadata preserved
    assert ds["model"]["developer"] == "DeepSeek"
    assert ds["model"]["open_weight"] == "supported"
    assert ds["model"]["license_name"] == "mit"
    assert ds["model"]["hugging_face_id"] == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert len(ds["model"]["pricing_overrides"]) >= 1
    assert ds["model"]["reasoning_config"]["default_enabled"] is True

    assert qw["model"]["open_weight"] == "supported"
    assert qw["model"]["license_name"] == "apache-2.0"
    assert "480" in (qw["model"]["parameter_count_label"] or "")
    assert "A35B" in (qw["model"]["parameter_count_label"] or "")
    assert qw["best_use_case"] != "General purpose"

    # Comparable benchmarks genuinely used (never fabricated, never missing!)
    assert len(data["comparable_benchmarks"]) >= 3
    assert ds["criterion_evidence"]["coding"] == "comparable_benchmark"
    assert qw["criterion_evidence"]["coding"] == "comparable_benchmark"
    assert ds["criterion_scores"]["coding"] > qw["criterion_scores"]["coding"]

    # Feature flags are NEVER treated as 100% measured performance/accuracy;
    # Artificial Analysis intelligence_index (40) is used for reasoning when available (single-model benchmark),
    # while tool_calling has only an API flag so it stays capped at 60.0 ("feature_availability_only").
    assert ds["criterion_evidence"]["tool_calling"] == "feature_availability_only"
    assert ds["criterion_scores"]["tool_calling"] == 60.0
    assert qw["criterion_evidence"]["tool_calling"] == "feature_availability_only"
    assert qw["criterion_scores"]["tool_calling"] == 60.0
    assert ds["criterion_evidence"]["reasoning"] == "published_benchmark_single"
    assert ds["criterion_scores"]["reasoning"] == 40.0
    assert ds["criterion_scores"]["debugging"] is None
    assert ds["criterion_scores"]["speed"] is None

    # Four separated metrics & no inflated near-perfect overall compatibility while primary criteria are unverified
    assert ds["confirmed_satisfaction"] < 80.0
    assert ds["match_score"] == ds["confirmed_satisfaction"]
    assert ds["observed_compatibility"] > ds["confirmed_satisfaction"]
    assert ds["evidence_coverage"] < 80.0
    assert ds["confidence"] == "low"
    assert "debugging" in ds["unverified_primary_requirements"]

    # No contradictory "No major verified gaps" summary when gaps exist
    assert "no major verified gaps" not in ds["main_weakness"].lower()
    assert "no major verified gaps" not in data["final_verdict"].lower()
    assert "unverified" in data["recommendation_summary"].lower()

    # Workload-based continuous cost differentiates models (not tied at 86!)
    assert ds["criterion_scores"]["cost_efficiency"] != qw["criterion_scores"]["cost_efficiency"]
    assert ds["offpeak_cost_per_workload"] is not None
    assert ds["offpeak_cost_per_workload"] < ds["effective_cost_per_workload"]

    # Assert exact math identity: confirmed_satisfaction == observed_compatibility * evidence_coverage / 100
    for r in data["rankings"]:
        if r["model"] and r["confirmed_satisfaction"] is not None:
            lhs = r["confirmed_satisfaction"]
            rhs = r["observed_compatibility"] * r["evidence_coverage"] / 100.0
            assert abs(lhs - rhs) < 0.05, f"Identity failed for {r['input_name']}: {lhs} vs {rhs}"
            assert r["calculation_breakdown"]["identity_check_diff"] < 1e-9

    # Budget winner now appears because "low API costs" is properly detected
    assert any(w["category"] == "budget" for w in data["alternative_winners"])


MOCK_NEMOTRON_V32_CATALOG = [
    {
        "id": "nvidia/nemotron-3.5-super-vl:free",
        "canonical_slug": "nvidia/nemotron-3.5-super-vl-20261015",
        "hugging_face_id": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "is_open_weight": True,
        "name": "NVIDIA: Nemotron 3.5 Super VL (free)",
        "context_length": 1000000,
        "top_provider": {"context_length": 1000000, "max_completion_tokens": 131072},
        "architecture": {"modality": "text+image+video->text", "input_modalities": ["text", "image", "video"], "output_modalities": ["text"], "tokenizer": "Other"},
        "pricing": {"prompt": "0", "completion": "0"},
        "supported_parameters": ["include_reasoning", "reasoning", "response_format", "structured_outputs", "tool_choice", "tools"],
        "benchmarks": {
            "design_arena": [
                {"arena": "agents", "category": "fullstack", "elo": 1098, "win_rate": 21.7, "rank": 59},
                {"arena": "agents", "category": "mobileapps", "elo": 1142, "win_rate": 40.1, "rank": 53},
                {"arena": "models", "category": "3d", "elo": 1042, "win_rate": 24.9, "rank": 115},
                {"arena": "models", "category": "codecategories", "elo": 1187, "win_rate": 30.7, "rank": 108},
                {"arena": "models", "category": "dataviz", "elo": 1100, "win_rate": 28.3, "rank": 109},
                {"arena": "models", "category": "gamedev", "elo": 1041, "win_rate": 25.9, "rank": 121},
                {"arena": "models", "category": "uicomponent", "elo": 1131, "win_rate": 31.7, "rank": 89},
                {"arena": "models", "category": "website", "elo": 1204, "win_rate": 33.9, "rank": 109},
            ],
            "artificial_analysis": {"intelligence_index": 13, "openness_index": 83, "coding_index": None, "coding_agent_index": None},
        },
    },
    {
        "id": "deepseek/deepseek-v3.2",
        "canonical_slug": "deepseek/deepseek-v3.2-20251201",
        "hugging_face_id": "deepseek-ai/DeepSeek-V3.2",
        "is_open_weight": True,
        "name": "DeepSeek: DeepSeek V3.2",
        "context_length": 163840,
        "top_provider": {"context_length": 163840, "max_completion_tokens": 147456},
        "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"], "tokenizer": "DeepSeek"},
        "pricing": {"prompt": "0.00000026", "completion": "0.00000038", "input_cache_read": "0.00000013"},
        "supported_parameters": ["include_reasoning", "parallel_tool_calls", "reasoning", "response_format", "structured_outputs", "tool_choice", "tools"],
        "benchmarks": {
            "design_arena": [
                {"arena": "models", "category": "3d", "elo": 1068, "win_rate": 49.5, "rank": 106},
                {"arena": "models", "category": "codecategories", "elo": 1205, "win_rate": 49.3, "rank": 102},
                {"arena": "models", "category": "dataviz", "elo": 1149, "win_rate": 48.1, "rank": 89},
                {"arena": "models", "category": "gamedev", "elo": 1066, "win_rate": 45.9, "rank": 114},
                {"arena": "models", "category": "uicomponent", "elo": 1127, "win_rate": 46.7, "rank": 92},
                {"arena": "models", "category": "website", "elo": 1215, "win_rate": 50.1, "rank": 100},
            ],
            "artificial_analysis": {"intelligence_index": None, "multilingual_index": 87, "coding_index": None, "coding_agent_index": None},
        },
    },
]

MOCK_NEMOTRON_V32_HF = {
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": {"cardData": {"license": "other"}, "safetensors": {"total": 120000000000}},
    "deepseek-ai/DeepSeek-V3.2": {"cardData": {"license": "mit"}, "safetensors": {"total": 685000000000}},
}


def test_negative_phrases_dispositions_and_tradeoffs() -> None:
    # Exact sentence from user request
    s = analyze_requirements("Image generation, creative writing and multimedia capabilities are not important to me.")
    by_k = {t.key: t for t in s.tags}
    assert by_k["image_generation"].disposition == "irrelevant"
    assert by_k["writing"].disposition == "irrelevant"
    assert by_k["multimedia"].disposition == "irrelevant"
    assert "image_generation" not in s.dynamic_weights
    assert "writing" not in s.dynamic_weights
    assert "multimedia" not in s.dynamic_weights
    assert "vision" not in s.dynamic_weights

    # All required phrasings
    phrases = [
        ("I don't need vision", "vision", "irrelevant"),
        ("Ignore multimedia", "multimedia", "irrelevant"),
        ("Speed is not necessary", "speed", "irrelevant"),
        ("Long context doesn't matter", "long_context", "irrelevant"),
        ("No preference on open weights", "open_weight", "irrelevant"),
        ("I can sacrifice speed", "speed", "low"),
        ("Vision is less important", "vision", "low"),
        ("Tool calling only if available", "tool_calling", "conditional"),
        ("Must not support image generation", "image_generation", "prohibited"),
    ]
    for txt, key, expected in phrases:
        res = analyze_requirements(txt)
        tmap = {t.key: t.disposition for t in res.tags}
        assert tmap.get(key) == expected, f"Expected {key}={expected} for {txt!r}, got {tmap}"

    # Tradeoff sentence: willing to sacrifice response speed for better coding accuracy
    tr = analyze_requirements(
        "I am willing to sacrifice response speed for better coding accuracy. "
        "My highest priorities are coding, debugging, and autonomous AI agents."
    )
    tdisp = {t.key: t.disposition for t in tr.tags}
    assert tdisp["speed"] == "low"
    assert tdisp["software_development"] == "high"
    assert tdisp["code_debugging"] == "high"
    assert tdisp["ai_agents"] == "high"
    assert tr.dynamic_weights["coding"] > tr.dynamic_weights["speed"] * 4

    # Irrelevant vs prohibited distinction
    irr = analyze_requirements("Coding assistant. Image generation is not important.")
    proh = analyze_requirements("Coding assistant. Must not support vision.")
    assert "image_generation" in irr.constraints["irrelevant"]
    assert "image_generation" not in irr.constraints["prohibited"]
    assert "vision" in proh.constraints["prohibited"]
    assert "vision" not in proh.constraints["irrelevant"]


def test_nemotron_vs_deepseek_v32_exclusions_and_reversal(monkeypatch) -> None:
    monkeypatch.setattr(resolver, "_fetch_openrouter_catalog", lambda: MOCK_NEMOTRON_V32_CATALOG)
    monkeypatch.setattr(resolver, "_fetch_hf_model", lambda repo: MOCK_NEMOTRON_V32_HF.get(repo))
    monkeypatch.setattr(resolver, "_needs_schema_refresh", lambda m, _now: m.source_origin != "curated_seed")

    pair = ["nvidia/nemotron-3.5-super-vl:free", "deepseek/deepseek-v3.2"]

    # 1. Coding prompt + exact excluded sentence
    coding_prompt = (
        "Image generation, creative writing and multimedia capabilities are not important to me. "
        "I am willing to sacrifice response speed for better coding accuracy. "
        "My highest priorities are coding, debugging, and autonomous AI agents with low API costs."
    )
    c_res = _compare(coding_prompt, pair, allow_live=True)
    for k in ("image_generation", "writing", "multimedia", "vision", "local_execution"):
        assert c_res["weights_used"].get(k, 0.0) == 0.0

    # Hosted API comparison must NOT cite self-hosting hardware or text-only vision limitations
    assert all(s["id"] != "local" for s in c_res["comparison_sections"])
    c_by_id = {r["model"]["canonical_id"]: r for r in c_res["rankings"]}
    ds = c_by_id["deepseek/deepseek-v3.2"]
    nm = c_by_id["nvidia/nemotron-3.5-super-vl:free"]

    for lim in ds["limitations"] + nm["limitations"]:
        low = lim.lower()
        assert "self-host" not in low and "multi-gpu" not in low and "server hardware" not in low
        assert "text-only" not in low and "image/vision" not in low

    # Benchmark relevance: coding uses models arena only (6 shared), agentic uses agents arena (Nemotron single),
    # debugging is strictly unverified (intelligence_index NEVER substituted for debugging; disclosed as indirect evidence!)
    assert len(ds["benchmark_mappings"]["coding"]) == 6
    assert ds["criterion_scores"]["coding"] > nm["criterion_scores"]["coding"]
    assert ds["criterion_scores"]["debugging"] is None
    assert nm["criterion_scores"]["debugging"] is None
    assert any("indirect evidence" in n.lower() for n in nm["indirect_evidence_notes"])

    # Exact math identity & provisional recommendation (since debugging is unverified critical priority!)
    assert c_res["recommendation_status"] == "provisional"
    assert "definitive winner" in c_res["recommendation_summary"].lower() or "provisional" in c_res["recommendation_summary"].lower()
    for r in (ds, nm):
        rhs = r["observed_compatibility"] * r["evidence_coverage"] / 100.0
        assert abs(r["confirmed_satisfaction"] - rhs) < 0.05
        assert r["calculation_breakdown"]["identity_check_diff"] < 1e-9

    # 2. Reverse requirements: prioritize vision & multimedia instead of coding
    vision_prompt = (
        "My highest priorities are image understanding and multimedia capabilities including video analysis. "
        "Coding is not important to me."
    )
    v_res = _compare(vision_prompt, pair, allow_live=False)
    assert v_res["weights_used"].get("coding", 0.0) == 0.0
    assert v_res["weights_used"].get("vision", 0.0) > 20.0
    assert v_res["weights_used"].get("multimedia", 0.0) > 20.0

    # Nemotron 3.5 Super VL (free) is the ONLY eligible model (high eligibility confidence,
    # insufficient performance confidence because MMMU/MathVista/OCRBench/ChartQA/DocVQA/ScreenSpot are missing!).
    # DeepSeek V3.2 is marked ineligible with N/A (None) instead of fabricated 0.0 performance scores!
    assert v_res["only_eligible_model"] is True
    assert v_res["eligible_count"] == 1
    assert v_res["ineligible_count"] == 1
    assert v_res["recommendation_status"] == "single_eligible"
    assert "Only eligible model among your selections." in v_res["recommendation_summary"]
    assert v_res["alternative_winners"] == []

    nm_v = v_res["rankings"][0]
    ds_v = v_res["rankings"][1]
    assert nm_v["model"]["canonical_id"] == "nvidia/nemotron-3.5-super-vl:free"
    assert nm_v["eligible"] is True
    assert nm_v["eligibility_confidence"] == "high"
    assert nm_v["performance_confidence"] == "insufficient"
    assert nm_v["confidence"] == "insufficient"
    assert nm_v["criterion_scores"]["vision"] is None
    assert nm_v["criterion_evidence"]["vision"] == "capability_only_unbenchmarked"
    assert nm_v["confirmed_satisfaction"] is None
    assert any("indirect evidence" in n.lower() for n in nm_v["indirect_evidence_notes"])

    assert ds_v["model"]["canonical_id"] == "deepseek/deepseek-v3.2"
    assert ds_v["eligible"] is False
    assert ds_v["eligibility_confidence"] == "high"
    assert ds_v["criterion_scores"]["vision"] is None
    assert ds_v["criterion_evidence"]["vision"] == "unsupported_ineligible"
    assert ds_v["criterion_scores"]["multimedia"] is None
    assert ds_v["criterion_evidence"]["multimedia"] == "unsupported_ineligible"


def test_different_preferences_shift_winners_and_cost_on_same_models(monkeypatch) -> None:
    monkeypatch.setattr(resolver, "_fetch_openrouter_catalog", lambda: MOCK_OR_CATALOG)
    monkeypatch.setattr(resolver, "_fetch_hf_model", lambda repo: MOCK_HF_CARDS.get(repo))
    monkeypatch.setattr(resolver, "_needs_schema_refresh", lambda _m, _now: False)

    pair = ["qwen/qwen3-coder", "deepseek/deepseek-v4.1-flash-1214"]

    # 1. Agentic / long-context coding (60% cached input): DeepSeek has lower effective cost due to $0.006 cache rate
    agent_res = _compare(
        "AI agents for coding over large codebases with long-context conversations and low API costs.",
        pair,
        allow_live=False,
    )
    agent_by_id = {r["model"]["canonical_id"]: r for r in agent_res["rankings"]}
    assert (
        agent_by_id["deepseek/deepseek-v4.1-flash-1214"]["effective_cost_per_workload"]
        < agent_by_id["qwen/qwen3-coder"]["effective_cost_per_workload"]
    )
    budget_agent = next(w for w in agent_res["alternative_winners"] if w["category"] == "budget")
    assert budget_agent["model_name"] == "DeepSeek V4.1 Flash 1214"

    # 2. Content writing / heavy uncached output (10% cached input, 1.5x output): Qwen3 Coder is cheaper!
    writing_res = _compare(
        "Daily content writing, drafting articles, and blog posts with low API costs and affordable budget.",
        pair,
        allow_live=False,
    )
    writing_by_id = {r["model"]["canonical_id"]: r for r in writing_res["rankings"]}
    assert (
        writing_by_id["qwen/qwen3-coder"]["effective_cost_per_workload"]
        < writing_by_id["deepseek/deepseek-v4.1-flash-1214"]["effective_cost_per_workload"]
    )
    budget_writing = next(w for w in writing_res["alternative_winners"] if w["category"] == "budget")
    assert budget_writing["model_name"] == "Qwen3 Coder 480B A35B"

    # 3. Direct ranking flip test on the same two models (universal check: no hardcoded model bias!)
    # When user strictly excludes coding benchmarks, reasoning, vision, and long context and only cares about
    # low-cost content generation (output-heavy uncached), Qwen3 Coder MUST rank #1 above DeepSeek!
    pure_budget_out = _compare(
        "Content writing and drafting articles; affordable low API costs. No vision, exclude coding, reasoning not required, long context not required, tool calling not required.",
        pair,
        allow_live=False,
    )
    assert pure_budget_out["rankings"][0]["model"]["canonical_id"] == "qwen/qwen3-coder"
    assert agent_res["rankings"][0]["model"]["canonical_id"] == "deepseek/deepseek-v4.1-flash-1214"


def test_universal_benchmark_unit_isolation() -> None:
    from app.schemas.api import ModelOut, ResolvedModelOut
    from app.services.ranker import build_comparison_response

    # Model A has both Elo and % coding benchmarks; Model B only has %.
    # Engine must ONLY use the shared % benchmark and never mix Elo with %.
    m_a = ModelOut(
        slug="alpha-x",
        name="Alpha X",
        canonical_id="org/alpha-x",
        context_window=128000,
        benchmarks=[
            {"slug": "bench-pct", "name": "Bench Pct", "category": "coding", "score": 60.0, "unit": "%", "source_type": "independent"},
            {"slug": "bench-elo", "name": "Bench Elo", "category": "coding", "score": 1500.0, "unit": " Elo", "source_type": "independent"},
        ],
    )
    m_b = ModelOut(
        slug="beta-y",
        name="Beta Y",
        canonical_id="org/beta-y",
        context_window=128000,
        benchmarks=[
            {"slug": "bench-pct", "name": "Bench Pct", "category": "coding", "score": 80.0, "unit": "%", "source_type": "independent"},
        ],
    )
    req = analyze_requirements("Coding benchmark comparison")
    res = build_comparison_response(
        req,
        [
            ResolvedModelOut(input_name="Alpha X", normalized_name="alpha-x", status="identified", model=m_a),
            ResolvedModelOut(input_name="Beta Y", normalized_name="beta-y", status="identified", model=m_b),
        ],
        [],
    )
    assert res.rankings[0].model is not None and res.rankings[0].model.slug == "beta-y"
    by_slug = {r.model.slug: r for r in res.rankings if r.model}
    assert by_slug["alpha-x"].criterion_scores["coding"] == 60.0
    assert by_slug["beta-y"].criterion_scores["coding"] == 80.0
    assert by_slug["alpha-x"].criterion_evidence["coding"] == "comparable_benchmark"


# --- Universal 7-state requirement engine, evidence gate, shared metrics & 10-scenario matrix ---

MATH_ONLY_PROMPT = (
    "Free availability is not important to me. "
    "I do not need extremely large context windows. "
    "I am willing to accept higher API costs. "
    "I am willing to sacrifice speed for accuracy. "
    "I only care about mathematical correctness."
)


def test_mathematics_only_contextual_parsing_and_evidence_gate(monkeypatch) -> None:
    monkeypatch.setattr(resolver, "_needs_schema_refresh", lambda _m, _now: False)

    req = analyze_requirements(MATH_ONLY_PROMPT)
    states = req.requirement_states
    assert req.exclusive_focus is True
    assert states["math"] == "mandatory"
    assert states["context"] == "irrelevant"
    assert states["cost_efficiency"] == "irrelevant"
    assert states["speed"] == "low_priority"
    assert states["vision"] == "unspecified"
    assert states["tool_calling"] == "unspecified"
    assert states["agentic"] == "unspecified"
    assert req.requires_free_only is False
    assert req.requires_low_cost is False
    assert req.requires_long_context is False

    # Dynamic weight normalization: ONLY mathematics gets weight (exact 100.0%)!
    assert req.dynamic_weights == {"math": 100.0}
    assert round(sum(req.dynamic_weights.values()), 2) == 100.0

    # Run against live-cached Nemotron vs DeepSeek V3.2 (neither has math benchmarks)
    res = _compare(MATH_ONLY_PROMPT, ["nvidia/nemotron-3.5-super-vl:free", "deepseek/deepseek-v3.2"], allow_live=False)
    assert res["evidence_gate_triggered"] is True
    assert res["recommended"] is None
    assert res["recommendation_status"] == "insufficient_evidence"
    assert "Insufficient comparable mathematics evidence." in res["recommendation_summary"]
    assert res["weights_used"] == {"math": 100.0}
    # No leaked alternative winners for irrelevant/unspecified criteria!
    assert res["alternative_winners"] == []
    # Specs & secondary comparison tables are still displayed separately
    assert any(s["id"] == "technical" for s in res["comparison_sections"])
    assert any(s["id"] == "pricing" for s in res["comparison_sections"])
    # Website/design benchmarks MUST NOT be mapped into mathematics
    for r in res["rankings"]:
        assert r["benchmark_mappings"].get("math") is None
        assert r["shared_evidence_coverage"] == 0.0
        assert r["shared_metrics_performance"] is None
        assert len(r["missing_primary_evidence"]) >= 1


def test_math_version_compatibility_and_gate_opens_on_shared_aime() -> None:
    from app.schemas.api import ModelOut, ResolvedModelOut
    from app.services.ranker import build_comparison_response

    # Case 1: Incompatible benchmark versions (AIME 2024 vs AIME 2025) -> gate MUST still trigger!
    m1_inc = ModelOut(
        slug="m1", name="Model One", canonical_id="org/m1",
        benchmarks=[{"slug": "aime-2024", "name": "AIME 2024", "category": "math", "score": 80.0, "unit": "%", "source_type": "independent"}],
    )
    m2_inc = ModelOut(
        slug="m2", name="Model Two", canonical_id="org/m2",
        benchmarks=[{"slug": "aime-2025", "name": "AIME 2025", "category": "math", "score": 70.0, "unit": "%", "source_type": "independent"}],
    )
    req = analyze_requirements("I only care about mathematical correctness.")
    r_inc = build_comparison_response(
        req,
        [
            ResolvedModelOut(input_name="m1", normalized_name="m1", status="identified", model=m1_inc),
            ResolvedModelOut(input_name="m2", normalized_name="m2", status="identified", model=m2_inc),
        ],
        [],
    )
    assert r_inc.evidence_gate_triggered is True
    assert r_inc.recommended is None
    assert "Insufficient comparable mathematics evidence." in r_inc.recommendation_summary

    # Case 2: Compatible shared benchmark (both AIME 2025 + MATH-500) -> gate OPENS and picks real math winner!
    m1_ok = ModelOut(
        slug="m1", name="Model One", canonical_id="org/m1",
        benchmarks=[
            {"slug": "aime-2025", "name": "AIME 2025", "category": "math", "score": 65.0, "unit": "%", "source_type": "independent"},
            {"slug": "math-500", "name": "MATH-500", "category": "math", "score": 90.0, "unit": "%", "source_type": "independent"},
        ],
    )
    m2_ok = ModelOut(
        slug="m2", name="Model Two", canonical_id="org/m2",
        benchmarks=[
            {"slug": "aime-2025", "name": "AIME 2025", "category": "math", "score": 85.0, "unit": "%", "source_type": "independent"},
            {"slug": "math-500", "name": "MATH-500", "category": "math", "score": 96.0, "unit": "%", "source_type": "independent"},
        ],
    )
    r_ok = build_comparison_response(
        req,
        [
            ResolvedModelOut(input_name="m1", normalized_name="m1", status="identified", model=m1_ok),
            ResolvedModelOut(input_name="m2", normalized_name="m2", status="identified", model=m2_ok),
        ],
        [],
    )
    assert r_ok.evidence_gate_triggered is False
    assert r_ok.recommended is not None and r_ok.recommended.model is not None and r_ok.recommended.model.slug == "m2"
    assert r_ok.recommended.shared_evidence_coverage == 100.0
    assert r_ok.recommended.shared_metrics_performance == 90.5


def test_ten_universal_requirement_scenarios_no_irrelevant_weights() -> None:
    scenarios = [
        ("Coding only", "coding", ("context", "cost_efficiency", "speed", "vision", "tool_calling", "agentic")),
        ("Mathematics only", "math", ("context", "cost_efficiency", "speed", "vision", "tool_calling", "agentic")),
        ("Cheapest model only", "cost_efficiency", ("coding", "context", "speed", "vision", "tool_calling", "agentic")),
        ("Fastest model only", "speed", ("coding", "context", "cost_efficiency", "vision", "tool_calling", "agentic")),
        ("Research only", "research", ("cost_efficiency", "speed", "vision", "tool_calling", "agentic")),
        ("Vision only", "vision", ("coding", "context", "cost_efficiency", "speed", "tool_calling", "agentic")),
        ("Local execution only", "local_execution", ("coding", "context", "cost_efficiency", "speed", "vision", "tool_calling", "agentic")),
        ("Autonomous agent development", "agentic", ("context", "cost_efficiency", "speed", "vision")),
        ("Creative writing only", "writing", ("coding", "context", "cost_efficiency", "speed", "vision", "tool_calling", "agentic")),
    ]
    for prompt, expected_crit, must_be_zero in scenarios:
        res = analyze_requirements(prompt)
        assert res.dynamic_weights.get(expected_crit, 0.0) > 0.0, f"{prompt}: {expected_crit} missing in {res.dynamic_weights}"
        assert round(sum(res.dynamic_weights.values()), 2) == 100.0, f"{prompt}: sum != 100 in {res.dynamic_weights}"
        for z in must_be_zero:
            assert res.dynamic_weights.get(z, 0.0) == 0.0, f"{prompt}: irrelevant {z} leaked into {res.dynamic_weights}"

    # 10. Mixed and contradictory requirements
    mixed = analyze_requirements(
        "I need a free only model with high accuracy on my 8GB RAM laptop. "
        "Context windows are not important, I don't need vision, and ignore speed."
    )
    assert mixed.dynamic_weights.get("context", 0.0) == 0.0
    assert mixed.dynamic_weights.get("vision", 0.0) == 0.0
    assert mixed.dynamic_weights.get("speed", 0.0) == 0.0
    assert mixed.requirement_states["local_execution"] == "mandatory"
    assert mixed.requirement_states["cost_efficiency"] == "mandatory"
    assert round(sum(mixed.dynamic_weights.values()), 2) == 100.0

    # Verify scientific reasoning & competitive programming evidence gates fire when unbenchmarked
    sci = _compare("I only care about scientific reasoning.", ["GPT-4.1", "DeepSeek V3"], allow_live=False)
    assert sci["evidence_gate_triggered"] is True
    assert "Insufficient comparable scientific reasoning evidence." in sci["recommendation_summary"]

    cp = _compare("I only care about competitive programming.", ["GPT-4.1", "DeepSeek V3"], allow_live=False)
    assert cp["evidence_gate_triggered"] is True
    assert "Insufficient comparable competitive programming evidence." in cp["recommendation_summary"]

    # Irrelevant capabilities have ZERO impact on final ranking score
    with_irrel = _compare(
        "Coding only. Image generation, vision, multimedia, large context windows, free availability, and speed are not important to me.",
        ["qwen/qwen3-coder", "deepseek/deepseek-v4.1-flash-1214"],
        allow_live=False,
    )
    pure_coding = _compare(
        "Coding only.",
        ["qwen/qwen3-coder", "deepseek/deepseek-v4.1-flash-1214"],
        allow_live=False,
    )
    assert with_irrel["weights_used"] == {"coding": 100.0}
    assert pure_coding["weights_used"] == {"coding": 100.0}
    assert [r["confirmed_satisfaction"] for r in with_irrel["rankings"]] == [r["confirmed_satisfaction"] for r in pure_coding["rankings"]]


def test_task_specific_vision_benchmarks_and_resolver_classification() -> None:
    from app.schemas.api import ModelOut, ResolvedModelOut
    from app.services.ranker import build_comparison_response
    from app.services.resolver import _classify_specialized_benchmark

    # Verify all required task-specific vision benchmark classifiers
    for name in ("MMMU", "MMMU-Pro", "MathVista", "OCRBench", "OCRBench v2", "ChartQA", "DocVQA", "ScreenSpot", "ScreenSpot-Pro", "Visual Grounding"):
        classified = _classify_specialized_benchmark(name)
        assert classified is not None and classified[0] == "vision", f"Failed vision classification for {name}: {classified}"

    # Verify two vision-eligible models WITH compatible MMMU + OCRBench + ChartQA benchmarks DO compare cleanly!
    m1 = ModelOut(
        slug="vl-a", name="VL Model A", canonical_id="org/vl-a",
        input_modalities=["text", "image"], capabilities={"vision": "supported"},
        benchmarks=[
            {"slug": "mmmu", "name": "MMMU", "category": "vision", "score": 62.0, "unit": "%", "source_type": "independent"},
            {"slug": "ocrbench", "name": "OCRBench", "category": "vision", "score": 78.0, "unit": "%", "source_type": "independent"},
            {"slug": "chartqa", "name": "ChartQA", "category": "vision", "score": 81.0, "unit": "%", "source_type": "independent"},
        ],
    )
    m2 = ModelOut(
        slug="vl-b", name="VL Model B", canonical_id="org/vl-b",
        input_modalities=["text", "image"], capabilities={"vision": "supported"},
        benchmarks=[
            {"slug": "mmmu", "name": "MMMU", "category": "vision", "score": 74.0, "unit": "%", "source_type": "independent"},
            {"slug": "ocrbench", "name": "OCRBench", "category": "vision", "score": 88.0, "unit": "%", "source_type": "independent"},
            {"slug": "chartqa", "name": "ChartQA", "category": "vision", "score": 90.0, "unit": "%", "source_type": "independent"},
        ],
    )
    req = analyze_requirements("I only care about image understanding and OCR accuracy.")
    res = build_comparison_response(
        req,
        [
            ResolvedModelOut(input_name="vl-a", normalized_name="vl-a", status="identified", model=m1),
            ResolvedModelOut(input_name="vl-b", normalized_name="vl-b", status="identified", model=m2),
        ],
        [],
    )
    assert res.evidence_gate_triggered is False
    assert res.recommended is not None and res.recommended.model is not None and res.recommended.model.slug == "vl-b"
    assert res.recommended.eligibility_confidence == "high"
    assert res.recommended.performance_confidence == "high"
    assert res.recommended.shared_evidence_coverage == 100.0
    assert res.recommended.shared_metrics_performance == 84.0
    assert any(w.category == "vision" for w in res.alternative_winners)

    # Verify two vision-eligible models WITHOUT vision benchmarks trigger the vision evidence gate
    # (high eligibility confidence != high performance confidence!).
    u1 = ModelOut(slug="vu-1", name="VU 1", canonical_id="org/vu-1", input_modalities=["text", "image"], capabilities={"vision": "supported"})
    u2 = ModelOut(slug="vu-2", name="VU 2", canonical_id="org/vu-2", input_modalities=["text", "image"], capabilities={"vision": "supported"})
    u_res = build_comparison_response(
        req,
        [
            ResolvedModelOut(input_name="vu-1", normalized_name="vu-1", status="identified", model=u1),
            ResolvedModelOut(input_name="vu-2", normalized_name="vu-2", status="identified", model=u2),
        ],
        [],
    )
    assert u_res.evidence_gate_triggered is True
    assert u_res.recommended is None
    assert "Insufficient comparable vision evidence." in u_res.recommendation_summary
    assert u_res.alternative_winners == []
    for rk in u_res.rankings:
        assert rk.eligibility_confidence == "high"
        assert rk.performance_confidence == "insufficient"
        assert rk.criterion_scores["vision"] is None
