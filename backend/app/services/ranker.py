"""Dynamic, requirement-driven, mathematically consistent ModelMatch AI ranking engine.

Execution pipeline:
  1. Receive extracted & normalized structured requirements, exclusions & conflicts.
  2. Identify comparable benchmarks across resolved models (version- & unit-matched).
  3. Evaluate mandatory/prohibited/AND-OR constraints via 3-state eligibility engine
     (PASS / FAIL / UNKNOWN -> eligible / needs_verification / ineligible).
  4. Separate eligible, needs-verification, and ineligible models.
  5. Score ONLY applicable performance criteria (internal [0.0, 1.0] unrounded floats):
       observed_compatibility = sum(w_i * ev_i * score_i) / sum(w_i * ev_i)
       evidence_coverage      = sum(w_i * ev_i) / sum(w_i)
       confirmed_satisfaction = observed_compatibility * evidence_coverage
     Exact algebraic identity holds to machine precision.
  6. Compute shared-evidence metrics so better-documented models never win unfairly.
  7. Pairwise Elo expected win probability strictly among models sharing the exact same
     (arena, category) Elo benchmark — NEVER arbitrary baselines or single-model Elo %.
  8. Emit one of 7 explicit result states (multiple_eligible, single_eligible,
     zero_eligible, insufficient_verification, insufficient_performance_evidence,
     conflicting_requirements, unknown_model).
  9. Generate concise, non-contradictory, evidence-based explanations.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from app.schemas.api import (
    AlternativeWinnerOut,
    CompareResponse,
    ComparisonSectionOut,
    ConstraintCheckOut,
    ModelOut,
    RankedModelOut,
    RequirementAnalysisOut,
    ResolvedModelOut,
)
from app.services.eligibility import evaluate_model_constraints

FEATURE_FLAG_EVIDENCE_WEIGHT = 0.5
SINGLE_BENCH_EVIDENCE_WEIGHT = 0.85

# Conservative capability-presence scores in [0.0, 1.0] (never 1.00!)
FEATURE_FLAG_SCORES_01 = {
    "supported": 0.60,
    "partial": 0.35,
    "not_supported": 0.0,
}

PRIMARY_EVIDENCE_GATES: dict[str, tuple[str, list[str], bool]] = {
    "math": ("Insufficient comparable mathematics evidence.", ["AIME (matched year/version)", "MATH-500", "HMMT / OlympiadBench"], True),
    "competitive_programming": ("Insufficient comparable competitive programming evidence.", ["LiveCodeBench (matched version)", "Codeforces rating"], True),
    "scientific_reasoning": ("Insufficient comparable scientific reasoning evidence.", ["GPQA Diamond", "SuperGPQA / SciCode"], True),
    "vision": ("Insufficient comparable vision evidence.", ["MMMU", "MathVista", "OCRBench", "ChartQA", "DocVQA", "ScreenSpot"], True),
    "multimedia": ("Insufficient comparable multimedia evidence.", ["Video-MME / audio understanding evals", "MMMU / multimodal reasoning"], True),
    "image_generation": ("Insufficient comparable image generation evidence.", ["DesignArena image Elo", "Human preference image-gen eval"], True),
    "research": ("Insufficient comparable research evidence.", ["GPQA Diamond", "Humanity's Last Exam / synthesis evals"], False),
    "debugging": ("Insufficient comparable debugging evidence.", ["SWE-bench Verified", "Debugging evaluation harness"], False),
    "speed": ("Insufficient comparable speed evidence.", ["Measured throughput (tok/s)", "Time-to-first-token (TTFT)"], False),
    "writing": ("Insufficient comparable writing evidence.", ["Controlled writing evaluation", "Writing Arena Elo"], False),
}

_CONF_RANK = {"insufficient": 0, "low": 1, "medium": 2, "high": 3}


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _min_conf(a: str, b: str) -> str:
    return a if _CONF_RANK.get(a, 0) <= _CONF_RANK.get(b, 0) else b


def _normalize_non_elo_01(score: float, unit: str) -> float | None:
    u = unit.strip().lower()
    if u in ("%", "pct", "percent", "idx", "index"):
        return _clamp01(score / 100.0)
    return None


def _compute_pairwise_elo_map(resolved: list[ResolvedModelOut]) -> dict[tuple[str, str], float]:
    """Compute pairwise Elo expected win probability strictly among models sharing the same benchmark slug."""
    by_slug: dict[str, list[tuple[str, float]]] = {}
    for it in resolved:
        if it.model is None:
            continue
        for b in it.model.benchmarks:
            if str(b.get("unit") or "").strip().lower() != "elo":
                continue
            sc = b.get("score")
            if not isinstance(sc, (int, float)):
                continue
            bslug = str(b.get("slug") or b.get("name") or "").strip().lower()
            if bslug:
                by_slug.setdefault(bslug, []).append((it.model.slug, float(sc)))

    out: dict[tuple[str, str], float] = {}
    for bslug, pairs in by_slug.items():
        if len(pairs) < 2:
            continue
        for slug_i, elo_i in pairs:
            others = [elo_j for slug_j, elo_j in pairs if slug_j != slug_i]
            if not others:
                continue
            probs = [1.0 / (1.0 + 10.0 ** ((elo_j - elo_i) / 400.0)) for elo_j in others]
            out[(slug_i, bslug)] = sum(probs) / len(probs)
    return out


def _spec_cap_01(status: str | None) -> float | None:
    if status == "supported":
        return 1.0
    if status == "partial":
        return 0.55
    if status == "not_supported":
        return 0.0
    return None


def _context_score_01(ctx: int | None) -> float | None:
    if ctx is None or ctx <= 0:
        return None
    lo = math.log10(4_000.0)
    hi = math.log10(1_048_576.0)
    return _clamp01((math.log10(max(float(ctx), 1_000.0)) - lo) / (hi - lo))


def _compute_workload_cost(
    in_cost: float | None,
    out_cost: float | None,
    cached_cost: float | None,
    workload: dict[str, Any],
) -> tuple[float | None, float | None]:
    if in_cost is None or out_cost is None:
        return None, None
    in_m = float(workload.get("input_tokens_m", 1.0))
    cache_share = _clamp01(float(workload.get("cached_input_share", 0.25)))
    out_m = float(workload.get("output_tokens_m", 0.5))
    eff_cached = cached_cost if cached_cost is not None else in_cost
    total = (in_m * (1.0 - cache_share) * in_cost) + (in_m * cache_share * eff_cached) + (out_m * out_cost)
    denom = in_m + out_m
    return total, (total / denom if denom > 0 else total)


def _cost_efficiency_eval(
    m: ModelOut,
    workload: dict[str, Any],
    wants_hosted_api: bool = False,
) -> tuple[float | None, float | None, float | None, float | None, str | None]:
    in_m = float(workload.get("input_tokens_m", 1.0))
    cache_share = _clamp01(float(workload.get("cached_input_share", 0.25)))
    out_m = float(workload.get("output_tokens_m", 0.5))
    has_hosted = any(not p.get("is_local") for p in (m.providers or []))

    # Never treat downloadable open weights alone as free hosted API!
    if m.pricing_type == "free_open_weight":
        return None, None, None, None, "Open-weight model (downloadable weights do not guarantee free hosted API inference)."
    if m.free_tier or (m.input_cost_per_m == 0.0 and m.output_cost_per_m == 0.0):
        if wants_hosted_api and m.providers and not has_hosted:
            return None, None, None, None, "Local-only model (no hosted API pricing available)."
        return 1.0, 0.0, 0.0, 0.0, "$0 API cost (verified free hosted tier or local compute)."

    total_cost, per_1m = _compute_workload_cost(m.input_cost_per_m, m.output_cost_per_m, m.cached_input_cost_per_m, workload)
    if total_cost is None or per_1m is None:
        return None, None, None, None, None

    score01 = _clamp01(1.0 / (1.0 + (max(per_1m, 0.0) / 1.5) ** 0.85))
    cached_lbl = f"${m.cached_input_cost_per_m:g} cached" if m.cached_input_cost_per_m is not None else "cached=input rate"
    note = f"Workload ({in_m:g}M in [{cache_share * 100:.0f}% cached], {out_m:g}M out) at ${m.input_cost_per_m:g}/{cached_lbl}/${m.output_cost_per_m:g} = ${total_cost:.3f} (${per_1m:.3f}/1M eq.)."

    offpeak_cost: float | None = None
    for ov in m.pricing_overrides or []:
        ov_in = ov.get("input_cost_per_m")
        ov_out = ov.get("output_cost_per_m")
        ov_cache = ov.get("cached_input_cost_per_m")
        cand, _ = _compute_workload_cost(
            ov_in if isinstance(ov_in, (int, float)) else m.input_cost_per_m,
            ov_out if isinstance(ov_out, (int, float)) else m.output_cost_per_m,
            ov_cache if isinstance(ov_cache, (int, float)) else m.cached_input_cost_per_m,
            workload,
        )
        if cand is not None and (offpeak_cost is None or cand < offpeak_cost):
            offpeak_cost = cand
    if offpeak_cost is not None and offpeak_cost < total_cost:
        note += f" Off-peak override: ${offpeak_cost:.3f}/workload."
    else:
        offpeak_cost = None
    return score01, total_cost, per_1m, offpeak_cost, note


def _local_score_01(m: ModelOut, ram_gb: float | None) -> float | None:
    if m.local_available == "not_supported":
        return 0.0
    if m.local_available == "unknown":
        return None
    if ram_gb is not None and m.estimated_ram_gb is not None:
        if m.estimated_ram_gb <= ram_gb:
            return 1.0
        if m.estimated_ram_gb <= ram_gb * 1.25:
            return 0.45
        return 0.10
    return 0.90 if m.local_available == "supported" else 0.65


def _speed_score_01(m: ModelOut) -> float | None:
    if m.measured_tokens_per_sec is not None:
        return min(1.0, m.measured_tokens_per_sec / 120.0)
    return None


def _find_comparable_benchmark_keys(resolved: list[ResolvedModelOut]) -> set[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for it in resolved:
        if it.model is None:
            continue
        seen: set[tuple[str, str]] = set()
        for b in it.model.benchmarks:
            bkey = str(b.get("slug") or b.get("name") or "").strip().lower()
            unit = str(b.get("unit") or "").strip().lower()
            if bkey and isinstance(b.get("score"), (int, float)):
                seen.add((bkey, unit))
        for k in seen:
            counts[k] += 1
    return {k for k, c in counts.items() if c >= 2}


def _evaluate_performance_criterion(
    m: ModelOut,
    category: str,
    cap_key: str,
    comparable_keys: set[tuple[str, str]],
    pairwise_elo: dict[tuple[str, str], float],
) -> tuple[float | None, str, float, str | None, list[dict[str, Any]]]:
    shared_by_unit: dict[str, list[dict[str, Any]]] = {}
    single_by_unit: dict[str, list[dict[str, Any]]] = {}

    for b in m.benchmarks:
        if b.get("category") != category:
            continue
        raw_score = b.get("score")
        if not isinstance(raw_score, (int, float)):
            continue
        unit = str(b.get("unit") or "").strip()
        u_low = unit.lower()
        bkey = str(b.get("slug") or b.get("name") or "").strip().lower()
        bname = str(b.get("name") or bkey)
        is_comp = (bkey, u_low) in comparable_keys

        # For Elo: ONLY normalize via pairwise Elo win probability strictly among models sharing the benchmark!
        # Never convert a single-model Elo into an arbitrary percentage.
        if u_low == "elo":
            if not is_comp or (m.slug, bkey) not in pairwise_elo:
                continue
            norm01 = pairwise_elo[(m.slug, bkey)]
        else:
            norm01 = _normalize_non_elo_01(float(raw_score), unit)
            if norm01 is None:
                continue

        entry = {
            "slug": bkey,
            "name": bname,
            "raw_score": float(raw_score),
            "unit": unit,
            "normalized_score": round(norm01 * 100.0, 2),
            "norm01": norm01,
            "comparable": is_comp,
            "eval_notes": b.get("eval_notes"),
            "source_url": b.get("source_url"),
        }
        (shared_by_unit if is_comp else single_by_unit).setdefault(u_low, []).append(entry)

    unit_pref = {"%": 0, "pct": 0, "percent": 0, "elo": 1, "idx": 2, "index": 2}
    if shared_by_unit:
        best_unit = sorted(shared_by_unit.keys(), key=lambda u: (-len(shared_by_unit[u]), unit_pref.get(u, 9)))[0]
        entries = shared_by_unit[best_unit]
        avg01 = sum(x["norm01"] for x in entries) / len(entries)
        summary = ", ".join(f"{x['name']}: {x['raw_score']:g} {x['unit']}" for x in entries[:3])
        extra_note = " (pairwise Elo win prob vs compared field)" if best_unit == "elo" else ""
        return avg01, "comparable_benchmark", 1.0, f"Head-to-head comparable ({len(entries)} shared){extra_note}: {summary}", entries

    if single_by_unit:
        best_unit = sorted(single_by_unit.keys(), key=lambda u: (unit_pref.get(u, 9), -len(single_by_unit[u])))[0]
        entries = single_by_unit[best_unit]
        avg01 = sum(x["norm01"] for x in entries) / len(entries)
        summary = ", ".join(f"{x['name']}: {x['raw_score']:g} {x['unit']}" for x in entries[:2])
        ev_mult = 1.0 if best_unit in ("%", "pct", "percent") else SINGLE_BENCH_EVIDENCE_WEIGHT
        return avg01, "published_benchmark_single", ev_mult, f"Single-model published benchmark (not head-to-head): {summary}", entries

    status = m.capabilities.get(cap_key, "unknown")
    flag01 = FEATURE_FLAG_SCORES_01.get(status)
    if flag01 is None:
        return None, "unverified", 0.0, f"No verified {category.replace('_', ' ')} benchmark or capability data.", []
    return (
        flag01,
        "feature_availability_only",
        FEATURE_FLAG_EVIDENCE_WEIGHT,
        f"Feature flag only ({status.replace('_', ' ').title()}) — {category.replace('_', ' ')} accuracy/performance unbenchmarked.",
        [],
    )


def _filter_relevant_limitations(
    m: ModelOut,
    req: RequirementAnalysisOut,
    unv_primary: list[str],
    unv_other: list[str],
) -> list[str]:
    out: list[str] = []
    wants_vision_or_mm = req.requires_vision or req.requires_multimedia
    wants_local = req.requires_local or bool((req.detected_preferences or {}).get("open_weight_preferred"))

    for raw in m.limitations or []:
        low = raw.lower()
        if not wants_local and any(p in low for p in ("self-host", "self host", "multi-gpu", "multi gpu", "server hardware", "cannot run locally", "ram", "vram")):
            continue
        if not wants_vision_or_mm and any(p in low for p in ("text-only", "vision", "image input", "multimodal")):
            continue
        out.append(raw)
    if m.stale_data:
        out.append("Cached specification is stale — re-verify against the upstream provider before production use.")
    if unv_primary:
        out.append(f"Evidence limitation — unverified primary criteria: {', '.join(unv_primary)}.")
    elif unv_other:
        out.append(f"Evidence limitation — unverified criteria: {', '.join(unv_other)}.")
    return out[:3]


def _score_model(
    m: ModelOut,
    req: RequirementAnalysisOut,
    comparable_keys: set[tuple[str, str]],
    pairwise_elo: dict[tuple[str, str], float],
) -> dict[str, Any]:
    workload = req.workload_profile or {
        "name": "Balanced general API usage",
        "input_tokens_m": 1.0,
        "cached_input_share": 0.25,
        "output_tokens_m": 0.5,
    }

    elig = evaluate_model_constraints(m, req)
    criteria01: dict[str, float | None] = {}
    evidence_types: dict[str, str] = {}
    evidence_mults: dict[str, float] = {}
    criterion_notes: dict[str, str] = {}
    benchmark_mappings: dict[str, list[dict[str, Any]]] = {}
    indirect_notes: list[str] = []

    for crit, cat, cap_key in (
        ("coding", "coding", "coding"),
        ("debugging", "debugging", "debugging"),
        ("math", "math", "math"),
        ("reasoning", "reasoning", "reasoning"),
        ("scientific_reasoning", "scientific_reasoning", "scientific_reasoning"),
        ("competitive_programming", "competitive_programming", "competitive_programming"),
        ("research", "research", "research"),
        ("agentic", "agentic", "agentic"),
        ("tool_calling", "tool_calling", "tool_calling"),
        ("writing", "writing", "writing"),
    ):
        sc01, ev_type, ev_mult, note, bmap = _evaluate_performance_criterion(m, cat, cap_key, comparable_keys, pairwise_elo)
        criteria01[crit] = sc01
        evidence_types[crit] = ev_type
        evidence_mults[crit] = ev_mult
        if note:
            criterion_notes[crit] = note
        if bmap:
            benchmark_mappings[crit] = bmap

    # Vision, multimedia, image_generation: modality support = ELIGIBILITY only, NOT 100% accuracy!
    for crit, is_req, cap_getter in (
        ("vision", req.requires_vision, lambda mm: mm.capabilities.get("vision", "unknown")),
        ("multimedia", req.requires_multimedia, lambda mm: mm.capabilities.get("multimedia", "unknown")),
        ("image_generation", req.requires_image_generation, lambda mm: mm.capabilities.get("image_generation", "unknown")),
    ):
        b_sc01, b_ev, b_mult, b_note, b_map = _evaluate_performance_criterion(m, crit, crit, comparable_keys, pairwise_elo)
        if b_map:
            criteria01[crit] = b_sc01
            evidence_types[crit] = b_ev
            evidence_mults[crit] = b_mult
            if b_note:
                criterion_notes[crit] = b_note
            benchmark_mappings[crit] = b_map
        else:
            sup = cap_getter(m)
            if sup == "unknown":
                if crit == "vision" and m.input_modalities:
                    sup = "supported" if "image" in {x.lower() for x in m.input_modalities} else "not_supported"
                elif crit == "multimedia" and m.input_modalities:
                    mods = {x.lower() for x in m.input_modalities}
                    sup = "supported" if ("image" in mods and ("video" in mods or "audio" in mods)) else ("partial" if "image" in mods else "not_supported")
                elif crit == "image_generation" and m.output_modalities:
                    sup = "supported" if "image" in {x.lower() for x in m.output_modalities} else "not_supported"
            criteria01[crit] = None
            evidence_mults[crit] = 0.0
            if sup == "not_supported":
                evidence_types[crit] = "unsupported_ineligible" if is_req else "unsupported_capability"
                criterion_notes[crit] = f"N/A — {crit.replace('_', ' ')} unsupported (model ineligible)." if is_req else f"{crit.replace('_', ' ').title()} not supported."
            elif sup in ("supported", "partial"):
                rec_b = ", ".join(PRIMARY_EVIDENCE_GATES[crit][1][:4]) if crit in PRIMARY_EVIDENCE_GATES else "task-specific benchmarks"
                evidence_types[crit] = "capability_only_unbenchmarked"
                criterion_notes[crit] = f"{crit.replace('_', ' ').title()} supported (eligibility verified); accuracy unbenchmarked (needs {rec_b})."
            else:
                evidence_types[crit] = "unverified"
                criterion_notes[crit] = f"No verified {crit.replace('_', ' ')} capability or benchmark data."

    # Also disclose raw un-normalized single-model Elo benchmarks explicitly as uncomparable notes
    for b in m.benchmarks:
        if str(b.get("unit") or "").strip().lower() == "elo":
            bkey = str(b.get("slug") or b.get("name") or "").strip().lower()
            if (bkey, "elo") not in comparable_keys and req.dynamic_weights.get(str(b.get("category") or ""), 0) > 0:
                indirect_notes.append(f"Single-model Elo (not converted to % — no shared peer result): {b.get('name')} = {b.get('score'):g} Elo.")

    # Disclose indirect generic reasoning benchmarks without contaminating target criteria
    r_benches = benchmark_mappings.get("reasoning") or []
    if r_benches:
        r_names = ", ".join(f"{b['name']} ({b['raw_score']:g}{b['unit']})" for b in r_benches[:2])
        if req.dynamic_weights.get("debugging", 0) > 0 and criteria01["debugging"] is None:
            indirect_notes.append(f"Indirect evidence only (NOT verified debugging performance): {r_names}.")
        if req.dynamic_weights.get("math", 0) > 0 and evidence_types["math"] not in ("comparable_benchmark", "published_benchmark_single"):
            indirect_notes.append(f"Indirect evidence only (NOT verified mathematics benchmark — AIME/MATH-500 unavailable): {r_names}.")
        if (req.dynamic_weights.get("vision", 0) > 0 or req.dynamic_weights.get("multimedia", 0) > 0) and (
            evidence_types.get("vision") not in ("comparable_benchmark", "published_benchmark_single")
            and evidence_types.get("multimedia") not in ("comparable_benchmark", "published_benchmark_single")
        ):
            indirect_notes.append(f"Indirect evidence only (NOT verified visual reasoning, OCR, or grounding performance): {r_names}.")

    # Context window, cost efficiency, local execution, speed (all [0.0, 1.0])
    ctx01 = _context_score_01(m.context_window)
    criteria01["context"] = ctx01
    evidence_types["context"] = "spec_value" if ctx01 is not None else "unverified"
    evidence_mults["context"] = 1.0 if ctx01 is not None else 0.0
    criterion_notes["context"] = f"{m.context_window:,} tokens (log-scaled 4K–1M+)." if m.context_window else "Context window unknown."

    wants_hosted_api = bool((req.detected_preferences or {}).get("wants_hosted_api"))
    cost01, tot_cost, per_1m, offpeak_cost, cost_note = _cost_efficiency_eval(m, workload, wants_hosted_api=wants_hosted_api)
    criteria01["cost_efficiency"] = cost01
    evidence_types["cost_efficiency"] = "pricing_formula" if cost01 is not None else "unverified"
    evidence_mults["cost_efficiency"] = 1.0 if cost01 is not None else 0.0
    if cost_note:
        criterion_notes["cost_efficiency"] = cost_note

    loc01 = _local_score_01(m, req.detected_ram_gb)
    criteria01["local_execution"] = loc01
    evidence_types["local_execution"] = "spec_value" if loc01 is not None else "unverified"
    evidence_mults["local_execution"] = 1.0 if loc01 is not None else 0.0
    criterion_notes["local_execution"] = f"Local: {m.local_available.replace('_', ' ')}" + (f" (~{m.estimated_ram_gb:g} GB RAM est.)" if m.estimated_ram_gb else "")

    spd01 = _speed_score_01(m)
    criteria01["speed"] = spd01
    evidence_types["speed"] = "measured_telemetry" if spd01 is not None else "unverified"
    evidence_mults["speed"] = 1.0 if spd01 is not None else 0.0
    criterion_notes["speed"] = f"Measured throughput: {m.measured_tokens_per_sec:g} tok/s." if m.measured_tokens_per_sec is not None else "No verified latency/throughput telemetry."

    # Eligibility confidence (distinct from performance confidence!)
    checks = elig["checks"]
    if checks:
        known_checks = sum(1 for c in checks if c["status"] != "UNKNOWN")
        ratio = known_checks / len(checks)
        elig_conf = "high" if ratio >= 1.0 else ("medium" if ratio >= 0.5 else ("low" if ratio > 0 else "insufficient"))
    else:
        elig_conf = "high" if (m.context_window or m.input_modalities or m.input_cost_per_m is not None) else "insufficient"

    # Weighted aggregation STRICTLY in [0.0, 1.0] without intermediate rounding!
    weights = req.dynamic_weights
    total_w = sum(w for w in weights.values() if w > 0)
    ev_w = 0.0
    obs_w_sum = 0.0

    unverified: list[str] = []
    unverified_primary: list[str] = []
    missing_primary: list[str] = []
    flag_only_primary: list[str] = []
    primary_set = set(req.primary_criteria or [])
    contributions: list[dict[str, Any]] = []

    if total_w > 0:
        for crit, w in weights.items():
            if w <= 0:
                continue
            val01 = criteria01.get(crit)
            ev_t = evidence_types.get(crit, "unverified")
            ev_m = evidence_mults.get(crit, 0.0) if val01 is not None else 0.0
            eff_w = w * ev_m
            contrib_pct = ((eff_w * val01) / total_w) * 100.0 if val01 is not None else 0.0

            if val01 is None:
                unverified.append(crit.replace("_", " "))
                if crit in primary_set:
                    unverified_primary.append(crit.replace("_", " "))
                    if crit in PRIMARY_EVIDENCE_GATES:
                        missing_primary.append(f"{crit.replace('_', ' ')} (needs {', '.join(PRIMARY_EVIDENCE_GATES[crit][1][:2])})")
                    else:
                        missing_primary.append(crit.replace("_", " "))
            else:
                ev_w += eff_w
                obs_w_sum += eff_w * val01
                if crit in primary_set and ev_t == "feature_availability_only":
                    flag_only_primary.append(crit.replace("_", " "))
                    if crit in PRIMARY_EVIDENCE_GATES:
                        missing_primary.append(f"{crit.replace('_', ' ')} (feature flag only — needs {', '.join(PRIMARY_EVIDENCE_GATES[crit][1][:2])})")

            contributions.append(
                {
                    "criterion": crit,
                    "weight": round(w, 2),
                    "evidence_type": ev_t,
                    "evidence_multiplier": ev_m,
                    "effective_evidence_weight": round(eff_w, 4),
                    "raw_score": round(val01 * 100.0, 2) if val01 is not None else None,
                    "contribution_to_confirmed": round(contrib_pct, 4),
                    "note": criterion_notes.get(crit, ""),
                }
            )

    ev_cov_01 = _clamp01(ev_w / total_w) if total_w > 0 else 0.0
    obs_01 = _clamp01(obs_w_sum / ev_w) if ev_w > 0 else None
    conf_sat_01 = _clamp01(obs_w_sum / total_w) if (total_w > 0 and ev_w > 0) else None
    identity_diff = abs((conf_sat_01 or 0.0) - ((obs_01 or 0.0) * ev_cov_01)) if conf_sat_01 is not None else 0.0

    # Possible satisfaction range [known, known + unknown_weight] (NOT a statistical CI!)
    possible_range: dict[str, Any] | None = None
    if total_w > 0:
        min_pct = round((obs_w_sum / total_w) * 100.0, 2)
        max_pct = round(((obs_w_sum + max(0.0, total_w - ev_w)) / total_w) * 100.0, 2)
        possible_range = {
            "min_pct": min_pct,
            "max_pct": max_pct,
            "label": "Possible satisfaction range from known + unknown weight (NOT a statistical confidence interval).",
        }

    if total_w <= 0:
        perf_conf = "insufficient"
    else:
        ev_pct = ev_cov_01 * 100.0
        all_prim_unv = bool(primary_set) and len(unverified_primary) == len(primary_set)
        if ev_w <= 0 or ev_pct < 25.0 or all_prim_unv:
            perf_conf = "insufficient"
        elif ev_pct < 50.0 or len(unverified_primary) > 0:
            perf_conf = "low"
        elif ev_pct < 75.0 or len(flag_only_primary) > 0:
            perf_conf = "medium"
        else:
            perf_conf = "high"

    overall_conf = _min_conf(elig_conf, perf_conf)
    elig_note = (
        "Eligible (passes all mandatory and prohibited constraints)."
        if elig["eligibility_status"] == "eligible"
        else (
            f"Needs verification — {'; '.join(c['requirement'] for c in elig['unknowns'])}."
            if elig["eligibility_status"] == "needs_verification"
            else f"Ineligible — {'; '.join(c['requirement'] + (' (' + str(c['difference']) + ')' if c.get('difference') else '') for c in elig['failures'])}."
        )
    )

    return {
        "observed_compatibility": round(obs_01 * 100.0, 2) if obs_01 is not None else None,
        "confirmed_satisfaction": round(conf_sat_01 * 100.0, 2) if conf_sat_01 is not None else None,
        "evidence_coverage": round(ev_cov_01 * 100.0, 2),
        "evidence_weight": ev_w,
        "total_weight": total_w,
        "observed_weighted_sum": obs_w_sum,
        "criteria_raw01": criteria01,
        "criteria_pct": {k: (round(v * 100.0, 1) if v is not None else None) for k, v in criteria01.items()},
        "evidence_types": evidence_types,
        "evidence_mults": evidence_mults,
        "criterion_notes": criterion_notes,
        "contributions": contributions,
        "benchmark_mappings": {k: v for k, v in benchmark_mappings.items() if weights.get(k, 0) > 0},
        "indirect_notes": indirect_notes,
        "possible_range": possible_range,
        "confidence": overall_conf,
        "eligibility_confidence": elig_conf,
        "performance_confidence": perf_conf,
        "eligibility_status": elig["eligibility_status"],
        "eligible": elig["eligible"],
        "eligibility_note": elig_note,
        "constraint_checks": elig["checks"],
        "failed_constraints": elig["failures"],
        "unknown_constraints": elig["unknowns"],
        "calculation_breakdown": {
            "internal_scale": "0.0 to 1.0 (converted to % for display only)",
            "total_weight": round(total_w, 6),
            "evidence_weight": round(ev_w, 6),
            "observed_weighted_sum_01": round(obs_w_sum, 6),
            "evidence_coverage_raw": round(ev_cov_01, 6),
            "observed_compatibility_raw": round(obs_01, 6) if obs_01 is not None else None,
            "confirmed_satisfaction_raw": round(conf_sat_01, 6) if conf_sat_01 is not None else None,
            "identity_formula": "confirmed_satisfaction = observed_compatibility * evidence_coverage",
            "identity_check_diff": round(identity_diff, 12),
        },
        "unverified": unverified,
        "unverified_primary": unverified_primary,
        "missing_primary_evidence": missing_primary,
        "flag_only_primary": flag_only_primary,
        "mandatory_fails": [f"{c['requirement']}: actual={c['actual_value']}, required={c['operator']} {c['required_value']}" for c in elig["failures"]],
        "total_cost": round(tot_cost, 4) if tot_cost is not None else None,
        "per_1m": round(per_1m, 4) if per_1m is not None else None,
        "offpeak_cost": round(offpeak_cost, 4) if offpeak_cost is not None else None,
        "cost_note": cost_note,
    }


def _check_primary_evidence_gate(req: RequirementAnalysisOut, scored_items: list[dict[str, Any]]) -> tuple[bool, str | None, list[str]]:
    if len(scored_items) < 2 or not req.dynamic_weights:
        return False, None, []
    for crit in req.primary_criteria or []:
        if crit not in PRIMARY_EVIDENCE_GATES:
            continue
        msg, rec_benches, always_gate = PRIMARY_EVIDENCE_GATES[crit]
        w = req.dynamic_weights.get(crit, 0.0)
        if not (always_gate or req.exclusive_focus or w >= 40.0):
            continue
        valid_ev = {"comparable_benchmark", "measured_telemetry"}
        if sum(1 for sc in scored_items if sc["evidence_types"].get(crit) in valid_ev) < 2:
            return True, msg, rec_benches
    return False, None, []


def _build_advantages(m: ModelOut, req: RequirementAnalysisOut, scored: dict[str, Any]) -> list[str]:
    adv: list[str] = []
    weights = req.dynamic_weights
    ev_types = scored["evidence_types"]
    for crit in ("coding", "math", "competitive_programming", "scientific_reasoning", "agentic", "vision"):
        if weights.get(crit, 0) > 0 and ev_types.get(crit) in ("comparable_benchmark", "published_benchmark_single"):
            adv.append(scored["criterion_notes"].get(crit, f"Verified {crit.replace('_', ' ')} benchmark results."))
    if req.requires_vision and m.capabilities.get("vision") == "supported" and ev_types.get("vision") == "capability_only_unbenchmarked":
        adv.append("Native image input supported (eligibility verified; task accuracy unbenchmarked).")
    if req.requires_multimedia and m.capabilities.get("multimedia") in ("supported", "partial"):
        adv.append(scored["criterion_notes"].get("multimedia", "Supports multimedia input."))
    if weights.get("context", 0) > 0 and m.context_window and m.context_window >= 150_000:
        adv.append(f"Large {m.context_window:,}-token context window.")
    if weights.get("tool_calling", 0) > 0 and m.capabilities.get("tool_calling") == "supported":
        adv.append("Supports tool/function calling (API flag verified; reliability unbenchmarked).")
    if weights.get("reasoning", 0) > 0 and m.capabilities.get("reasoning") == "supported":
        adv.append("Supports reasoning mode (API flag verified; accuracy unbenchmarked).")
    if weights.get("cost_efficiency", 0) > 0:
        if m.free_tier or (m.input_cost_per_m == 0 and m.output_cost_per_m == 0):
            adv.append("Zero API token cost ($0 free tier / local compute).")
        elif scored["per_1m"] is not None and scored["per_1m"] <= 0.6:
            adv.append(f"Economical under this workload (~${scored['per_1m']:.3f}/1M blended tokens).")
        if scored["offpeak_cost"] is not None and scored["total_cost"] is not None:
            adv.append(f"Off-peak pricing override lowers workload cost from ${scored['total_cost']:.3f} to ${scored['offpeak_cost']:.3f}.")
    if weights.get("local_execution", 0) > 0 and m.local_available == "supported":
        adv.append(f"Runnable locally (~{m.estimated_ram_gb or '?'} GB RAM est.).")
    if (req.detected_preferences or {}).get("open_weight_preferred") and m.open_weight == "supported":
        adv.append("Open weights" + (f" ({m.license_name})" if m.license_name else "") + ".")
    return adv[:4]


def _fmt_price(m: ModelOut | None, workload_cost: float | None = None) -> str:
    if not m:
        return "Unknown"
    if m.free_tier or (m.input_cost_per_m == 0 and m.output_cost_per_m == 0):
        return "$0 API (free/local)"
    if m.input_cost_per_m is not None and m.output_cost_per_m is not None:
        base = f"${m.input_cost_per_m:g} in / ${m.output_cost_per_m:g} out per 1M"
        return f"${workload_cost:.3f}/workload ({base})" if workload_cost is not None else base
    return "Unknown"


def _fmt_override_row(m: ModelOut) -> str:
    overrides = m.pricing_overrides or []
    if not overrides:
        return "None reported"
    seen: list[str] = []
    seen_set: set[tuple[Any, Any, Any]] = set()
    for ov in overrides:
        key = (ov.get("input_cost_per_m"), ov.get("output_cost_per_m"), ov.get("cached_input_cost_per_m"))
        if key in seen_set or all(v is None for v in key):
            continue
        seen_set.add(key)
        parts = [f"${v:g} {lbl}" for v, lbl in zip(key, ("in", "out", "cached"), strict=True) if v is not None]
        days = ", ".join(str(d)[:3].title() for d in (ov.get("utc_days") or [])) or "Scheduled"
        win = f" {ov['utc_start']}-{ov['utc_end']} UTC" if ov.get("utc_start") is not None and ov.get("utc_end") is not None else ""
        seen.append(f"{' / '.join(parts)} ({days}{win})")
    return "; ".join(seen[:2]) if seen else "None reported"


def _fmt_reasoning_config(m: ModelOut) -> str:
    rc = m.reasoning_config or {}
    if not rc:
        return "Unknown"
    parts = []
    if "default_enabled" in rc:
        parts.append("Default on" if rc["default_enabled"] else "Default off")
    if rc.get("default_effort"):
        parts.append(f"default effort: {rc['default_effort']}")
    if rc.get("supported_efforts"):
        parts.append(f"efforts: {', '.join(str(e) for e in rc['supported_efforts'])}")
    return " · ".join(parts) if parts else "Unknown"


def build_comparison_response(
    req: RequirementAnalysisOut,
    resolved: list[ResolvedModelOut],
    duplicates_removed: list[str],
) -> CompareResponse:
    comparable_keys = _find_comparable_benchmark_keys(resolved)
    pairwise_elo = _compute_pairwise_elo_map(resolved)
    weights = req.dynamic_weights
    total_weight = sum(w for w in weights.values() if w > 0)

    scored_map: dict[str, dict[str, Any]] = {}
    for item in resolved:
        if item.model is not None:
            scored_map[item.input_name] = _score_model(item.model, req, comparable_keys, pairwise_elo)

    all_scored = list(scored_map.values())
    eligible_scored = [sc for sc in all_scored if sc["eligibility_status"] == "eligible"]
    needs_ver_scored = [sc for sc in all_scored if sc["eligibility_status"] == "needs_verification"]
    ineligible_scored = [sc for sc in all_scored if sc["eligibility_status"] == "ineligible"]

    eligible_count = len(eligible_scored)
    needs_ver_count = len(needs_ver_scored)
    ineligible_count = len(ineligible_scored)
    only_eligible_model = (eligible_count == 1 and (ineligible_count >= 1 or needs_ver_count >= 1))

    # Common evidence set across all eligible models (or all identified if <= 1 eligible)
    compare_pool = eligible_scored if len(eligible_scored) >= 2 else all_scored
    shared_criteria: set[str] = set()
    if len(compare_pool) >= 2 and total_weight > 0:
        for crit, w in weights.items():
            if w > 0 and all(sc["criteria_raw01"].get(crit) is not None for sc in compare_pool):
                shared_criteria.add(crit)
    elif len(compare_pool) == 1 and total_weight > 0:
        shared_criteria = {c for c, w in weights.items() if w > 0 and compare_pool[0]["criteria_raw01"].get(c) is not None}

    gate_triggered, gate_message, gate_benchmarks = (
        (False, None, [])
        if (only_eligible_model or eligible_count == 0 or total_weight <= 0)
        else _check_primary_evidence_gate(req, eligible_scored)
    )

    ranked_raw: list[RankedModelOut] = []
    failed_details: list[dict[str, Any]] = []

    for item in resolved:
        if item.model is None:
            ranked_raw.append(
                RankedModelOut(
                    rank=0,
                    input_name=item.input_name,
                    resolved_status=item.status,
                    model=None,
                    evidence_coverage=0.0,
                    confidence="insufficient",
                    eligibility_confidence="insufficient",
                    performance_confidence="insufficient",
                    eligibility_status="needs_verification",
                    eligible=False,
                    eligibility_note=item.notice or "Model could not be identified.",
                    best_use_case="Unverified",
                    main_weakness=item.notice or "Model could not be identified.",
                )
            )
            continue

        m = item.model
        sc = scored_map[item.input_name]
        for fc in sc["failed_constraints"]:
            failed_details.append(
                {
                    "model_name": m.name,
                    "canonical_id": m.canonical_id,
                    "requirement": fc["requirement"],
                    "required_value": fc["required_value"],
                    "actual_value": fc["actual_value"],
                    "difference": fc["difference"],
                    "source": fc["source"],
                }
            )

        shared_ev_w = 0.0
        shared_w_sum = 0.0
        if total_weight > 0:
            for crit in shared_criteria:
                w = weights.get(crit, 0.0)
                val01 = sc["criteria_raw01"].get(crit)
                if val01 is None or w <= 0:
                    continue
                min_mult = min(other["evidence_mults"].get(crit, 0.0) for other in compare_pool)
                eff = w * min_mult
                shared_ev_w += eff
                shared_w_sum += eff * val01
        shared_cov_disp = round(_clamp01(shared_ev_w / total_weight) * 100.0, 2) if total_weight > 0 else 0.0
        shared_perf_disp = round((shared_w_sum / shared_ev_w) * 100.0, 2) if shared_ev_w > 0 else None

        adv = _build_advantages(m, req, sc)
        lims = _filter_relevant_limitations(m, req, sc["unverified_primary"], sc["unverified"])

        if sc["eligibility_status"] == "ineligible":
            weakness = sc["eligibility_note"]
        elif sc["eligibility_status"] == "needs_verification":
            weakness = sc["eligibility_note"]
        elif sc["missing_primary_evidence"]:
            weakness = f"Evidence limitation — missing primary evidence: {'; '.join(sc['missing_primary_evidence'])}."
        elif sc["unverified_primary"]:
            weakness = f"Evidence limitation — unverified primary criteria: {', '.join(sc['unverified_primary'])}."
        elif lims:
            weakness = lims[0]
        elif sc["flag_only_primary"]:
            weakness = f"Evidence limitation — feature flag only (unbenchmarked): {', '.join(sc['flag_only_primary'])}."
        else:
            weakness = "Verified against all active weighted requirements (check source dates for freshness)."

        conf = "insufficient" if gate_triggered else sc["confidence"]
        sc["calculation_breakdown"].update(
            {
                "overall_evidence_coverage": sc["evidence_coverage"],
                "shared_evidence_coverage": shared_cov_disp,
                "shared_metrics_performance": shared_perf_disp,
                "shared_criteria": sorted(shared_criteria),
                "possible_satisfaction_range": sc["possible_range"],
            }
        )

        ranked_raw.append(
            RankedModelOut(
                rank=0,
                input_name=item.input_name,
                resolved_status=item.status,
                model=m,
                match_score=sc["confirmed_satisfaction"],
                observed_compatibility=sc["observed_compatibility"],
                confirmed_satisfaction=sc["confirmed_satisfaction"],
                evidence_coverage=sc["evidence_coverage"],
                overall_evidence_coverage=sc["evidence_coverage"],
                shared_evidence_coverage=shared_cov_disp,
                shared_metrics_performance=shared_perf_disp,
                missing_primary_evidence=sc["missing_primary_evidence"],
                confidence=conf,
                eligibility_confidence=sc["eligibility_confidence"],
                performance_confidence=sc["performance_confidence"],
                eligibility_status=sc["eligibility_status"],
                eligible=sc["eligible"],
                eligibility_note=sc["eligibility_note"],
                constraint_checks=[ConstraintCheckOut(**c) for c in sc["constraint_checks"]],
                failed_constraints=[ConstraintCheckOut(**c) for c in sc["failed_constraints"]],
                unknown_constraints=[ConstraintCheckOut(**c) for c in sc["unknown_constraints"]],
                possible_satisfaction_range=sc["possible_range"],
                criterion_scores=sc["criteria_pct"],
                criterion_evidence=sc["evidence_types"],
                criterion_notes=sc["criterion_notes"],
                score_contributions=sc["contributions"],
                benchmark_mappings=sc["benchmark_mappings"],
                indirect_evidence_notes=sc["indirect_notes"],
                calculation_breakdown=sc["calculation_breakdown"],
                effective_cost_per_workload=sc["total_cost"],
                cost_per_1m_equivalent=sc["per_1m"],
                offpeak_cost_per_workload=sc["offpeak_cost"],
                cost_calculation_notes=sc["cost_note"],
                advantages=adv,
                limitations=lims,
                unverified_requirements=sc["unverified"],
                unverified_primary_requirements=sc["unverified_primary"],
                mandatory_failures=sc["mandatory_fails"],
                best_use_case=m.best_use_case or "Unspecified",
                main_weakness=weakness,
            )
        )

    _elig_order = {"eligible": 0, "needs_verification": 1, "ineligible": 2}
    all_have_strong_shared = len(eligible_scored) >= 2 and all(
        r.shared_evidence_coverage >= 50.0 for r in ranked_raw if r.model is not None and r.eligible
    )
    ranked_raw.sort(
        key=lambda r: (
            1 if r.model is None else 0,
            _elig_order.get(r.eligibility_status, 2),
            -(r.shared_metrics_performance if (all_have_strong_shared and r.shared_metrics_performance is not None) else (r.confirmed_satisfaction if r.confirmed_satisfaction is not None else -1.0)),
            -(r.confirmed_satisfaction if r.confirmed_satisfaction is not None else -1.0),
            -(r.observed_compatibility if r.observed_compatibility is not None else -1.0),
            r.input_name.lower(),
        )
    )
    for idx, r in enumerate(ranked_raw):
        r.rank = idx + 1

    top = ranked_raw[0] if ranked_raw and ranked_raw[0].model is not None else None
    if top:
        for other in ranked_raw[1:]:
            if other.model is None:
                other.why_lower = "Could not be identified with verified metadata."
            elif other.eligibility_status == "ineligible":
                other.why_lower = other.eligibility_note
            elif other.eligibility_status == "needs_verification":
                other.why_lower = other.eligibility_note
            elif gate_triggered:
                other.why_lower = "No primary-requirement winner declared due to insufficient comparable evidence."
            elif top.confirmed_satisfaction is not None and other.confirmed_satisfaction is not None and other.confirmed_satisfaction < top.confirmed_satisfaction:
                diff = round(top.confirmed_satisfaction - other.confirmed_satisfaction, 2)
                shared_part = f"; shared metrics {other.shared_metrics_performance:.1f}% vs {top.shared_metrics_performance:.1f}%" if other.shared_metrics_performance is not None and top.shared_metrics_performance is not None else ""
                other.why_lower = f"Scored {diff:g} pts lower than {top.model.name} on confirmed satisfaction (observed {other.observed_compatibility:.1f}% vs {top.observed_compatibility:.1f}%{shared_part})."
            elif other.evidence_coverage + 5 < top.evidence_coverage:
                other.why_lower = f"Lower evidence coverage ({other.evidence_coverage:.1f}% vs {top.evidence_coverage:.1f}%); extra documentation alone does not prove superior capability."

    # Alternative Winners — ZERO when zero_eligible or insufficient_verification;
    # when a primary performance gate triggers, suppress overall & task quality winners while keeping verified objective secondary comparisons (e.g. workload cost, local availability).
    alts: list[AlternativeWinnerOut] = []
    valid = [r for r in ranked_raw if r.model is not None and r.eligible]
    if valid and total_weight > 0:
        def add_best(cat: str, label: str, key_fn, reason_fn):
            elig_pool = [r for r in valid if key_fn(r) is not None]
            if not elig_pool:
                return
            w_obj = max(elig_pool, key=key_fn)
            if w_obj.model is not None:
                alts.append(AlternativeWinnerOut(category=cat, label=label, model_name=w_obj.model.name, reason=reason_fn(w_obj)))

        if not only_eligible_model and len(valid) >= 2:
            if not gate_triggered:
                add_best(
                    "overall",
                    "Highest confirmed satisfaction",
                    lambda r: r.confirmed_satisfaction,
                    lambda r: f"{r.confirmed_satisfaction:.1f}% confirmed ({r.observed_compatibility:.1f}% observed × {r.evidence_coverage:.1f}% evidence, {r.performance_confidence} perf. confidence).",
                )
                if weights.get("coding", 0) > 0:
                    add_best("coding", "Best for coding", lambda r: r.criterion_scores.get("coding"), lambda r: "Strongest head-to-head comparable coding benchmark." if r.criterion_evidence.get("coding") == "comparable_benchmark" else "Coding capability flag only (benchmark unavailable).")
                if weights.get("math", 0) > 0:
                    add_best("math", "Best for mathematics", lambda r: r.criterion_scores.get("math") if r.criterion_evidence.get("math") == "comparable_benchmark" else None, lambda r: r.criterion_notes.get("math", "Comparable math benchmark winner."))
                if weights.get("competitive_programming", 0) > 0:
                    add_best("competitive_programming", "Best for competitive programming", lambda r: r.criterion_scores.get("competitive_programming") if r.criterion_evidence.get("competitive_programming") == "comparable_benchmark" else None, lambda r: r.criterion_notes.get("competitive_programming", "Comparable competitive programming winner."))
                if weights.get("scientific_reasoning", 0) > 0:
                    add_best("scientific_reasoning", "Best for scientific reasoning", lambda r: r.criterion_scores.get("scientific_reasoning") if r.criterion_evidence.get("scientific_reasoning") == "comparable_benchmark" else None, lambda r: r.criterion_notes.get("scientific_reasoning", "Comparable scientific reasoning winner."))
                if weights.get("agentic", 0) > 0:
                    add_best("agentic", "Best for autonomous agents", lambda r: r.criterion_scores.get("agentic"), lambda r: "Strongest agentic benchmark score." if r.criterion_evidence.get("agentic") in ("comparable_benchmark", "published_benchmark_single") else "Agentic capability flag only.")
                if weights.get("vision", 0) > 0 or weights.get("multimedia", 0) > 0:
                    add_best("vision", "Best for vision & visual reasoning", lambda r: r.criterion_scores.get("vision") if r.criterion_evidence.get("vision") == "comparable_benchmark" else None, lambda r: r.criterion_notes.get("vision", "Comparable vision benchmark winner."))
                if weights.get("reasoning", 0) > 0:
                    add_best("reasoning", "Best for reasoning", lambda r: r.criterion_scores.get("reasoning"), lambda r: "Benchmark-backed reasoning score." if r.criterion_evidence.get("reasoning") in ("comparable_benchmark", "published_benchmark_single") else "Reasoning API flag verified (accuracy unbenchmarked).")
                if weights.get("tool_calling", 0) > 0:
                    add_best("tools", "Best for tool calling", lambda r: r.criterion_scores.get("tool_calling"), lambda r: "Benchmark-backed tool/agentic score." if r.criterion_evidence.get("tool_calling") in ("comparable_benchmark", "published_benchmark_single") else "Tool calling API flag supported (reliability unbenchmarked).")
            if weights.get("cost_efficiency", 0) > 0:
                add_best("budget", "Best budget option (workload estimate)", lambda r: r.criterion_scores.get("cost_efficiency"), lambda r: _fmt_price(r.model, r.effective_cost_per_workload))
            if weights.get("speed", 0) > 0:
                add_best("speed", "Fastest measured option", lambda r: r.model.measured_tokens_per_sec if r.model and r.model.measured_tokens_per_sec is not None else None, lambda r: f"{r.model.measured_tokens_per_sec:g} tok/s measured." if r.model else "")
        if weights.get("local_execution", 0) > 0:
            add_best("local", "Best for local execution", lambda r: r.criterion_scores.get("local_execution") if r.model and r.model.local_available != "not_supported" else None, lambda r: f"Local available (~{r.model.estimated_ram_gb or '?'} GB RAM)." if r.model else "")

    # Comparison Table sections
    def make_row(label: str, getter, higher_numeric: bool | None = None, lower_numeric: bool = False) -> dict[str, Any]:
        vals: list[str] = []
        raw_nums: list[float | None] = []
        for it in resolved:
            if it.model is None:
                vals.append("Unknown")
                raw_nums.append(None)
            else:
                v, n = getter(it.model)
                vals.append(v)
                raw_nums.append(n)
        best_indices: list[int] = []
        known_nums = [(i, x) for i, x in enumerate(raw_nums) if x is not None]
        if len(known_nums) >= 2:
            target = min(x for _, x in known_nums) if lower_numeric else (max(x for _, x in known_nums) if higher_numeric else None)
            if target is not None:
                best_indices = [i for i, x in known_nums if x == target]
        return {"label": label, "values": vals, "best_indices": best_indices, "is_different": len({v.lower() for v in vals}) > 1}

    bench_meta: dict[str, tuple[str, str, bool]] = {}
    for it in resolved:
        if not it.model:
            continue
        for b in it.model.benchmarks:
            bn = str(b.get("name") or "").strip()
            bkey = str(b.get("slug") or bn).strip().lower()
            unit = str(b.get("unit") or "").strip().lower()
            if bn and bn not in bench_meta:
                bench_meta[bn] = (bkey, unit, (bkey, unit) in comparable_keys)

    ordered_benches = sorted(bench_meta.keys(), key=lambda bn: (0 if bench_meta[bn][2] else 1, bn))
    comparable_bench_names = [bn for bn in ordered_benches if bench_meta[bn][2]]

    def _bench_cell(m: ModelOut, target: str) -> tuple[str, float | None]:
        for b in m.benchmarks:
            if b.get("name") == target:
                sc = b.get("score")
                notes = f" — {b['eval_notes']}" if b.get("eval_notes") else ""
                src = str(b.get("source_type") or "").replace("_", " ")
                return f"{sc:g}{b.get('unit') or ''}{notes} ({src})", float(sc) if isinstance(sc, (int, float)) else None
        return "Unavailable", None

    benchmark_rows = (
        [make_row(f"{bn} [Comparable]" if bench_meta[bn][2] else f"{bn} [Single model]", lambda m, target=bn: _bench_cell(m, target), higher_numeric=bench_meta[bn][2]) for bn in ordered_benches]
        if ordered_benches
        else [make_row("Published Results", lambda _m: ("Verified benchmark data unavailable", None))]
    )

    scored_by_slug = {r.model.slug: r for r in ranked_raw if r.model is not None}

    def _est_cost_cell(m: ModelOut) -> tuple[str, float | None]:
        rk = scored_by_slug.get(m.slug)
        if not rk or rk.effective_cost_per_workload is None or rk.cost_per_1m_equivalent is None:
            return "Unknown", None
        txt = f"${rk.effective_cost_per_workload:.3f} (${rk.cost_per_1m_equivalent:.3f}/1M eq.)"
        if rk.offpeak_cost_per_workload is not None:
            txt += f" · off-peak ${rk.offpeak_cost_per_workload:.3f}"
        return txt, rk.effective_cost_per_workload

    workload_label = req.workload_profile.get("name", "Balanced workload") if req.workload_profile else "Balanced workload"

    sections = [
        ComparisonSectionOut(
            id="general",
            title="General",
            rows=[
                make_row("Developer", lambda m: (m.developer or "Unknown", None)),
                make_row("Model Family", lambda m: (m.family or "Unknown", None)),
                make_row("Version", lambda m: (m.version or "Unknown", None)),
                make_row("License", lambda m: (m.license_name or "Unknown", None)),
                make_row("Open Weights", lambda m: (m.open_weight.replace("_", " ").title(), _spec_cap_01(m.open_weight)), higher_numeric=True),
                make_row("Parameters", lambda m: (m.parameter_count_label or "Unknown", None)),
                make_row("Knowledge Cutoff", lambda m: (m.knowledge_cutoff or "Unknown", None)),
                make_row("Hugging Face Repo", lambda m: (m.hugging_face_id or "Unknown", None)),
                make_row("Data Freshness", lambda m: ("Stale cache" if m.stale_data else "Fresh / Verified", None)),
            ],
        ),
        ComparisonSectionOut(
            id="technical",
            title="Technical Specifications",
            rows=[
                make_row("Context Window", lambda m: (f"{m.context_window:,} tokens" if m.context_window else "Unknown", float(m.context_window) if m.context_window else None), higher_numeric=True),
                make_row("Max Output Tokens", lambda m: (f"{m.max_output_tokens:,}" if m.max_output_tokens else "Unknown", float(m.max_output_tokens) if m.max_output_tokens else None), higher_numeric=True),
                make_row("Architecture", lambda m: (m.architecture or "Unknown", None)),
                make_row("Tokenizer", lambda m: (m.tokenizer or "Unknown", None)),
                make_row("Input Modalities", lambda m: (", ".join(m.input_modalities) if m.input_modalities else "Unknown", None)),
                make_row("Output Modalities", lambda m: (", ".join(m.output_modalities) if m.output_modalities else "Unknown", None)),
                make_row("Tool Calling (API flag)", lambda m: (m.capabilities.get("tool_calling", "unknown").replace("_", " ").title(), _spec_cap_01(m.capabilities.get("tool_calling"))), higher_numeric=True),
                make_row("Structured Output", lambda m: (m.capabilities.get("structured_output", "unknown").replace("_", " ").title(), _spec_cap_01(m.capabilities.get("structured_output"))), higher_numeric=True),
                make_row("Reasoning Support (API flag)", lambda m: (m.capabilities.get("reasoning", "unknown").replace("_", " ").title(), _spec_cap_01(m.capabilities.get("reasoning"))), higher_numeric=True),
                make_row("Reasoning Config", lambda m: (_fmt_reasoning_config(m), None)),
                make_row("Vision Support", lambda m: (m.capabilities.get("vision", "unknown").replace("_", " ").title(), _spec_cap_01(m.capabilities.get("vision"))), higher_numeric=True),
                make_row("Multimedia Support", lambda m: (m.capabilities.get("multimedia", "unknown").replace("_", " ").title(), _spec_cap_01(m.capabilities.get("multimedia"))), higher_numeric=True),
                make_row("Streaming", lambda m: (m.capabilities.get("streaming", "unknown").replace("_", " ").title(), None)),
            ],
        ),
        ComparisonSectionOut(
            id="pricing",
            title="Pricing & Workload Cost",
            rows=[
                make_row("Pricing Type", lambda m: (m.pricing_type.replace("_", " ").title(), None)),
                make_row("Input / 1M tokens", lambda m: ("$0 (free/local)" if m.free_tier else (f"${m.input_cost_per_m:g}" if m.input_cost_per_m is not None else "Unknown"), 0.0 if m.free_tier else m.input_cost_per_m), lower_numeric=True),
                make_row("Output / 1M tokens", lambda m: ("$0 (free/local)" if m.free_tier else (f"${m.output_cost_per_m:g}" if m.output_cost_per_m is not None else "Unknown"), 0.0 if m.free_tier else m.output_cost_per_m), lower_numeric=True),
                make_row("Cached Input / 1M", lambda m: (f"${m.cached_input_cost_per_m:g}" if m.cached_input_cost_per_m is not None else "Unknown", m.cached_input_cost_per_m), lower_numeric=True),
                make_row(f"Est. Cost ({workload_label})", _est_cost_cell, lower_numeric=True),
                make_row("Off-Peak / Pricing Overrides", lambda m: (_fmt_override_row(m), None)),
            ],
        ),
    ]

    if req.requires_local or (req.detected_preferences or {}).get("open_weight_preferred"):
        sections.append(
            ComparisonSectionOut(
                id="local",
                title="Local Execution & Hardware",
                rows=[
                    make_row("Local Availability", lambda m: (m.local_available.replace("_", " ").title(), None)),
                    make_row("Estimated RAM", lambda m: (f"~{m.estimated_ram_gb:g} GB" if m.estimated_ram_gb else "Unknown / N/A", m.estimated_ram_gb), lower_numeric=True),
                    make_row("Estimated VRAM", lambda m: (f"~{m.estimated_vram_gb:g} GB" if m.estimated_vram_gb else "Unknown / N/A", m.estimated_vram_gb), lower_numeric=True),
                    make_row("CPU Compatible", lambda m: (m.cpu_compatible.replace("_", " ").title(), None)),
                    make_row("Quantization", lambda m: (", ".join(m.quantization_options) or "Unknown / N/A", None)),
                    make_row("Inference Engines", lambda m: (", ".join(m.inference_engines) or "Cloud API", None)),
                ],
            )
        )

    sections.append(ComparisonSectionOut(id="benchmarks", title="Verified Benchmarks", rows=benchmark_rows))

    # Determine explicit Result State (States A–G!)
    unresolved = [it for it in resolved if it.status != "identified"]
    uc_str = ", ".join(req.use_cases).lower()
    insufficient_warn: str | None = None
    recommended: RankedModelOut | None = None
    rec_status: str = "insufficient"
    result_state: str = "multiple_eligible"

    if eligible_count == 0 and needs_ver_count == 0 and ineligible_count > 0:
        # STATE C: ZERO ELIGIBLE MODELS
        result_state = "zero_eligible"
        rec_status = "insufficient"
        recommended = None
        alts = []
        insufficient_warn = "No AI model satisfies all your mandatory requirements."
        rec_summary = (
            "No AI model satisfies all your mandatory requirements. "
            f"All {ineligible_count} identified model(s) failed at least one mandatory or prohibited constraint; "
            "no winner or alternative winner is recommended. Review each failed requirement below."
        )
        verdict = "No AI model satisfies all your mandatory requirements. Adjust your requirements or compare additional models."
    elif eligible_count == 0 and needs_ver_count > 0:
        # STATE D: INSUFFICIENT VERIFICATION
        result_state = "insufficient_verification"
        rec_status = "insufficient"
        recommended = None
        alts = []
        insufficient_warn = "No model could be fully verified against your mandatory requirements."
        rec_summary = (
            "No model could be fully verified against your mandatory requirements. "
            f"{needs_ver_count} model(s) have UNKNOWN mandatory constraints (and {ineligible_count} failed). "
            "Do not treat unverified constraints as satisfied."
        )
        verdict = "No model could be fully verified against your mandatory requirements. Verify the missing specifications listed below."
    elif len(unresolved) == len(resolved):
        # STATE G: UNKNOWN MODELS
        result_state = "unknown_model"
        rec_status = "insufficient"
        recommended = None
        alts = []
        insufficient_warn = "Entered models could not be identified from verified sources."
        rec_summary = insufficient_warn
        verdict = "Correct the model identifiers above and compare again."
    elif only_eligible_model and top and top.model and top.eligible:
        # STATE B: ONE ELIGIBLE MODEL
        result_state = "single_eligible"
        rec_status = "single_eligible"
        recommended = top
        excl_names = [f"{r.model.name if r.model else r.input_name} ({r.eligibility_note})" for r in ranked_raw if r.eligibility_status != "eligible"]
        missing_txt = f" Missing task-specific performance evidence: {'; '.join(top.missing_primary_evidence)}." if top.missing_primary_evidence else ""
        insufficient_warn = f"Only eligible model among your selections.{missing_txt}"
        rec_summary = (
            f"Only eligible model among your selections. {top.model.name} satisfies all mandatory requirements "
            f"(eligibility confidence: {top.eligibility_confidence}; performance confidence: {top.performance_confidence}). "
            f"It is NOT automatically labeled the highest-performing model. Excluded/unverified: {'; '.join(excl_names)}."
            + missing_txt
        )
        verdict = f"{top.model.name} is the only eligible model among your selections for {uc_str} (eligibility: {top.eligibility_confidence}, performance: {top.performance_confidence})." + missing_txt
    elif req.conflicting_notes and eligible_count == 0:
        # STATE F: CONFLICTING REQUIREMENTS
        result_state = "conflicting_requirements"
        rec_status = "insufficient"
        recommended = None
        alts = []
        insufficient_warn = " ".join(req.conflicting_notes)
        rec_summary = f"Conflicting requirements detected: {insufficient_warn}"
        verdict = "Resolve the conflicting requirements and re-run the comparison."
    elif gate_triggered and gate_message:
        # STATE E: INSUFFICIENT PERFORMANCE EVIDENCE (task-gated)
        result_state = "insufficient_performance_evidence"
        rec_status = "insufficient_evidence"
        recommended = None
        needed = ", ".join(gate_benchmarks)
        insufficient_warn = f"{gate_message} Eligible models were found, but comparable performance evidence is insufficient to determine a winner. Needed: {needed}."
        rec_summary = (
            f"{gate_message} Eligible models were found, but comparable performance evidence is insufficient to determine a winner "
            f"({needed}). Specifications and secondary comparisons remain listed separately below."
        )
        verdict = f"{gate_message} Compare eligible models on {needed} before choosing a winner for {uc_str}."
    elif total_weight <= 0 and eligible_count >= 1:
        # Mandatory-only gates without performance preferences: return eligible choices without inventing a ranking!
        result_state = "multiple_eligible" if eligible_count >= 2 else "single_eligible"
        rec_status = "single_eligible" if eligible_count == 1 else "insufficient_evidence"
        recommended = top if eligible_count == 1 else None
        insufficient_warn = "Only mandatory requirements were specified (no performance preferences); eligible models are listed without an invented performance ranking."
        rec_summary = insufficient_warn
        verdict = "All listed eligible models satisfy your mandatory constraints. Add performance preferences to rank them."
    elif top and top.model and top.eligible and top.confirmed_satisfaction is not None and top.evidence_coverage >= 25.0:
        # STATE A: MULTIPLE ELIGIBLE MODELS
        result_state = "multiple_eligible"
        recommended = top
        if top.unverified_primary_requirements or top.performance_confidence in ("low", "insufficient"):
            rec_status = "provisional"
            insufficient_warn = f"Provisional recommendation (not definitive): {top.model.name} leads on available evidence ({top.evidence_coverage:.1f}% overall / {top.shared_evidence_coverage:.1f}% shared coverage), with unverified primary criteria ({', '.join(top.unverified_primary_requirements) or 'low coverage'})."
            unver_note = f" Unverified primary requirements remain: {', '.join(top.unverified_primary_requirements)}." if top.unverified_primary_requirements else " Unverified evidence lowers confidence."
            rec_summary = (
                f"Provisional recommendation for {uc_str}: {top.model.name} scores {top.confirmed_satisfaction:.1f}% confirmed satisfaction "
                f"({top.observed_compatibility:.1f}% observed × {top.evidence_coverage:.1f}% evidence coverage; shared metrics: "
                f"{f'{top.shared_metrics_performance:.1f}%' if top.shared_metrics_performance is not None else 'N/A'})."
                + unver_note
                + " Confirmed satisfaction measures verified requirement support, not overall model intelligence."
            )
            verdict = f"Provisionally consider {top.model.name} for {uc_str} ({top.confirmed_satisfaction:.1f}% confirmed / {top.evidence_coverage:.1f}% evidence). What could change this: verifying {', '.join(top.unverified_primary_requirements) or 'missing task benchmarks'}."
        else:
            rec_status = "definitive"
            rec_summary = (
                f"Based on your active requirements ({uc_str}), {top.model.name} achieves the highest confirmed satisfaction "
                f"at {top.confirmed_satisfaction:.1f}% ({top.observed_compatibility:.1f}% observed × {top.evidence_coverage:.1f}% evidence; "
                f"shared metrics: {f'{top.shared_metrics_performance:.1f}%' if top.shared_metrics_performance is not None else 'N/A'}). "
                "Confirmed satisfaction measures verified requirement support, not overall model intelligence."
            )
            verdict = f"Choose {top.model.name} for {uc_str} ({top.confirmed_satisfaction:.1f}% confirmed / {top.evidence_coverage:.1f}% evidence)."
    else:
        result_state = "insufficient_performance_evidence"
        rec_status = "insufficient_evidence"
        recommended = None
        insufficient_warn = "Insufficient comparable evidence to determine a winner."
        rec_summary = "Eligible models were found, but comparable performance evidence is insufficient to determine a winner."
        verdict = "Review the verified specifications and missing evidence notes below before committing to a model."

    explanation_details = {
        "requested": req.use_cases,
        "mandatory": [sr.field for sr in req.structured_requirements if sr.priority == "mandatory"],
        "weights_applied": weights,
        "excluded_criteria": sorted(set((req.constraints or {}).get("irrelevant") or []) | set((req.constraints or {}).get("prohibited") or [])),
        "qualifying_models": [r.model.name for r in ranked_raw if r.model and r.eligibility_status == "eligible"],
        "needs_verification_models": [r.model.name for r in ranked_raw if r.model and r.eligibility_status == "needs_verification"],
        "ineligible_models": [r.model.name for r in ranked_raw if r.model and r.eligibility_status == "ineligible"],
        "missing_information": sorted({m_ev for r in ranked_raw for m_ev in r.missing_primary_evidence}),
        "what_could_change": (
            "Adding verified primary benchmarks (" + ", ".join(gate_benchmarks) + "), changing mandatory thresholds, or adjusting criteria priorities."
            if gate_benchmarks
            else "Verified measurements for currently unverified/unknown criteria, updated provider pricing, or adjusted user priorities."
        ),
    }

    scoring_methodology = {
        "internal_scale": "Normalized [0.0, 1.0] floats (no intermediate rounding; % for display only).",
        "requirement_states": req.requirement_states,
        "exclusive_focus": req.exclusive_focus,
        "all_mandatory": req.all_mandatory,
        "observed_compatibility": "sum(w_i * ev_i * score_i) / sum(w_i * ev_i)",
        "evidence_coverage": "sum(w_i * ev_i) / sum(w_i)",
        "confirmed_satisfaction": "observed_compatibility * evidence_coverage",
        "normalization_methods": {
            "percentage_and_index": "Direct score / 100 clamped to [0, 1].",
            "elo_comparable": "Pairwise Elo expected win probability strictly among models sharing the exact same (arena, category) Elo benchmark. Single-model Elo is NOT converted into %.",
            "context_window": "Log-scaled continuous 4,000 tokens (0.0) -> 1,048,576 tokens (1.0).",
            "cost_efficiency": "Continuous workload formula: 1 / (1 + (cost_per_1m_equiv / 1.5)^0.85).",
            "feature_flag": "Conservative 0.60 supported / 0.35 partial / 0.0 not_supported at 0.5x evidence (never 1.00 accuracy).",
        },
        "primary_evidence_gate": {"triggered": gate_triggered, "message": gate_message, "recommended_benchmarks": gate_benchmarks},
        "workload_profile": req.workload_profile,
        "disclaimer": "Confirmed satisfaction reflects verified support for stated requirements, not overall model intelligence. Possible satisfaction ranges are NOT statistical confidence intervals.",
    }

    return CompareResponse(
        analyzed_requirements=req,
        identified_models=resolved,
        rankings=ranked_raw,
        recommended=recommended,
        recommendation_status=rec_status,  # type: ignore[arg-type]
        result_state=result_state,  # type: ignore[arg-type]
        only_eligible_model=only_eligible_model,
        eligible_count=eligible_count,
        needs_verification_count=needs_ver_count,
        ineligible_count=ineligible_count,
        failed_requirement_details=failed_details,
        explanation_details=explanation_details,
        evidence_gate_triggered=gate_triggered,
        evidence_gate_message=gate_message,
        recommended_benchmarks=gate_benchmarks,
        recommendation_summary=rec_summary,
        final_verdict=verdict,
        alternative_winners=alts,
        comparison_sections=sections,
        weights_used=weights,
        comparable_benchmarks=comparable_bench_names,
        scoring_methodology=scoring_methodology,
        duplicates_removed=duplicates_removed,
        insufficient_evidence_warning=insufficient_warn,
        progress_steps=[
            "Extracting structured requirements & numerical limits",
            "Resolving exact model identities & sources",
            "Validating mandatory constraints (PASS / FAIL / UNKNOWN)",
            "Comparing shared evidence & task-specific benchmarks",
            "Generating evidence-based result & calculation trace",
        ],
        generated_at=datetime.now(UTC),
    )
