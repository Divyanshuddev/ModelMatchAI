"""Three-state mandatory/prohibited constraint & AND/OR eligibility engine.

Rules:
- Every mandatory constraint evaluates strictly to:
    PASS    : Verified data confirms the requirement is satisfied.
    FAIL    : Verified data confirms the requirement is violated.
    UNKNOWN : Available information is insufficient.
- Model eligibility:
    Any mandatory FAIL            -> ineligible
    No FAIL, any mandatory UNKNOWN -> needs_verification
    All mandatory constraints PASS -> eligible
- High performance scores NEVER override a failed mandatory constraint.
- Never silently relaxes user requirements.
"""

from __future__ import annotations

import re
from typing import Any

from app.schemas.api import ModelOut, RequirementAnalysisOut


def _compare_numeric(actual: float | None, operator: str, target: float | list[float]) -> str:
    if actual is None:
        return "UNKNOWN"
    if operator == "between" and isinstance(target, list) and len(target) == 2:
        lo, hi = float(target[0]), float(target[1])
        return "PASS" if lo <= actual <= hi else "FAIL"
    t = float(target[0] if isinstance(target, list) else target)
    if operator == ">=":
        return "PASS" if actual >= t else "FAIL"
    if operator == ">":
        return "PASS" if actual > t else "FAIL"
    if operator == "<=":
        return "PASS" if actual <= t else "FAIL"
    if operator == "<":
        return "PASS" if actual < t else "FAIL"
    if operator == "==":
        return "PASS" if abs(actual - t) <= 1e-9 else "FAIL"
    return "UNKNOWN"


def _fmt_diff(actual: float | None, operator: str, target: float | list[float], unit: str) -> str | None:
    if actual is None:
        return "Unknown / unverified"
    if operator == "between" and isinstance(target, list) and len(target) == 2:
        lo, hi = float(target[0]), float(target[1])
        if actual < lo:
            return f"{actual - lo:+,g} {unit} below min"
        if actual > hi:
            return f"{actual - hi:+,g} {unit} above max"
        return "0 (within range)"
    t = float(target[0] if isinstance(target, list) else target)
    diff = actual - t
    if unit == "tokens":
        return f"{int(round(diff)):+,} tokens"
    return f"{diff:+,g} {unit}"


def _primary_source(m: ModelOut, field_hint: str | None = None) -> str:
    if field_hint and m.field_evidence:
        ev = m.field_evidence.get(field_hint)
        if isinstance(ev, dict) and ev.get("source_url"):
            return str(ev["source_url"])
    if m.sources:
        return str(m.sources[0].get("url") or m.sources[0].get("title") or "Catalog")
    return m.official_url or "Unknown source"


def _has_hosted_api(m: ModelOut) -> str:
    if m.providers:
        return "PASS" if any(not p.get("is_local") for p in m.providers) else "FAIL"
    if m.local_available == "not_supported":
        return "PASS"
    if m.local_available == "supported" and (m.input_cost_per_m == 0.0 and m.output_cost_per_m == 0.0 and not m.pricing_type == "free_hosted_api"):
        return "FAIL"
    return "UNKNOWN"


def _is_free_hosted_api(m: ModelOut) -> tuple[str, str]:
    """Never classify a model as free hosted API solely because weights are downloadable."""
    ptype = getattr(m, "pricing_type", None)
    hosted_status = _has_hosted_api(m)
    if hosted_status == "FAIL":
        return "FAIL", "Local-only model (no free hosted API verified)"
    if ptype == "free_hosted_api":
        return "PASS", "Free hosted API ($0 input / $0 output)"
    if ptype == "limited_free_tier":
        return "UNKNOWN", "Limited free tier (verify usage caps / free-only guarantee)"
    if m.input_cost_per_m is not None and m.output_cost_per_m is not None:
        if m.input_cost_per_m == 0.0 and m.output_cost_per_m == 0.0 and hosted_status == "PASS":
            return "PASS", "$0 input / $0 output hosted API"
        if m.input_cost_per_m > 0.0 or m.output_cost_per_m > 0.0:
            return "FAIL", f"${m.input_cost_per_m:g} in / ${m.output_cost_per_m:g} out per 1M tokens (paid)"
    return "UNKNOWN", "Hosted API pricing unknown"


def _check_provider_or_engine(m: ModelOut, term: str) -> str:
    t = term.lower().strip()
    engines = {e.lower() for e in (m.inference_engines or [])}
    prov_slugs = {str(p.get("slug") or "").lower() for p in (m.providers or [])}
    prov_names = {str(p.get("name") or "").lower() for p in (m.providers or [])}
    all_known = engines | prov_slugs | prov_names
    if any(t in x for x in all_known):
        return "PASS"
    if all_known:
        return "FAIL"
    return "UNKNOWN"


def _active_params_b(m: ModelOut) -> float | None:
    label = m.parameter_count_label or ""
    am = re.search(r"A(\d+(?:\.\d+)?)\s*B\b", label, re.IGNORECASE)
    return float(am.group(1)) if am else None


def evaluate_model_constraints(
    m: ModelOut,
    req: RequirementAnalysisOut,
) -> dict[str, Any]:
    """Evaluate all mandatory, prohibited, numerical, and logical AND/OR constraints.

    Returns:
      eligibility_status: "eligible" | "needs_verification" | "ineligible"
      eligible: bool (True ONLY when eligibility_status == "eligible")
      checks: list[dict] with {field, requirement, operator, required_value, actual_value,
                               difference, status (PASS|FAIL|UNKNOWN), source, reason}
      failures: list[dict] (subset with status == FAIL)
      unknowns: list[dict] (subset with status == UNKNOWN)
    """
    checks: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, str, str]] = set()

    def record(
        field: str,
        label: str,
        operator: str,
        required_val: Any,
        actual_val: Any,
        status: str,
        diff: str | None = None,
        source: str | None = None,
        reason: str | None = None,
    ) -> None:
        sig = (field, operator, str(required_val))
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        checks.append(
            {
                "field": field,
                "requirement": label,
                "operator": operator,
                "required_value": required_val,
                "actual_value": actual_val,
                "difference": diff,
                "status": status,
                "source": source or _primary_source(m, field),
                "reason": reason or "",
            }
        )

    states = req.requirement_states or {}
    prohibited = set((req.constraints or {}).get("prohibited") or [])
    structured = list(getattr(req, "structured_requirements", None) or [])
    logical_groups = list((req.constraints or {}).get("logical_groups") or [])

    # 1. Numerical / structured mandatory constraints
    for sr in structured:
        sr_d = sr if isinstance(sr, dict) else sr.model_dump()
        if sr_d.get("priority") != "mandatory":
            continue
        fld = sr_d["field"]
        op = sr_d["operator"]
        val = sr_d["value"]
        unit = sr_d.get("unit") or ""

        if fld == "context_window":
            actual = float(m.context_window) if m.context_window is not None else None
            st = _compare_numeric(actual, op, val)
            record(fld, f"Context window {op} {val:,} tokens" if isinstance(val, (int, float)) else f"Context window {op} {val}", op, val, m.context_window, st, _fmt_diff(actual, op, val, "tokens"), _primary_source(m, "context_window"))
        elif fld == "max_output_tokens":
            actual = float(m.max_output_tokens) if m.max_output_tokens is not None else None
            st = _compare_numeric(actual, op, val)
            record(fld, f"Max output tokens {op} {val:,}" if isinstance(val, (int, float)) else f"Max output tokens {op} {val}", op, val, m.max_output_tokens, st, _fmt_diff(actual, op, val, "tokens"), _primary_source(m, "max_output_tokens"))
        elif fld == "estimated_ram_gb":
            actual = float(m.estimated_ram_gb) if m.estimated_ram_gb is not None else None
            st = _compare_numeric(actual, op, val)
            record(fld, f"Estimated RAM {op} {val} GB", op, f"{val} GB", f"{m.estimated_ram_gb:g} GB" if m.estimated_ram_gb is not None else "Unknown", st, _fmt_diff(actual, op, val, "GB"), _primary_source(m, "estimated_ram_gb"))
        elif fld == "estimated_vram_gb":
            actual = float(m.estimated_vram_gb) if m.estimated_vram_gb is not None else None
            st = _compare_numeric(actual, op, val)
            record(fld, f"Estimated VRAM {op} {val} GB", op, f"{val} GB", f"{m.estimated_vram_gb:g} GB" if m.estimated_vram_gb is not None else "Unknown", st, _fmt_diff(actual, op, val, "GB"), _primary_source(m, "estimated_vram_gb"))
        elif fld == "parameter_count_billions":
            actual = float(m.parameter_count_billions) if m.parameter_count_billions is not None else None
            st = _compare_numeric(actual, op, val)
            record(fld, f"Parameters {op} {val}B", op, f"{val}B", m.parameter_count_label or "Unknown", st, _fmt_diff(actual, op, val, "B"), _primary_source(m, "parameter_count_billions"))
        elif fld == "active_parameter_count_billions":
            actual = _active_params_b(m)
            st = _compare_numeric(actual, op, val)
            record(fld, f"Active parameters {op} {val}B", op, f"{val}B", f"{actual:g}B" if actual is not None else "Unknown", st, _fmt_diff(actual, op, val, "B"), _primary_source(m, "parameter_count_billions"))
        elif fld == "input_cost_per_m":
            actual = 0.0 if m.free_tier else (float(m.input_cost_per_m) if m.input_cost_per_m is not None else None)
            st = _compare_numeric(actual, op, val)
            record(fld, f"Input price {op} ${val}/1M", op, f"${val}/1M", f"${actual:g}/1M" if actual is not None else "Unknown", st, _fmt_diff(actual, op, val, "USD/1M"), _primary_source(m, "pricing"))
        elif fld == "output_cost_per_m":
            actual = 0.0 if m.free_tier else (float(m.output_cost_per_m) if m.output_cost_per_m is not None else None)
            st = _compare_numeric(actual, op, val)
            record(fld, f"Output price {op} ${val}/1M", op, f"${val}/1M", f"${actual:g}/1M" if actual is not None else "Unknown", st, _fmt_diff(actual, op, val, "USD/1M"), _primary_source(m, "pricing"))
        elif fld == "cached_input_cost_per_m":
            actual = float(m.cached_input_cost_per_m) if m.cached_input_cost_per_m is not None else None
            st = _compare_numeric(actual, op, val)
            record(fld, f"Cached input price {op} ${val}/1M", op, f"${val}/1M", f"${actual:g}/1M" if actual is not None else "Unknown", st, _fmt_diff(actual, op, val, "USD/1M"), _primary_source(m, "pricing"))
        elif fld == "measured_tokens_per_sec":
            actual = float(m.measured_tokens_per_sec) if m.measured_tokens_per_sec is not None else None
            st = _compare_numeric(actual, op, val)
            record(fld, f"Generation speed {op} {val} tok/s", op, f"{val} tok/s", f"{actual:g} tok/s" if actual is not None else "Unknown", st, _fmt_diff(actual, op, val, "tok/s"), _primary_source(m, "measured_tokens_per_sec"))
        elif fld == "monthly_budget":
            record(fld, f"Monthly budget {op} {val} {unit}", op, f"{val} {unit}", "Workload unknown", "UNKNOWN", "Provide monthly token volume to verify affordability", _primary_source(m, "pricing"), "Monthly budget cannot be verified without expected token usage.")
        elif fld in ("latency_ms", "storage_gb", "api_rate_limit_rpm", "benchmark_accuracy_pct"):
            record(fld, f"{fld.replace('_', ' ').title()} {op} {val} {unit}".strip(), op, f"{val} {unit}".strip(), "Unknown", "UNKNOWN", "No verified measurement available", _primary_source(m))

    # 2. Mandatory capability / deployment / pricing boolean constraints
    prefs = req.detected_preferences or {}
    global_mand = bool(prefs.get("all_mandatory"))
    tag_states = {t.key: t.state for t in (req.tags or [])}

    def is_mand_tag(key: str) -> bool:
        return tag_states.get(key) == "mandatory" or (global_mand and tag_states.get(key) not in (None, "irrelevant", "prohibited", "low_priority"))

    # Native image input / vision
    if is_mand_tag("vision") or (req.requires_vision and (states.get("vision") == "mandatory" or global_mand)) or req.requires_vision:
        vis = m.capabilities.get("vision", "unknown")
        if vis == "unknown" and m.input_modalities:
            vis = "supported" if "image" in {x.lower() for x in m.input_modalities} else "not_supported"
        if states.get("vision") == "mandatory" or is_mand_tag("vision"):
            st = "PASS" if vis == "supported" else ("FAIL" if vis == "not_supported" else "UNKNOWN")
            record("image_input", "Native image input", "==", True, vis == "supported" if vis != "unknown" else "Unknown", st, None if st == "PASS" else ("Text-only input" if st == "FAIL" else "Modality unknown"), _primary_source(m, "input_modalities"))
        elif req.requires_vision and vis == "not_supported":
            record("image_input", "Image understanding support", "==", True, False, "FAIL", "Text-only input", _primary_source(m, "input_modalities"))

    # Multimedia input
    if req.requires_multimedia:
        mm = m.capabilities.get("multimedia", "unknown")
        if mm == "unknown" and m.input_modalities:
            mods = {x.lower() for x in m.input_modalities}
            mm = "supported" if ("image" in mods and ("video" in mods or "audio" in mods)) else ("partial" if "image" in mods else "not_supported")
        if states.get("multimedia") == "mandatory" or is_mand_tag("multimedia"):
            st = "PASS" if mm == "supported" else ("FAIL" if mm in ("not_supported", "partial") else "UNKNOWN")
            record("multimedia", "Multimedia input (image + video/audio)", "==", True, mm, st, None if st == "PASS" else f"Actual: {mm}", _primary_source(m, "input_modalities"))
        elif mm == "not_supported":
            record("multimedia", "Multimedia input support", "==", True, mm, "FAIL", "Text-only input", _primary_source(m, "input_modalities"))

    # Image generation output
    if req.requires_image_generation and (states.get("image_generation") == "mandatory" or is_mand_tag("image_generation")):
        ig = m.capabilities.get("image_generation", "unknown")
        if ig == "unknown" and m.output_modalities:
            ig = "supported" if "image" in {x.lower() for x in m.output_modalities} else "not_supported"
        st = "PASS" if ig == "supported" else ("FAIL" if ig == "not_supported" else "UNKNOWN")
        record("image_generation", "Image generation output", "==", True, ig, st, None if st == "PASS" else f"Actual: {ig}", _primary_source(m, "output_modalities"))

    # Tool / function calling (separate mandatory check when explicitly required/all_mandatory)
    if is_mand_tag("tool_calling") or (states.get("tool_calling") == "mandatory"):
        fc = m.capabilities.get("function_calling") or m.capabilities.get("tool_calling") or "unknown"
        st = "PASS" if fc == "supported" else ("FAIL" if fc == "not_supported" else "UNKNOWN")
        record("function_calling", "Function / tool calling", "==", True, fc, st, None if st == "PASS" else f"Actual: {fc}", _primary_source(m, "tool_calling"))

    # Structured JSON output
    if is_mand_tag("structured_output") or bool(prefs.get("requires_structured_output")) and global_mand:
        so = m.capabilities.get("structured_output", "unknown")
        st = "PASS" if so == "supported" else ("FAIL" if so == "not_supported" else "UNKNOWN")
        record("structured_output", "Structured JSON output", "==", True, so, st, None if st == "PASS" else f"Actual: {so}", _primary_source(m, "structured_output"))

    # Free availability (strict: downloadable open weights != free hosted API!)
    if bool(prefs.get("requires_free_hosted_api")):
        st, note = _is_free_hosted_api(m)
        record("free_hosted_api", "Completely free hosted API", "==", True, note, st, None if st == "PASS" else note, _primary_source(m, "pricing"))
    elif req.requires_free_only:
        if req.requires_local and m.local_available == "supported" and (m.open_weight == "supported" or getattr(m, "pricing_type", None) in ("local_execution", "free_open_weight", "free_hosted_api")):
            record("free_cost", "Zero API cost (local execution)", "==", True, "Local open-weight execution ($0 API cost)", "PASS", None, _primary_source(m, "local_available"))
        else:
            st, note = _is_free_hosted_api(m)
            record("free_hosted_api", "Completely free hosted API", "==", True, note, st, None if st == "PASS" else note, _primary_source(m, "pricing"))

    # Hosted API without local hardware
    if bool(prefs.get("no_local_hardware_required")):
        st = _has_hosted_api(m)
        act = "Hosted API available" if st == "PASS" else ("Local-only (requires local hardware)" if st == "FAIL" else "Unknown")
        record("hosted_api_no_local_hw", "Hosted API (no local hardware required)", "==", True, act, st, None if st == "PASS" else act, _primary_source(m, "providers"))

    # Local execution & CPU-only
    if req.requires_local:
        loc = m.local_available
        st = "PASS" if loc in ("supported", "config_dependent") else ("FAIL" if loc == "not_supported" else "UNKNOWN")
        record("local_execution", "Local / offline execution", "==", True, loc, st, None if st == "PASS" else "Cloud-only API", _primary_source(m, "local_available"))
        # Also apply legacy RAM constraint if no structured estimated_ram_gb check was already added
        if req.detected_ram_gb is not None and not any(c["field"] == "estimated_ram_gb" for c in checks):
            actual = float(m.estimated_ram_gb) if m.estimated_ram_gb is not None else None
            rst = _compare_numeric(actual, "<=", req.detected_ram_gb)
            record("estimated_ram_gb", f"Estimated RAM <= {req.detected_ram_gb:g} GB", "<=", f"{req.detected_ram_gb:g} GB", f"{m.estimated_ram_gb:g} GB" if m.estimated_ram_gb is not None else "Unknown", rst, _fmt_diff(actual, "<=", req.detected_ram_gb, "GB"), _primary_source(m, "estimated_ram_gb"))

    if bool(prefs.get("requires_cpu_only")):
        cpu = m.cpu_compatible
        st = "PASS" if cpu == "supported" else ("FAIL" if cpu in ("not_supported", "not_applicable") else "UNKNOWN")
        record("cpu_compatible", "CPU-only execution", "==", True, cpu, st, None if st == "PASS" else f"Actual: {cpu}", _primary_source(m, "cpu_compatible"))

    # 3. Prohibited capabilities
    if "vision" in prohibited:
        vis = m.capabilities.get("vision", "unknown")
        st = "FAIL" if vis == "supported" else ("PASS" if vis == "not_supported" else "UNKNOWN")
        record("prohibited_vision", "Must NOT support vision", "==", False, vis, st, "Has prohibited capability" if st == "FAIL" else None, _primary_source(m, "input_modalities"))
    if "image_generation" in prohibited:
        ig = m.capabilities.get("image_generation", "unknown")
        st = "FAIL" if ig == "supported" else ("PASS" if ig == "not_supported" else "UNKNOWN")
        record("prohibited_image_generation", "Must NOT support image generation", "==", False, ig, st, "Has prohibited capability" if st == "FAIL" else None, _primary_source(m, "output_modalities"))
    if "mandatory_subscription" in prohibited:
        ptype = getattr(m, "pricing_type", None) or "unknown"
        if ptype == "subscription_required":
            st, note = "FAIL", "Requires mandatory subscription"
        elif ptype in ("free_hosted_api", "limited_free_tier", "paid_inference", "local_execution", "free_open_weight"):
            st, note = "PASS", f"No mandatory subscription ({ptype.replace('_', ' ')})"
        else:
            st, note = "UNKNOWN", "Subscription requirement unknown"
        record("prohibited_subscription", "No mandatory subscription", "==", False, note, st, None if st == "PASS" else note, _primary_source(m, "pricing"))
    if "local_inference" in prohibited:
        loc_only = m.local_available == "supported" and _has_hosted_api(m) == "FAIL"
        record("prohibited_local_only", "No local-only deployment", "==", False, "local-only" if loc_only else m.local_available, "FAIL" if loc_only else "PASS", None, _primary_source(m, "local_available"))

    # 4. Logical AND / OR groups (e.g., "Must support Ollama or LM Studio", "Must support tool calling and structured JSON output")
    for grp in logical_groups:
        op_logic = str(grp.get("logic") or "AND").upper()
        terms = list(grp.get("terms") or [])
        if not terms:
            continue
        term_results = [_check_provider_or_engine(m, t) for t in terms]
        if op_logic == "OR":
            if "PASS" in term_results:
                st = "PASS"
            elif "UNKNOWN" in term_results:
                st = "UNKNOWN"
            else:
                st = "FAIL"
            label = f"Supports {' OR '.join(terms)}"
        else:
            if "FAIL" in term_results:
                st = "FAIL"
            elif "UNKNOWN" in term_results:
                st = "UNKNOWN"
            else:
                st = "PASS"
            label = f"Supports {' AND '.join(terms)}"
        record(
            f"logical_{op_logic.lower()}_{'_'.join(t.lower().replace(' ', '_') for t in terms)}",
            label,
            op_logic,
            terms,
            dict(zip(terms, term_results, strict=False)),
            st,
            None if st == "PASS" else f"Results: {dict(zip(terms, term_results, strict=False))}",
            _primary_source(m, "providers"),
        )

    failures = [c for c in checks if c["status"] == "FAIL"]
    unknowns = [c for c in checks if c["status"] == "UNKNOWN"]
    if failures:
        status = "ineligible"
    elif unknowns:
        status = "needs_verification"
    else:
        status = "eligible"

    return {
        "eligibility_status": status,
        "eligible": status == "eligible",
        "checks": checks,
        "failures": failures,
        "unknowns": unknowns,
    }
