"""Robust numerical requirement & unit normalization parser.

Handles:
- Digits & commas: 2000000, 2,000,000, 1.5
- Suffixes & word multipliers: K, M, B, million, thousand, billion, lakh, crore
- Written English numbers: "two million", "five hundred", "one hundred twenty eight thousand"
- Storage/memory: B, KB, MB, GB, TB (explicit decimal vs binary convention documented)
- Currencies & billing units: $0.50 per million tokens, ₹500 per month, /1M tokens
- Speed & latency: 100 tokens per second, 500 milliseconds, 1.2s
- Accuracy/benchmarks: 90% accuracy, >= 80% on SWE-bench
- Comparison operators: >=, <=, >, <, ==, between
- Strict field disambiguation (context_window != max_output_tokens, RAM != VRAM,
  monthly_budget != token pricing, total_params != active_params, input != output price).
"""

from __future__ import annotations

import re
from typing import Any

# Explicit word-number dictionary (covers 0..100+ compositional phrases like "two million", "one hundred twenty eight thousand")
_ONES: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES: dict[str, float] = {
    "hundred": 100.0,
    "k": 1_000.0,
    "thousand": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "m": 1_000_000.0,
    "million": 1_000_000.0,
    "millions": 1_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "cr": 10_000_000.0,
    "b": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
    "billions": 1_000_000_000.0,
}

_NUMBER_WORDS_PATTERN = (
    r"(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
    r"thousand|million|millions|billion|billions|lakh|lakhs|lac|crore|crores|cr)[\s-]*)+"
)

_NUM_TOKEN_RE = re.compile(
    rf"(?P<num>\d+(?:,\d{{3}})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<suf>k|m|b|thousand|million|millions|billion|billions|lakh|lakhs|lac|crore|crores|cr)?\b"
    rf"|(?P<words>{_NUMBER_WORDS_PATTERN})",
    re.IGNORECASE,
)

# Decimal token convention vs binary memory convention (documented transparently)
UNIT_CONVENTIONS = {
    "tokens": "decimal (1K=1,000; 1M=1,000,000; 1 lakh=100,000; 1 crore=10,000,000)",
    "memory_gb": "binary GiB-aligned GB convention (1 TB=1024 GB, 1024 MB=1 GB)",
    "parameters_b": "decimal billions (1B=1,000,000,000 params)",
    "latency_ms": "milliseconds (1s=1,000 ms)",
}


def parse_number_phrase(raw: str) -> float | None:
    """Parse numeric string with commas, word numbers, K/M/B, million, lakh, crore."""
    s = raw.strip().lower().replace(",", "").replace("-", " ")
    if not s:
        return None
    # Pure digit (+ optional suffix)
    dm = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(k|m|b|thousand|million|millions|billion|billions|lakh|lakhs|lac|crore|crores|cr)?",
        s,
    )
    if dm:
        val = float(dm.group(1))
        suf = dm.group(2)
        return val * _SCALES[suf] if suf else val

    # Word composition (supports "two million", "one hundred twenty eight thousand", "two lakh fifty thousand")
    tokens = [t for t in s.split() if t != "and"]
    if not tokens:
        return None
    total = 0.0
    current = 0.0
    matched_any = False
    for tok in tokens:
        if tok in _ONES:
            current += _ONES[tok]
            matched_any = True
        elif tok in _TENS:
            current += _TENS[tok]
            matched_any = True
        elif tok == "hundred":
            current = (current if current > 0 else 1.0) * 100.0
            matched_any = True
        elif tok in _SCALES:
            scale = _SCALES[tok]
            base = current if current > 0 else 1.0
            total += base * scale
            current = 0.0
            matched_any = True
        else:
            try:
                current += float(tok)
                matched_any = True
            except ValueError:
                return None
    return (total + current) if matched_any else None


def detect_operator(pre_context: str, default: str = ">=") -> str:
    """Infer comparison operator from preceding phrasing."""
    low = pre_context.lower()
    if re.search(r"\b(?:no\s+more\s+than|at\s+most|maximum(?:\s+of)?|max(?:\s+of)?|up\s+to|under|below|less\s+than|within|<=|≤)\s*$", low):
        if re.search(r"\b(?:under|below|less\s+than|<)\s*$", low) and not re.search(r"no\s+more\s+than|at\s+most|<=|≤", low):
            return "<"
        return "<="
    if re.search(r"\b(?:more\s+than|greater\s+than|above|over|exceeding|(?<!<)(?<!=)>(?!=))\s*$", low):
        return ">"
    if re.search(r"\b(?:at\s+least|minimum(?:\s+of)?|min(?:\s+of)?|no\s+less\s+than|>=|≥)\s*$", low):
        return ">="
    if re.search(r"\b(?:exactly|equal\s+to|equals|==|=)\s*$", low):
        return "=="
    # Broader window fallback (within 32 chars before number)
    if re.search(r"\b(?:no\s+more\s+than|at\s+most|maximum|max|up\s+to|within|budget\s+of|<=|≤)\b", low):
        return "<="
    if re.search(r"\b(?:under|below|less\s+than)\b", low) and "no less than" not in low:
        return "<"
    if re.search(r"\b(?:more\s+than|greater\s+than|above)\b", low):
        return ">"
    if re.search(r"\b(?:at\s+least|minimum|min|no\s+less\s+than|>=|≥)\b", low):
        return ">="
    if re.search(r"\b(?:exactly|equal\s+to)\b", low):
        return "=="
    return default


def _value_expr() -> str:
    return (
        r"(?:\d+(?:,\d{3})*(?:\.\d+)?\s*(?:k|m|b|thousand|million|millions|billion|billions|lakh|lakhs|lac|crore|crores|cr)?|"
        r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|millions|billion|billions|lakh|lakhs|crore|crores)(?:\s+(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|millions|billion|billions|lakh|lakhs|crore|crores))*)"
    )


def _normalize_memory_gb(val: float, unit: str) -> float:
    u = unit.lower()
    if u in ("tb", "tib"):
        return round(val * 1024.0, 4)
    if u in ("mb", "mib"):
        return round(val / 1024.0, 4)
    if u in ("kb", "kib"):
        return round(val / (1024.0 * 1024.0), 6)
    return round(val, 4)


def _normalize_param_billions(val: float) -> float:
    # parse_number_phrase("70B") returns 70_000_000_000; convert to billions for DB comparison
    if val >= 1_000_000:
        return round(val / 1_000_000_000.0, 6)
    return round(val, 6)


def _clean_original(sentence: str, start: int, end: int) -> str:
    lo = max(0, start - 36)
    hi = min(len(sentence), end + 24)
    if lo > 0:
        sp = sentence.find(" ", lo, start)
        if sp != -1:
            lo = sp + 1
    if hi < len(sentence):
        sp = sentence.rfind(" ", end, hi)
        if sp != -1:
            hi = sp
    return sentence[lo:hi].strip(" ,.;")


def extract_numerical_requirements(sentence: str, global_mandatory: bool = False) -> list[dict[str, Any]]:
    """Extract disambiguated numerical constraints from a normalized sentence."""
    out: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    val_pat = _value_expr()

    def overlaps(s: int, e: int) -> bool:
        return any(os_ < e and s < oe for os_, oe in occupied)

    def add_req(
        field: str,
        operator: str,
        value: float | int | list[float],
        unit: str,
        category: str,
        start: int,
        end: int,
        default_priority: str = "mandatory",
    ) -> None:
        if overlaps(start, end):
            return
        occupied.append((start, end))
        pre = sentence[max(0, start - 40) : start]
        prio = "mandatory" if (global_mandatory or re.search(r"\b(?:must|minimum|maximum|at\s+least|at\s+most|required|no\s+more\s+than|no\s+less\s+than|under|within|strictly)\b", pre)) else default_priority
        if re.search(r"\b(?:prefer|ideally|preferably|nice\s+to\s+have)\b", pre) and not global_mandatory:
            prio = "preferred"
        out.append(
            {
                "field": field,
                "operator": operator,
                "value": value,
                "unit": unit,
                "priority": prio,
                "category": category,
                "original_text": _clean_original(sentence, start, end),
                "confidence": 1.0,
                "source": "explicit",
            }
        )

    # 1. BETWEEN ranges for context window / max output / params / RAM / VRAM / budget
    between_re = re.compile(
        rf"\bbetween\s+(?P<a>{val_pat})\s*(?P<ua>gb|gib|tb|mb|tokens?|b|params?|parameters?|ms|milliseconds?)?\s+and\s+(?P<b>{val_pat})\s*(?P<ub>gb|gib|tb|mb|tokens?|tok/s|tokens?\s+per\s+second|ms|milliseconds?|s|seconds?)?",
        re.IGNORECASE,
    )
    for m in between_re.finditer(sentence):
        a = parse_number_phrase(m.group("a"))
        b = parse_number_phrase(m.group("b"))
        if a is None or b is None:
            continue
        unit = (m.group("ub") or m.group("ua") or "").lower()
        ctx_win = sentence[max(0, m.start() - 35) : min(len(sentence), m.end() + 35)]
        if "vram" in ctx_win:
            add_req("estimated_vram_gb", "between", [_normalize_memory_gb(a, unit or "gb"), _normalize_memory_gb(b, unit or "gb")], "GB", "hardware", m.start(), m.end())
        elif "ram" in ctx_win:
            add_req("estimated_ram_gb", "between", [_normalize_memory_gb(a, unit or "gb"), _normalize_memory_gb(b, unit or "gb")], "GB", "hardware", m.start(), m.end())
        elif "output token" in ctx_win or "completion token" in ctx_win:
            add_req("max_output_tokens", "between", [int(round(a)), int(round(b))], "tokens", "technical", m.start(), m.end())
        elif "context" in ctx_win or "token" in unit:
            add_req("context_window", "between", [int(round(a)), int(round(b))], "tokens", "technical", m.start(), m.end())
        elif "param" in ctx_win:
            add_req("parameter_count_billions", "between", [_normalize_param_billions(a), _normalize_param_billions(b)], "B", "technical", m.start(), m.end())

    # 2. VRAM (must check BEFORE RAM so "4GB VRAM" is never misclassified as RAM!)
    vram_re = re.compile(
        r"(?P<op>(?:at\s+least|at\s+most|minimum(?:\s+of)?|maximum(?:\s+of)?|up\s+to|under|less\s+than|more\s+than|no\s+more\s+than|no\s+less\s+than|within|exactly|>=|<=|>|<)\s+)?(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>tb|tib|gb|gib|mb|mib)\s*(?:of\s+)?vram\b",
        re.IGNORECASE,
    )
    for m in vram_re.finditer(sentence):
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        gb = _normalize_memory_gb(raw_v, m.group("unit"))
        op = detect_operator(m.group("op") or sentence[max(0, m.start() - 32) : m.start()], default="<=")
        add_req("estimated_vram_gb", op, gb, "GB", "hardware", m.start(), m.end())

    # 3. RAM (never matches "VRAM" because of word boundary)
    ram_re = re.compile(
        r"(?P<op>(?:at\s+least|at\s+most|minimum(?:\s+of)?|maximum(?:\s+of)?|up\s+to|under|less\s+than|more\s+than|no\s+more\s+than|no\s+less\s+than|within|exactly|>=|<=|>|<)\s+)?(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>tb|tib|gb|gib|mb|mib)\s*(?:of\s+)?(?<!v)ram\b",
        re.IGNORECASE,
    )
    for m in ram_re.finditer(sentence):
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        gb = _normalize_memory_gb(raw_v, m.group("unit"))
        op = detect_operator(m.group("op") or sentence[max(0, m.start() - 32) : m.start()], default="<=")
        add_req("estimated_ram_gb", op, gb, "GB", "hardware", m.start(), m.end())

    # 4. Storage / file size
    stor_re = re.compile(
        r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>tb|gb|mb)\s*(?:of\s+)?(?:storage|disk|file\s+size|download\s+size|model\s+size)\b",
        re.IGNORECASE,
    )
    for m in stor_re.finditer(sentence):
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        gb = _normalize_memory_gb(raw_v, m.group("unit"))
        op = detect_operator(sentence[max(0, m.start() - 32) : m.start()], default="<=")
        add_req("storage_gb", op, gb, "GB", "hardware", m.start(), m.end())

    # 5. Monthly subscription / budget (₹500 per month, $20/month) — checked BEFORE per-token pricing!
    monthly_re = re.compile(
        r"(?P<cur>\$|usd\s*|₹|inr\s*|€|eur\s*)(?P<val>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:per\s+|/\s*|a\s+)(?:month|mo|monthly)\b",
        re.IGNORECASE,
    )
    for m in monthly_re.finditer(sentence):
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        cur = m.group("cur").strip().upper()
        cur_lbl = "USD" if cur in ("$", "USD") else ("INR" if cur in ("₹", "INR") else "EUR")
        op = detect_operator(sentence[max(0, m.start() - 36) : m.start()], default="<=")
        add_req("monthly_budget", op, round(raw_v, 2), f"{cur_lbl}/month", "budget", m.start(), m.end())

    # 6. Token pricing ($0.50 per million tokens, input/output price caps; strict \b after M to never match "month"!)
    price_re = re.compile(
        r"(?P<cur>\$|usd\s*|₹|inr\s*|€|eur\s*)(?P<val>\d+(?:\.\d+)?)\s*(?:per\s+|/\s*)(?:1\s*m|1m|m|million)\b\s*(?:input\s+|output\s+|completion\s+|prompt\s+|cached\s+)?(?:tokens?)?",
        re.IGNORECASE,
    )
    for m in price_re.finditer(sentence):
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        cur = m.group("cur").strip().upper()
        cur_lbl = "USD" if cur in ("$", "USD") else ("INR" if cur in ("₹", "INR") else "EUR")
        match_low = m.group(0).lower()
        post_near = sentence[m.end() : min(len(sentence), m.end() + 18)].lower()
        pre_near = sentence[max(0, m.start() - 24) : m.start()].lower()
        if "cached" in match_low or "cache read" in match_low or "cached" in post_near:
            fld = "cached_input_cost_per_m"
        elif "output" in match_low or "completion" in match_low or "output" in post_near or "completion" in post_near:
            fld = "output_cost_per_m"
        elif "input" in match_low or "prompt" in match_low or "input" in post_near or "prompt" in post_near:
            fld = "input_cost_per_m"
        elif "cached" in pre_near or "cache read" in pre_near:
            fld = "cached_input_cost_per_m"
        elif "output" in pre_near or "completion" in pre_near:
            fld = "output_cost_per_m"
        else:
            fld = "input_cost_per_m"
        op = detect_operator(sentence[max(0, m.start() - 36) : m.start()], default="<=")
        add_req(fld, op, round(raw_v, 6), f"{cur_lbl}/1M_tokens", "budget", m.start(), m.end())

    # 7. Generation speed (100 tokens per second, 80 tok/s, 100 tps)
    speed_re = re.compile(
        r"(?P<val>\d+(?:\.\d+)?)\s*(?:tokens?\s*(?:per\s+|/\s*)(?:second|sec|s)|tok/s|tps)\b",
        re.IGNORECASE,
    )
    for m in speed_re.finditer(sentence):
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        op = detect_operator(sentence[max(0, m.start() - 36) : m.start()], default=">=")
        add_req("measured_tokens_per_sec", op, round(raw_v, 2), "tok/s", "performance", m.start(), m.end())

    # 8. Response latency (500 milliseconds, 500ms, 1.5 seconds latency)
    lat_re = re.compile(
        r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>milliseconds?|ms|seconds?|sec)\b",
        re.IGNORECASE,
    )
    for m in lat_re.finditer(sentence):
        near = sentence[max(0, m.start() - 36) : min(len(sentence), m.end() + 28)].lower()
        if not any(w in near for w in ("latency", "ttft", "response", "time", "ms", "millisecond")):
            continue
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        unit = m.group("unit").lower()
        ms = raw_v * 1000.0 if unit.startswith("s") else raw_v
        op = detect_operator(sentence[max(0, m.start() - 36) : m.start()], default="<=")
        add_req("latency_ms", op, round(ms, 2), "ms", "performance", m.start(), m.end())

    # 9. Accuracy / benchmark percentage (90% accuracy, >= 80% SWE-bench)
    pct_re = re.compile(
        r"(?P<val>\d+(?:\.\d+)?)\s*%\s*(?:accuracy|score|pass|coding|math|swe\s*bench|mmlu|mmmu|aime|gpqa|livecodebench|ifeval)?",
        re.IGNORECASE,
    )
    for m in pct_re.finditer(sentence):
        near = sentence[max(0, m.start() - 32) : min(len(sentence), m.end() + 28)].lower()
        if not any(w in near for w in ("accuracy", "score", "benchmark", "pass", "swe", "aime", "math", "mmlu", "mmmu", "gpqa", "livecodebench", "ifeval", "correctness")):
            continue
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        op = detect_operator(sentence[max(0, m.start() - 36) : m.start()], default=">=")
        add_req("benchmark_accuracy_pct", op, round(raw_v, 2), "%", "performance", m.start(), m.end())

    # 10. Rate limits (60 RPM / requests per minute)
    rpm_re = re.compile(
        r"(?P<val>\d+(?:,\d{3})*)\s*(?:rpm|requests?\s+per\s+minute|req/min)\b",
        re.IGNORECASE,
    )
    for m in rpm_re.finditer(sentence):
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None:
            continue
        op = detect_operator(sentence[max(0, m.start() - 36) : m.start()], default=">=")
        add_req("api_rate_limit_rpm", op, int(round(raw_v)), "rpm", "technical", m.start(), m.end())

    # 11. Active vs total parameter count (strictly separated!)
    param_re = re.compile(
        rf"(?P<val>{val_pat})\s*(?:active\s+)?(?:parameters?|params?)\b",
        re.IGNORECASE,
    )
    for m in param_re.finditer(sentence):
        raw_v = parse_number_phrase(m.group("val"))
        if raw_v is None or raw_v <= 0:
            continue
        near = sentence[max(0, m.start() - 25) : min(len(sentence), m.end() + 20)].lower()
        fld = "active_parameter_count_billions" if "active" in near else "parameter_count_billions"
        op = detect_operator(sentence[max(0, m.start() - 36) : m.start()], default="<=")
        add_req(fld, op, _normalize_param_billions(raw_v), "B", "technical", m.start(), m.end())

    # 12. Maximum output tokens (checked BEFORE context window so output tokens never collide!)
    out_tok_re = re.compile(
        rf"(?:max(?:imum)?\s+)?(?:output|completion)\s+tokens?\s*(?:of\s+|at\s+least\s+|minimum\s+|>=|<=|>|<|:\s*)?(?P<val>{val_pat})|(?P<val2>{val_pat})\s*(?:max(?:imum)?\s+)?(?:output|completion)\s+tokens?",
        re.IGNORECASE,
    )
    for m in out_tok_re.finditer(sentence):
        raw_s = m.group("val") or m.group("val2")
        if not raw_s:
            continue
        raw_v = parse_number_phrase(raw_s)
        if raw_v is None or raw_v < 100:
            continue
        op_end = sentence.lower().find(raw_s.lower(), max(0, m.start() - 4))
        op_win = sentence[max(0, op_end - 36) : op_end] if op_end >= 0 else sentence[max(0, m.start() - 36) : m.start()]
        op = detect_operator(op_win, default=">=")
        add_req("max_output_tokens", op, int(round(raw_v)), "tokens", "technical", m.start(), m.end())

    # 13. Context window (supports "minimum context window of two million tokens", "2M context", "128K", "20 lakh tokens")
    ctx_re = re.compile(
        rf"(?:minimum|min|at\s+least|maximum|max|at\s+most|no\s+less\s+than|no\s+more\s+than|over|above|under|less\s+than|more\s+than|greater\s+than|exactly)?\s*(?:a\s+)?context(?:\s+window|\s+length)?\s*(?:of\s+|at\s+least\s+|at\s+most\s+|minimum\s+|maximum\s+|>=|<=|>|<|:\s*)?(?P<val>{val_pat})(?:\s+tokens?)?"
        rf"|(?P<val2>{val_pat})\s*(?:tokens?\s+)?context(?:\s+window|\s+length)?\b"
        rf"|(?P<val3>{val_pat})\s+tokens?\b",
        re.IGNORECASE,
    )
    for m in ctx_re.finditer(sentence):
        raw_s = m.group("val") or m.group("val2") or m.group("val3")
        if not raw_s:
            continue
        raw_v = parse_number_phrase(raw_s)
        if raw_v is None or raw_v < 1000:
            continue
        # Guard against bare "per million tokens" pricing phrase matching as context window
        around = sentence[max(0, m.start() - 28) : min(len(sentence), m.end() + 18)].lower()
        if any(p in around for p in ("per million", "/m", "$", "₹", "€", "usd", "inr", "eur", "price", "pricing", "cost", "output token", "completion token", "per second", "tok/s")):
            continue
        op_ctx = sentence[max(0, m.start() - 40) : m.start() + (m.group(0).lower().find(raw_s.lower()) if raw_s.lower() in m.group(0).lower() else 0)]
        op = detect_operator(op_ctx, default=">=")
        add_req("context_window", op, int(round(raw_v)), "tokens", "technical", m.start(), m.end())

    return out


def extract_all_numerical_requirements(text: str, global_mandatory: bool = False) -> list[dict[str, Any]]:
    """Run numeric extraction sentence-by-sentence, preserving precision and deduplicating identical constraints."""
    norm = re.sub(r"[\r\n\t]+", " ", text.replace("\u2019", "'"))
    # Turn letter-letter hyphens into spaces, keep numeric commas & decimal dots intact
    norm = re.sub(r"(?<=[a-zA-Z])-(?=[a-zA-Z])", " ", norm)
    sentences = [s.strip() for s in re.split(r"(?:\.(?=\s|$)|[!?;]+)", norm) if s.strip()]
    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for sent in sentences:
        for req in extract_numerical_requirements(sent, global_mandatory=global_mandatory):
            sig = (req["field"], req["operator"], str(req["value"]))
            if sig not in seen:
                seen.add(sig)
                results.append(req)
    return results
