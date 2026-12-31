"""Universal sentence- and clause-level requirement analyzer & dynamic weight normalizer.

Requirement states (every criterion maps to exactly one state):
- mandatory      : explicitly required / exclusive focus ("must have", "only care about")
- high_priority  : elevated importance ("highest priorities", tradeoff target)
- preferred      : explicitly requested at standard importance
- low_priority   : reduced importance ("less important", "willing to sacrifice")
- irrelevant     : explicitly dismissed -> EXACTLY 0.0 weight (never rewarded or penalized)
- prohibited     : explicitly forbidden -> EXACTLY 0.0 weight + separate exclusion constraint
- unspecified    : not requested by the user -> 0.0 weight whenever explicit priorities exist
                   (only completely vague/general prompts fall back to balanced defaults)
"""

from __future__ import annotations

import re
from typing import Any

from app.schemas.api import (
    DispositionLevel,
    ExtractedRequirementOut,
    PriorityLevel,
    RequirementAnalysisOut,
    RequirementState,
    StructuredRequirementOut,
)
from app.services.llm_extractor import extract_with_optional_llm
from app.services.numeric_parser import extract_all_numerical_requirements

ALL_CRITERIA = (
    "coding",
    "debugging",
    "math",
    "reasoning",
    "scientific_reasoning",
    "competitive_programming",
    "research",
    "writing",
    "context",
    "cost_efficiency",
    "speed",
    "vision",
    "multimedia",
    "image_generation",
    "tool_calling",
    "agentic",
    "local_execution",
)

# (key, label, category, synonyms)
TAG_DICTIONARY: list[tuple[str, str, str, list[str]]] = [
    (
        "free_availability",
        "Free availability",
        "constraint",
        [
            "free availability",
            "being free",
            "free hosted api",
            "free models",
            "free model",
            "free access",
            "free api",
            "free tier",
            "free only",
            "completely free",
            "zero api cost",
            "zero cost",
            "no api costs",
            "no api cost",
            "no api fees",
            "without paying",
            "$0",
        ],
    ),
    (
        "mandatory_subscription",
        "Mandatory subscription",
        "constraint",
        ["mandatory subscriptions", "mandatory subscription", "paid subscription", "paid subscriptions", "subscription required", "subscriptions"],
    ),
    (
        "structured_output",
        "Structured JSON output",
        "capability",
        ["structured json output", "structured json outputs", "structured outputs", "structured output", "json output", "json mode", "json schema"],
    ),
    (
        "image_generation",
        "Image generation",
        "capability",
        ["image generation", "generate images", "text to image", "image creation", "creating images"],
    ),
    (
        "multimedia",
        "Multimedia",
        "capability",
        [
            "multimedia capabilities",
            "multimedia support",
            "multimedia",
            "video understanding",
            "video analysis",
            "video input",
            "audio understanding",
            "audio input",
            "audio and video",
            "video",
            "audio",
        ],
    ),
    (
        "vision",
        "Image understanding",
        "capability",
        [
            "image understanding",
            "image analysis",
            "native image input",
            "image input",
            "visual understanding",
            "visual analysis",
            "visual reasoning",
            "visual grounding",
            "mathvista",
            "ocrbench",
            "chartqa",
            "docvqa",
            "screenspot",
            "mmmu",
            "ocr",
            "vision",
            "images",
            "image",
            "screenshots",
            "screenshot",
            "multimodal",
            "diagrams",
            "charts",
            "visual",
        ],
    ),
    (
        "competitive_programming",
        "Competitive programming",
        "use_case",
        ["competitive programming", "livecodebench", "codeforces", "algorithms", "leetcode", "ioi", "usaco"],
    ),
    (
        "scientific_reasoning",
        "Scientific reasoning",
        "use_case",
        [
            "scientific reasoning",
            "scientific problems",
            "gpqa diamond",
            "gpqa",
            "physics",
            "chemistry",
            "biology",
            "science benchmarks",
        ],
    ),
    (
        "software_development",
        "Software development",
        "use_case",
        [
            "software development",
            "software engineering",
            "full stack",
            "coding performance",
            "coding accuracy",
            "coding",
            "programming",
            "developer",
            "web applications",
            "web app",
            "web apps",
            "build apps",
            "backend",
            "frontend",
            "code",
            "postgresql",
            "postgres",
            "sql",
        ],
    ),
    ("python", "Python", "technology", ["python", "django", "flask", "pytest"]),
    ("fastapi", "FastAPI", "technology", ["fastapi"]),
    ("nextjs", "Next.js", "technology", ["next.js", "nextjs", "react", "typescript", "javascript"]),
    (
        "code_debugging",
        "Code debugging",
        "use_case",
        [
            "code debugging",
            "debugging",
            "debug complex errors",
            "debug",
            "complex errors",
            "fix bugs",
            "bug fixing",
            "stack trace",
            "troubleshoot",
            "root cause",
        ],
    ),
    (
        "code_generation",
        "Code generation",
        "use_case",
        [
            "code generation",
            "generate production ready code",
            "generate code",
            "write code",
            "implement new features",
            "implement features",
            "optimize existing applications",
            "optimize code",
            "refactor",
            "refactoring",
        ],
    ),
    (
        "repo_understanding",
        "Repository understanding",
        "capability",
        [
            "large repositories",
            "large repository",
            "large codebases",
            "large codebase",
            "whole repo",
            "entire codebase",
            "repository understanding",
            "repository scale",
            "multi file",
            "codebase",
            "codebases",
        ],
    ),
    (
        "long_context",
        "Long context",
        "capability",
        [
            "extremely large context windows",
            "extremely large context window",
            "very large context windows",
            "very large context window",
            "large context windows",
            "large context window",
            "long context conversations",
            "long context windows",
            "long context window",
            "long context",
            "large context",
            "extended context",
            "context windows",
            "context window",
            "context handling",
            "large repositories",
            "large codebases",
            "large documents",
            "many files",
            "1m context",
            "100k context",
            "200k context",
            "1m",
            "100k",
        ],
    ),
    (
        "mathematics",
        "Mathematics",
        "use_case",
        [
            "mathematical correctness",
            "mathematical accuracy",
            "mathematical reasoning",
            "math correctness",
            "math accuracy",
            "math reasoning",
            "math proofs",
            "calculus proofs",
            "mathematics",
            "mathematical",
            "math 500",
            "math500",
            "frontiermath",
            "olympiadbench",
            "aime",
            "calculus",
            "algebra",
            "proofs",
            "math",
        ],
    ),
    (
        "reasoning",
        "Logical reasoning",
        "capability",
        [
            "autonomous problem solving",
            "multi step reasoning",
            "logical reasoning",
            "deep reasoning",
            "deep thinking",
            "complex problems",
            "problem solving",
            "step by step",
            "chain of thought",
            "reasoning",
        ],
    ),
    (
        "research",
        "Academic & scientific research",
        "use_case",
        ["scientific research", "academic research", "research", "academic", "scientific", "literature review", "papers", "citations"],
    ),
    (
        "data_analysis",
        "Data science & analysis",
        "use_case",
        ["data analysis", "data science", "analytics", "csv", "spreadsheets", "machine learning", "ml"],
    ),
    (
        "ai_agents",
        "AI agent development",
        "use_case",
        [
            "autonomous ai agents",
            "autonomous agent development",
            "autonomous execution",
            "autonomous problem solving",
            "terminal execution through ai agents",
            "autonomous agents",
            "autonomous agent",
            "coding agents",
            "coding agent",
            "ai agents",
            "ai agent",
            "terminal execution",
            "computer use",
            "browser automation",
            "agentic capabilities",
            "agentic",
            "multi step",
        ],
    ),
    (
        "tool_calling",
        "Tool & function calling",
        "capability",
        [
            "parallel tool calling",
            "function calling",
            "tool calling",
            "tool use",
            "use tools",
            "tools",
            "mcp",
        ],
    ),
    (
        "writing",
        "Writing & content",
        "use_case",
        ["creative writing", "professional writing", "content writing", "copywriting", "drafting", "writing", "blog", "articles"],
    ),
    ("translation", "Translation", "use_case", ["translation", "translate", "multilingual"]),
    ("document_analysis", "Document analysis", "use_case", ["document analysis", "summarize documents", "pdfs", "pdf", "rag"]),
    ("business_automation", "Business automation", "use_case", ["business automation", "workflow automation", "workflow", "automation", "ops"]),
    (
        "cost_efficiency",
        "Cost efficiency",
        "constraint",
        [
            "higher api costs",
            "higher api cost",
            "keep api costs low",
            "keep costs low",
            "low api costs",
            "low api cost",
            "lower api costs",
            "low cost",
            "cost efficiency",
            "cost effective",
            "cost efficient",
            "cost optimization",
            "minimize cost",
            "minimize costs",
            "reduce costs",
            "price sensitive",
            "cheapest",
            "cheap",
            "affordable",
            "budget",
            "economical",
            "inexpensive",
            "pricing",
        ],
    ),
    (
        "speed",
        "Fast response speed",
        "constraint",
        [
            "response speed",
            "fast responses",
            "fast response",
            "low latency",
            "high throughput",
            "real time",
            "daily usage",
            "fastest",
            "faster",
            "quick",
            "speed",
            "fast",
            "responsive",
            "snappy",
        ],
    ),
    (
        "local_inference",
        "Local / offline execution",
        "constraint",
        [
            "local execution",
            "local hardware",
            "self hosting",
            "self host",
            "self hosted",
            "offline only",
            "on my laptop",
            "on device",
            "no cloud",
            "air gapped",
            "locally",
            "local",
            "offline",
            "privacy",
            "private",
            "ollama",
            "lm studio",
        ],
    ),
    (
        "open_weight",
        "Open weights",
        "constraint",
        ["open weight", "open weights", "open source", "apache license", "mit license", "downloadable weights", "self hostable"],
    ),
    (
        "high_accuracy",
        "High accuracy",
        "constraint",
        [
            "minimal hallucinations",
            "fewer hallucinations",
            "low hallucinations",
            "low hallucination",
            "high coding accuracy",
            "coding accuracy",
            "high factual accuracy",
            "high accuracy",
            "most accurate",
            "accuracy",
            "accurate",
            "best quality",
            "reliable",
            "frontier",
            "precise",
        ],
    ),
]

CACHE_HEAVY_PHRASES = (
    "large codebase",
    "large codebases",
    "large repos",
    "large repositories",
    "long context conversations",
    "multi turn",
    "ai agent",
    "ai agents",
    "coding agent",
    "coding agents",
    "terminal execution",
    "prompt caching",
    "cached input",
    "agentic",
    "system prompt",
)

TAG_TO_CRITERIA: dict[str, list[str]] = {
    "software_development": ["coding"],
    "python": ["coding"],
    "fastapi": ["coding"],
    "nextjs": ["coding"],
    "code_generation": ["coding"],
    "competitive_programming": ["competitive_programming"],
    "scientific_reasoning": ["scientific_reasoning"],
    "code_debugging": ["debugging"],
    "repo_understanding": ["context", "coding"],
    "long_context": ["context"],
    "mathematics": ["math"],
    "reasoning": ["reasoning"],
    "research": ["research", "scientific_reasoning"],
    "ai_agents": ["agentic", "tool_calling"],
    "tool_calling": ["tool_calling"],
    "vision": ["vision"],
    "image_generation": ["image_generation"],
    "multimedia": ["multimedia"],
    "writing": ["writing"],
    "cost_efficiency": ["cost_efficiency"],
    "free_availability": ["cost_efficiency"],
    "speed": ["speed"],
    "local_inference": ["local_execution"],
    "structured_output": ["tool_calling"],
}

_TYPO_MAP = {
    "pyhton": "python",
    "mathmatics": "mathematics",
    "mathmatical": "mathematical",
    "reasning": "reasoning",
    "debuging": "debugging",
    "programing": "programming",
    "structurd": "structured",
    "multimodel": "multimodal",
    "vison": "vision",
    "benchamrk": "benchmark",
    "accuarcy": "accuracy",
}

GLOBAL_MANDATORY_RE = re.compile(
    r"\b(?:every\s+requirement\s+is\s+mandatory|all\s+requirements?\s+(?:are|is)\s+(?:mandatory|required)|unwilling\s+to\s+compromise|no\s+compromises?|all\s+these\s+(?:features|requirements|conditions)\s+are\s+required|only\s+recommend\s+models?\s+satisfying\s+(?:every|all)\s+condition|strictly\s+satisfy\s+all)\b"
)

NO_LOCAL_HW_RE = re.compile(
    r"\b(?:without\s+(?:requiring\s+)?local\s+hardware|no\s+local\s+hardware|do\s+not\s+require\s+local\s+hardware|don't\s+require\s+local\s+hardware|without\s+local\s+gpu|no\s+local\s+gpu|no\s+self\s+hosting)\b"
)

CPU_ONLY_RE = re.compile(r"\b(?:cpu\s+only|only\s+cpu|without\s+a?\s*gpu|no\s+gpu)\b")

LOGICAL_PROVIDER_RE = re.compile(
    r"\b(?:must\s+support|support|run\s+with|via)\s+(?P<a>ollama|lm\s*studio|vllm|openrouter|openai|anthropic|google|deepseek|mistral|sglang|llama\.?cpp)\s+(?P<op>or|and)\s+(?P<b>ollama|lm\s*studio|vllm|openrouter|openai|anthropic|google|deepseek|mistral|sglang|llama\.?cpp)\b",
    re.IGNORECASE,
)

DISPOSITION_TO_PRIORITY: dict[DispositionLevel, PriorityLevel] = {
    "required": "must_have",
    "high": "high",
    "preferred": "preferred",
    "conditional": "preferred",
    "low": "preferred",
    "irrelevant": "excluded",
    "prohibited": "excluded",
}

DISPOSITION_TO_STATE: dict[DispositionLevel, RequirementState] = {
    "required": "mandatory",
    "high": "high_priority",
    "preferred": "preferred",
    "conditional": "low_priority",
    "low": "low_priority",
    "irrelevant": "irrelevant",
    "prohibited": "prohibited",
}

DISPOSITION_MULTIPLIER: dict[DispositionLevel, float] = {
    "required": 1.6,
    "high": 1.4,
    "preferred": 1.0,
    "conditional": 0.0,
    "low": 0.25,
    "irrelevant": 0.0,
    "prohibited": 0.0,
}

PROHIBITED_RE = re.compile(
    r"\b(?:must\s+not|cannot|can't|prohibit(?:ed)?|forbid(?:den)?|strictly\s+no|must\s+avoid|do\s+not\s+use|no\s+[a-z\s]{1,25}\s+allowed|excluding|banned)\b"
)

IRRELEVANT_CLAUSE_SUFFIX_RE = re.compile(
    r"\b(?:are|is|were|was)?\s*(?:not\s+important|not\s+necessary|unnecessary|not\s+needed|not\s+required|isn't\s+required|isn't\s+needed|doesn't\s+matter|does\s+not\s+matter|don't\s+matter|no\s+longer\s+needed|irrelevant|not\s+a\s+concern|not\s+a\s+priority)\b"
)

IRRELEVANT_PREFIX_RE = re.compile(
    r"\b(?:i\s+don't\s+need|i\s+do\s+not\s+need|don't\s+need|do\s+not\s+need|don't\s+care\s+about|do\s+not\s+care\s+about|no\s+need\s+for|no\s+preference\s+(?:for|on|about|regarding)?|ignore|skip|without|excluding|no\s+interest\s+in)\b"
)

ACCEPT_HIGHER_COST_RE = re.compile(
    r"\b(?:willing\s+to\s+accept\s+higher|accept\s+higher|willing\s+to\s+pay\s+more|don't\s+mind\s+paying\s+more|do\s+not\s+mind\s+paying\s+more|higher\s+(?:api\s+)?costs?\s+(?:are|is)\s+(?:fine|okay|ok|acceptable)|budget\s+(?:is\s+)?not\s+(?:a\s+concern|an\s+issue|important)|cost\s+(?:is\s+)?not\s+(?:a\s+concern|an\s+issue|important)|money\s+is\s+no\s+object|price\s+doesn't\s+matter)\b"
)

EXCLUSIVE_FOCUS_RE = re.compile(
    r"\b(?:i\s+only\s+care\s+about|only\s+care\s+about|solely\s+(?:care\s+about|focused\s+on|for)|strictly\s+(?:for|focused\s+on)|i\s+only\s+need|i\s+only\s+want|nothing\s+(?:else\s+)?matters\s+(?:except|but)|only\s+matters?\s+is)\b"
)

ONLY_SUFFIX_RE = re.compile(
    r"^\s*(?:only\s+)?([a-z0-9\s]+?)\s+only\s*$"
)

LOW_PRIORITY_RE = re.compile(
    r"\b(?:less\s+important|lower\s+priority|not\s+as\s+important|minor\s+concern|secondary|can\s+sacrifice|willing\s+to\s+sacrifice|happy\s+to\s+sacrifice|fine\s+sacrificing)\b"
)

CONDITIONAL_RE = re.compile(
    r"\b(?:only\s+if\s+available|if\s+available|nice\s+to\s+have|bonus\s+if|optional(?:ly)?)\b"
)

HIGH_PRIORITY_LEAD_RE = re.compile(
    r"\b(?:my\s+(?:highest|top|main|primary)\s+priorit(?:y|ies)\s+(?:are|is)|(?:highest|top|main|primary)\s+priorit(?:y|ies)\s+(?:are|is)|i\s+prioriti[sz]e|prioriti[sz]e|primary\s+focus\s+(?:is|are)|main\s+focus\s+(?:is|are)|most\s+important(?:\s+things?)?\s+(?:are|is)|especially|critical(?:\s+that|\s+for)?)\b"
)

MUST_PREFIX_RE = re.compile(
    r"\b(?:must\s+have|must\s+support|must\s+run|must\s+include|must\s+be|mandatory|strictly\s+required|required\s+to)\b"
)

TRADEOFF_RE = re.compile(
    r"\b(?:willing\s+to\s+sacrifice|can\s+sacrifice|happy\s+to\s+sacrifice|sacrifice|trade\s*off|trade)\s+(.+?)\s+\bfor\b\s+(?:better|higher|stronger|more|improved|greater|superior)?\s*(.+)"
)

OVER_TRADEOFF_RE = re.compile(
    r"\b(?:prioriti[sz]e|prefer|favor|favour)\s+(.+?)\s+\bover\b\s+(.+)"
)

_DISP_RANK: dict[DispositionLevel, int] = {
    "prohibited": 7,
    "irrelevant": 6,
    "required": 5,
    "high": 4,
    "low": 3,
    "conditional": 2,
    "preferred": 1,
}

_STATE_RANK: dict[RequirementState, int] = {
    "prohibited": 7,
    "irrelevant": 6,
    "mandatory": 5,
    "high_priority": 4,
    "preferred": 3,
    "low_priority": 2,
    "unspecified": 1,
}


def _normalize(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = s.replace("\u2019", "'")
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", s)
    s = re.sub(r"\s+", " ", s)
    for bad, good in _TYPO_MAP.items():
        s = re.sub(rf"\b{re.escape(bad)}\b", good, s)
    return s


def _split_sentences(norm_text: str) -> list[str]:
    parts = re.split(r"(?:\.(?=\s|$)|[!?;]+)", norm_text)
    return [p.strip() for p in parts if p.strip()]


def _find_tags_in_span(span_text: str) -> list[tuple[str, str, str, int, int, str]]:
    occupied: list[tuple[int, int]] = []
    found: list[tuple[str, str, str, int, int, str]] = []

    candidates: list[tuple[int, int, int, str, str, str, str]] = []
    for key, label, cat, syns in TAG_DICTIONARY:
        for syn in syns:
            pat = rf"(?<![a-z0-9]){re.escape(syn)}(?![a-z0-9])"
            for m in re.finditer(pat, span_text):
                candidates.append((-(m.end() - m.start()), m.start(), m.end(), key, label, cat, syn))
    candidates.sort()

    seen_keys: set[str] = set()
    for _neg_len, s, e, key, label, cat, syn in candidates:
        if any(os_ < e and s < oe for os_, oe in occupied):
            continue
        if key in seen_keys:
            continue
        occupied.append((s, e))
        seen_keys.add(key)
        found.append((key, label, cat, s, e, syn))
    found.sort(key=lambda x: x[3])
    return found


def _classify_sentence_tags(sentence: str) -> tuple[list[tuple[str, str, str, DispositionLevel, str, str]], bool]:
    """Return ([(key, label, cat, disposition, phrase, reason)], is_exclusive_focus)."""
    out: list[tuple[str, str, str, DispositionLevel, str, str]] = []
    exclusive = False

    # 1. Exclusive focus sentence ("I only care about mathematical correctness" / "mathematics only")
    excl_m = EXCLUSIVE_FOCUS_RE.search(sentence)
    if excl_m:
        tail = sentence[excl_m.end() :].strip()
        tail_tags = _find_tags_in_span(tail)
        if tail_tags:
            exclusive = True
            for key, label, cat, _s, _e, syn in tail_tags:
                out.append((key, label, cat, "required", syn, f"Exclusive focus via '{excl_m.group(0).strip()}'."))
            return out, exclusive

    only_m = ONLY_SUFFIX_RE.match(sentence)
    if only_m:
        only_tags = _find_tags_in_span(only_m.group(1))
        if only_tags:
            exclusive = True
            for key, label, cat, _s, _e, syn in only_tags:
                out.append((key, label, cat, "required", syn, f"Exclusive focus ('{sentence}')."))
            return out, exclusive

    # 2. Cost-acceptance sentence ("I am willing to accept higher API costs")
    acc_m = ACCEPT_HIGHER_COST_RE.search(sentence)
    if acc_m:
        out.append(("cost_efficiency", "Cost efficiency", "constraint", "irrelevant", acc_m.group(0).strip(), "User explicitly accepts higher API costs."))
        rem = (sentence[: acc_m.start()] + " " + sentence[acc_m.end() :]).strip()
        # Drop stray "higher api costs" fragment already handled
        rem = re.sub(r"\b(?:api\s+)?costs?\b", "", rem).strip()
        if rem:
            sub_out, sub_excl = _classify_sentence_tags(rem)
            out.extend(sub_out)
            exclusive = exclusive or sub_excl
        return out, exclusive

    # 3. Tradeoff sentence ("I am willing to sacrifice speed for accuracy")
    tm = TRADEOFF_RE.search(sentence)
    if tm:
        sac_span, gain_span = tm.group(1), tm.group(2)
        for key, label, cat, _s, _e, syn in _find_tags_in_span(sac_span):
            out.append((key, label, cat, "low", syn, f"Reduced priority (willing to sacrifice '{sac_span.strip()}')."))
        for key, label, cat, _s, _e, syn in _find_tags_in_span(gain_span):
            out.append((key, label, cat, "high", syn, f"Elevated priority (tradeoff target '{gain_span.strip()}')."))
        outside = (sentence[: tm.start()] + " " + sentence[tm.end() :]).strip()
        if outside:
            sub_out, sub_excl = _classify_sentence_tags(outside)
            out.extend(sub_out)
            exclusive = exclusive or sub_excl
        return out, exclusive

    # 4. Preference tradeoff ("prioritize X over Y")
    om = OVER_TRADEOFF_RE.search(sentence)
    if om:
        win_span, lose_span = om.group(1), om.group(2)
        for key, label, cat, _s, _e, syn in _find_tags_in_span(win_span):
            out.append((key, label, cat, "high", syn, f"Prioritized over '{lose_span.strip()}'."))
        for key, label, cat, _s, _e, syn in _find_tags_in_span(lose_span):
            out.append((key, label, cat, "low", syn, f"Deprioritized in favor of '{win_span.strip()}'."))
        return out, exclusive

    # 5. Contrast conjunction split first
    subclauses = re.split(r"\b(?:but|however|while|except|although)\b", sentence)
    if len(subclauses) > 1:
        for sc in subclauses:
            sc = sc.strip()
            if sc:
                sub_out, sub_excl = _classify_sentence_tags(sc)
                out.extend(sub_out)
                exclusive = exclusive or sub_excl
        return out, exclusive

    # 6. Trailing coordinated-list irrelevance predicate
    irrel_m = IRRELEVANT_CLAUSE_SUFFIX_RE.search(sentence)
    if irrel_m and irrel_m.start() > 0:
        subject_span = sentence[: irrel_m.start()].strip()
        prefix_rem = ""
        if re.search(r"\b(?:i\s+need|i\s+want|i\s+prefer|we\s+need)\b", subject_span):
            split_m = re.search(r",\s*and\s+(?=[^,]*$)", subject_span)
            if split_m:
                prefix_rem = subject_span[: split_m.start()].strip()
                subject_span = subject_span[split_m.end() :].strip()
        sub_tags = _find_tags_in_span(subject_span)
        if sub_tags:
            if prefix_rem:
                pre_out, pre_excl = _classify_sentence_tags(prefix_rem)
                out.extend(pre_out)
                exclusive = exclusive or pre_excl
            for key, label, cat, _s, _e, syn in sub_tags:
                out.append((key, label, cat, "irrelevant", syn, f"Marked irrelevant by '{irrel_m.group(0).strip()}'."))
            tail = sentence[irrel_m.end() :].strip()
            if tail:
                t_out, t_excl = _classify_sentence_tags(tail)
                out.extend(t_out)
                exclusive = exclusive or t_excl
            return out, exclusive

    # 7. Leading high-priority coordinated list
    hp_m = HIGH_PRIORITY_LEAD_RE.search(sentence)
    if hp_m:
        tail = sentence[hp_m.end() :].strip()
        if tail:
            list_tags = _find_tags_in_span(tail)
            if list_tags:
                for key, label, cat, _s, _e, syn in list_tags:
                    out.append((key, label, cat, "high", syn, f"Elevated priority via '{hp_m.group(0).strip()}'."))
                pre = sentence[: hp_m.start()].strip()
                if pre:
                    p_out, p_excl = _classify_sentence_tags(pre)
                    out.extend(p_out)
                    exclusive = exclusive or p_excl
                return out, exclusive

    # 8. Clause-level directives
    tags = _find_tags_in_span(sentence)
    if not tags:
        return out, exclusive

    proh_m = PROHIBITED_RE.search(sentence)
    irrel_pre_m = IRRELEVANT_PREFIX_RE.search(sentence)
    low_m = LOW_PRIORITY_RE.search(sentence)
    cond_m = CONDITIONAL_RE.search(sentence)
    must_m = MUST_PREFIX_RE.search(sentence)

    for key, label, cat, s, e, syn in tags:
        pre_win = sentence[max(0, s - 45) : s]
        post_win = sentence[e : min(len(sentence), e + 35)]

        disp: DispositionLevel = "preferred"
        reason = f"Matched '{syn}'."

        if key == "mandatory_subscription":
            if re.search(r"\b(?:without|no|avoid|exclude|excluding)\s+", pre_win) or proh_m:
                disp, reason = "prohibited", "Mandatory subscriptions explicitly prohibited."
            else:
                disp, reason = "irrelevant", "Subscription mentioned."
        elif key == "free_availability":
            if IRRELEVANT_PREFIX_RE.search(pre_win) or IRRELEVANT_CLAUSE_SUFFIX_RE.search(post_win):
                disp, reason = "irrelevant", "Free availability explicitly marked irrelevant."
            elif proh_m and proh_m.start() < s:
                disp, reason = "irrelevant", "Free availability not required."
            elif any(p in syn for p in ("free only", "completely free", "zero api cost", "zero cost", "no api cost", "no api fees", "without paying", "$0")):
                disp, reason = "required", f"Mandatory $0 cost constraint ('{syn}')."
        elif key == "high_accuracy" and "hallucination" in syn:
            disp, reason = "preferred", f"Accuracy preference ('{syn}')."
        elif CONDITIONAL_RE.search(post_win) or (cond_m and cond_m.start() >= e and e - s <= 40) or (cond_m and cond_m.start() < s and s - cond_m.end() <= 24):
            disp, reason = "conditional", "Conditional preference ('only if available')."
        elif PROHIBITED_RE.search(pre_win) or (proh_m and proh_m.start() < s and proh_m.start() < tags[0][3] + 2):
            disp, reason = "prohibited", f"Explicitly prohibited via '{proh_m.group(0).strip() if proh_m else 'prohibition'}'."
        elif IRRELEVANT_PREFIX_RE.search(pre_win) or (irrel_pre_m and irrel_pre_m.start() < s and s <= tags[-1][3] and irrel_pre_m.start() < tags[0][3]):
            disp, reason = "irrelevant", f"Marked irrelevant via '{irrel_pre_m.group(0).strip() if irrel_pre_m else 'negation'}'."
        elif re.search(r"\bno\s+$", pre_win) and key not in ("free_availability", "high_accuracy"):
            if proh_m:
                disp, reason = "prohibited", "Explicitly prohibited ('no ... allowed')."
            else:
                disp, reason = "irrelevant", f"Marked irrelevant ('no {syn}')."
        elif LOW_PRIORITY_RE.search(pre_win) or LOW_PRIORITY_RE.search(post_win) or (low_m and low_m.start() >= e):
            disp, reason = "low", "Reduced priority ('less important' / 'can sacrifice')."
        elif must_m and must_m.start() < s:
            disp, reason = "required", f"Mandatory requirement via '{must_m.group(0).strip()}'."
        elif ("must " in sentence or "only " in sentence) and key in ("local_inference", "vision", "open_weight"):
            if "only if" not in sentence:
                disp, reason = "required", "Mandatory constraint phrasing."

        if key == "local_inference" and disp not in ("irrelevant", "prohibited", "conditional") and (
            "offline only" in sentence or "must run local" in sentence or "on my laptop" in sentence
        ):
            disp, reason = "required", "Explicit local/offline execution requirement."

        out.append((key, label, cat, disp, syn, reason))

    return out, exclusive


def _build_workload_profile(active_keys: set[str], norm_text: str) -> dict[str, Any]:
    is_cache_heavy = any(p in norm_text for p in CACHE_HEAVY_PHRASES)
    is_coding_agent = ("ai_agents" in active_keys or "tool_calling" in active_keys) and any(
        k in active_keys for k in ("software_development", "code_generation", "code_debugging", "repo_understanding")
    )
    is_writing = ("writing" in active_keys or "translation" in active_keys) and not any(
        k in active_keys for k in ("software_development", "code_generation", "code_debugging")
    )
    is_math = "mathematics" in active_keys and not is_coding_agent

    if is_coding_agent or (is_cache_heavy and ("repo_understanding" in active_keys or "long_context" in active_keys)):
        return {
            "name": "Agentic / long-context coding",
            "input_tokens_m": 5.0,
            "cached_input_share": 0.60,
            "output_tokens_m": 0.8,
            "rationale": "Multi-turn repo/agent sessions reuse context heavily (60% cached input share).",
        }
    if is_writing:
        return {
            "name": "Content writing / generation",
            "input_tokens_m": 1.0,
            "cached_input_share": 0.10,
            "output_tokens_m": 1.5,
            "rationale": "Longer generated responses relative to prompt input (1.5x output).",
        }
    if is_math:
        return {
            "name": "Math / deep reasoning",
            "input_tokens_m": 0.5,
            "cached_input_share": 0.10,
            "output_tokens_m": 2.0,
            "rationale": "Short problem statements with longer step-by-step reasoning outputs.",
        }
    return {
        "name": "Balanced general API usage",
        "input_tokens_m": 1.0,
        "cached_input_share": 0.25,
        "output_tokens_m": 0.5,
        "rationale": "Standard mixed prompt/completion API workload with moderate context reuse.",
    }


def _normalize_to_100(pos_weights: dict[str, float]) -> dict[str, float]:
    total = sum(pos_weights.values())
    if total <= 0:
        return {}
    rounded = {k: round((v / total) * 100.0, 2) for k, v in pos_weights.items()}
    # Fix rounding residual on the largest weight so normalized weights sum to EXACTLY 100.00
    diff = round(100.0 - sum(rounded.values()), 2)
    if diff != 0.0 and rounded:
        largest = max(rounded, key=lambda k: rounded[k])
        rounded[largest] = round(rounded[largest] + diff, 2)
    return rounded


def analyze_requirements(
    text: str,
    override_tags: list[ExtractedRequirementOut] | None = None,
) -> RequirementAnalysisOut:
    norm = _normalize(text)
    all_mandatory = bool(GLOBAL_MANDATORY_RE.search(norm))
    no_local_hw = bool(NO_LOCAL_HW_RE.search(norm))
    requires_cpu_only = bool(CPU_ONLY_RE.search(norm))
    requires_hosted_api_phrase = bool(re.search(r"\b(?:through\s+a\s+hosted\s+api|hosted\s+api|cloud\s+api|via\s+(?:an?\s+)?api)\b", norm))

    # Strip "without requiring local hardware" before tag scanning so "local" doesn't falsely trigger local_inference!
    scan_norm = NO_LOCAL_HW_RE.sub(" ", norm)
    sentences = _split_sentences(scan_norm)
    exclusive_focus = False
    mode: str = "deterministic"

    # Optional Pydantic-validated LLM extraction (strictly skipped when env keys absent)
    llm_payload = None if override_tags is not None else extract_with_optional_llm(text)
    if llm_payload is not None:
        mode = "deterministic_plus_llm"
        all_mandatory = all_mandatory or bool(llm_payload.all_mandatory)

    # Extract logical AND / OR provider groups (e.g. "Must support Ollama or LM Studio")
    logical_groups: list[dict[str, Any]] = []
    for lm in LOGICAL_PROVIDER_RE.finditer(norm):
        logical_groups.append(
            {
                "logic": lm.group("op").upper(),
                "terms": [lm.group("a").strip(), lm.group("b").strip()],
                "original_text": lm.group(0),
            }
        )

    # Extract structured numerical requirements (preserves precision, operators, units & original text)
    raw_numeric_reqs = extract_all_numerical_requirements(text, global_mandatory=all_mandatory)
    structured_reqs: list[StructuredRequirementOut] = [
        StructuredRequirementOut(**nr) for nr in raw_numeric_reqs
    ]
    if llm_payload is not None:
        existing_sigs = {(r.field, r.operator, str(r.value)) for r in structured_reqs}
        for lr in llm_payload.requirements:
            sig = (lr.field, lr.operator, str(lr.value))
            if sig not in existing_sigs:
                existing_sigs.add(sig)
                st_val = lr.priority if lr.priority in _STATE_RANK else "preferred"
                structured_reqs.append(
                    StructuredRequirementOut(
                        field=lr.field,
                        operator=lr.operator,
                        value=lr.value,
                        unit=lr.unit,
                        priority=st_val,  # type: ignore[arg-type]
                        category=lr.category,
                        original_text=lr.original_text,
                        confidence=lr.confidence,
                        source="llm_validated",
                    )
                )

    if override_tags is not None:
        tags = []
        for t in override_tags:
            disp = t.disposition
            if t.priority == "excluded" and disp not in ("irrelevant", "prohibited", "conditional"):
                disp = "irrelevant"
            elif t.priority == "must_have":
                disp = "required"
            elif t.priority == "high":
                disp = "high"
            state = DISPOSITION_TO_STATE.get(disp, "preferred")
            tags.append(
                ExtractedRequirementOut(
                    key=t.key,
                    label=t.label,
                    category=t.category,
                    priority=t.priority,
                    disposition=disp,
                    state=state,
                    weight_multiplier=DISPOSITION_MULTIPLIER.get(disp, 1.0),
                    source_phrase=t.source_phrase,
                    reason=t.reason,
                )
            )
    else:
        merged: dict[str, ExtractedRequirementOut] = {}
        for sent in sentences:
            sent_tags, sent_excl = _classify_sentence_tags(sent)
            exclusive_focus = exclusive_focus or sent_excl
            for key, label, cat, disp, syn, reason in sent_tags:
                prev = merged.get(key)
                if prev is None or _DISP_RANK[disp] > _DISP_RANK[prev.disposition]:
                    merged[key] = ExtractedRequirementOut(
                        key=key,
                        label=label,
                        category=cat,
                        priority=DISPOSITION_TO_PRIORITY[disp],
                        disposition=disp,
                        state=DISPOSITION_TO_STATE[disp],
                        weight_multiplier=DISPOSITION_MULTIPLIER[disp],
                        source_phrase=syn,
                        reason=reason,
                    )
        tags = list(merged.values())

    # Apply global mandatory directive ("Every requirement is mandatory" / "unwilling to compromise")
    # WITHOUT converting explicitly irrelevant / prohibited / low-priority preferences into mandatory!
    if all_mandatory and override_tags is None:
        promoted: list[ExtractedRequirementOut] = []
        for t in tags:
            if t.disposition in ("irrelevant", "prohibited", "conditional", "low"):
                promoted.append(t)
            else:
                promoted.append(
                    t.model_copy(
                        update={
                            "priority": "must_have",
                            "disposition": "required",
                            "state": "mandatory",
                            "weight_multiplier": DISPOSITION_MULTIPLIER["required"],
                            "reason": (t.reason or "") + " (Promoted by global mandatory requirement.)",
                        }
                    )
                )
        tags = promoted

    active_tags = [t for t in tags if t.disposition not in ("irrelevant", "prohibited", "conditional")]
    active_keys = {t.key for t in active_tags}
    irrelevant_keys = {t.key for t in tags if t.disposition == "irrelevant"}
    prohibited_keys = {t.key for t in tags if t.disposition == "prohibited"}
    conditional_keys = {t.key for t in tags if t.disposition == "conditional"}
    sacrificed_keys = {t.key for t in tags if t.disposition == "low"}
    disp_by_key = {t.key: t.disposition for t in tags}

    ram_req = next((sr for sr in structured_reqs if sr.field == "estimated_ram_gb" and isinstance(sr.value, (int, float))), None)
    ram_gb = float(ram_req.value) if ram_req else None
    if ram_gb is None:
        ram_match = re.search(r"(\d+(?:\.\d+)?)\s*gb\s*(?:of\s+)?(?<!v)ram\b", norm)
        ram_gb = float(ram_match.group(1)) if ram_match else None

    requires_local = (
        ("local_inference" in active_keys) or (ram_gb is not None) or requires_cpu_only
    ) and (not no_local_hw) and "local_inference" not in irrelevant_keys and "local_inference" not in prohibited_keys
    requires_free = (
        "free_availability" in active_keys and disp_by_key.get("free_availability") == "required"
    )
    requires_free_hosted_api = requires_free and (requires_hosted_api_phrase or no_local_hw)
    requires_structured_output = "structured_output" in active_keys
    requires_low_cost = (
        ("cost_efficiency" in active_keys and disp_by_key.get("cost_efficiency") != "low")
        or requires_free
    ) and "cost_efficiency" not in irrelevant_keys
    requires_vision = "vision" in active_keys
    requires_multimedia = "multimedia" in active_keys
    requires_image_gen = "image_generation" in active_keys
    requires_tools = "tool_calling" in active_keys or "ai_agents" in active_keys
    requires_agentic = "ai_agents" in active_keys
    requires_long_ctx = "long_context" in active_keys or "repo_understanding" in active_keys
    requires_math = "mathematics" in active_keys
    requires_comp_prog = "competitive_programming" in active_keys
    requires_sci = "scientific_reasoning" in active_keys
    requires_research = "research" in active_keys or "document_analysis" in active_keys
    requires_speed = "speed" in active_keys and "speed" not in irrelevant_keys
    is_coding = any(
        k in active_keys
        for k in ("software_development", "python", "fastapi", "nextjs", "code_debugging", "code_generation")
    )

    # Determine explicit state for EVERY scoring criterion
    requirement_states: dict[str, RequirementState] = {c: "unspecified" for c in ALL_CRITERIA}
    for k, disp in disp_by_key.items():
        st = DISPOSITION_TO_STATE[disp]
        for c in TAG_TO_CRITERIA.get(k, []):
            if _STATE_RANK[st] > _STATE_RANK[requirement_states[c]]:
                requirement_states[c] = st
    # Handle ram detection implying mandatory local_execution unless explicitly excluded
    if ram_gb is not None and requirement_states["local_execution"] not in ("irrelevant", "prohibited"):
        requirement_states["local_execution"] = "mandatory"

    # Build raw weights STRICTLY from explicitly active requirements (ZERO unrequested default weights!)
    base_weights: dict[str, float] = {
        "coding": 35.0,
        "debugging": 25.0,
        "math": 40.0,
        "reasoning": 25.0,
        "scientific_reasoning": 35.0,
        "competitive_programming": 35.0,
        "research": 30.0,
        "writing": 35.0,
        "context": 20.0,
        "cost_efficiency": 25.0 if is_coding else 35.0,
        "speed": 25.0,
        "vision": 35.0 if not is_coding else 25.0,
        "multimedia": 35.0 if not is_coding else 25.0,
        "image_generation": 25.0,
        "tool_calling": 20.0,
        "agentic": 25.0,
        "local_execution": 35.0,
    }

    raw_weights: dict[str, float] = {c: 0.0 for c in ALL_CRITERIA}
    for c in ALL_CRITERIA:
        st = requirement_states[c]
        if st == "mandatory":
            raw_weights[c] = base_weights[c] * 1.6
        elif st == "high_priority":
            raw_weights[c] = base_weights[c] * 1.4
        elif st == "preferred":
            raw_weights[c] = base_weights[c] * 1.0
        elif st == "low_priority":
            # Keep sacrificed criteria ONLY if user didn't declare exclusive focus on another criterion
            raw_weights[c] = 0.0 if exclusive_focus else base_weights[c] * 0.25
        else:
            # irrelevant, prohibited, unspecified -> EXACTLY 0.0!
            raw_weights[c] = 0.0

    # If user emphasized "accuracy" (e.g. "sacrifice speed for accuracy"), boost the active domain criterion
    if "high_accuracy" in active_keys:
        acc_mult = 1.4 if disp_by_key.get("high_accuracy") in ("high", "required") else 1.15
        domain_targets = [
            c
            for c in ("math", "competitive_programming", "scientific_reasoning", "coding", "debugging", "research", "reasoning")
            if raw_weights.get(c, 0.0) > 0
        ]
        if domain_targets:
            for dt in domain_targets:
                raw_weights[dt] *= acc_mult
        elif not exclusive_focus:
            raw_weights["reasoning"] = base_weights["reasoning"] * acc_mult
            requirement_states["reasoning"] = "high_priority" if acc_mult >= 1.4 else "preferred"

    # Special guard: when exclusive_focus=True (e.g. "I only care about mathematical correctness"),
    # keep ONLY mandatory/high_priority explicitly focused criteria!
    if exclusive_focus:
        focused = {c for c, st in requirement_states.items() if st in ("mandatory", "high_priority") and raw_weights.get(c, 0) > 0}
        if focused:
            for c in ALL_CRITERIA:
                if c not in focused:
                    raw_weights[c] = 0.0

    # Guarantee ZERO weight for any irrelevant/prohibited criteria before normalization
    for c in ALL_CRITERIA:
        if requirement_states[c] in ("irrelevant", "prohibited"):
            raw_weights[c] = 0.0

    # Fallback ONLY when the prompt contains ZERO active explicit criteria (e.g. empty / "General purpose")
    pos_weights = {k: v for k, v in raw_weights.items() if v > 0}
    if not pos_weights:
        defaults = {"coding": 20.0, "reasoning": 20.0, "context": 20.0, "tool_calling": 20.0, "cost_efficiency": 20.0}
        pos_weights = {k: v for k, v in defaults.items() if requirement_states.get(k) not in ("irrelevant", "prohibited")}
        if not pos_weights:
            pos_weights = {"reasoning": 100.0}

    weights = _normalize_to_100(pos_weights)

    # Primary criteria: mandatory/high_priority (weight > 0), or highest weighted active criteria >= 15%
    primary_set: set[str] = {
        c
        for c, st in requirement_states.items()
        if st in ("mandatory", "high_priority") and weights.get(c, 0.0) > 0
    }
    for c, w in sorted(weights.items(), key=lambda p: -p[1]):
        if w >= 10.0 and requirement_states.get(c) != "low_priority":
            primary_set.add(c)
    if not primary_set and weights:
        primary_set.add(max(weights, key=lambda c: weights[c]))
    primary_criteria = sorted(primary_set, key=lambda c: -weights.get(c, 0.0))

    workload_profile = _build_workload_profile(active_keys, norm)

    conflicts: list[str] = []
    if requires_local and ram_gb is not None and ram_gb <= 8 and requires_long_ctx:
        conflicts.append(
            f"Running locally on {ram_gb:g} GB RAM while needing very large repository/long-context accuracy creates a hardware tradeoff."
        )
    if requires_free and "high_accuracy" in active_keys and not requires_local:
        conflicts.append(
            "Zero-cost ($0) access combined with flagship cloud accuracy usually requires local open-weight models or limited free tiers."
        )
    if requires_free_hosted_api and requires_local:
        conflicts.append("Conflicting deployment constraints: requested both hosted API and local/offline execution.")
    if "vision" in active_keys and "vision" in prohibited_keys:
        conflicts.append("Conflicting vision constraints: both requested and prohibited image input.")
    if "free_availability" in active_keys and disp_by_key.get("free_availability") == "required" and "cost_efficiency" in irrelevant_keys:
        conflicts.append("Conflicting cost constraints: free availability is mandatory while higher API costs were marked acceptable.")

    # Append boolean / capability structured requirements for full transparency & auditability
    def _add_bool_sr(field: str, val: Any, priority: RequirementState, cat: str, orig: str) -> None:
        if any(r.field == field for r in structured_reqs):
            return
        structured_reqs.append(
            StructuredRequirementOut(
                field=field,
                operator="==",
                value=val,
                unit="boolean",
                priority=priority,
                category=cat,
                original_text=orig,
                confidence=1.0,
                source="explicit",
            )
        )

    if requires_vision:
        _add_bool_sr("image_input", True, requirement_states["vision"], "capability", "image input / vision")
    if requires_tools:
        _add_bool_sr("function_calling", True, requirement_states["tool_calling"], "capability", "tool / function calling")
    if requires_structured_output:
        _add_bool_sr("structured_output", True, "mandatory" if (all_mandatory or disp_by_key.get("structured_output") == "required") else "preferred", "capability", "structured JSON output")
    if requires_free_hosted_api:
        _add_bool_sr("free_hosted_api", True, "mandatory", "budget", "completely free hosted API")
    if no_local_hw:
        _add_bool_sr("local_hardware_required", False, "mandatory" if all_mandatory else "preferred", "deployment", "without requiring local hardware")
    if requires_cpu_only:
        _add_bool_sr("cpu_only", True, "mandatory" if all_mandatory else "preferred", "hardware", "CPU-only execution")
    if "mandatory_subscription" in prohibited_keys:
        _add_bool_sr("mandatory_subscription", False, "prohibited", "budget", "without mandatory subscriptions")
    if all_mandatory:
        _add_bool_sr("all_mandatory", True, "mandatory", "policy", "every requirement is mandatory")

    # Remember: numeric-only requirements (like "minimum context window of 2M tokens") are mandatory
    # eligibility gates, NOT automatically performance scoring weights unless user asked for performance.
    if not any(t.key == "long_context" for t in tags):
        if any(sr.field == "context_window" for sr in structured_reqs):
            requirement_states["context"] = "mandatory" if any(sr.field == "context_window" and sr.priority == "mandatory" for sr in structured_reqs) else "preferred"

    use_cases = [t.label for t in active_tags if t.category == "use_case"]
    if not use_cases and (requires_vision or requires_multimedia or requires_image_gen):
        use_cases = [t.label for t in active_tags if t.key in ("vision", "multimedia", "image_generation")]
    if not use_cases and requires_free:
        use_cases = ["Free / $0 API usage"]
    elif not use_cases and requires_low_cost:
        use_cases = ["Low-cost API usage"]
    elif not use_cases and requires_speed:
        use_cases = ["Fast response speed"]
    elif not use_cases and requires_local:
        use_cases = ["Local execution"]
    if not use_cases:
        use_cases = ["General purpose"]

    # Note: if user ONLY stated mandatory binary/numerical gates (no performance preferences!),
    # do NOT invent fake performance weights or fallback coding/reasoning defaults.
    has_only_mandatory_gates = bool(all_mandatory and not any(t.category == "use_case" for t in active_tags))
    wants_api_only = (bool(re.search(r"\bapi\s+(?:model|models|only|pricing|cost|costs|key)\b", norm)) or requires_hosted_api_phrase or no_local_hw) and not requires_local

    return RequirementAnalysisOut(
        original_text=text,
        use_cases=use_cases,
        tags=tags,
        structured_requirements=structured_reqs,
        requirement_states=requirement_states,
        exclusive_focus=exclusive_focus,
        all_mandatory=all_mandatory,
        interpretation_confidence=0.95 if (tags or structured_reqs) else 0.5,
        dynamic_weights={} if has_only_mandatory_gates else weights,
        constraints={
            "ram_gb": ram_gb,
            "excluded": sorted(irrelevant_keys | prohibited_keys),
            "irrelevant": sorted(irrelevant_keys),
            "prohibited": sorted(prohibited_keys),
            "conditional": sorted(conditional_keys),
            "sacrificed": sorted(sacrificed_keys),
            "must_have": sorted(t.key for t in tags if t.state == "mandatory"),
            "high_priority": sorted(t.key for t in tags if t.state == "high_priority"),
            "logical_groups": logical_groups,
        },
        detected_ram_gb=ram_gb,
        requires_local=requires_local,
        requires_free_only=requires_free,
        requires_low_cost=requires_low_cost,
        requires_vision=requires_vision,
        requires_multimedia=requires_multimedia,
        requires_image_generation=requires_image_gen,
        requires_tool_calling=requires_tools,
        requires_agentic=requires_agentic,
        requires_long_context=requires_long_ctx,
        requires_math_reasoning=requires_math,
        requires_competitive_programming=requires_comp_prog,
        requires_scientific_reasoning=requires_sci or requires_research,
        requires_speed=requires_speed,
        primary_criteria=[] if has_only_mandatory_gates else primary_criteria,
        workload_profile=workload_profile,
        detected_preferences={
            "cache_heavy": any(p in norm for p in CACHE_HEAVY_PHRASES),
            "wants_hosted_api": wants_api_only,
            "all_mandatory": all_mandatory,
            "requires_free_hosted_api": requires_free_hosted_api,
            "requires_structured_output": requires_structured_output,
            "no_local_hardware_required": no_local_hw,
            "requires_cpu_only": requires_cpu_only,
            "exclusive_focus": exclusive_focus,
            "negations": sorted(irrelevant_keys | prohibited_keys),
            "irrelevant": sorted(irrelevant_keys),
            "prohibited": sorted(prohibited_keys),
            "conditional": sorted(conditional_keys),
            "sacrificed": sorted(sacrificed_keys),
            "high_priority_keys": sorted(t.key for t in tags if t.state in ("high_priority", "mandatory")),
            "accuracy_sensitive": "high_accuracy" in active_keys,
            "open_weight_preferred": "open_weight" in active_keys,
        },
        conflicting_notes=conflicts,
        mode=mode,  # type: ignore[arg-type]
    )
