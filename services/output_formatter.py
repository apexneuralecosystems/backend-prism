"""Output Formatter Module.

Two responsibilities:

1. Shared helpers for every text AI agent (resume parser, JD analyzer, strict ATS,
   AI-interview evaluator): a single OpenAI structured-output call, tolerant JSON
   parsing, and score/recommendation normalization so all agents report on the
   same 0-100 scale with the same recommendation labels.
2. ``OutputFormatter``: renders the comparator report as "Key: value" lines.
   The frontend (ManageJobs.tsx / OrganizationJobPost.tsx / ReviewForm.tsx) shows
   ``additional_details`` by splitting on newlines; a line without ":" is a section
   header and "Key: value" lines are rendered as pairs, so every value must stay
   on a single line.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# Model / client configuration
# --------------------------------------------------------------------------- #

DEFAULT_MODEL = "gpt-4o-mini"
NOT_AVAILABLE = "info not available in resume"

RECOMMENDATIONS = ["strong_yes", "yes", "maybe", "no"]
RECOMMENDATION_LABELS = {
    "strong_yes": "Strong Yes",
    "yes": "Yes",
    "maybe": "Maybe",
    "no": "No",
}


class AgentError(RuntimeError):
    """Raised when an AI agent cannot produce a valid structured result."""


def resolve_model(*env_vars: str, default: str = DEFAULT_MODEL) -> str:
    """First non-empty env var among ``env_vars`` then ``OPENAI_AGENT_MODEL``, else default."""
    for name in (*env_vars, "OPENAI_AGENT_MODEL"):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return default


def _timeout() -> float:
    try:
        return float(os.getenv("OPENAI_AGENT_TIMEOUT", "90"))
    except ValueError:
        return 90.0


import threading as _threading
_call_lock = _threading.Lock()
_calls_made = 0


def _call_budget_check(label: str) -> None:
    """Hard cap on real OpenAI calls (OPENAI_MAX_CALLS, unset = unlimited). Logged to openai_calls.log."""
    global _calls_made
    cap = os.getenv("OPENAI_MAX_CALLS", "").strip()
    with _call_lock:
        if cap and _calls_made >= int(cap):
            raise AgentError(f"OpenAI call limit reached ({cap}); call blocked")  # test-only cap, no alert
        _calls_made += 1
        n = _calls_made
    try:
        from pathlib import Path
        log = Path(__file__).resolve().parent.parent / "openai_calls.log"
        with open(log, "a", encoding="utf-8") as f:
            import time as _t
            f.write(f"{_t.strftime('%H:%M:%S')} call #{n} {label}" + chr(10))
    except Exception:
        pass


def _max_retries() -> int:
    return 0 if os.getenv("OPENAI_MAX_CALLS", "").strip() else 2


def _report_ai(err, where: str) -> None:
    """Tell ai_health about an AI failure (sends the admin alert when AI is down)."""
    try:
        from services.ai_health import report_ai_failure
        report_ai_failure(err, where)
    except Exception:
        pass


def get_openai_client():
    """Sync OpenAI client (created lazily so importing an agent never needs a key)."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        _report_ai("OPENAI_API_KEY is not set", "AI agent")
        raise AgentError("OPENAI_API_KEY is not set")
    from openai import OpenAI

    return OpenAI(api_key=api_key, timeout=_timeout(), max_retries=_max_retries())


def get_async_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        _report_ai("OPENAI_API_KEY is not set", "AI agent")
        raise AgentError("OPENAI_API_KEY is not set")
    from openai import AsyncOpenAI

    return AsyncOpenAI(api_key=api_key, timeout=_timeout(), max_retries=_max_retries())


# --------------------------------------------------------------------------- #
# JSON schema helpers (OpenAI strict structured outputs)
# --------------------------------------------------------------------------- #

def obj(properties: Dict[str, Any]) -> Dict[str, Any]:
    """Strict-mode object: every property required, no extra keys."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False,
    }


STR = {"type": "string"}
INT = {"type": "integer"}
STR_LIST = {"type": "array", "items": {"type": "string"}}
RECOMMENDATION_ENUM = {"type": "string", "enum": RECOMMENDATIONS}


# --------------------------------------------------------------------------- #
# Schema conformance: never hand callers a dict with missing / wrong-typed fields
# --------------------------------------------------------------------------- #

_SAFE_ENUM_DEFAULTS = ("maybe", "unknown", "none", "not_available", "other", "consider", "no")


def _default_for(schema: Dict[str, Any]) -> Any:
    if "anyOf" in schema:
        return None
    if "enum" in schema:
        enum = schema["enum"]
        for safe in _SAFE_ENUM_DEFAULTS:
            if safe in enum:
                return safe
        return enum[-1] if enum else ""
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    return {"string": "", "integer": 0, "number": 0, "boolean": False, "array": [],
            "object": None}.get(t, "")


def missing_required(data: Any, schema: Dict[str, Any], path: str = "") -> List[str]:
    """Dotted paths of required properties that are absent or null (objects, recursive)."""
    out: List[str] = []
    if schema.get("type") != "object" or not isinstance(data, dict):
        return out
    props = schema.get("properties", {})
    for key in schema.get("required", list(props.keys())):
        sub = props.get(key, {})
        val = data.get(key)
        p = f"{path}.{key}" if path else key
        nullable = "anyOf" in sub or (isinstance(sub.get("type"), list) and "null" in sub.get("type"))
        if key not in data or (val is None and not nullable):
            out.append(p)
        elif sub.get("type") == "object":
            out.extend(missing_required(val, sub, p))
    return out


def conform(data: Any, schema: Dict[str, Any]) -> Any:
    """Coerce ``data`` to ``schema``: fill missing fields, fix types, drop unknown keys."""
    if "anyOf" in schema:
        if data is None:
            return None
        for opt in schema["anyOf"]:
            if opt.get("type") != "null":
                return conform(data, opt)
        return data
    t = schema.get("type")
    if isinstance(t, list):
        if data is None and "null" in t:
            return None
        t = next((x for x in t if x != "null"), "string")
    if "enum" in schema:
        val = str(data).strip().lower().replace(" ", "_") if data is not None else ""
        lowered = {str(e).lower(): e for e in schema["enum"]}
        return lowered.get(val, _default_for(schema))
    if t == "object":
        props = schema.get("properties", {})
        src = data if isinstance(data, dict) else {}
        out = {}
        for key, sub in props.items():
            if key in src and src[key] is not None:
                out[key] = conform(src[key], sub)
            else:
                d = _default_for(sub)
                out[key] = conform({}, sub) if (sub.get("type") == "object" and d is None) else d
        return out
    if t == "array":
        item_schema = schema.get("items", {"type": "string"})
        if data is None:
            return []
        if not isinstance(data, list):
            data = [] if (isinstance(data, str) and not data.strip()) else [data]
        items = [conform(x, item_schema) for x in data if x is not None]
        if item_schema.get("type") == "string":
            items = [x for x in items if x != ""]
        return items
    if t == "string":
        if data is None:
            return ""
        if isinstance(data, list):
            return ", ".join(str(x) for x in data if x is not None)
        if isinstance(data, dict):
            return json.dumps(data, ensure_ascii=False)
        return str(data)
    if t in ("integer", "number"):
        try:
            if isinstance(data, bool):
                data = int(data)
            if isinstance(data, str):
                m = re.search(r"-?\d+(?:\.\d+)?", data)
                data = float(m.group(0)) if m else 0
            num = float(data)
            if num != num:  # NaN
                num = 0
            lo, hi = schema.get("minimum"), schema.get("maximum")
            if lo is not None:
                num = max(lo, num)
            if hi is not None:
                num = min(hi, num)
            return int(round(num)) if t == "integer" else num
        except (TypeError, ValueError):
            return 0
    if t == "boolean":
        if isinstance(data, str):
            return data.strip().lower() in ("true", "yes", "1", "y")
        return bool(data)
    return data


def _retry_note(missing: List[str], error: str = "") -> str:
    if missing:
        return ("\n\nYour previous answer was missing these required fields: " + ", ".join(missing[:30])
                + ". Return the COMPLETE JSON object with EVERY field from the schema. "
                "Use an empty string, 0 or [] when the information is not available.")
    return ("\n\nYour previous answer was not valid JSON (" + error[:120] + "). "
            "Return ONE complete, valid JSON object that matches the schema exactly.")


def _retryable(exc: Exception) -> bool:
    t = str(exc).lower()
    return any(k in t for k in ("parse json", "truncated", "empty content", "no choices"))


def _unwrap(data: Any, schema: Dict[str, Any]) -> Any:
    """Models sometimes wrap the answer: {"output": {...}} / {"result": {...}}."""
    props = set(schema.get("properties", {}))
    if isinstance(data, dict) and len(data) == 1 and props:
        (key, inner), = data.items()
        if key not in props and isinstance(inner, dict) and set(inner) & props:
            return inner
    return data


def _finish(data: Dict[str, Any], schema: Dict[str, Any], schema_name: str) -> Dict[str, Any]:
    missing = missing_required(data, schema)
    if missing:
        print(f"[ai-agent] {schema_name}: filled safe defaults for missing fields {missing[:10]}")
    return conform(data, schema)


def _response_format(name: str, schema: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }


def _is_response_format_unsupported(exc: Exception) -> bool:
    text = str(exc).lower()
    return "response_format" in text or "json_schema" in text or "structured output" in text


def _extract_content(response: Any) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise AgentError("OpenAI returned no choices")
    choice = choices[0]
    message = getattr(choice, "message", None)
    refusal = getattr(message, "refusal", None) if message is not None else None
    if refusal:
        raise AgentError(f"Model refused: {refusal}")
    if getattr(choice, "finish_reason", None) == "length":
        raise AgentError("Model output was truncated (max_tokens reached)")
    content = getattr(message, "content", None) if message is not None else None
    if not content or not str(content).strip():
        raise AgentError("OpenAI returned empty content")
    return str(content)


def _build_messages(system_prompt: str, user_prompt: str, fallback: bool) -> List[Dict[str, str]]:
    system = system_prompt
    if fallback:
        # json_object mode requires the word JSON in the prompt; restate the contract.
        system += "\n\nReturn ONLY one valid JSON object matching the schema described above."
    return [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}]


def _call_once_sync(
    *,
    system_prompt: str,
    user_prompt: str,
    schema_name: str,
    schema: Dict[str, Any],
    model: str,
    max_tokens: int = 2000,
    temperature: float = 0.0,
    client: Any = None,
) -> Dict[str, Any]:
    """Call OpenAI chat completions with a strict JSON schema and return the parsed dict.

    Falls back to ``json_object`` mode if the model rejects ``json_schema``.
    Raises ``AgentError`` on any failure (never returns an empty/silent result).
    """
    base = dict(model=model, temperature=temperature, max_tokens=max_tokens, seed=7)
    try:
        _call_budget_check(schema_name)
        response = client.chat.completions.create(
            messages=_build_messages(system_prompt, user_prompt, False),
            response_format=_response_format(schema_name, schema),
            **base,
        )
    except AgentError:
        raise
    except Exception as exc:  # noqa: BLE001 - openai raises many error types
        if not _is_response_format_unsupported(exc):
            _report_ai(f"OpenAI request failed: {exc}", schema_name)
            raise AgentError(f"OpenAI request failed: {exc}") from exc
        try:
            _call_budget_check(schema_name)
            response = client.chat.completions.create(
                messages=_build_messages(system_prompt, user_prompt, True),
                response_format={"type": "json_object"},
                **base,
            )
        except Exception as exc2:  # noqa: BLE001
            _report_ai(f"OpenAI request failed: {exc2}", schema_name)
            raise AgentError(f"OpenAI request failed: {exc2}") from exc2
    return parse_llm_json(_extract_content(response))


async def _call_once_async(
    *,
    system_prompt: str,
    user_prompt: str,
    schema_name: str,
    schema: Dict[str, Any],
    model: str,
    max_tokens: int = 2000,
    temperature: float = 0.0,
    client: Any = None,
) -> Dict[str, Any]:
    """Async twin of :func:`call_openai_json` (uses ``AsyncOpenAI``)."""
    base = dict(model=model, temperature=temperature, max_tokens=max_tokens, seed=7)
    try:
        _call_budget_check(schema_name)
        response = await client.chat.completions.create(
            messages=_build_messages(system_prompt, user_prompt, False),
            response_format=_response_format(schema_name, schema),
            **base,
        )
    except AgentError:
        raise
    except Exception as exc:  # noqa: BLE001
        if not _is_response_format_unsupported(exc):
            _report_ai(f"OpenAI request failed: {exc}", schema_name)
            raise AgentError(f"OpenAI request failed: {exc}") from exc
        try:
            _call_budget_check(schema_name)
            response = await client.chat.completions.create(
                messages=_build_messages(system_prompt, user_prompt, True),
                response_format={"type": "json_object"},
                **base,
            )
        except Exception as exc2:  # noqa: BLE001
            _report_ai(f"OpenAI request failed: {exc2}", schema_name)
            raise AgentError(f"OpenAI request failed: {exc2}") from exc2
    return parse_llm_json(_extract_content(response))


def call_openai_json(
    *,
    system_prompt: str,
    user_prompt: str,
    schema_name: str,
    schema: Dict[str, Any],
    model: str,
    max_tokens: int = 2000,
    temperature: float = 0.0,
    client: Any = None,
) -> Dict[str, Any]:
    """Structured call with one retry when the answer is broken or incomplete.

    The result ALWAYS has every schema field with the right type (missing ones get safe
    defaults after the retry). Raises ``AgentError`` only when no usable answer comes back.
    """
    client = client or get_openai_client()
    note, data = "", None
    for attempt in range(2):
        try:
            data = _call_once_sync(system_prompt=system_prompt, user_prompt=user_prompt + note,
                                   schema_name=schema_name, schema=schema, model=model,
                                   max_tokens=max_tokens, temperature=temperature, client=client)
        except AgentError as exc:
            if attempt == 1 or not _retryable(exc):
                if data is not None:
                    return _finish(data, schema, schema_name)
                raise
            note = _retry_note([], str(exc))
            continue
        data = _unwrap(data, schema)
        missing = missing_required(data, schema)
        if not missing:
            return conform(data, schema)
        note = _retry_note(missing)
    return _finish(data, schema, schema_name)


async def acall_openai_json(
    *,
    system_prompt: str,
    user_prompt: str,
    schema_name: str,
    schema: Dict[str, Any],
    model: str,
    max_tokens: int = 2000,
    temperature: float = 0.0,
    client: Any = None,
) -> Dict[str, Any]:
    """Async twin of :func:`call_openai_json`."""
    client = client or get_async_openai_client()
    note, data = "", None
    for attempt in range(2):
        try:
            data = await _call_once_async(system_prompt=system_prompt, user_prompt=user_prompt + note,
                                          schema_name=schema_name, schema=schema, model=model,
                                          max_tokens=max_tokens, temperature=temperature, client=client)
        except AgentError as exc:
            if attempt == 1 or not _retryable(exc):
                if data is not None:
                    return _finish(data, schema, schema_name)
                raise
            note = _retry_note([], str(exc))
            continue
        data = _unwrap(data, schema)
        missing = missing_required(data, schema)
        if not missing:
            return conform(data, schema)
        note = _retry_note(missing)
    return _finish(data, schema, schema_name)


def parse_llm_json(content: str) -> Dict[str, Any]:
    """Parse a JSON object from LLM text (tolerates code fences, prose, trailing commas)."""
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for cand in candidates:
        for attempt in (cand, re.sub(r",(\s*[}\]])", r"\1", cand)):
            try:
                data = json.loads(attempt)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(data, dict):
                return data
    raise AgentError(f"Could not parse JSON from model output: {text[:300]!r}")


# --------------------------------------------------------------------------- #
# Normalization helpers (shared scale + labels for every scoring agent)
# --------------------------------------------------------------------------- #

def clamp_score(value: Any, default: int = 0) -> int:
    """Coerce an LLM score ("85", "85%", 85.4, "85/100") to an int in [0, 100]."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        num = float(value)
    else:
        match = re.search(r"-?\d+(?:\.\d+)?", str(value))
        if not match:
            return default
        num = float(match.group())
    return int(max(0, min(100, round(num))))


def weighted_score(sub_scores: Dict[str, int], weights: Dict[str, float]) -> int:
    total_w = sum(weights.values()) or 1.0
    return clamp_score(sum(sub_scores.get(k, 0) * w for k, w in weights.items()) / total_w)


def recommendation_from_score(score: int) -> str:
    """Single banding used by every agent: 80+ strong_yes, 65+ yes, 50+ maybe, else no."""
    if score >= 80:
        return "strong_yes"
    if score >= 65:
        return "yes"
    if score >= 50:
        return "maybe"
    return "no"


def clean_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        value = ", ".join(clean_str(v) for v in value if clean_str(v))
    elif isinstance(value, dict):
        value = ", ".join(f"{k}: {clean_str(v)}" for k, v in value.items() if clean_str(v))
    text = str(value).strip()
    return text if text else default


def clean_str_list(value: Any, limit: Optional[int] = None) -> List[str]:
    """List of unique, non-empty, non-placeholder strings."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out: List[str] = []
    seen = set()
    for item in value:
        text = clean_str(item)
        if not text or text.lower() in {NOT_AVAILABLE, "none", "n/a", "na", "null"}:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out[:limit] if limit else out


def one_line(value: Any) -> str:
    """Collapse whitespace/newlines so a value fits one 'Key: value' line."""
    return re.sub(r"\s+", " ", clean_str(value)).strip()


def join_or(items: List[str], empty: str = "None", sep: str = "; ") -> str:
    items = [one_line(i) for i in items if one_line(i)]
    return sep.join(items) if items else empty


# --------------------------------------------------------------------------- #
# AI voice-interview evaluation (used by main._evaluate_ai_interview_with_llm)
# --------------------------------------------------------------------------- #

INTERVIEW_WEIGHTS = {
    "technical_depth": 0.35,
    "jd_alignment": 0.30,
    "problem_solving": 0.20,
    "communication": 0.15,
}
INSUFFICIENT_EVIDENCE_CAP = 40
MIN_CANDIDATE_WORDS = 40  # below this the interview cannot support a positive evaluation

INTERVIEW_EVAL_SCHEMA = obj(
    {
        "sub_scores": obj({k: INT for k in INTERVIEW_WEIGHTS}),
        "jd_requirements_covered": STR_LIST,
        "jd_requirements_not_demonstrated": STR_LIST,
        "strengths": STR_LIST,
        "concerns": STR_LIST,
        "evidence_sufficient": {"type": "boolean"},
        "summary": STR,
    }
)


def format_interview_transcript(transcript: List[Dict[str, Any]], max_chars: int = 60000) -> Dict[str, Any]:
    """Render transcript as 'Interviewer:/Candidate:' turns; returns text + candidate stats.

    Roles: "assistant" = AI interviewer, "user" (or anything else non-system) = candidate.
    If the text is longer than ``max_chars`` the middle is dropped (start and end are kept).
    """
    lines: List[str] = []
    candidate_turns = 0
    candidate_words = 0
    for msg in transcript or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").lower()
        text = clean_str(msg.get("text") or msg.get("content"))
        if not text or role == "system":
            continue
        if role == "assistant":
            lines.append(f"Interviewer: {text}")
        else:
            candidate_turns += 1
            candidate_words += len(text.split())
            lines.append(f"Candidate: {text}")
    text = "\n\n".join(lines)
    if len(text) > max_chars:
        half = max_chars // 2
        text = text[:half] + "\n\n[... middle of transcript omitted for length ...]\n\n" + text[-half:]
    return {"text": text, "candidate_turns": candidate_turns, "candidate_words": candidate_words}


def build_interview_suggestion(summary: str, strengths: List[str], concerns: List[str],
                               not_demonstrated: List[str], recommendation: str) -> str:
    """Multi-line text shown in the UI under 'Panel evaluation' (rendered with pre-wrap)."""
    parts = [summary.strip()]
    if strengths:
        parts.append("Strengths:\n" + "\n".join(f"- {s}" for s in strengths))
    if concerns:
        parts.append("Concerns:\n" + "\n".join(f"- {c}" for c in concerns))
    if not_demonstrated:
        parts.append("JD requirements not demonstrated: " + ", ".join(not_demonstrated))
    parts.append(f"Recommendation: {RECOMMENDATION_LABELS.get(recommendation, recommendation)}")
    return "\n\n".join(p for p in parts if p)


def normalize_interview_evaluation(raw: Dict[str, Any], candidate_words: int = MIN_CANDIDATE_WORDS) -> Dict[str, Any]:
    """Turn the model's JSON into the stored ``llm_evaluation`` document.

    Keeps legacy keys ``score`` (int 0-100) and ``suggestion`` (str) used by the frontend.
    """
    raw = raw if isinstance(raw, dict) else {}
    sub_raw = raw.get("sub_scores") if isinstance(raw.get("sub_scores"), dict) else {}
    sub_scores = {k: clamp_score(sub_raw.get(k)) for k in INTERVIEW_WEIGHTS}
    score = weighted_score(sub_scores, INTERVIEW_WEIGHTS)
    evidence_ok = raw.get("evidence_sufficient")
    evidence_ok = (evidence_ok is not False) and candidate_words >= MIN_CANDIDATE_WORDS
    if not evidence_ok:
        score = min(score, INSUFFICIENT_EVIDENCE_CAP)
    recommendation = recommendation_from_score(score)
    strengths = clean_str_list(raw.get("strengths"), limit=5)
    concerns = clean_str_list(raw.get("concerns"), limit=6)
    covered = clean_str_list(raw.get("jd_requirements_covered"), limit=15)
    missing = clean_str_list(raw.get("jd_requirements_not_demonstrated"), limit=15)
    summary = clean_str(raw.get("summary"), "No summary provided by the model.")
    if not evidence_ok and "insufficient" not in summary.lower():
        summary = "Insufficient interview evidence to evaluate the candidate reliably. " + summary
    return {
        "score": score,
        "suggestion": build_interview_suggestion(summary, strengths, concerns, missing, recommendation),
        "recommendation": recommendation,
        "sub_scores": sub_scores,
        "strengths": strengths,
        "concerns": concerns,
        "jd_requirements_covered": covered,
        "jd_requirements_not_demonstrated": missing,
        "evidence_sufficient": evidence_ok,
        "summary": summary,
    }


# --------------------------------------------------------------------------- #
# Comparator report formatter
# --------------------------------------------------------------------------- #

class OutputFormatter:
    """Formats comparison results into the line-based report stored in additional_details."""

    def format(
        self,
        candidate_data: Dict[str, Any],
        employee_comparison: Dict[str, Any],
        jd_analysis: Optional[Dict[str, Any]],
        additional_info: Dict[str, Any] = None,
    ) -> str:
        additional_info = additional_info or {}
        jd_analysis = jd_analysis or {}
        lines: List[str] = []

        def kv(key: str, value: Any) -> None:
            lines.append(f"{key}: {one_line(value) or 'No'}")

        def as_list_str(items: Any, empty: str = "No") -> str:
            if isinstance(items, str):
                return items or empty
            items = [i for i in (items or []) if i and i not in ("No", "Not mentioned")]
            return ", ".join(one_line(i) for i in items) if items else empty

        # ---- Comparison with employees (deterministic) ----
        lines.append("Comparison with Our Employees")
        lines.append("")
        employee_count = employee_comparison.get("employee_count")
        if employee_count is not None:
            kv("Employee Profiles Compared", employee_count)
        kv("Location", employee_comparison.get("location", "Not mentioned"))
        lines.append("")

        edu_institute, edu_matches, edu_note = employee_comparison.get(
            "education_institute", ("Not mentioned", "No", "")
        )
        kv("Education Institute", edu_institute)
        kv("Anyone from same Institution", edu_matches or "No")
        if edu_note:
            kv("Note", edu_note)
        lines.append("")

        edu_spec, spec_matches = employee_comparison.get("education_specialization", ("Not mentioned", "No"))
        kv("Education Specialization", edu_spec)
        kv("Related Specialization", spec_matches if spec_matches and spec_matches != "No" else "No")
        lines.append("")

        exp_companies, exp_matches = employee_comparison.get("experience_companies", ("Not mentioned", "No"))
        kv("Candidate Previous Experience", exp_companies)
        kv("Anyone from there", exp_matches or "No")
        lines.append("")

        clients, common_clients = employee_comparison.get("clients", ("Not mentioned", "No"))
        kv("Previous Clients Served", clients)
        kv("Common Clients", common_clients or "No")
        lines.append("")

        for label, key, empty in (
            ("Skills", "skills", "No"),
            ("Hobbies/Activities", "hobbies", "No"),
            ("Achievements", "achievements", "No"),
            ("Certifications", "certifications", "No"),
            ("Languages", "languages", "Not mentioned"),
        ):
            common, unique = employee_comparison.get(key, ([], []))
            kv(f"Common {label}", as_list_str(common, empty))
            kv(f"Unique {label}", as_list_str(unique, "No"))
            lines.append("")

        cultural = employee_comparison.get("cultural_fit_score")
        if cultural is None:
            kv("Cultural Fit Score", "Not available (no employee profiles on file to compare with)")
        else:
            kv("Cultural Fit Score", f"{clamp_score(cultural)}/100")
        breakdown = employee_comparison.get("cultural_fit_breakdown")
        if breakdown:
            kv(
                "Cultural Fit Breakdown",
                ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in breakdown.items()),
            )
        lines.append("")

        # ---- JD analysis (LLM) ----
        lines.append("Job Description Analysis")
        lines.append("")
        if jd_analysis.get("error"):
            kv("JD Relevance Score", "Not available")
            kv("AI Suggestion", f"Automated JD analysis failed ({jd_analysis['error']}). Please review manually.")
            return "\n".join(lines)

        kv("JD Relevance Score", f"{clamp_score(jd_analysis.get('jd_relevance_score'))}/100")
        rec = jd_analysis.get("recommendation")
        if rec:
            kv("Recommendation", RECOMMENDATION_LABELS.get(rec, rec))
        sub = jd_analysis.get("sub_scores") or {}
        if sub:
            kv(
                "Score Breakdown",
                ", ".join(f"{k.replace('_', ' ').title()} {v}/100" for k, v in sub.items()),
            )
        if jd_analysis.get("candidate_years_experience"):
            kv("Experience", jd_analysis.get("candidate_years_experience"))
        if "matched_skills" in jd_analysis:
            kv("Matched JD Requirements", join_or(jd_analysis.get("matched_skills") or [], sep=", "))
        if jd_analysis.get("partial_skills"):
            kv("Partly Matched", join_or(jd_analysis.get("partial_skills") or [], sep=", "))
        if "missing_skills" in jd_analysis:
            kv("Missing JD Requirements", join_or(jd_analysis.get("missing_skills") or [], sep=", "))
        reqs = jd_analysis.get("requirements") or []
        if reqs:
            label = {"met": "Met", "partial": "Partly met", "missing": "Missing"}
            lines.append("")
            lines.append("Requirement Check (with evidence from the resume)")
            for r in reqs[:20]:
                lines.append(f"- {label.get(r.get('status'), r.get('status'))}: {r.get('requirement')}"
                             + (f" ({r.get('evidence')})" if r.get("evidence") else ""))
            lines.append("")
        if "strengths" in jd_analysis:
            kv("Strengths", join_or(jd_analysis.get("strengths") or []))
        if "gaps" in jd_analysis:
            kv("Gaps", join_or(jd_analysis.get("gaps") or []))
        kv("AI Suggestion", jd_analysis.get("ai_suggestion", "") or "No suggestion")
        return "\n".join(lines)
