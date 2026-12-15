"""Pure helpers for deterministic clarification-answer precedence."""

from __future__ import annotations

from typing import Any
import re

from .relevance import canonicalize_role, normalize_location_scope


_QUESTION_FIELD_PATTERNS = {
    "location_scope": re.compile(
        r"\b(city|metro|region|state|location|geograph|where|all of|whole of|statewide|particular area)\b",
        re.IGNORECASE,
    ),
    "seniority": re.compile(r"\b(seniority|experience level|years of experience|junior|senior)\b", re.IGNORECASE),
    "work_mode": re.compile(r"\b(work mode|remote|hybrid|on[ -]?site|onsite)\b", re.IGNORECASE),
    "role_specialization": re.compile(
        r"\b(discipline|speciali[sz]ation|speciali[sz]e|kind of (engineer|developer|analyst|manager)|"
        r"type of (engineer|developer|analyst|manager)|engineering field|which role|what role)\b",
        re.IGNORECASE,
    ),
}


def clarification_question_field(question: str) -> str | None:
    """Map a clarification question to the single state field it is asking to resolve."""
    text = str(question or "").strip()
    if not text:
        return None
    # Geography is checked first because a question may mention both the role and its location.
    for field in ("location_scope", "seniority", "work_mode", "role_specialization"):
        if _QUESTION_FIELD_PATTERNS[field].search(text):
            return field
    return None


def merge_clarification_questions(
    primary_questions: list[str],
    supplemental_questions: list[str] | None = None,
    *,
    already_resolved_fields: set[str] | None = None,
    limit: int = 3,
) -> list[str]:
    """Keep one question per unresolved field, prioritizing deterministic questions.

    The deterministic intake questions are placed first. LLM questions may add a new
    topic, but a second wording of the same role/location question is discarded.
    """
    resolved = set(already_resolved_fields or set())
    seen_fields: set[str] = set()
    seen_text: set[str] = set()
    kept: list[str] = []
    for candidate in list(primary_questions or []) + list(supplemental_questions or []):
        question = " ".join(str(candidate or "").split()).strip()
        if not question:
            continue
        normalized = re.sub(r"[^a-z0-9]+", " ", question.casefold()).strip()
        field = clarification_question_field(question)
        if field and (field in resolved or field in seen_fields):
            continue
        if normalized in seen_text:
            continue
        if field:
            seen_fields.add(field)
        seen_text.add(normalized)
        kept.append(question)
        if len(kept) >= max(1, limit):
            break
    return kept



def country_from_location(location: str, default_country: str = "in") -> str:
    text = str(location or "").lower()
    if any(term in text for term in ("texas", "california", "new york", "usa", "united states", "austin", "seattle", "san francisco")):
        return "us"
    if any(term in text for term in ("india", "bengaluru", "bangalore", "hyderabad", "mumbai", "delhi", "pune", "chennai")):
        return "in"
    if "london" in text or "united kingdom" in text or " uk" in text:
        return "gb"
    if "sydney" in text or "australia" in text:
        return "au"
    if "toronto" in text or "canada" in text:
        return "ca"
    return str(default_country or "in").lower()


def resolve_clarification_fields(
    *,
    original_role: str,
    original_location: str,
    original_country_code: str,
    answers: dict[str, Any],
    model_role: str | None = None,
    model_location: str | None = None,
    model_country_code: str | None = None,
) -> dict[str, str]:
    """Resolve user clarification, ensuring explicit non-empty answers always win."""
    if "role_specialization" in answers:
        role_answer = str(answers.get("role_specialization") or "").strip()
        role = canonicalize_role(role_answer) if role_answer else original_role
    else:
        role = canonicalize_role(model_role) if model_role else original_role

    if "location_scope" in answers:
        location_answer = str(answers.get("location_scope") or "").strip()
        location = normalize_location_scope(location_answer) if location_answer else original_location
    else:
        location = normalize_location_scope(model_location) if model_location else original_location

    if "location_scope" in answers and str(answers.get("location_scope") or "").strip():
        country_code = country_from_location(location, original_country_code)
    elif model_country_code:
        country_code = str(model_country_code).lower()
    else:
        country_code = str(original_country_code or "in").lower()

    result = {"role": role, "location": location, "country_code": country_code}
    for key in ("seniority", "work_mode"):
        if key in answers:
            value = str(answers.get(key) or "").strip()
            if value:
                result[key] = value
        elif key == "seniority" and model_role:
            # Seniority is handled separately by the graph; no inferred default here.
            pass
    return result
