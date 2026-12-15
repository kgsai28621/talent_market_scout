"""Deterministic core/adjacent/non-match occupation classification.

Classification is based on job-title evidence. Core matches drive the primary market
statistics, adjacent occupations are reported separately, and non-matches are excluded.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

RelevanceClass = Literal["core", "adjacent", "non_match"]


@dataclass(frozen=True)
class RoleProfile:
    canonical_name: str
    search_variants: tuple[str, ...]
    core_patterns: tuple[str, ...]
    adjacent_patterns: tuple[str, ...] = ()
    adjacent_override_patterns: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()


PROFILES: tuple[RoleProfile, ...] = (
    RoleProfile(
        canonical_name="Software Engineer",
        search_variants=(
            "Software Engineer",
            "Software Developer",
            "Software Development Engineer",
            "Backend Software Engineer",
            "Frontend Software Engineer",
            "Full Stack Software Engineer",
        ),
        core_patterns=(
            r"\bsoftware engineer\b",
            r"\bsoftware engineering\b",
            r"\bsoftware developer\b",
            r"\bsoftware development engineer\b",
            r"\bapplication software engineer\b",
            r"\bsoftware programmer\b",
            r"\b(?:java|python|c\+\+|c#) programmer\b",
        ),
        adjacent_patterns=(
            r"\bback[- ]end (?:software )?(?:engineer|developer)\b",
            r"\bbackend (?:software )?(?:engineer|developer)\b",
            r"\bfront[- ]end (?:software )?(?:engineer|developer)\b",
            r"\bfrontend (?:software )?(?:engineer|developer)\b",
            r"\bfull[- ]stack (?:software )?(?:engineer|developer)\b",
            r"\bfull stack (?:software )?(?:engineer|developer)\b",
            r"\bweb developer\b",
            r"\bapplication developer\b",
            r"\bpython backend engineer\b",
            r"\bjava full stack developer\b",
        ),
        adjacent_override_patterns=(
            r"\bsdet\b",
            r"\bsoftware engineering technical leader\b",
            r"\bsoftware (?:engineering )?(?:test|testing) engineer\b",
            # Slash-separated titles that explicitly combine two distinct occupations.
            r"\bsoftware engineer\b[^/]{0,40}/\s*(?:junior\s+)?data scientist\b",
            r"\bdata warehouse developer\b\s*/\s*(?:junior\s+)?software engineer\b",
        ),
        exclude_patterns=(
            r"\b(manager|director|head|vp|vice president|recruiter|trainer|interpreter)\b",
            r"\bhardware engineer\b",
        ),
    ),
    RoleProfile(
        canonical_name="Data Analyst",
        search_variants=(
            "Data Analyst",
            "Business Intelligence Analyst",
            "BI Analyst",
            "Reporting Analyst",
            "Analytics Analyst",
        ),
        core_patterns=(
            r"\bdata analyst\b",
            r"\bdata analytics analyst\b",
        ),
        adjacent_patterns=(
            r"\bbusiness intelligence analyst\b",
            r"\bbi analyst\b",
            r"\breporting analyst\b",
            r"\banalytics analyst\b",
            r"\binsights analyst\b",
            r"\bdecision support analyst\b",
            r"\bdata reporting analyst\b",
            r"\bdata and reporting analyst\b",
            r"\bdata & reporting analyst\b",
        ),
        adjacent_override_patterns=(
            r"\bmaster data analyst\b",
            r"\bservice master data analyst\b",
            r"\b(accounting|accounts payable|finance|financial|trade|transaction|regulatory)\b.*\breporting analyst\b",
            r"\b(reporting analyst)\b.*\b(accounting|accounts payable|finance|financial|trade|transaction|regulatory)\b",
        ),
        exclude_patterns=(
            r"\bdata scientist\b",
            r"\bdata engineer\b",
            r"\banalytics engineer\b",
            r"\bdata architect\b",
            r"\bdata platform engineer\b",
        ),
    ),
    RoleProfile(
        canonical_name="Civil Engineer",
        search_variants=("Civil Engineer", "Structural Engineer", "Site Engineer"),
        core_patterns=(
            r"\bcivil engineer\b",
            r"\bstructural engineer\b",
            r"\bsite engineer\b",
            r"\bgeotechnical engineer\b",
        ),
        adjacent_patterns=(r"\bconstruction project engineer\b", r"\binfrastructure engineer\b"),
        exclude_patterns=(r"\bsoftware\b", r"\bhardware\b"),
    ),
    RoleProfile(
        canonical_name="Mechanical Engineer",
        search_variants=("Mechanical Engineer", "Mechanical Design Engineer", "Manufacturing Engineer"),
        core_patterns=(
            r"\bmechanical engineer\b",
            r"\bmechanical design engineer\b",
            r"\bmanufacturing engineer\b",
            r"\bproduct design engineer\b",
            r"\bthermal engineer\b",
        ),
        adjacent_patterns=(r"\bprocess engineer\b", r"\bproduction engineer\b"),
        exclude_patterns=(r"\bsoftware\b", r"\bhardware\b"),
    ),
    RoleProfile(
        canonical_name="Electrical Engineer",
        search_variants=("Electrical Engineer", "Electronics Engineer", "Power Systems Engineer"),
        core_patterns=(
            r"\belectrical engineer\b",
            r"\belectronics engineer\b",
            r"\bpower systems engineer\b",
            r"\bcontrols engineer\b",
            r"\binstrumentation engineer\b",
        ),
        adjacent_patterns=(r"\bembedded systems engineer\b",),
        exclude_patterns=(r"\bsoftware\b",),
    ),
)

SPECIALIZATION_ALIASES = {
    "software": "Software Engineer",
    "software engineering": "Software Engineer",
    "software engineer": "Software Engineer",
    "software developer": "Software Engineer",
    "civil": "Civil Engineer",
    "civil engineering": "Civil Engineer",
    "civil engineer": "Civil Engineer",
    "mechanical": "Mechanical Engineer",
    "mechanical engineering": "Mechanical Engineer",
    "mechanical engineer": "Mechanical Engineer",
    "electrical": "Electrical Engineer",
    "electrical engineering": "Electrical Engineer",
    "electrical engineer": "Electrical Engineer",
    "data analyst": "Data Analyst",
    "analytics": "Data Analyst",
}

_GENERIC_ROLE_WORDS = {
    "engineer", "developer", "analyst", "manager", "designer", "consultant",
    "specialist", "technician", "executive", "associate", "scientist",
}
_STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "for", "in", "on", "to", "with",
    "senior", "sr", "junior", "jr", "lead", "staff", "principal", "entry", "level",
}


def _norm(value: str) -> str:
    value = value.lower().replace("&", " and ")
    value = value.replace("–", "-").replace("—", "-")
    value = re.sub(r"[^a-z0-9+#.\-/ ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def canonicalize_role(value: str) -> str:
    clean = str(value or "").strip()
    return SPECIALIZATION_ALIASES.get(_norm(clean), clean)


def normalize_location_scope(value: str) -> str:
    clean = re.sub(r"\s+", " ", str(value or "")).strip()
    normal = _norm(clean)
    texas_aliases = {"texas", "all texas", "all of texas", "entire texas", "statewide texas", "texas statewide"}
    if normal in texas_aliases:
        return "Texas, USA"
    if normal in {"all of the united states", "all usa", "all of usa", "united states nationwide"}:
        return "United States"
    return clean


def _strip_seniority_prefix(role: str) -> str:
    return re.sub(r"^(senior|sr\.?|junior|jr\.?|lead|staff|principal|entry[- ]level)\s+", "", role, flags=re.IGNORECASE).strip()


def get_role_profile(role: str) -> RoleProfile | None:
    normalized = _norm(_strip_seniority_prefix(canonicalize_role(role)))
    for profile in PROFILES:
        if normalized == _norm(profile.canonical_name):
            return profile
    return None


def search_variants_for_role(role: str, proposed: list[str] | None = None) -> list[str]:
    profile = get_role_profile(role)
    if profile:
        requested = canonicalize_role(role).strip()
        variants = [requested, *profile.search_variants] if _norm(requested) != _norm(profile.canonical_name) else list(profile.search_variants)
        return list(dict.fromkeys(variants))[:5]

    base = canonicalize_role(role).strip()
    variants: list[str] = [base] if base else []
    target_tokens = [x for x in re.findall(r"[a-z0-9+#.]+", _norm(base)) if x not in _STOPWORDS]
    for item in proposed or []:
        candidate = str(item).strip()
        if candidate and target_tokens and all(token in _norm(candidate) for token in target_tokens):
            variants.append(candidate)
    return list(dict.fromkeys(variants))[:5]


def classify_posting_title(title: str, role: str) -> tuple[RelevanceClass, str]:
    """Return explicit occupation class and rule explaining the classification."""
    title_norm = _norm(title)
    if not title_norm:
        return "non_match", "missing job title"

    profile = get_role_profile(role)
    if profile:
        for pattern in profile.exclude_patterns:
            if re.search(pattern, title_norm, flags=re.IGNORECASE):
                return "non_match", f"excluded by title rule: {pattern}"
        for pattern in profile.adjacent_override_patterns:
            if re.search(pattern, title_norm, flags=re.IGNORECASE):
                return "adjacent", f"adjacent occupation rule: {pattern}"
        for pattern in profile.core_patterns:
            if re.search(pattern, title_norm, flags=re.IGNORECASE):
                return "core", f"matched core {profile.canonical_name} title rule: {pattern}"
        for pattern in profile.adjacent_patterns:
            if re.search(pattern, title_norm, flags=re.IGNORECASE):
                return "adjacent", f"matched adjacent {profile.canonical_name} occupation rule: {pattern}"
        return "non_match", f"title does not match core or adjacent {profile.canonical_name} occupation rules"

    requested = _norm(canonicalize_role(role))
    tokens = [token for token in re.findall(r"[a-z0-9+#.]+", requested) if token not in _STOPWORDS]
    if not tokens:
        return "non_match", "no substantive role terms available"
    if len(tokens) == 1 and tokens[0] in _GENERIC_ROLE_WORDS:
        if re.search(rf"\b{re.escape(tokens[0])}\b", title_norm):
            return "core", "matched generic role term; specialization remains broad"
        return "non_match", "title does not contain the requested generic role term"
    if all(re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", title_norm) for token in tokens):
        return "core", "matched all substantive requested role terms in title"
    phrase = r"\s+".join(re.escape(token) for token in tokens)
    if re.search(phrase, title_norm):
        return "core", "matched requested role phrase"
    return "non_match", "title does not match requested role terms"


def match_posting_title(title: str, role: str) -> tuple[bool, str]:
    """Backward-compatible boolean matcher; core and adjacent both count as relevant."""
    classification, reason = classify_posting_title(title, role)
    return classification != "non_match", reason


def classify_and_filter_postings(
    postings: list[dict[str, Any]], role: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split advertisements into core, adjacent and non-match collections."""
    core: list[dict[str, Any]] = []
    adjacent: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for posting in postings:
        title = str(posting.get("title") or "")
        classification, reason = classify_posting_title(title, role)
        annotated = {**posting, "relevance_class": classification, "relevance_reason": reason}
        if classification == "core":
            core.append(annotated)
        elif classification == "adjacent":
            adjacent.append(annotated)
        else:
            rejected.append({
                **annotated,
                "posting_id": str(posting.get("posting_id") or ""),
                "company": str(posting.get("company") or "Not disclosed"),
                "location": str(posting.get("location") or "Not specified"),
                "reason": reason,
            })
    return core, adjacent, rejected


def filter_role_relevant_postings(
    postings: list[dict[str, Any]], role: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Backward-compatible wrapper: return all relevant classes and true non-matches."""
    core, adjacent, rejected = classify_and_filter_postings(postings, role)
    return core + adjacent, rejected


def summarize_adjacent_titles(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize separately reported adjacent occupation titles."""
    counts = Counter(str(item.get("title") or "Unknown") for item in postings)
    return [{"title": title, "posting_count": count} for title, count in counts.most_common(10)]
