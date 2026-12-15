"""LangGraph workflow for the Joveo Talent Market Scout assessment."""

from __future__ import annotations

import json
import operator
import re
import uuid
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Send, interrupt
from langchain_ollama import ChatOllama

from .analytics import compute_market_metrics, deduplicate_postings
from .relevance import (
    canonicalize_role, classify_and_filter_postings, normalize_location_scope, search_variants_for_role,
)
from .request_resolution import (
    clarification_question_field,
    merge_clarification_questions,
    resolve_clarification_fields,
)
from .reporting import build_market_brief, render_markdown
from .config import Settings
from .jobs_api import AdzunaClient, JobAPIError, COUNTRY_CURRENCY
from .prompts import (
    BATCH_ANALYSIS_PROMPT,
    FETCH_TOOL_PROMPT,
    INTAKE_PROMPT,
    PLAN_PROMPT,
)
from .schemas import (
    BatchAnalysis,
    ClarificationResolution,
    IntakeAssessment,
    SearchPlan,
)


class ScoutState(TypedDict, total=False):
    """Typed graph state. Each field is described in README/docs/architecture.md."""

    role: str
    location: str
    seniority: str
    work_mode: str
    country_code: str
    currency: str
    requested_currency: str
    request_details: str
    intake_assessment: dict[str, Any]
    clarification_questions: list[str]
    clarification_answers: dict[str, str]
    assumptions: list[str]
    search_plan: dict[str, Any]
    search_attempts: int
    tool_calls_in_attempt: int
    postings: list[dict[str, Any]]
    raw_postings: list[dict[str, Any]]
    adjacent_postings: list[dict[str, Any]]
    rejected_postings: list[dict[str, Any]]
    relevance_diagnostics: dict[str, Any]
    search_queries: list[str]
    search_warnings: list[str]
    messages: Annotated[list[AnyMessage], add_messages]
    batch_analyses: Annotated[list[dict[str, Any]], operator.add]
    metrics: dict[str, Any]
    brief: dict[str, Any]
    brief_markdown: str
    questions_asked: list[str]
    enough_postings: bool


class BatchWorkerState(TypedDict, total=False):
    batch: list[dict[str, Any]]
    batch_index: int
    role: str
    location: str
    currency: str
    batch_analyses: Annotated[list[dict[str, Any]], operator.add]


def _make_model(settings: Settings) -> ChatOllama:
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.ollama_temperature,
        reasoning=False,
        num_ctx=settings.ollama_num_ctx,
        keep_alive="10m",
    )


def _invoke_structured(model: ChatOllama, schema: type, prompt: str, payload: str):
    """Call Ollama structured output, with function-calling as a compatibility fallback."""
    try:
        structured = model.with_structured_output(schema, method="json_schema")
        return structured.invoke([SystemMessage(content=prompt), HumanMessage(content=payload)])
    except Exception:
        structured = model.with_structured_output(schema, method="function_calling")
        return structured.invoke([SystemMessage(content=prompt), HumanMessage(content=payload)])


def _safe_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _is_generic_role(role: str) -> bool:
    value = role.strip().lower()
    generic = {
        "engineer", "developer", "analyst", "manager", "designer", "consultant",
        "specialist", "technician", "executive", "associate", "scientist",
    }
    words = re.findall(r"[a-z]+", value)
    return len(words) == 1 and value in generic


def _heuristic_intake(role: str, location: str) -> IntakeAssessment:
    questions: list[str] = []
    if not role.strip():
        questions.append("What job role or job title should I research?")
    elif _is_generic_role(role):
        questions.append(
            f"Which discipline do you mean by '{role}' (for example, software, civil, mechanical, or electrical)?"
        )
    if not location.strip():
        questions.append("Which city/region and country should I search?")
    elif location.strip().lower() in {"texas", "california", "new york", "london", "india", "usa", "united states"}:
        questions.append(
            f"Should I search all of {location}, or a particular city/metro area within it?"
        )
    return IntakeAssessment(
        is_clear=not questions,
        questions=questions[:3],
        rationale="Deterministic validation checks for missing or overly generic role/location fields.",
    )


def _country_from_location(location: str, default_country: str) -> str:
    text = location.lower()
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
    return default_country


def _fallback_plan(state: ScoutState, settings: Settings) -> SearchPlan:
    role = canonicalize_role(str(state.get("role", "")).strip())
    seniority = str(state.get("seniority", "")).strip()
    work_mode = str(state.get("work_mode", "")).strip()
    country = str(state.get("country_code") or _country_from_location(state.get("location", ""), settings.adzuna_country)).lower()
    variants = search_variants_for_role(role)
    if seniority:
        variants = [f"{seniority} {variant}" for variant in variants]
    if work_mode and work_mode.lower() not in {"any", "on-site", "onsite"}:
        variants = [f"{variant} {work_mode}" for variant in variants]
    variants = list(dict.fromkeys(item.strip() for item in variants if item.strip()))[:5]
    return SearchPlan(
        title_variants=variants or [role or "job"],
        location=str(state.get("location", "")).strip(),
        country_code=country,
        date_range_days=settings.adzuna_max_days_old,
        results_per_page=settings.adzuna_results_per_page,
        desired_postings=max(settings.min_postings_target, 50),
        rationale="Deterministic, occupation-constrained fallback search plan.",
    )


def _apply_resolution(state: ScoutState, resolution: ClarificationResolution, raw_answers: Any) -> dict[str, Any]:
    """Apply explicit user answers before any LLM interpretation of those answers."""
    answers = raw_answers if isinstance(raw_answers, dict) else {"response": str(raw_answers)}
    resolved = resolve_clarification_fields(
        original_role=str(state.get("role", "")).strip(),
        original_location=str(state.get("location", "")).strip(),
        original_country_code=str(state.get("country_code") or "in"),
        answers=answers,
        model_role=resolution.role,
        model_location=resolution.location,
        model_country_code=resolution.country_code,
    )
    updates: dict[str, Any] = {
        "role": resolved["role"],
        "location": resolved["location"],
        "country_code": resolved["country_code"],
        "clarification_answers": {str(k): str(v) for k, v in answers.items()},
    }
    for key in ("seniority", "work_mode"):
        if key in resolved:
            updates[key] = resolved[key]
        elif getattr(resolution, key, None) and key not in answers:
            updates[key] = str(getattr(resolution, key)).strip()

    current_assumptions = list(state.get("assumptions", []))
    current_assumptions.extend(resolution.assumptions)
    current_assumptions.append("Explicit clarification answers take precedence over model-resolved values.")
    if not any(str(value).strip() for value in answers.values()):
        current_assumptions.append("Clarification was left unanswered; original role/location were retained.")
    if _is_generic_role(str(updates.get("role", state.get("role", "")))):
        current_assumptions.append("Role remains broad after clarification; results may include multiple specializations.")
    updates["assumptions"] = list(dict.fromkeys(current_assumptions))
    return updates






def build_graph(settings: Settings | None = None):
    """Build and compile the explicit LangGraph StateGraph with an in-memory checkpointer."""
    settings = settings or Settings.from_env()
    model = _make_model(settings)
    jobs_client = AdzunaClient(settings)

    @tool(response_format="content_and_artifact")
    def search_jobs(
        query: str,
        location: str,
        country_code: str,
        page: int = 1,
        results_per_page: int = 25,
        max_days_old: int = 30,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search the configured jobs API for a job-title keyword and geography.

        Returns a concise text summary to the LLM and the full normalized postings as
        a tool artifact for the graph. Artifacts are not copied into the model context.
        """
        try:
            result = jobs_client.search_jobs(
                query=query,
                location=location,
                country_code=country_code,
                page=page,
                results_per_page=results_per_page,
                max_days_old=max_days_old,
            )
            summary = {
                "query": query,
                "location": location,
                "country_code": country_code,
                "retrieved_in_this_call": len(result["postings"]),
                "source": result["source"],
                "is_synthetic": result["is_synthetic"],
                "note": "Full posting records are attached as a graph artifact, not included in this text summary.",
            }
            return _safe_json(summary), result["postings"]
        except JobAPIError as exc:
            return _safe_json({"query": query, "error": str(exc)}), []

    tool_node = ToolNode([search_jobs], handle_tool_errors=True)
    tool_bound_model = model.bind_tools([search_jobs])

    def assess_intake(state: ScoutState) -> dict[str, Any]:
        role = str(state.get("role", "")).strip()
        location = str(state.get("location", "")).strip()
        heuristic = _heuristic_intake(role, location)
        assessment = heuristic
        try:
            payload = {
                "role": role,
                "location": location,
                "seniority": state.get("seniority", ""),
                "work_mode": state.get("work_mode", ""),
                "details": state.get("request_details", ""),
                "deterministic_flags": heuristic.model_dump(),
            }
            llm_assessment = _invoke_structured(model, IntakeAssessment, INTAKE_PROMPT, _safe_json(payload))
            # The LLM may add clarifying questions but must not suppress obvious deterministic gaps.
            already_resolved: set[str] = set()
            if role and not _is_generic_role(role):
                already_resolved.add("role_specialization")
            if state.get("seniority"):
                already_resolved.add("seniority")
            if state.get("work_mode"):
                already_resolved.add("work_mode")
            if not any(clarification_question_field(q) == "location_scope" for q in heuristic.questions):
                already_resolved.add("location_scope")
            questions = merge_clarification_questions(
                heuristic.questions,
                llm_assessment.questions,
                already_resolved_fields=already_resolved,
                limit=3,
            )
            assessment = IntakeAssessment(
                is_clear=not questions,
                questions=questions,
                rationale=llm_assessment.rationale or heuristic.rationale,
            )
        except Exception:
            pass
        return {
            "intake_assessment": assessment.model_dump(),
            "clarification_questions": assessment.questions,
            "questions_asked": assessment.questions,
            "country_code": state.get("country_code") or _country_from_location(location, settings.adzuna_country),
            "assumptions": list(state.get("assumptions", [])),
        }

    def route_after_intake(state: ScoutState) -> str:
        assessment = state.get("intake_assessment", {})
        if not assessment.get("is_clear", False):
            return "clarify"
        return "plan_search"

    def clarify_request(state: ScoutState) -> dict[str, Any]:
        questions = state.get("clarification_questions", [])[:3]
        prompt_payload = {
            "type": "clarification",
            "message": "Please answer the following so I can target the job search accurately.",
            "questions": questions,
            "answer_format": {
                "role_specialization": "e.g. Software Engineer, Civil Engineer, Data Analyst",
                "location_scope": "e.g. Austin, Texas, USA or statewide Texas, USA",
                "seniority": "optional",
                "work_mode": "optional: remote, hybrid, on-site, or any",
            },
        }
        raw_answers = interrupt(prompt_payload)
        try:
            resolution = _invoke_structured(
                model,
                ClarificationResolution,
                "Resolve the user's clarification answers into role/location fields. "
                "Do not invent missing details. Keep unresolved original values.",
                _safe_json({
                    "original": {
                        "role": state.get("role"),
                        "location": state.get("location"),
                        "country_code": state.get("country_code"),
                    },
                    "questions": questions,
                    "answers": raw_answers,
                }),
            )
        except Exception:
            answers_map = raw_answers if isinstance(raw_answers, dict) else {"response": str(raw_answers)}
            role_answer = " ".join(str(v) for k, v in answers_map.items() if "role" in str(k).lower() or "special" in str(k).lower())
            location_answer = " ".join(str(v) for k, v in answers_map.items() if "location" in str(k).lower() or "scope" in str(k).lower())
            fallback_role = role_answer or str(state.get("role", ""))
            fallback_location = location_answer or str(state.get("location", ""))
            if _is_generic_role(fallback_role) and "software" in _safe_json(raw_answers).lower():
                fallback_role = "Software Engineer"
            if fallback_location.lower().strip() == "texas":
                fallback_location = "Texas, USA"
            resolution = ClarificationResolution(
                role=fallback_role,
                location=fallback_location,
                country_code=_country_from_location(fallback_location, settings.adzuna_country),
                assumptions=["Clarification resolution used deterministic fallback parsing."],
            )
        return _apply_resolution(state, resolution, raw_answers)

    def plan_search(state: ScoutState) -> dict[str, Any]:
        fallback = _fallback_plan(state, settings)
        plan = fallback
        try:
            payload = {
                "role": state.get("role"),
                "location": state.get("location"),
                "seniority": state.get("seniority", ""),
                "work_mode": state.get("work_mode", ""),
                "request_details": state.get("request_details", ""),
                "requested_currency": state.get("requested_currency", ""),
                "default_country_code": state.get("country_code") or settings.adzuna_country,
                "limits": {
                    "date_range_days": settings.adzuna_max_days_old,
                    "results_per_page": settings.adzuna_results_per_page,
                    "desired_postings": 50,
                },
            }
            plan = _invoke_structured(model, SearchPlan, PLAN_PROMPT, _safe_json(payload))
            # Re-apply safe limits and user-selected geography; never let a model silently change them.
            approved_variants = search_variants_for_role(str(state.get("role", "")), plan.title_variants)
            plan = plan.model_copy(update={
                "title_variants": approved_variants,
                "location": str(state.get("location", "")).strip(),
                "country_code": str(state.get("country_code") or plan.country_code).lower(),
                "results_per_page": settings.adzuna_results_per_page,
                "date_range_days": settings.adzuna_max_days_old,
            })
        except Exception:
            plan = fallback
        return {
            "search_plan": plan.model_dump(),
            "tool_calls_in_attempt": 0,
            "search_attempts": int(state.get("search_attempts", 0)),
            "postings": list(state.get("postings", [])),
            "search_queries": list(state.get("search_queries", [])),
            "search_warnings": list(state.get("search_warnings", [])),
        }

    def approve_search_plan(state: ScoutState) -> dict[str, Any]:
        if not settings.enable_plan_approval:
            return {"assumptions": list(state.get("assumptions", []))}
        decision = interrupt({
            "type": "plan_approval",
            "message": "Review the proposed search plan before I call the jobs API.",
            "plan": state.get("search_plan", {}),
            "answer_format": {"approved": True, "edits": {"location": "optional location override", "title_variants": ["optional", "title", "variants"]}},
        })
        plan = dict(state.get("search_plan", {}))
        assumptions = list(state.get("assumptions", []))
        if isinstance(decision, dict):
            if decision.get("approved") is False:
                assumptions.append("User rejected or edited the proposed plan; edits were applied where supplied.")
            edits = decision.get("edits") or {}
            if isinstance(edits, dict):
                for key in ("location", "title_variants", "date_range_days"):
                    if key in edits and edits[key]:
                        plan[key] = edits[key]
                if edits.get("location"):
                    plan["location"] = normalize_location_scope(str(edits["location"]))
                    plan["country_code"] = _country_from_location(
                        plan["location"], str(plan.get("country_code") or settings.adzuna_country)
                    )
        return {"search_plan": plan, "assumptions": assumptions}

    def fetch_agent(state: ScoutState) -> dict[str, Any]:
        plan = state.get("search_plan", {})
        used = int(state.get("tool_calls_in_attempt", 0))
        remaining = max(0, settings.max_tool_calls_per_attempt - used)
        if remaining == 0:
            return {"messages": [AIMessage(content="Search tool-call budget exhausted for this attempt.")]}
        completed = state.get("search_queries", [])
        prompt = (
            f"Request: {state.get('role')} in {state.get('location')}.\n"
            f"Seniority: {state.get('seniority', '') or 'not specified'}. Work mode: {state.get('work_mode', '') or 'any'}.\n"
            f"Additional context: {state.get('request_details', '')}.\n"
            f"Search plan: {_safe_json(plan)}\n"
            f"Already searched: {_safe_json(completed)}\n"
            f"Unique postings collected: {len(state.get('postings', []))}.\n"
            f"Target: {plan.get('desired_postings', 50)}; minimum useful sample: {settings.min_postings_target}.\n"
            f"Remaining tool calls in this attempt: {remaining}.\n"
            "Choose one untried title variant and call search_jobs once. Use the plan's location and country_code. "
            "Use results_per_page from the plan. If no useful untried title variant remains, do not call a tool."
        )
        history = list(state.get("messages", []))[-8:]
        try:
            response = tool_bound_model.invoke(
                [SystemMessage(content=FETCH_TOOL_PROMPT), *history, HumanMessage(content=prompt)]
            )
            calls = getattr(response, "tool_calls", []) or []
            return {
                "messages": [response],
                "tool_calls_in_attempt": used + len(calls),
            }
        except Exception as exc:
            return {
                "messages": [AIMessage(content=f"Tool-calling error: {type(exc).__name__}: {exc}")],
                "search_warnings": list(state.get("search_warnings", [])) + [
                    f"Model tool-calling failed; deterministic API fallback will be attempted ({type(exc).__name__})."
                ],
            }

    def route_after_fetch_agent(state: ScoutState) -> str:
        messages = state.get("messages", [])
        if messages and isinstance(messages[-1], AIMessage) and getattr(messages[-1], "tool_calls", None):
            return "tools"
        if not state.get("postings") and not state.get("search_queries"):
            return "fallback_fetch"
        return "sufficiency"

    def deterministic_fetch_fallback(state: ScoutState) -> dict[str, Any]:
        plan = state.get("search_plan", {})
        variants = plan.get("title_variants", []) or [state.get("role", "")]
        query = next((item for item in variants if item not in state.get("search_queries", [])), variants[0])
        try:
            result = jobs_client.search_jobs(
                query=query,
                location=str(plan.get("location", state.get("location", ""))),
                country_code=str(plan.get("country_code", state.get("country_code", settings.adzuna_country))),
                page=1,
                results_per_page=int(plan.get("results_per_page", settings.adzuna_results_per_page)),
                max_days_old=int(plan.get("date_range_days", settings.adzuna_max_days_old)),
            )
            raw_postings = deduplicate_postings(list(state.get("raw_postings", [])) + result["postings"])
            core, adjacent, rejected = classify_and_filter_postings(raw_postings, str(state.get("role", "")))
            return {
                "raw_postings": raw_postings,
                "postings": core,
                "adjacent_postings": adjacent,
                "rejected_postings": rejected,
                "relevance_diagnostics": {
                    "raw_unique_postings": len(raw_postings),
                    "core_match_postings": len(core),
                    "adjacent_match_postings": len(adjacent),
                    "non_match_postings": len(rejected),
                    "role_matched_postings": len(core),
                    "classified_relevant_postings": len(core) + len(adjacent),
                    "excluded_postings": len(rejected),
                },
                "search_queries": list(state.get("search_queries", [])) + [query],
                "search_warnings": list(state.get("search_warnings", [])) + [
                    "The LLM did not issue a search tool call; the graph used a deterministic fallback query."
                ],
            }
        except JobAPIError as exc:
            return {"search_warnings": list(state.get("search_warnings", [])) + [str(exc)]}

    def collect_tool_results(state: ScoutState) -> dict[str, Any]:
        raw_postings = list(state.get("raw_postings", []))
        queries = list(state.get("search_queries", []))
        warnings = list(state.get("search_warnings", []))
        for message in state.get("messages", []):
            if not isinstance(message, ToolMessage):
                continue
            artifact = getattr(message, "artifact", None)
            if isinstance(artifact, list):
                raw_postings.extend(item for item in artifact if isinstance(item, dict))
            try:
                content = message.content
                if isinstance(content, list):
                    content = "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content)
                summary = json.loads(str(content))
                query = str(summary.get("query", "")).strip()
                if query and query not in queries:
                    queries.append(query)
                if summary.get("error"):
                    warnings.append(str(summary["error"]))
            except (ValueError, TypeError, AttributeError):
                pass
        raw_unique = deduplicate_postings(raw_postings)
        core, adjacent, rejected = classify_and_filter_postings(raw_unique, str(state.get("role", "")))
        return {
            "raw_postings": raw_unique,
            "postings": core,
            "adjacent_postings": adjacent,
            "rejected_postings": rejected,
            "relevance_diagnostics": {
                "raw_unique_postings": len(raw_unique),
                "core_match_postings": len(core),
                "adjacent_match_postings": len(adjacent),
                "non_match_postings": len(rejected),
                "role_matched_postings": len(core),
                "classified_relevant_postings": len(core) + len(adjacent),
                "excluded_postings": len(rejected),
            },
            "search_queries": queries,
            "search_warnings": list(dict.fromkeys(warnings)),
        }


    def route_after_collect(state: ScoutState) -> str:
        plan = state.get("search_plan", {})
        target = int(plan.get("desired_postings", settings.min_postings_target))
        if len(state.get("postings", [])) >= target:
            return "sufficiency"
        if int(state.get("tool_calls_in_attempt", 0)) < settings.max_tool_calls_per_attempt:
            return "fetch_agent"
        return "sufficiency"

    def assess_sufficiency(state: ScoutState) -> dict[str, Any]:
        enough = len(state.get("postings", [])) >= settings.min_postings_target
        return {"enough_postings": enough}

    def route_after_sufficiency(state: ScoutState) -> str:
        if state.get("enough_postings") or int(state.get("search_attempts", 0)) >= settings.max_search_retries:
            return "prepare_analysis"
        return "broaden_search"

    def broaden_search(state: ScoutState) -> dict[str, Any]:
        attempt = int(state.get("search_attempts", 0)) + 1
        plan = dict(state.get("search_plan", {}))
        role = str(state.get("role", "")).strip()
        if attempt == 1:
            broad_variant = f"{role} jobs".strip()
        else:
            # Remove seniority qualifiers and broaden to the role family while preserving geography.
            broad_variant = re.sub(r"\b(intern|junior|senior|lead|staff|principal|entry.level)\b", "", role, flags=re.I)
            broad_variant = re.sub(r"\s+", " ", broad_variant).strip() or role
            if broad_variant in state.get("search_queries", []):
                broad_variant = f"{broad_variant} vacancies"
        if broad_variant in state.get("search_queries", []):
            broad_variant = f"{broad_variant} openings"
        existing = list(plan.get("title_variants", []))
        # Keep the canonical role query in the plan, then append only the new role-family
        # broadening term. Never replace a software/data role with a generic occupation.
        variants = list(dict.fromkeys([role] + existing[1:4] + [broad_variant]))[:5]
        plan["title_variants"] = variants
        plan["desired_postings"] = max(settings.min_postings_target, int(plan.get("desired_postings", 50)) // 2)
        warnings = list(state.get("search_warnings", []))
        warnings.append(
            f"Search broadened (retry {attempt}/{settings.max_search_retries}) because only "
            f"{len(state.get('postings', []))} unique postings were retrieved. Geography was preserved."
        )
        return {
            "search_plan": plan,
            "search_attempts": attempt,
            "tool_calls_in_attempt": 0,
            "search_warnings": warnings,
        }

    def prepare_analysis(state: ScoutState) -> dict[str, Any]:
        country = str(state.get("country_code") or settings.adzuna_country).lower()
        currency = COUNTRY_CURRENCY.get(country, "UNKNOWN")
        if state.get("postings"):
            detected = next((item.get("currency") for item in state["postings"] if item.get("currency")), None)
            currency = detected or currency
        warnings = list(state.get("search_warnings", []))
        requested = str(state.get("requested_currency", "")).upper().strip()
        if requested and requested != currency:
            warnings.append(
                f"Requested currency {requested} differs from the provider's local currency {currency}; "
                "no FX conversion is performed, so the report remains in provider currency."
            )
        return {"currency": currency, "batch_analyses": [], "search_warnings": warnings}

    def dispatch_analysis(state: ScoutState):
        postings = deduplicate_postings(state.get("postings", []))
        size = settings.analysis_batch_size
        batches = [postings[i : i + size] for i in range(0, len(postings), size)] or [[]]
        return [
            Send(
                "analyze_batch",
                {
                    "batch": batch,
                    "batch_index": index,
                    "role": state.get("role", ""),
                    "location": state.get("location", ""),
                    "currency": state.get("currency", "UNKNOWN"),
                },
            )
            for index, batch in enumerate(batches)
        ]

    def analyze_batch(worker_state: BatchWorkerState) -> dict[str, Any]:
        batch = worker_state.get("batch", [])
        compact = [
            {
                "posting_id": item.get("posting_id"),
                "title": item.get("title"),
                "company": item.get("company"),
                "location": item.get("location"),
                "posted_at": item.get("posted_at"),
                "salary_min": item.get("salary_min"),
                "salary_max": item.get("salary_max"),
                "salary_is_predicted": item.get("salary_is_predicted"),
                "description": str(item.get("description", ""))[:450],
            }
            for item in batch
        ]
        fallback = BatchAnalysis(
            demand_observation=f"Batch contains {len(batch)} retrieved postings.",
            compensation_observation="Pay is summarized from structured salary fields; see deterministic aggregate statistics.",
            skill_themes=[],
            data_quality_warnings=["LLM batch analysis unavailable; deterministic metrics are still computed."],
            caveats=[],
        )
        analysis = fallback
        if batch:
            try:
                analysis = _invoke_structured(
                    model,
                    BatchAnalysis,
                    BATCH_ANALYSIS_PROMPT,
                    _safe_json({
                        "role": worker_state.get("role"),
                        "location": worker_state.get("location"),
                        "currency": worker_state.get("currency"),
                        "postings": compact,
                    }),
                )
            except Exception as exc:
                analysis = fallback.model_copy(update={
                    "data_quality_warnings": [
                        f"Batch {worker_state.get('batch_index', 0)} LLM analysis failed ({type(exc).__name__}); deterministic fallback retained."
                    ]
                })
        item = analysis.model_dump()
        item["batch_index"] = int(worker_state.get("batch_index", 0))
        item["posting_count"] = len(batch)
        return {"batch_analyses": [item]}

    def merge_analysis(state: ScoutState) -> dict[str, Any]:
        country = str(state.get("country_code") or settings.adzuna_country).lower()
        currency = str(state.get("currency") or COUNTRY_CURRENCY.get(country, "UNKNOWN"))
        metrics = compute_market_metrics(
            state.get("postings", []),
            currency=currency,
            salary_period=settings.adzuna_default_salary_period,
        )
        brief = build_market_brief(
            state=state,
            settings=settings,
            metrics=metrics,
            batch_analyses=sorted(state.get("batch_analyses", []), key=lambda item: item.get("batch_index", 0)),
        )
        return {"metrics": metrics, "brief": brief.model_dump(), "brief_markdown": render_markdown(brief)}

    builder = StateGraph(ScoutState)
    builder.add_node("assess_intake", assess_intake)
    builder.add_node("clarify_request", clarify_request)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_search_plan", approve_search_plan)
    builder.add_node("fetch_agent", fetch_agent)
    builder.add_node("search_tools", tool_node)
    builder.add_node("collect_tool_results", collect_tool_results)
    builder.add_node("fallback_fetch", deterministic_fetch_fallback)
    builder.add_node("assess_sufficiency", assess_sufficiency)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("prepare_analysis", prepare_analysis)
    builder.add_node("analyze_batch", analyze_batch)
    builder.add_node("merge_analysis", merge_analysis)

    builder.add_edge(START, "assess_intake")
    builder.add_conditional_edges("assess_intake", route_after_intake, {
        "clarify": "clarify_request",
        "plan_search": "plan_search",
    })
    builder.add_edge("clarify_request", "plan_search")
    builder.add_edge("plan_search", "approve_search_plan")
    builder.add_edge("approve_search_plan", "fetch_agent")
    builder.add_conditional_edges("fetch_agent", route_after_fetch_agent, {
        "tools": "search_tools",
        "fallback_fetch": "fallback_fetch",
        "sufficiency": "assess_sufficiency",
    })
    builder.add_edge("search_tools", "collect_tool_results")
    builder.add_conditional_edges("collect_tool_results", route_after_collect, {
        "fetch_agent": "fetch_agent",
        "sufficiency": "assess_sufficiency",
    })
    builder.add_edge("fallback_fetch", "assess_sufficiency")
    builder.add_conditional_edges("assess_sufficiency", route_after_sufficiency, {
        "broaden_search": "broaden_search",
        "prepare_analysis": "prepare_analysis",
    })
    builder.add_edge("broaden_search", "fetch_agent")
    builder.add_conditional_edges("prepare_analysis", dispatch_analysis, ["analyze_batch"])
    builder.add_edge("analyze_batch", "merge_analysis")
    builder.add_edge("merge_analysis", END)

    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    # Expose a safe close handle for CLI/UI process shutdown.
    graph._scout_jobs_client = jobs_client  # type: ignore[attr-defined]
    return graph


def initial_state(
    role: str,
    location: str,
    seniority: str = "",
    work_mode: str = "",
    request_details: str = "",
    country_code: str = "",
    currency: str = "",
) -> ScoutState:
    """Create a fully-initialized state payload for graph.invoke()."""
    return {
        "role": role.strip(),
        "location": location.strip(),
        "seniority": seniority.strip(),
        "work_mode": work_mode.strip(),
        "request_details": request_details.strip(),
        "country_code": country_code.strip().lower(),
        "currency": "",
        "requested_currency": currency.strip().upper(),
        "intake_assessment": {},
        "clarification_questions": [],
        "clarification_answers": {},
        "assumptions": [],
        "search_plan": {},
        "search_attempts": 0,
        "tool_calls_in_attempt": 0,
        "postings": [],
        "adjacent_postings": [],
        "raw_postings": [],
        "rejected_postings": [],
        "relevance_diagnostics": {},
        "search_queries": [],
        "search_warnings": [],
        "messages": [],
        "batch_analyses": [],
        "metrics": {},
        "brief": {},
        "brief_markdown": "",
        "questions_asked": [],
        "enough_postings": False,
    }


def make_thread_config(thread_id: str | None = None, settings: Settings | None = None) -> dict[str, Any]:
    runtime_settings = settings or Settings.from_env()
    return {
        "configurable": {"thread_id": thread_id or str(uuid.uuid4())},
        "recursion_limit": 100,
        "max_concurrency": runtime_settings.graph_max_concurrency,
    }


def interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first LangGraph interrupt payload, if the graph is paused."""
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", None) or (first.get("value") if isinstance(first, dict) else None)


def resume_graph(graph, answers: Any, config: dict[str, Any]):
    """Resume a paused graph on the same thread using Command(resume=...)."""
    return graph.invoke(Command(resume=answers), config=config)
