"""Minimal Streamlit interface that exposes LangGraph interrupts and resumes."""

from __future__ import annotations

import json
import uuid
from dataclasses import replace
from typing import Any

import streamlit as st

from talent_market_scout.config import Settings
from talent_market_scout.graph import (
    build_graph,
    initial_state,
    interrupt_payload,
    make_thread_config,
    resume_graph,
)


st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
st.title("Talent Market Scout")
st.caption("Human-in-the-loop market research · LangGraph + Ollama + Adzuna")

settings = Settings.from_env()
with st.sidebar:
    st.subheader("Runtime")
    use_demo = st.checkbox(
        "Use synthetic demo fixtures",
        value=settings.demo_mode,
        help="Demo postings are synthetic and must not be presented as real market evidence.",
    )
    plan_approval = st.checkbox("Pause for search-plan approval", value=settings.enable_plan_approval)
    st.write(f"**LLM:** `{settings.ollama_model}`")
    st.write(f"**Jobs source:** {'Synthetic fixtures' if use_demo else 'Adzuna API'}")
    if not use_demo and (not settings.adzuna_app_id or not settings.adzuna_app_key):
        st.warning("Add ADZUNA_APP_ID and ADZUNA_APP_KEY to .env, or enable demo mode.")

settings = replace(settings, demo_mode=use_demo, enable_plan_approval=plan_approval)

if "scout_graph" not in st.session_state or st.session_state.get("graph_demo_mode") != settings.demo_mode or st.session_state.get("graph_plan_approval") != settings.enable_plan_approval:
    old_graph = st.session_state.get("scout_graph")
    if old_graph:
        old_client = getattr(old_graph, "_scout_jobs_client", None)
        if old_client:
            old_client.close()
    st.session_state.scout_graph = build_graph(settings)
    st.session_state.graph_demo_mode = settings.demo_mode
    st.session_state.graph_plan_approval = settings.enable_plan_approval

with st.form("request_form"):
    col1, col2 = st.columns(2)
    with col1:
        role = st.text_input("Role / job title", placeholder="Data Analyst")
        seniority = st.text_input("Seniority (optional)", placeholder="Mid-level")
    with col2:
        location = st.text_input("Location", placeholder="Bengaluru, India")
        work_mode = st.selectbox("Work mode", ["Any", "On-site", "Hybrid", "Remote"])
    details = st.text_area("Additional hiring context (optional)", placeholder="Industry, must-have skills, team context…")
    requested_currency = st.text_input("Requested currency (optional; no FX conversion is performed)", placeholder="INR")
    submitted = st.form_submit_button("Scout this talent market", type="primary")

if submitted:
    if not role.strip() or not location.strip():
        st.error("Enter both a role and a location to start.")
    else:
        thread_id = str(uuid.uuid4())
        config = make_thread_config(thread_id, settings)
        st.session_state.thread_id = thread_id
        st.session_state.graph_config = config
        st.session_state.result = st.session_state.scout_graph.invoke(
            initial_state(
                role=role,
                location=location,
                seniority=seniority,
                work_mode="" if work_mode == "Any" else work_mode,
                request_details=details,
                currency=requested_currency,
            ),
            config=config,
        )
        st.rerun()

result = st.session_state.get("result")
if result:
    payload = interrupt_payload(result)
    if payload:
        kind = payload.get("type", "clarification") if isinstance(payload, dict) else "clarification"
        st.divider()
        if kind == "plan_approval":
            st.subheader("Review search plan")
            st.json(payload.get("plan", {}))
            with st.form("plan_review_form"):
                approved = st.radio("Proceed?", ["Approve", "Edit before proceeding"], horizontal=True)
                edited_location = st.text_input("Location override (optional)")
                edited_titles = st.text_input("Title variants, comma-separated (optional)")
                submit_plan = st.form_submit_button("Continue")
            if submit_plan:
                edits: dict[str, Any] = {}
                if edited_location.strip():
                    edits["location"] = edited_location.strip()
                if edited_titles.strip():
                    edits["title_variants"] = [x.strip() for x in edited_titles.split(",") if x.strip()]
                st.session_state.result = resume_graph(
                    st.session_state.scout_graph,
                    {"approved": approved == "Approve", "edits": edits},
                    st.session_state.graph_config,
                )
                st.rerun()
        else:
            st.subheader("A couple of details before searching")
            for question in payload.get("questions", []):
                st.write(f"- {question}")
            with st.form("clarification_form"):
                role_answer = st.text_input("Role specialization", placeholder="Software Engineer / Civil Engineer / Data Analyst")
                location_answer = st.text_input("City or geographic scope", placeholder="Austin, Texas, USA / statewide Texas")
                seniority_answer = st.text_input("Seniority (optional)")
                work_mode_answer = st.text_input("Work mode (optional)")
                submit_answers = st.form_submit_button("Submit answers and resume")
            if submit_answers:
                answers = {
                    "role_specialization": role_answer,
                    "location_scope": location_answer,
                    "seniority": seniority_answer,
                    "work_mode": work_mode_answer,
                }
                st.session_state.result = resume_graph(
                    st.session_state.scout_graph,
                    answers,
                    st.session_state.graph_config,
                )
                st.rerun()
    elif result.get("brief"):
        st.divider()
        brief = result["brief"]
        st.subheader("Market brief")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Core postings", brief["demand_volume"]["unique_core_postings_analysed"])
        c2.metric("Salary disclosure", f"{brief['compensation']['disclosure_share_percent']}%")
        c3.metric("Median salary", "Not available" if brief["compensation"]["median"] is None else f"{brief['compensation']['currency']} {brief['compensation']['median']:,.0f}")
        c4.metric("Hiring outlook", brief["hiring_outlook"])
        st.markdown(result.get("brief_markdown", ""))
        with st.expander("Core occupation matches (used in primary metrics)"):
            st.dataframe(result.get("postings", []), use_container_width=True)
        with st.expander("Adjacent occupations (not included in primary metrics)"):
            st.caption("These advertisements are related to the requested occupation but are reported separately to avoid mixing distinct job families into the core benchmark.")
            st.dataframe(result.get("adjacent_postings", []), use_container_width=True)
        with st.expander("Excluded non-matching job titles"):
            st.caption("These advertisements did not match either the core or adjacent occupation rules.")
            st.dataframe(result.get("rejected_postings", []), use_container_width=True)
        st.download_button(
            "Download brief.json",
            data=json.dumps(brief, indent=2, ensure_ascii=False),
            file_name="talent_market_brief.json",
            mime="application/json",
        )
        st.download_button(
            "Download brief.md",
            data=result.get("brief_markdown", ""),
            file_name="talent_market_brief.md",
            mime="text/markdown",
        )
        with st.expander("Search plan and run diagnostics"):
            st.json({
                "search_plan": result.get("search_plan", {}),
                "search_queries": result.get("search_queries", []),
                "search_attempts": result.get("search_attempts", 0),
                "search_warnings": result.get("search_warnings", []),
                "raw_unique_postings": len(result.get("raw_postings", [])),
                "core_match_postings": len(result.get("postings", [])),
                "adjacent_match_postings": len(result.get("adjacent_postings", [])),
                "non_match_postings": len(result.get("rejected_postings", [])),
                "relevance_diagnostics": result.get("relevance_diagnostics", {}),
            })
