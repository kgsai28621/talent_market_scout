"""Interactive command-line runner with same-thread interrupt/resume handling."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import Settings
from .graph import build_graph, initial_state, interrupt_payload, make_thread_config, resume_graph
from .request_resolution import clarification_question_field


def _check_ollama(settings: Settings) -> None:
    try:
        response = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=4)
        response.raise_for_status()
        models = response.json().get("models", [])
        names = {str(item.get("name", "")) for item in models}
        if not any(name == settings.ollama_model or name.startswith(settings.ollama_model + ":") for name in names):
            raise RuntimeError(
                f"Ollama is reachable, but model '{settings.ollama_model}' is not listed. "
                f"Run: ollama pull {settings.ollama_model}"
            )
    except httpx.RequestError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {settings.ollama_base_url}. Start the Ollama app or run 'ollama serve'."
        ) from exc


def _ask_clarification(payload: dict[str, Any]) -> dict[str, str]:
    print("\nThe agent needs a little more detail:")
    answers: dict[str, str] = {}
    for index, question in enumerate(payload.get("questions", []), start=1):
        print(f"\n• {question}")
        answer = input("Your answer: ").strip()
        field = clarification_question_field(question)
        if field:
            answers[field] = answer
        else:
            answers[f"additional_detail_{index}"] = answer
    seniority = input("Seniority (optional; press Enter to skip): ").strip()
    work_mode = input("Work mode (optional: remote/hybrid/on-site/any): ").strip()
    if seniority:
        answers["seniority"] = seniority
    if work_mode:
        answers["work_mode"] = work_mode
    return answers


def _review_plan(payload: dict[str, Any]) -> dict[str, Any]:
    print("\nProposed search plan:")
    print(json.dumps(payload.get("plan", {}), indent=2, ensure_ascii=False))
    approved = input("Proceed with this plan? [Y/n]: ").strip().lower() not in {"n", "no"}
    edits: dict[str, Any] = {}
    if not approved:
        location = input("Replacement location (blank keeps current): ").strip()
        variants = input("Replacement title variants separated by commas (blank keeps current): ").strip()
        if location:
            edits["location"] = location
        if variants:
            edits["title_variants"] = [part.strip() for part in variants.split(",") if part.strip()]
    return {"approved": approved, "edits": edits}


def _save_outputs(result: dict[str, Any], settings: Settings) -> Path | None:
    brief = result.get("brief")
    if not brief:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = settings.output_dir / f"run_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "brief.md").write_text(result.get("brief_markdown", ""), encoding="utf-8")
    (out_dir / "postings.json").write_text(
        json.dumps(result.get("postings", []), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "raw_postings.json").write_text(
        json.dumps(result.get("raw_postings", []), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "adjacent_postings.json").write_text(
        json.dumps(result.get("adjacent_postings", []), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "rejected_postings.json").write_text(
        json.dumps(result.get("rejected_postings", []), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "run_state.json").write_text(
        json.dumps({
            "role": result.get("role"),
            "location": result.get("location"),
            "search_plan": result.get("search_plan"),
            "search_queries": result.get("search_queries", []),
            "search_attempts": result.get("search_attempts", 0),
            "search_warnings": result.get("search_warnings", []),
            "relevance_diagnostics": result.get("relevance_diagnostics", {}),
            "raw_unique_postings": len(result.get("raw_postings", [])),
            "core_match_postings": len(result.get("postings", [])),
            "adjacent_match_postings": len(result.get("adjacent_postings", [])),
            "non_match_postings": len(result.get("rejected_postings", [])),
        }, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Joveo Talent Market Scout Agent")
    parser.add_argument("--role", default="", help="Role/job title to research")
    parser.add_argument("--location", default="", help="City/region and country")
    parser.add_argument("--seniority", default="")
    parser.add_argument("--work-mode", default="")
    parser.add_argument("--details", default="", help="Other hiring-request details")
    parser.add_argument("--country-code", default="", help="Optional two-letter Adzuna country code")
    parser.add_argument("--currency", default="", help="Optional requested currency code; no FX conversion is performed")
    parser.add_argument("--thread-id", default="", help="Reuse a thread ID when resuming a paused run")
    parser.add_argument("--demo", action="store_true", help="Use synthetic fixture postings (not real market evidence)")
    parser.add_argument("--approve-plan", action="store_true", help="Enable the second human approval pause")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.demo:
        settings = replace(settings, demo_mode=True)
    if args.approve_plan:
        settings = replace(settings, enable_plan_approval=True)

    if not settings.demo_mode and (not settings.adzuna_app_id or not settings.adzuna_app_key):
        print("ERROR: Adzuna credentials are not configured. Copy .env.example to .env and set ADZUNA_APP_ID/KEY.")
        print("For a non-market-data smoke test, run with --demo; all fixture outputs are labelled synthetic.")
        return 2

    try:
        _check_ollama(settings)
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 2

    role = args.role or input("Role/job title: ").strip()
    location = args.location or input("Location (city/region, country): ").strip()
    thread_id = args.thread_id or str(uuid.uuid4())
    config = make_thread_config(thread_id, settings)
    graph = build_graph(settings)

    try:
        result = graph.invoke(
            initial_state(
                role=role,
                location=location,
                seniority=args.seniority,
                work_mode=args.work_mode,
                request_details=args.details,
                country_code=args.country_code,
                currency=args.currency,
            ),
            config=config,
        )
        while (payload := interrupt_payload(result)) is not None:
            kind = payload.get("type") if isinstance(payload, dict) else "clarification"
            if kind == "plan_approval":
                answers = _review_plan(payload)
            else:
                answers = _ask_clarification(payload)
            # IMPORTANT: the same config/thread_id is reused for Command(resume=...).
            result = resume_graph(graph, answers, config)

        if result.get("brief_markdown"):
            print("\n" + result["brief_markdown"])
            output_path = _save_outputs(result, settings)
            if output_path:
                print(f"\nSaved JSON, Markdown, postings and run notes to: {output_path}")
            return 0
        print("The graph completed without a brief. Inspect search warnings:")
        print(json.dumps(result.get("search_warnings", []), indent=2))
        return 1
    finally:
        client = getattr(graph, "_scout_jobs_client", None)
        if client:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
