"""Rebuild sample JSON/Markdown reports from previously saved live Adzuna runs.

The utility does not call Adzuna. It reads the archived outputs and recalculates
all deterministic metrics with the current project version.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from talent_market_scout import __version__
from talent_market_scout.analytics import compute_market_metrics
from talent_market_scout.config import Settings
from talent_market_scout.reporting import build_market_brief, render_markdown
from talent_market_scout.relevance import classify_and_filter_postings
from talent_market_scout.request_resolution import merge_clarification_questions
from talent_market_scout.schemas import MarketBrief


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _find_runs(root: Path) -> list[Path]:
    return sorted(
        [path.parent for path in root.rglob("brief.json") if path.parent.is_dir()],
        key=lambda path: path.name,
    )


def _choose_run(runs: list[Path], *, clear: bool) -> Path:
    candidates: list[tuple[str, Path]] = []
    for run_dir in runs:
        brief = _read_json(run_dir / "brief.json", {})
        metadata = brief.get("metadata", {})
        notes = brief.get("run_notes", {})
        role = str(metadata.get("role", "")).casefold()
        location = str(metadata.get("location", "")).casefold()
        answers = notes.get("answers_received", {}) or {}
        if clear and "data analyst" in role and ("bengaluru" in location or "bangalore" in location):
            candidates.append((str(metadata.get("generated_at_utc", "")), run_dir))
        elif not clear and "software engineer" in role and "texas" in location and answers.get("role_specialization"):
            candidates.append((str(metadata.get("generated_at_utc", "")), run_dir))
    if not candidates:
        wanted = "Data Analyst in Bengaluru" if clear else "clarified Software Engineer in Texas"
        raise FileNotFoundError(f"Could not find a saved live run for {wanted} under the supplied outputs directory.")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _rebuild_one(run_dir: Path, destination: Path, sample_name: str) -> dict[str, Any]:
    old_brief = _read_json(run_dir / "brief.json", {})
    old_notes = old_brief.get("run_notes", {})
    old_meta = old_brief.get("metadata", {})
    run_state = _read_json(run_dir / "run_state.json", {})
    prior_postings = _read_json(run_dir / "postings.json", [])
    raw_postings = _read_json(run_dir / "raw_postings.json", prior_postings)

    if old_meta.get("data_mode") != "live_api":
        raise ValueError(f"{run_dir} is not a live API run; synthetic samples must not be presented as live evidence.")

    questions = list(old_notes.get("questions_asked", []))
    answers = dict(old_notes.get("answers_received", {}))
    deduplicated_topics = merge_clarification_questions(questions)
    duplicate_topics_present = len(deduplicated_topics) < len(questions)

    assumptions = list(old_notes.get("assumptions", []))
    assumptions.append(
        f"This sample report was reprocessed offline with project version {__version__}; the Adzuna API was not queried again."
    )
    if duplicate_topics_present:
        assumptions.append(
            "The archived interaction contained a repeated role-specialization question. The original questions are preserved verbatim for provenance; this project version deduplicates clarification topics before presenting the pause."
        )

    salary_period = str(old_meta.get("salary_period", "annual"))
    settings = Settings(
        demo_mode=False,
        adzuna_default_salary_period=salary_period,
        output_dir=Path.cwd() / "outputs",
    )
    currency = str(old_meta.get("currency", "UNKNOWN"))
    role = str(old_meta.get("role", ""))
    core_postings, adjacent_postings, rejected_postings = classify_and_filter_postings(raw_postings, role)
    postings = core_postings
    metrics = compute_market_metrics(postings, currency=currency, salary_period=salary_period)
    batch_count = int(old_notes.get("batch_count", 0))
    batches = [
        {"batch_index": index, "data_quality_warnings": []}
        for index in range(batch_count)
    ]

    state = {
        "role": str(old_meta.get("role", "")),
        "location": str(old_meta.get("location", "")),
        "country_code": str(old_meta.get("country_code", "")),
        "currency": currency,
        "postings": postings,
        "adjacent_postings": adjacent_postings,
        "raw_postings": raw_postings,
        "rejected_postings": rejected_postings,
        "search_plan": run_state.get("search_plan", {}),
        "search_queries": list(old_notes.get("searches_performed", run_state.get("search_queries", []))),
        "search_attempts": int(old_notes.get("search_retries", run_state.get("search_attempts", 0))),
        "search_warnings": list(run_state.get("search_warnings", [])),
        "assumptions": list(dict.fromkeys(assumptions)),
        "clarification_questions": questions,
        "clarification_answers": answers,
    }
    brief = build_market_brief(state, settings, metrics, batches)
    # Preserve the real collection timestamp; report regeneration is not a new market search.
    brief_data = brief.model_dump()
    brief_data["metadata"]["generated_at_utc"] = old_meta.get("generated_at_utc", brief_data["metadata"]["generated_at_utc"])
    brief = MarketBrief.model_validate(brief_data)
    markdown = render_markdown(brief)

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (destination / "brief.md").write_text(markdown, encoding="utf-8")
    for filename, data in (
        ("postings.json", postings),
        ("adjacent_postings.json", adjacent_postings),
        ("raw_postings.json", raw_postings),
        ("rejected_postings.json", rejected_postings),
    ):
        (destination / filename).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    questions_payload = {
        "questions_asked": questions,
        "answers": answers,
        "question_count_as_recorded": len(questions),
        "deduplicated_question_topics": deduplicated_topics,
        "v1_1_3_deduplicated_question_preview": deduplicated_topics,
        "duplicate_question_topic_was_present": duplicate_topics_present,
    }
    (destination / "questions_and_answers.json").write_text(
        json.dumps(questions_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    provenance = {
        "sample_name": sample_name,
        "data_source": "Adzuna API (live data from a user-supplied saved run)",
        "original_generated_at_utc": old_meta.get("generated_at_utc"),
        "report_reprocessed_with_version": __version__,
        "live_api_refetched": False,
        "original_run_directory": run_dir.name,
        "original_question_count": len(questions),
        "duplicate_question_topic_was_present": duplicate_topics_present,
        "note": (
            "The JSON and Markdown report were recalculated with the current deterministic analytics. "
            "The original interaction transcript is retained verbatim. Re-run the scenario with this version "
            "to create a fresh interaction transcript."
        ),
    }
    (destination / "run_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (destination / "run_state.json").write_text(
        json.dumps({
            **run_state,
            "report_reprocessed_with_version": __version__,
            "live_api_refetched": False,
            "raw_unique_postings": len(raw_postings),
            "core_match_postings": len(postings),
            "adjacent_match_postings": len(adjacent_postings),
            "non_match_postings": len(rejected_postings),
            "classification_counts": {
                "core": len(postings),
                "adjacent": len(adjacent_postings),
                "non_match": len(rejected_postings),
            },
            "distinct_employer_labels": metrics.get("distinct_employer_count", 0),
            "salary_outlier_details": metrics["compensation"].get("statistical_outlier_details", []),
        }, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "sample": sample_name,
        "source_run": run_dir.name,
        "raw_postings": len(raw_postings),
        "core_match_postings": len(postings),
        "adjacent_match_postings": len(adjacent_postings),
        "non_match_postings": len(rejected_postings),
        "distinct_employer_labels": metrics.get("distinct_employer_count", 0),
        "salary_records": metrics["compensation"]["disclosed_postings"],
        "outlier_count": metrics["compensation"].get("statistical_outlier_postings", 0),
        "questions_recorded": len(questions),
        "duplicate_question_topic": duplicate_topics_present,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild live samples from saved Adzuna run outputs without making new API calls.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="ZIP containing outputs/run_*/ artifacts")
    source.add_argument("--outputs-dir", type=Path, help="Directory containing run_*/ artifacts")
    parser.add_argument("--samples-dir", type=Path, default=Path("samples"))
    args = parser.parse_args()

    temporary = None
    if args.archive:
        temporary = tempfile.TemporaryDirectory(prefix="joveo_live_samples_")
        root = Path(temporary.name)
        with zipfile.ZipFile(args.archive) as archive:
            archive.extractall(root)
        outputs_root = root / "outputs"
        if not outputs_root.exists():
            outputs_root = root
    else:
        outputs_root = args.outputs_dir.resolve()

    try:
        runs = _find_runs(outputs_root)
        clear_run = _choose_run(runs, clear=True)
        ambiguous_run = _choose_run(runs, clear=False)
        clear = _rebuild_one(clear_run, args.samples_dir / "clear_request", "clear_request")
        ambiguous = _rebuild_one(ambiguous_run, args.samples_dir / "ambiguous_request", "ambiguous_request")
        print(json.dumps({"clear_request": clear, "ambiguous_request": ambiguous}, indent=2))
        print("\nReports rebuilt from saved data. No live Adzuna requests were made.")
        return 0
    finally:
        if temporary:
            temporary.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
