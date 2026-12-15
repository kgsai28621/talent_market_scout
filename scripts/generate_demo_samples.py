"""Regenerate current-format synthetic examples after role filtering.

These examples are for software verification only, not live-market evidence.
Run: python scripts/generate_demo_samples.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from talent_market_scout.analytics import compute_market_metrics, confidence_for_sample_size  # noqa: E402
from talent_market_scout.config import Settings  # noqa: E402
from talent_market_scout.jobs_api import AdzunaClient, COUNTRY_CURRENCY  # noqa: E402
from talent_market_scout.relevance import classify_and_filter_postings  # noqa: E402
from talent_market_scout.schemas import (  # noqa: E402
    Insight, MarketBrief, Recommendations, ReportMetadata, RunNotes,
    SalaryStatistics, SkillDemand, TopEmployer,
)


def build_report(role: str, location: str, country: str, query: str, questions=None, answers=None):
    settings = Settings(demo_mode=True, adzuna_country=country, adzuna_default_salary_period="annual")
    client = AdzunaClient(settings)
    result = client.search_jobs(query, location, country, results_per_page=50)
    raw_postings = result["postings"]
    postings, adjacent, rejected = classify_and_filter_postings(raw_postings, role)
    metrics = compute_market_metrics(postings, COUNTRY_CURRENCY[country], "annual")
    comp = metrics["compensation"]
    n = metrics["posting_count"]
    raw_n = len(raw_postings)
    adjacent_count = len(adjacent)

    salary_band = "Not enough disclosed salary data"
    salary_basis = "At least five core-match non-predicted advertised salary records are required to show a band."
    if comp["disclosed_postings"] >= 5 and comp["percentile_25"] is not None and comp["percentile_75"] is not None:
        salary_band = f"{comp['percentile_25']:,.0f}–{comp['percentile_75']:,.0f} {comp['currency']} per {comp['period']}"
        salary_basis = "Middle 50% of core-match, non-predicted advertised salary-range midpoints in the synthetic fixture."

    insights = []
    if n:
        ids = [str(x.get("posting_id", "")) for x in postings]
        insights.append(Insight(
            finding=f"The synthetic search returned {n} title-matched postings for {role} in {location}.",
            confidence=confidence_for_sample_size(n), evidence_postings=n,
            rationale="Deterministic title-based relevance filter; synthetic records only, not a live vacancy count.",
            supporting_posting_ids=ids,
        ))
    if comp["disclosed_postings"] and comp["median"] is not None:
        insights.append(Insight(
            finding=f"{comp['disclosure_share_percent']}% of title-matched synthetic postings disclose non-predicted pay; the median is {comp['median']:,.0f} {comp['currency']} per {comp['period']}.",
            confidence=confidence_for_sample_size(comp["disclosed_postings"], n),
            evidence_postings=comp["disclosed_postings"],
            rationale="Computed from synthetic fixture salary fields; predicted values are excluded.",
            supporting_posting_ids=metrics["salary_supporting_posting_ids"],
        ))
    for skill in metrics["skills"][:5]:
        insights.append(Insight(
            finding=f"{skill['skill']} appears in {skill['posting_count']} of {n} title-matched synthetic postings ({skill['share_of_postings']:.1f}%).",
            confidence=confidence_for_sample_size(skill["posting_count"], n),
            evidence_postings=skill["posting_count"],
            rationale="Counted once per posting using the deterministic skill alias dictionary.",
            supporting_posting_ids=skill["supporting_posting_ids"],
        ))

    summary = (
        f"This illustrative run retrieved {raw_n} synthetic fixture advertisements, of which {n} were core matches and "
        f"{adjacent_count} were adjacent occupation matches for {role} in {location}. "
        f"{comp['disclosed_postings']} core-match fixtures contain non-predicted salary values; "
        "these records demonstrate calculations only and must not be treated as live market evidence."
    )
    if not n and adjacent_count:
        summary = f"The synthetic fixture returned {adjacent_count} adjacent occupation matches but no core title matches for {role} in {location}; this is not evidence of zero live vacancies."
    elif not n:
        summary = f"The synthetic fixture returned no core or adjacent title matches for {role} in {location}; this is not evidence of zero live vacancies."

    rejected_count = len(rejected)
    brief = MarketBrief(
        metadata=ReportMetadata(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            role=role, location=location, country_code=country,
            data_source="DEMO_FIXTURE (synthetic; not real job advertisements)",
            data_mode="synthetic_demo", currency=COUNTRY_CURRENCY[country], salary_period="annual",
        ),
        summary=summary,
        demand_volume={
            "raw_unique_postings_retrieved": raw_n,
            "core_match_postings_analysed": n,
            "adjacent_match_postings": adjacent_count,
            "adjacent_match_titles": [
                {"title": title, "posting_count": sum(1 for item in adjacent if item.get("title") == title)}
                for title in dict.fromkeys(str(item.get("title") or "Unknown") for item in adjacent)
            ][:10],
            "role_matched_postings_analysed": n,
            "excluded_nonmatching_postings": rejected_count,
            "classified_relevant_postings": n + adjacent_count,
            "relevance_share_percent": round((n + adjacent_count) / raw_n * 100, 1) if raw_n else 0.0,
            "core_relevance_share_percent": round(n / raw_n * 100, 1) if raw_n else 0.0,
            "unique_core_postings_analysed": n,
            "postings_with_dates": metrics["dated_postings"],
            "postings_created_last_30_days": metrics["postings_created_last_30_days"],
            "recent_share_percent": metrics["recent_share_percent"],
            "most_common_titles": metrics["most_common_titles"],
            "scope_note": "Synthetic core-match sample only; adjacent occupations are shown separately; not a census of current vacancies.",
            "relevance_method": "Deterministic title-based core/adjacent/non-match classification; description-only mentions do not qualify.",
        },
        compensation=SalaryStatistics(**{k: v for k, v in comp.items() if k in SalaryStatistics.model_fields}),
        skills=[SkillDemand(**x) for x in metrics["skills"]],
        top_employers=[TopEmployer(**x) for x in metrics["top_employers"]],
        insights=insights,
        recommendations=Recommendations(
            suggested_job_title=role,
            salary_band=salary_band,
            salary_band_basis=salary_basis,
            top_skills_to_highlight=[x["skill"] for x in metrics["skills"][:8]],
            job_description_guidance=[
                "Use a precise role title and explicitly state seniority and work mode.",
                "Review each skill's posting count and supporting IDs before making it a must-have.",
                "Validate any pay range against live postings and internal compensation policy.",
            ],
        ),
        hiring_outlook="Competitive",
        hiring_outlook_reason="Illustrative label only. Synthetic postings do not measure candidate supply or actual hiring difficulty.",
        run_notes=RunNotes(
            questions_asked=questions or [],
            answers_received=answers or {},
            assumptions=["All records in this sample are synthetic and generated for software demonstration."],
            searches_performed=[query], search_retries=0,
            postings_retrieved=raw_n, postings_analysed=n, postings_rejected=rejected_count,
            batch_count=max(1, (n + 9) // 10),
            warnings=[
                "DO NOT PRESENT AS REAL MARKET DATA: the postings are synthetic fixtures.",
                *metrics["data_quality_warnings"],
                *([f"Excluded {rejected_count} non-matching titles using role-specific relevance rules."] if rejected_count else []),
            ],
        ),
    )
    client.close()

    target = ROOT / "demo_samples" / ("clear_request" if not questions else "ambiguous_request")
    target.mkdir(parents=True, exist_ok=True)
    (target / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (target / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    (target / "raw_postings.json").write_text(json.dumps(raw_postings, indent=2, ensure_ascii=False), encoding="utf-8")
    (target / "postings.json").write_text(json.dumps(postings, indent=2, ensure_ascii=False), encoding="utf-8")
    (target / "adjacent_postings.json").write_text(json.dumps(adjacent, indent=2, ensure_ascii=False), encoding="utf-8")
    (target / "rejected_postings.json").write_text(json.dumps(rejected, indent=2, ensure_ascii=False), encoding="utf-8")
    (target / "questions_and_answers.json").write_text(
        json.dumps({"questions": questions or [], "answers": answers or {}}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def render_markdown(brief: MarketBrief) -> str:
    c = brief.compensation
    rows = [
        f"# Talent Market Brief: {brief.metadata.role} — {brief.metadata.location}", "",
        f"**Data source:** {brief.metadata.data_source}",
        "**IMPORTANT:** Synthetic demonstration only. This is not a live market report.", "",
        "## Executive summary", brief.summary, "",
        "## Demand and relevance",
        f"- Raw unique postings: {brief.demand_volume['raw_unique_postings_retrieved']}",
        f"- Core-match postings analysed: {brief.demand_volume['unique_core_postings_analysed']}",
        f"- Adjacent occupation postings: {brief.demand_volume.get('adjacent_match_postings', 0)}",
        f"- Excluded non-matching titles: {brief.demand_volume['excluded_nonmatching_postings']}",
        f"- Relevance share (core + adjacent): {brief.demand_volume['relevance_share_percent']}%",
        f"- Dated postings: {brief.demand_volume['postings_with_dates']}",
        f"- Recent postings (30 days): {brief.demand_volume['postings_created_last_30_days']}", "",
        "## Compensation", f"- Non-predicted salary disclosure: {c.disclosed_postings}/{c.total_postings} ({c.disclosure_share_percent}%)",
    ]
    if c.median is not None:
        rows += [f"- Median: {c.median:,.0f} {c.currency} per {c.period}", f"- Middle 50%: {c.percentile_25:,.0f}–{c.percentile_75:,.0f} {c.currency} per {c.period}"]
    else:
        rows.append("- No comparable salary percentiles available.")
    rows += [
        f"- Predicted salaries excluded: {c.predicted_postings_excluded}",
        f"- Period mismatches excluded: {c.period_mismatch_postings_excluded}",
        f"- Missing salaries: {c.missing_salary_postings}",
        "", "## Most requested skills", "| Skill | Postings | Share |", "|---|---:|---:|",
    ]
    rows += [f"| {s.skill} | {s.posting_count} | {s.share_of_postings:.1f}% |" for s in brief.skills[:10]]
    rows += ["", "## Top employers", "| Employer | Postings |", "|---|---:|"]
    rows += [f"| {e.employer} | {e.posting_count} |" for e in brief.top_employers[:10]]
    rows += ["", "## Insights"]
    rows += [f"- **[{i.confidence}] {i.finding}** ({i.evidence_postings} supporting postings)" for i in brief.insights]
    rows += [
        "", "## Recommendations",
        f"- Suggested title: {brief.recommendations.suggested_job_title}",
        f"- Salary band: {brief.recommendations.salary_band}",
        f"- Skills: {', '.join(brief.recommendations.top_skills_to_highlight)}",
        "", "## Hiring outlook", f"**{brief.hiring_outlook}** — {brief.hiring_outlook_reason}", "",
        "## Run notes",
        f"- Questions asked: {brief.run_notes.questions_asked}",
        f"- Answers received: {brief.run_notes.answers_received}",
        f"- Raw postings retrieved: {brief.run_notes.postings_retrieved}",
        f"- Postings analysed: {brief.run_notes.postings_analysed}",
        f"- Postings rejected: {brief.run_notes.postings_rejected}",
        "", "## Limitations",
        "These records are synthetic fixtures created to demonstrate the workflow. They do not represent real job advertisements, actual employers' hiring activity, or compensation. Replace them with authenticated Adzuna API runs before discussing market conclusions.",
    ]
    return "\n".join(rows)


if __name__ == "__main__":
    build_report("Data Analyst", "Bengaluru, Karnataka, India", "in", "Data Analyst")
    build_report(
        "Software Engineer", "Texas, USA", "us", "Software Engineer",
        questions=[
            "Which discipline do you mean by 'Engineer'?",
            "Should I search all of Texas or a particular city/metro area?",
        ],
        answers={"role_specialization": "software", "location_scope": "all of Texas", "work_mode": "any"},
    )
    print("Generated role-filtered examples under demo_samples/ from synthetic fixtures. They are not live market evidence.")
