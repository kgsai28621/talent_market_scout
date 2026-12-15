"""Deterministic, testable construction and rendering of evidence-backed market reports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from .analytics import confidence_for_sample_size, deduplicate_postings
from .config import Settings
from .jobs_api import COUNTRY_CURRENCY
from .relevance import summarize_adjacent_titles
from .schemas import (
    Insight,
    MarketBrief,
    Recommendations,
    ReportMetadata,
    RunNotes,
    SalaryStatistics,
    SkillDemand,
    TopEmployer,
)


def _safe_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def build_market_brief(
    state: dict[str, Any],
    settings: Settings,
    metrics: dict[str, Any],
    batch_analyses: list[dict[str, Any]],
) -> MarketBrief:
    """Build client-facing claims from deterministic, role-filtered evidence only."""
    postings = deduplicate_postings(state.get("postings", []))
    raw_postings = deduplicate_postings(state.get("raw_postings", []))
    adjacent = deduplicate_postings(state.get("adjacent_postings", []))
    rejected = state.get("rejected_postings", [])
    count = len(postings)
    adjacent_count = len(adjacent)
    raw_count = len(raw_postings)
    currency = str(state.get("currency") or COUNTRY_CURRENCY.get(state.get("country_code", ""), "UNKNOWN"))
    salary = metrics["compensation"]
    requested_role = str(state.get("role", "")).strip()
    location = str(state.get("location", "")).strip()
    employer_count = int(metrics.get("distinct_employer_count", len(metrics.get("top_employers", []))))
    recent_count = metrics.get("postings_created_last_30_days", 0)
    dated_count = metrics.get("dated_postings", 0)

    if count:
        summary = (
            f"The search retrieved {count} core occupation-match advertisements for "
            f"{requested_role} in {location}."
        )
        if adjacent_count:
            summary += f" Another {adjacent_count} adjacent-occupation advertisements were classified separately and excluded from the primary market metrics."
        if dated_count:
            summary += f" {recent_count} of {dated_count} dated core-match postings were published in the last 30 days."
        if salary["median"] is not None:
            summary += (
                f" {salary['disclosed_postings']} core-match postings ({salary['disclosure_share_percent']}%) "
                f"contain non-predicted comparable advertised pay; the sample median is "
                f"{salary['median']:,.0f} {currency} per {salary['period']}."
            )
        elif salary["disclosed_postings"] == 1:
            observation = salary.get("salary_observations", [{}])[0]
            low = observation.get("salary_min")
            high = observation.get("salary_max")
            if low is not None and high is not None and float(low) != float(high):
                observed_value = f"an advertised range of {float(low):,.0f}–{float(high):,.0f} {currency}"
            else:
                observed_value = f"{observation.get('midpoint', 0):,.0f} {currency}"
            summary += (
                f" One non-predicted salary advertisement was identified: {observed_value} under the configured "
                f"{salary['period']} pay-period assumption; one record is insufficient "
                "to estimate a market salary distribution."
            )
        elif salary["disclosed_postings"] > 1:
            summary += (
                f" {salary['disclosed_postings']} non-predicted salary observations were identified, "
                "but fewer than five are available; distribution percentiles are withheld."
            )
        else:
            summary += " No non-predicted comparable advertised salary records were available among core matches."
    elif adjacent_count:
        summary = (
            f"The search retrieved {adjacent_count} adjacent-occupation advertisements related to "
            f"{requested_role} in {location}, but none qualified as a core title match. "
            "Adjacent occupations are shown separately and are not used for primary market statistics. "
            "The result must not be interpreted as zero vacancies in the market."
        )
    else:
        summary = (
            f"The search retrieved {raw_count} unique advertisements, but none passed the "
            f"core or adjacent title-based relevance rules for {requested_role} in {location}. "
            "The result must not be interpreted as zero vacancies in the market."
        )

    # Job-ad counts do not reveal candidate supply or time-to-hire. Competitive is used as
    # the conservative required rubric label, not as a measured claim of candidate scarcity.
    hiring_outlook = "Competitive"
    if count:
        hiring_reason = (
            f"The retrieved sample contains {count} core-match postings across {employer_count} "
            "distinct employer labels. Adzuna job ads do not expose candidate supply, applicant volume, "
            "time-to-hire or offer acceptance; Competitive is therefore a provisional planning "
            "label, not evidence of a talent shortage."
        )
    else:
        hiring_reason = (
            "No postings passed the core role-title relevance filter, so the available evidence cannot "
            "support a hiring-difficulty conclusion. Competitive is retained only as the required "
            "neutral provisional category; it is not a claim about candidate supply."
        )

    insight_ids = [str(item.get("posting_id", "")) for item in postings]
    insights: list[Insight] = []
    if count:
        insights.append(
            Insight(
                finding=f"The search retrieved {count} unique core occupation-match postings for {requested_role} in {location}.",
                confidence=confidence_for_sample_size(count),
                evidence_postings=count,
                rationale=(
                    "Postings were deduplicated by provider ID and classified as core, adjacent or non-match using deterministic job-title rules. "
                    "This is the retrieved sample, not a census of vacancies."
                ),
                supporting_posting_ids=insight_ids[:100],
            )
        )

    if salary["disclosed_postings"]:
        if salary["median"] is not None:
            salary_finding = (
                f"{salary['disclosure_share_percent']}% of core-match postings contain comparable, "
                f"non-predicted advertised pay; the sample median is {salary['median']:,.0f} "
                f"{currency} per {salary['period']}."
            )
        else:
            salary_finding = (
                f"{salary['disclosed_postings']} of {count} core-match postings contain non-predicted "
                "salary observations, but fewer than five observations are available for a market distribution."
            )
        insights.append(
            Insight(
                finding=(salary_finding),
                confidence=confidence_for_sample_size(salary["disclosed_postings"], count),
                evidence_postings=salary["disclosed_postings"],
                rationale=(
                    "Computed in Python from non-predicted salary fields with the configured pay-period "
                    "assumption; predicted, invalid and period-mismatched records are excluded."
                ),
                supporting_posting_ids=metrics.get("salary_supporting_posting_ids", [])[:100],
            )
        )

    for skill in metrics.get("skills", [])[:5]:
        support_ids = skill.get("supporting_posting_ids", [])
        skill_count = int(skill.get("posting_count", 0))
        insights.append(
            Insight(
                finding=(
                    f"{skill['skill']} appears in {skill_count} of {count} core-match postings "
                    f"({skill['share_of_postings']:.1f}% of the sample)."
                ),
                confidence=confidence_for_sample_size(skill_count, count),
                evidence_postings=skill_count,
                rationale=(
                    "Skill names are matched using a transparent alias dictionary and counted at most "
                    "once per posting; supporting posting IDs are included in the JSON output."
                ),
                supporting_posting_ids=support_ids[:100],
            )
        )

    warnings = list(state.get("search_warnings", []))
    warnings.extend(metrics.get("data_quality_warnings", []))
    if adjacent_count:
        warnings.append(
            f"Classified {adjacent_count} adjacent-occupation posting(s) separately; they are excluded from the primary market metrics and listed in the adjacent-postings audit file."
        )
    for batch in batch_analyses:
        for message in batch.get("data_quality_warnings", []):
            if "LLM batch analysis failed" in str(message) or "LLM batch analysis unavailable" in str(message):
                warnings.append(str(message))
    if raw_count and rejected:
        warnings.append(
            f"Excluded {len(rejected)} of {raw_count} unique retrieved advertisements because their titles did not match the requested occupation rules."
        )
    if state.get("assumptions"):
        warnings.extend(state["assumptions"])
    if not postings:
        warnings.append("No core occupation-match postings were analysed; adjacent occupations are reported separately and this is not evidence of zero market demand.")

    salary_band = "Not enough disclosed salary data"
    salary_basis = (
        "A descriptive salary band is withheld unless at least five core-match postings contain "
        "comparable, non-predicted advertised pay."
    )
    if salary["disclosed_postings"] >= 5 and salary["percentile_25"] is not None and salary["percentile_75"] is not None:
        salary_band = (
            f"{salary['percentile_25']:,.0f}–{salary['percentile_75']:,.0f} "
            f"{currency} per {salary['period']}"
        )
        salary_basis = (
            "Middle 50% (25th–75th percentile) of per-posting midpoints from at least five "
            "core-match, non-predicted advertised salary records. Descriptive only, not a guaranteed offer recommendation."
        )

    top_skills = [item["skill"] for item in metrics.get("skills", [])[:8]]
    recommendations = Recommendations(
        suggested_job_title=requested_role or "Role not specified",
        salary_band=salary_band,
        salary_band_basis=salary_basis,
        top_skills_to_highlight=top_skills,
        job_description_guidance=[
            "Prioritize skills with the highest posting counts; review each skill's evidence count before treating it as a must-have.",
            "Use the requested occupation title and explicitly state seniority, location and work mode.",
            "Validate any descriptive salary band against internal compensation ranges before publishing.",
        ] + ([
            "Manually verify the flagged salary outlier posting(s) against the original listings before using the salary band; they remain included in descriptive calculations until verified."
        ] if salary.get("statistical_outlier_postings", 0) else []),
    )

    questions = list(state.get("clarification_questions", []))
    answers = state.get("clarification_answers", {})
    plan = state.get("search_plan", {})
    data_mode = "synthetic_demo" if settings.demo_mode else "live_api"
    source = "DEMO_FIXTURE (synthetic; not real job advertisements)" if settings.demo_mode else "Adzuna API"
    meta = ReportMetadata(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        role=requested_role,
        location=location,
        country_code=str(state.get("country_code") or plan.get("country_code", settings.adzuna_country)),
        data_source=source,
        data_mode=data_mode,
        currency=currency,
        salary_period=str(settings.adzuna_default_salary_period),
    )
    run_notes = RunNotes(
        questions_asked=questions,
        answers_received=answers,
        assumptions=list(dict.fromkeys(state.get("assumptions", []))),
        searches_performed=list(state.get("search_queries", [])),
        search_retries=int(state.get("search_attempts", 0)),
        postings_retrieved=raw_count,
        postings_analysed=count,
        postings_rejected=len(rejected),
        batch_count=len(batch_analyses),
        warnings=list(dict.fromkeys(warnings)),
    )
    classified_relevant_count = count + adjacent_count
    demand_volume = {
        "raw_unique_postings_retrieved": raw_count,
        "core_match_postings_analysed": count,
        "adjacent_match_postings": adjacent_count,
        "adjacent_match_titles": summarize_adjacent_titles(adjacent),
        "role_matched_postings_analysed": count,
        "excluded_nonmatching_postings": len(rejected),
        "classified_relevant_postings": classified_relevant_count,
        "relevance_share_percent": round(classified_relevant_count / raw_count * 100, 1) if raw_count else 0.0,
        "core_relevance_share_percent": round(count / raw_count * 100, 1) if raw_count else 0.0,
        "distinct_employer_labels": employer_count,
        "unique_core_postings_analysed": count,
        "postings_with_dates": metrics.get("dated_postings", 0),
        "postings_created_last_30_days": recent_count,
        "recent_share_percent": metrics.get("recent_share_percent"),
        "most_common_titles": metrics.get("most_common_titles", []),
        "scope_note": "Core occupation-match unique advertisements returned by the configured provider; adjacent occupations are disclosed separately; not a census of all vacancies.",
        "relevance_method": "Deterministic job-title rules classify advertisements as core, adjacent or non-match; adjacent occupations are not used in primary metrics and description-only mentions do not qualify.",
    }
    return MarketBrief(
        metadata=meta,
        summary=summary,
        demand_volume=demand_volume,
        compensation=SalaryStatistics(**{k: v for k, v in salary.items() if k in SalaryStatistics.model_fields}),
        skills=[SkillDemand(**item) for item in metrics.get("skills", [])],
        top_employers=[TopEmployer(**item) for item in metrics.get("top_employers", [])],
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=hiring_outlook,
        hiring_outlook_reason=hiring_reason,
        run_notes=run_notes,
    )


def render_markdown(brief: MarketBrief) -> str:
    """Render a compact human-readable companion to the Pydantic/JSON report."""
    comp = brief.compensation
    lines = [
        f"# Talent Market Brief: {brief.metadata.role} — {brief.metadata.location}",
        "",
        f"**Generated (UTC):** {brief.metadata.generated_at_utc}",
        f"**Source:** {brief.metadata.data_source}",
        f"**Market:** {brief.metadata.country_code.upper()} · **Currency:** {comp.currency} · **Pay period:** {comp.period}",
        "",
        "## Executive summary",
        brief.summary,
        "",
        "## Demand and volume",
        f"- Raw unique postings retrieved: **{brief.demand_volume.get('raw_unique_postings_retrieved', brief.demand_volume['unique_core_postings_analysed'])}**",
        f"- Core occupation-match postings analysed: **{brief.demand_volume['unique_core_postings_analysed']}**",
        f"- Adjacent occupation postings (reported separately): **{brief.demand_volume.get('adjacent_match_postings', 0)}**",
        f"- Excluded as non-matching titles: **{brief.demand_volume.get('excluded_nonmatching_postings', 0)}**",
        f"- Distinct employer labels in core sample: **{brief.demand_volume.get('distinct_employer_labels', 0)}**",
        f"- Relevance share (core + adjacent): **{brief.demand_volume.get('relevance_share_percent', 0)}%**",
        f"- Core occupation share: **{brief.demand_volume.get('core_relevance_share_percent', 0)}%**",
        f"- Postings with a publication date: **{brief.demand_volume['postings_with_dates']}**",
        f"- Dated postings from the last 30 days: **{brief.demand_volume['postings_created_last_30_days']}**",
        f"- Recent share: **{brief.demand_volume['recent_share_percent']}%**" if brief.demand_volume.get("recent_share_percent") is not None else "- Recent share: Not available",
        f"- Scope: {brief.demand_volume['scope_note']}",
        "",
        "## Adjacent occupation signals (excluded from primary metrics; top 10 titles shown)",
    ]
    adjacent_titles = brief.demand_volume.get("adjacent_match_titles", [])
    if adjacent_titles:
        lines.extend(["| Adjacent title | Postings |", "|---|---:|"])
        for item in adjacent_titles:
            lines.append(f"| {str(item['title']).replace('|', '/')} | {item['posting_count']} |")
    else:
        lines.append("No adjacent occupation matches were identified.")
    lines.extend([
        "",
        "## Compensation",
        f"- Salary disclosed: **{comp.disclosed_postings}/{comp.total_postings} ({comp.disclosure_share_percent}%)**",
    ])
    if comp.median is not None:
        lines.extend(
            [
                f"- Median: **{comp.median:,.0f} {comp.currency} per {comp.period}**",
                f"- Middle 50%: **{comp.percentile_25:,.0f}–{comp.percentile_75:,.0f} {comp.currency} per {comp.period}**",
                f"- Observed range: {comp.minimum:,.0f}–{comp.maximum:,.0f} {comp.currency} per {comp.period}",
            ]
        )
    else:
        lines.append(
            f"- Salary distribution statistics withheld: at least {comp.minimum_observations_for_distribution} comparable non-predicted observations are required."
        )
        if comp.salary_observations:
            lines.append("- Individual advertised salary observations (not a market range):")
            for observation in comp.salary_observations:
                low = observation.get("salary_min")
                high = observation.get("salary_max")
                if low is not None and high is not None and float(low) != float(high):
                    amount = (
                        f"advertised range {float(low):,.0f}–{float(high):,.0f} {comp.currency} "
                        f"(midpoint {observation['midpoint']:,.0f})"
                    )
                else:
                    amount = f"{observation['midpoint']:,.0f} {comp.currency}"
                source_id = observation.get("posting_id", "unknown posting ID")
                assumption = "; pay period is a configured assumption" if observation.get("period_is_assumed") else ""
                lines.append(f"  - {amount} (posting ID: `{source_id}`{assumption}).")
    lines.extend(
        [
            f"- Basis: {comp.statistic_basis}.",
            f"- Predicted salary estimates excluded: {comp.predicted_postings_excluded}.",
            f"- Period-mismatched salary records excluded: {comp.period_mismatch_postings_excluded}.",
            f"- Invalid salary records excluded: {comp.invalid_salary_postings_excluded}.",
            f"- Statistical salary outliers flagged (retained pending manual verification): {comp.statistical_outlier_postings}.",
            f"- Outlier detection: {comp.outlier_detection_method or 'Not applied'}.",
            f"- Pay-period note: {comp.salary_period_note}" if comp.salary_period_note else (
                "- Pay period: Not applicable; no comparable advertised salary records were available."
                if comp.disclosed_postings == 0 else "- Pay period: provider-supplied or fixture metadata."
            ),
            f"- Postings with missing salary: {comp.missing_salary_postings}.",
            "",
            "## Most requested skills",
            "| Skill | Postings mentioning skill | Share of sample |",
            "|---|---:|---:|",
        ]
    )
    if brief.skills:
        for skill in brief.skills[:12]:
            lines.append(f"| {skill.skill} | {skill.posting_count} | {skill.share_of_postings:.1f}% |")
    else:
        lines.append("| No mapped skills detected | 0 | 0.0% |")
    lines.extend(["", "## Top hiring employers in core-match sample", "| Employer | Postings |", "|---|---:|"])
    if brief.top_employers:
        for employer in brief.top_employers[:10]:
            lines.append(f"| {employer.employer.replace('|', '/')} | {employer.posting_count} |")
    else:
        lines.append("| Employer names not available | 0 |")
    lines.extend(["", "## Insights"])
    for insight in brief.insights:
        evidence_label = "posting" if insight.evidence_postings == 1 else "postings"
        lines.append(
            f"- **[{insight.confidence}] {insight.finding}** "
            f"(evidence: {insight.evidence_postings} {evidence_label}; {insight.rationale})"
        )
    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested title:** {brief.recommendations.suggested_job_title}",
            f"- **Salary band:** {brief.recommendations.salary_band}",
            f"- **Basis:** {brief.recommendations.salary_band_basis}",
            f"- **Skills to lead with:** {', '.join(brief.recommendations.top_skills_to_highlight) or 'No mapped skills detected'}",
        ]
    )
    for item in brief.recommendations.job_description_guidance:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Hiring outlook",
            f"**{brief.hiring_outlook}** — {brief.hiring_outlook_reason}",
            "",
            "## Run notes",
            f"- Questions asked: {len(brief.run_notes.questions_asked)}",
            f"- Clarification answers: {_safe_json(brief.run_notes.answers_received)}",
            f"- Search retries: {brief.run_notes.search_retries}",
            f"- Search queries: {', '.join(brief.run_notes.searches_performed) or 'None recorded'}",
            f"- Analysis batches: {brief.run_notes.batch_count}",
            f"- Postings analysed: {brief.run_notes.postings_analysed}",
        ]
    )
    if brief.run_notes.assumptions:
        lines.append("- Assumptions: " + "; ".join(brief.run_notes.assumptions))
    if brief.run_notes.warnings:
        lines.append("- Warnings: " + "; ".join(brief.run_notes.warnings))
    lines.extend(
        [
            "",
            "## Methodology and limitations",
            "Counts are based on unique advertisements deduplicated by posting ID and classified from job titles as core, adjacent or non-match. "
            "Primary demand, compensation, skills and employer metrics use core matches only; adjacent occupations are disclosed separately and non-matches are excluded. "
            "Description-only mentions do not qualify for occupation matching. Salary percentiles use each core-match posting's advertised range midpoint; predicted, invalid or period-mismatched amounts are excluded. "
            "Skill counts match job titles and the provider-returned description text, count each skill at most once per posting, and include supporting posting IDs in JSON. "
            "For Adzuna, description text may be snippet-length or truncated, so observed skill frequencies can understate full job requirements. "
            "Hiring outlook is a directional posting-side judgement; this workflow does not observe candidate supply, applications, "
            "time-to-hire or placements. Employer totals count distinct employer labels in the full matched sample; the table shows only the top ten. ",
            "",
            (
                "Data source attribution: Adzuna API (live mode). Review Adzuna's API terms before using output for commercial purposes."
                if brief.metadata.data_mode == "live_api"
                else "Data source: synthetic demo fixtures. These records are not real job advertisements and are not evidence about real employers or current vacancies."
            ),
        ]
    )
    return "\n".join(lines)

