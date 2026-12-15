"""Deterministic, auditable market calculations from core occupation-match job ads."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .jobs_api import posting_fingerprint


SKILL_PATTERNS: dict[str, tuple[str, ...]] = {
    # Programming, querying and analysis languages
    "Python": (r"\bpython\b",),
    "SQL": (r"\bsql\b",),
    "R": (r"\br programming\b", r"\blanguage r\b", r"\brstudio\b", r"\br\s+statistical\s+software\b"),
    "Java": (r"\bjava\b",),
    "JavaScript": (r"\bjavascript\b",),
    "TypeScript": (r"\btypescript\b",),
    "VBA": (r"\bvba\b", r"visual basic for applications"),
    "MATLAB": (r"\bmatlab\b",),

    # Spreadsheets, BI and reporting
    "Excel": (r"\bmicrosoft excel\b", r"\bexcel\b", r"\bvlookup\b", r"\bxlookup\b", r"\bpivot tables?\b"),
    "Power BI": (r"power\s*bi",),
    "Power Query": (r"\bpower query\b",),
    "DAX": (r"\bdax\b",),
    "Tableau": (r"\btableau\b",),
    "Looker": (r"\blooker(?: studio)?\b",),
    "Qlik Sense": (r"\bqlik(?: sense|view)?\b",),
    "Business Intelligence": (r"\bbusiness intelligence\b", r"\bbi reporting\b"),
    "Dashboarding": (r"\bdashboard(?:s|ing)?\b", r"\bexecutive dashboards?\b"),
    "KPI Reporting": (r"\bkpis?\b", r"\bkey performance indicators?\b"),
    "Google Analytics": (r"\bgoogle analytics\b", r"\bga4\b"),

    # Statistics and analytical methods
    "Statistical Analysis": (r"statistical analysis", r"statistical modell?ing", r"\bstatistics\b"),
    "Regression Analysis": (r"\bregression analysis\b", r"\blogistic regression\b", r"\blinear regression\b"),
    "A/B Testing": (r"\ba/b test(?:ing)?s?\b", r"\bab test(?:ing)?s?\b", r"\bexperimentation\b"),
    "Forecasting": (r"\bforecasting\b", r"\btime[- ]series\b"),
    "Data Visualization": (r"data visuali[sz]ation", r"visuali[sz]ation dashboard"),
    "Data Modeling": (r"\bdata modell?ing\b", r"\bdimensional modell?ing\b"),
    "Data Cleaning": (r"\bdata cleaning\b", r"\bdata cleansing\b", r"\bdata wrangling\b"),

    # Data platforms, warehouses and pipelines
    "PostgreSQL": (r"\bpostgres(?:ql)?\b",),
    "MySQL": (r"\bmysql\b",),
    "Microsoft SQL Server": (r"\bsql server\b", r"\bmssql\b", r"\bt-sql\b"),
    "Oracle Database": (r"\boracle database\b", r"\boracle sql\b", r"\bpl/sql\b"),
    "BigQuery": (r"\bbigquery\b", r"\bgoogle bigquery\b"),
    "Snowflake": (r"\bsnowflake\b",),
    "Amazon Redshift": (r"\bredshift\b",),
    "Databricks": (r"\bdatabricks\b",),
    "dbt": (r"\bdbt\b",),
    "Apache Spark": (r"\bspark\b", r"apache spark"),
    "Hadoop": (r"\bhadoop\b",),
    "Apache Airflow": (r"\bairflow\b",),
    "ETL": (r"\betl\b", r"extract(?:ion)? transform(?:ation)? load(?:ing)?"),
    "Data Warehousing": (r"\bdata warehouse\b", r"\bdata warehousing\b"),
    "Pandas": (r"\bpandas\b",),
    "NumPy": (r"\bnumpy\b", r"\bnp\."),

    # Enterprise applications and business systems
    "SAP": (r"\bsap\b",),
    "Salesforce": (r"\bsalesforce\b",),
    "ServiceMax": (r"\bservicemax\b",),
    "CRM": (r"\bcrm\b", r"customer relationship management"),
    "ERP": (r"\berp\b", r"enterprise resource planning"),

    # Software engineering, cloud and AI
    "React": (r"\breact(?:\.js)?\b",),
    "Node.js": (r"\bnode(?:\.js)?\b",),
    "AWS": (r"\baws\b", r"amazon web services"),
    "Microsoft Azure": (r"\bazure\b",),
    "Google Cloud": (r"\bgcp\b", r"google cloud"),
    "Docker": (r"\bdocker\b",),
    "Kubernetes": (r"\bkubernetes\b", r"\bk8s\b"),
    "Git": (r"\bgit\b", r"github"),
    "Machine Learning": (r"machine learning",),
    "Deep Learning": (r"deep learning",),
    "TensorFlow": (r"\btensorflow\b",),
    "PyTorch": (r"\bpytorch\b",),
    "Scikit-learn": (r"scikit.learn", r"sklearn"),
    "MongoDB": (r"\bmongodb\b",),
    "REST APIs": (r"\brest(?:ful)? api",),

    # Cross-functional capabilities
    "Communication": (r"communication skills", r"verbal and written communication"),
    "Stakeholder Management": (r"stakeholder management", r"stakeholder communication"),
    "Agile": (r"\bagile\b", r"scrum"),
}
_COMPILED_SKILLS = {
    skill: [re.compile(pattern, flags=re.IGNORECASE) for pattern in patterns]
    for skill, patterns in SKILL_PATTERNS.items()
}


def deduplicate_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for item in postings:
        key = posting_fingerprint(item)
        if key not in unique:
            unique[key] = {**item, "posting_id": str(item.get("posting_id") or key)}
    return list(unique.values())


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 2)


def _salary_midpoint(posting: dict[str, Any], target_period: str) -> tuple[float | None, str | None]:
    """Return an eligible advertised-pay midpoint and a deterministic exclusion reason."""
    low = posting.get("salary_min")
    high = posting.get("salary_max")
    if low is None and high is None:
        return None, "missing"
    if bool(posting.get("salary_is_predicted", False)):
        return None, "predicted"
    period = str(posting.get("salary_period") or target_period).lower()
    if period != target_period:
        return None, "period_mismatch"
    try:
        low_value = float(low) if low is not None else None
        high_value = float(high) if high is not None else None
        values = [value for value in (low_value, high_value) if value is not None]
        if not values or any(value <= 0 for value in values):
            return None, "invalid"
        if low_value is not None and high_value is not None and low_value > high_value:
            return None, "invalid"
        if low_value is not None and high_value is not None:
            return (low_value + high_value) / 2, None
        return values[0], None
    except (TypeError, ValueError):
        return None, "invalid"


def confidence_for_sample_size(count: int, total: int | None = None) -> str:
    """Conservative confidence based on evidence count and its share of the sample."""
    count = max(0, int(count))
    if total is not None and total > 0:
        share = count / total
        if count >= 30 and share >= 0.25:
            return "High"
        if count >= 10 and share >= 0.10:
            return "Medium"
        return "Low"
    if count >= 30:
        return "High"
    if count >= 10:
        return "Medium"
    return "Low"


def compute_market_metrics(
    postings: list[dict[str, Any]],
    currency: str,
    salary_period: str = "annual",
) -> dict[str, Any]:
    """Compute traceable counts, pay statistics, employers and skill support IDs."""
    postings = deduplicate_postings(postings)
    total = len(postings)
    now = datetime.now(timezone.utc)
    dated: list[datetime] = []
    future_dated = 0
    for item in postings:
        raw = item.get("posted_at")
        if not raw:
            continue
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
            dated.append(dt)
            if (dt - now).total_seconds() > 86400:
                future_dated += 1
        except (ValueError, TypeError):
            continue

    salaries: list[float] = []
    salary_ids: list[str] = []
    salary_records: list[tuple[float, str]] = []
    salary_observations: list[dict[str, Any]] = []
    salary_period_assumed = False
    salary_exclusions: Counter[str] = Counter()
    for posting in postings:
        midpoint, reason = _salary_midpoint(posting, salary_period)
        if midpoint is not None:
            posting_id = str(posting.get("posting_id", ""))
            salaries.append(midpoint)
            salary_ids.append(posting_id)
            salary_records.append((midpoint, posting_id))
            salary_observations.append({
                "posting_id": posting_id,
                "midpoint": round(midpoint, 2),
                "salary_min": posting.get("salary_min"),
                "salary_max": posting.get("salary_max"),
                "period": salary_period,
                "period_is_assumed": (
                    posting.get("salary_period_source") == "configured_assumption"
                    or (posting.get("source") == "Adzuna" and not posting.get("salary_period_source"))
                ),
            })
            if posting.get("salary_period_source") == "configured_assumption" or (
                posting.get("source") == "Adzuna" and not posting.get("salary_period_source")
            ):
                salary_period_assumed = True
        elif reason:
            salary_exclusions[reason] += 1

    salary_count = len(salaries)
    distribution_ready = salary_count >= 5
    disclosure = round((salary_count / total * 100), 1) if total else 0.0

    # Tukey's 1.5×IQR rule flags unusual disclosed values for human review.
    # Flagged values remain in the descriptive statistics; no salary is silently removed.
    outlier_details: list[dict[str, Any]] = []
    if salary_count >= 5:
        q1 = _percentile(salaries, 0.25)
        q3 = _percentile(salaries, 0.75)
        if q1 is not None and q3 is not None and q3 > q1:
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr
            for midpoint, posting_id in salary_records:
                if midpoint < lower_fence:
                    outlier_details.append({
                        "posting_id": posting_id,
                        "midpoint": round(midpoint, 2),
                        "direction": "below_lower_fence",
                        "lower_fence": round(lower_fence, 2),
                        "upper_fence": round(upper_fence, 2),
                    })
                elif midpoint > upper_fence:
                    outlier_details.append({
                        "posting_id": posting_id,
                        "midpoint": round(midpoint, 2),
                        "direction": "above_upper_fence",
                        "lower_fence": round(lower_fence, 2),
                        "upper_fence": round(upper_fence, 2),
                    })
    salary_stats = {
        "currency": currency,
        "period": salary_period,
        "disclosed_postings": salary_count,
        "total_postings": total,
        "disclosure_share_percent": disclosure,
        # Do not publish a market distribution from fewer than five salary observations.
        "minimum": round(min(salaries), 2) if distribution_ready else None,
        "percentile_25": _percentile(salaries, 0.25) if distribution_ready else None,
        "median": _percentile(salaries, 0.50) if distribution_ready else None,
        "percentile_75": _percentile(salaries, 0.75) if distribution_ready else None,
        "maximum": round(max(salaries), 2) if distribution_ready else None,
        "salary_observations": salary_observations,
        "distribution_statistics_withheld": bool(0 < salary_count < 5),
        "minimum_observations_for_distribution": 5,
        "statistic_basis": "Per-posting midpoint of non-predicted advertised salary ranges; distribution statistics are shown only when at least five comparable records are available; period-mismatched records excluded",
        "excluded_salary_records": salary_exclusions["predicted"] + salary_exclusions["period_mismatch"] + salary_exclusions["invalid"],
        "predicted_postings_excluded": salary_exclusions["predicted"],
        "period_mismatch_postings_excluded": salary_exclusions["period_mismatch"],
        "invalid_salary_postings_excluded": salary_exclusions["invalid"],
        "missing_salary_postings": salary_exclusions["missing"],
        "supporting_posting_ids": salary_ids,
        "salary_period_is_assumed": salary_period_assumed,
        "salary_period_note": (
            f"The configured pay-period assumption is {salary_period}; Adzuna search results do not provide per-posting pay-period metadata. Verify the original listing before using these pay-period comparisons."
            if salary_period_assumed else ""
        ),
        "statistical_outlier_postings": len(outlier_details),
        "statistical_outlier_posting_ids": [item["posting_id"] for item in outlier_details],
        "statistical_outlier_details": outlier_details,
        "outlier_detection_method": "Tukey 1.5×IQR; flagged values are retained pending manual verification" if outlier_details else "Tukey 1.5×IQR; no outliers flagged or fewer than five salary records",
    }

    employers = Counter(
        str(item.get("company") or "Not disclosed")
        for item in postings
        if str(item.get("company") or "Not disclosed").lower() not in {"not disclosed", "unknown", ""}
    )
    distinct_employer_count = len(employers)
    top_employers = [
        {"employer": name, "posting_count": count}
        for name, count in employers.most_common(10)
    ]

    skill_counts: Counter[str] = Counter()
    skill_ids: dict[str, list[str]] = {skill: [] for skill in SKILL_PATTERNS}
    for posting in postings:
        text = f"{posting.get('title', '')} {posting.get('description', '')}"
        posting_id = str(posting.get("posting_id", ""))
        for skill, patterns in _COMPILED_SKILLS.items():
            if any(pattern.search(text) for pattern in patterns):
                skill_counts[skill] += 1
                skill_ids[skill].append(posting_id)

    skills = [
        {
            "skill": skill,
            "posting_count": count,
            "share_of_postings": round((count / total * 100), 1) if total else 0.0,
            "supporting_posting_ids": skill_ids[skill][:100],
        }
        for skill, count in skill_counts.most_common(15)
    ]

    recent_30 = 0
    for dt in dated:
        age_days = (now - dt).total_seconds() / 86400
        if 0 <= age_days <= 30:
            recent_30 += 1

    titles = Counter(str(item.get("title") or "Unknown") for item in postings)
    warnings: list[str] = []
    if salary_exclusions["predicted"]:
        warnings.append(
            f"Excluded {salary_exclusions['predicted']} predicted salary estimate(s) from advertised-pay statistics."
        )
    if salary_exclusions["period_mismatch"]:
        warnings.append(
            f"Excluded {salary_exclusions['period_mismatch']} salary record(s) with a pay period different from {salary_period}."
        )
    if salary_exclusions["invalid"]:
        warnings.append(f"Excluded {salary_exclusions['invalid']} invalid or non-positive salary record(s).")
    if salary_exclusions["missing"]:
        warnings.append(f"{salary_exclusions['missing']} core-match posting(s) had no salary values.")
    if total and salary_count == 0:
        warnings.append("No non-predicted, comparable advertised salary records were available in the core-match sample.")
    elif 0 < salary_count < 5:
        warnings.append(
            f"Only {salary_count} non-predicted salary observation(s) were available; distribution percentiles and market-range statistics are withheld because fewer than five comparable records are available."
        )
    if future_dated:
        warnings.append(f"{future_dated} posting(s) have publication dates more than 24 hours in the future; they are not counted as recent.")
    if salary_period_assumed:
        warnings.append(
            f"Pay period '{salary_period}' is a configured assumption because Adzuna search results do not provide per-posting pay-period metadata; verify original listings."
        )
    for outlier in outlier_details:
        warnings.append(
            "Potential salary outlier flagged by the Tukey 1.5×IQR rule and retained in calculations pending manual verification: "
            f"{outlier['posting_id']} ({outlier['midpoint']:,.2f} {currency} per {salary_period})."
        )
    if any(item.get("source") == "Adzuna" for item in postings):
        warnings.append(
            "Skill frequencies are observed mentions in job titles and Adzuna-returned description text, which may be snippet-length or truncated; counts may understate full job requirements."
        )

    return {
        "posting_count": total,
        "dated_postings": len(dated),
        "postings_created_last_30_days": recent_30,
        "recent_share_percent": round(recent_30 / len(dated) * 100, 1) if dated else None,
        "future_dated_postings": future_dated,
        "top_employers": top_employers,
        "distinct_employer_count": distinct_employer_count,
        "compensation": salary_stats,
        "skills": skills,
        "most_common_titles": [{"title": title, "count": count} for title, count in titles.most_common(8)],
        "salary_supporting_posting_ids": salary_ids,
        "skill_supporting_posting_ids": {skill: ids[:100] for skill, ids in skill_ids.items() if ids},
        "data_quality_warnings": warnings,
    }
