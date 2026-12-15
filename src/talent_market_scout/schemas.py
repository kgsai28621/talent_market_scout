"""Pydantic schemas used for model output and persisted market briefs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class IntakeAssessment(StrictModel):
    is_clear: bool = Field(description="True only when role and geography are actionable.")
    questions: list[str] = Field(default_factory=list, max_length=3)
    rationale: str = Field(description="Brief explanation of ambiguity or clarity.")


class SearchPlan(StrictModel):
    title_variants: list[str] = Field(min_length=1, max_length=5)
    location: str
    country_code: str = Field(min_length=2, max_length=2)
    date_range_days: int = Field(default=30, ge=1, le=365)
    results_per_page: int = Field(default=25, ge=1, le=50)
    desired_postings: int = Field(default=50, ge=1, le=500)
    rationale: str


class ClarificationResolution(StrictModel):
    role: str | None = None
    location: str | None = None
    seniority: str | None = None
    work_mode: str | None = None
    country_code: str | None = Field(default=None, min_length=2, max_length=2)
    assumptions: list[str] = Field(default_factory=list)


class BatchAnalysis(StrictModel):
    demand_observation: str = Field(description="What this batch suggests about hiring demand.")
    compensation_observation: str = Field(description="What the disclosed pay data suggests; avoid unsupported numbers.")
    skill_themes: list[str] = Field(default_factory=list, max_length=15)
    data_quality_warnings: list[str] = Field(default_factory=list, max_length=10)
    caveats: list[str] = Field(default_factory=list, max_length=10)



class TopEmployer(StrictModel):
    employer: str
    posting_count: int = Field(ge=0)


class SkillDemand(StrictModel):
    skill: str
    posting_count: int = Field(ge=0)
    share_of_postings: float = Field(ge=0, le=100)
    supporting_posting_ids: list[str] = Field(default_factory=list)


class SalaryStatistics(StrictModel):
    currency: str
    period: str
    disclosed_postings: int = Field(ge=0)
    total_postings: int = Field(ge=0)
    disclosure_share_percent: float = Field(ge=0, le=100)
    minimum: float | None = None
    percentile_25: float | None = None
    median: float | None = None
    percentile_75: float | None = None
    maximum: float | None = None
    salary_observations: list[dict] = Field(default_factory=list)
    distribution_statistics_withheld: bool = False
    minimum_observations_for_distribution: int = 5
    statistic_basis: str = "Per-posting midpoint of disclosed salary ranges"
    excluded_salary_records: int = 0
    predicted_postings_excluded: int = 0
    period_mismatch_postings_excluded: int = 0
    invalid_salary_postings_excluded: int = 0
    missing_salary_postings: int = 0
    salary_period_is_assumed: bool = False
    salary_period_note: str = ""
    statistical_outlier_postings: int = 0
    statistical_outlier_posting_ids: list[str] = Field(default_factory=list)
    statistical_outlier_details: list[dict] = Field(default_factory=list)
    outlier_detection_method: str = ""


class Insight(StrictModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    evidence_postings: int = Field(ge=0)
    rationale: str
    supporting_posting_ids: list[str] = Field(default_factory=list)


class Recommendations(StrictModel):
    suggested_job_title: str
    salary_band: str
    salary_band_basis: str
    top_skills_to_highlight: list[str]
    job_description_guidance: list[str] = Field(default_factory=list)


class RunNotes(StrictModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_received: dict[str, str] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    searches_performed: list[str] = Field(default_factory=list)
    search_retries: int = 0
    postings_retrieved: int = 0
    postings_analysed: int = 0
    postings_rejected: int = 0
    batch_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class ReportMetadata(StrictModel):
    generated_at_utc: str
    role: str
    location: str
    country_code: str
    data_source: str
    data_mode: Literal["live_api", "synthetic_demo"]
    currency: str
    salary_period: str
    posting_count_scope: str = "Unique core occupation-match postings retrieved and analysed; adjacent occupations are disclosed separately; not a census of all vacancies"


class MarketBrief(StrictModel):
    metadata: ReportMetadata
    summary: str
    demand_volume: dict
    compensation: SalaryStatistics
    skills: list[SkillDemand]
    top_employers: list[TopEmployer]
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str
    run_notes: RunNotes
