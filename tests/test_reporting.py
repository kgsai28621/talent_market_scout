from talent_market_scout.analytics import compute_market_metrics
from talent_market_scout.config import Settings
from talent_market_scout.reporting import build_market_brief, render_markdown


def _posting(pid, company):
    return {
        "posting_id": pid,
        "title": "Software Engineer",
        "company": company,
        "location": "Texas, USA",
        "description": "Python and REST APIs",
        "source": "Adzuna",
        "salary_min": None,
        "salary_max": None,
        "salary_is_predicted": False,
        "posted_at": "2026-12-10T00:00:00Z",
    }


def test_report_uses_full_employer_count_and_explains_snippet_limitations():
    postings = [_posting(f"p{i}", f"Employer {i}") for i in range(13)]
    metrics = compute_market_metrics(postings, "USD", "annual")
    settings = Settings(demo_mode=False, adzuna_default_salary_period="annual")
    state = {
        "role": "Software Engineer",
        "location": "Texas, USA",
        "country_code": "us",
        "currency": "USD",
        "postings": postings,
        "raw_postings": postings,
        "rejected_postings": [],
        "search_queries": ["Software Engineer"],
        "search_warnings": [],
        "assumptions": [],
        "clarification_questions": [],
        "clarification_answers": {},
        "search_attempts": 0,
        "search_plan": {"country_code": "us"},
    }
    brief = build_market_brief(state, settings, metrics, [])
    markdown = render_markdown(brief)
    assert brief.demand_volume["distinct_employer_labels"] == 13
    assert "across 13 distinct employer labels" in brief.hiring_outlook_reason
    assert "snippet-length or truncated" in markdown



def test_adjacent_occupations_are_disclosed_but_excluded_from_primary_metrics():
    core = [_posting("core-1", "Core Co"), _posting("core-2", "Core Two")]
    adjacent = [{
        "posting_id": "adj-1",
        "title": "Business Intelligence Analyst",
        "company": "Adjacent Co",
        "location": "Bengaluru, India",
        "description": "SQL and Tableau",
    }]
    raw = core + adjacent
    metrics = compute_market_metrics(core, "INR", "annual")
    state = {
        "role": "Data Analyst",
        "location": "Bengaluru, India",
        "country_code": "in",
        "currency": "INR",
        "postings": core,
        "adjacent_postings": adjacent,
        "raw_postings": raw,
        "rejected_postings": [],
        "search_queries": ["Data Analyst"],
        "search_warnings": [],
        "assumptions": [],
        "clarification_questions": [],
        "clarification_answers": {},
        "search_attempts": 0,
        "search_plan": {"country_code": "in"},
    }
    settings = Settings(demo_mode=False, adzuna_default_salary_period="annual")
    brief = build_market_brief(state, settings, metrics, [])
    markdown = render_markdown(brief)
    assert brief.demand_volume["unique_core_postings_analysed"] == 2
    assert brief.demand_volume["adjacent_match_postings"] == 1
    assert brief.demand_volume["classified_relevant_postings"] == 3
    assert brief.compensation.total_postings == 2
    assert brief.demand_volume["distinct_employer_labels"] == 2
    assert "Business Intelligence Analyst" in markdown
    assert "excluded from primary metrics" in markdown


def test_single_salary_observation_does_not_appear_as_market_median_or_band():
    posting = _posting("one-salary", "One Employer")
    posting.update({
        "salary_min": 700000,
        "salary_max": 700000,
        "salary_is_predicted": False,
        "salary_period_source": "configured_assumption",
    })
    metrics = compute_market_metrics([posting], "INR", "annual")
    state = {
        "role": "Data Analyst",
        "location": "Bengaluru, India",
        "country_code": "in",
        "currency": "INR",
        "postings": [posting],
        "raw_postings": [posting],
        "rejected_postings": [],
        "search_queries": ["Data Analyst"],
        "search_warnings": [],
        "assumptions": [],
        "clarification_questions": [],
        "clarification_answers": {},
        "search_attempts": 0,
        "search_plan": {"country_code": "in"},
    }
    brief = build_market_brief(state, Settings(demo_mode=False, adzuna_default_salary_period="annual"), metrics, [])
    markdown = render_markdown(brief)
    assert brief.compensation.median is None
    assert brief.compensation.percentile_25 is None
    assert brief.recommendations.salary_band == "Not enough disclosed salary data"
    assert "One non-predicted salary advertisement was identified: 700,000 INR" in brief.summary
    assert "Individual advertised salary observations (not a market range)" in markdown
    assert "one-salary" in markdown
    assert "sample median is 700,000" not in brief.summary
    assert "unique_core_postings_analysed" in brief.model_dump_json()
    assert "unique_postings_retrieved" not in brief.demand_volume
