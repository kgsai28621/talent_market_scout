from talent_market_scout.analytics import compute_market_metrics, deduplicate_postings


def posting(pid, **kwargs):
    base = {
        "posting_id": pid,
        "title": "Data Analyst",
        "company": "Acme",
        "location": "Bengaluru, India",
        "description": "Python, PostgreSQL and SQL. Python required.",
        "posted_at": "2026-12-10T00:00:00Z",
        "salary_min": 800000,
        "salary_max": 1200000,
        "salary_is_predicted": False,
        "salary_period": "annual",
    }
    base.update(kwargs)
    return base


def test_deduplicate_by_posting_id():
    items = [posting("x"), posting("x", company="Different company"), posting("y")]
    assert len(deduplicate_postings(items)) == 2


def test_skill_count_is_once_per_posting_and_aliases_merge():
    items = [
        posting("x", description="Postgres SQL PostgreSQL Python Python"),
        posting("y", description="PostgreSQL and Python"),
    ]
    metrics = compute_market_metrics(items, "INR", "annual")
    values = {item["skill"]: item["posting_count"] for item in metrics["skills"]}
    assert values["PostgreSQL"] == 2
    assert values["SQL"] == 1
    assert values["Python"] == 2


def test_salary_metrics_exclude_predicted_and_period_mismatch():
    items = [
        posting("a", salary_min=800000, salary_max=1200000),
        posting("b", salary_min=1000000, salary_max=1400000),
        posting("c", salary_min=900000, salary_max=1300000, salary_is_predicted=True),
        posting("d", salary_min=40, salary_max=50, salary_period="hourly"),
        posting("e", salary_min=None, salary_max=None),
    ]
    metrics = compute_market_metrics(items, "INR", "annual")
    salary = metrics["compensation"]
    assert salary["disclosed_postings"] == 2
    assert salary["excluded_salary_records"] == 2
    assert salary["median"] is None
    assert salary["percentile_25"] is None
    assert salary["percentile_75"] is None
    assert salary["distribution_statistics_withheld"] is True  # Two records are below the minimum of five.
    assert salary["disclosure_share_percent"] == 40.0
    assert salary["predicted_postings_excluded"] == 1
    assert salary["period_mismatch_postings_excluded"] == 1
    assert salary["missing_salary_postings"] == 1


def test_empty_market_does_not_invent_salary_or_skills():
    metrics = compute_market_metrics([], "INR", "annual")
    assert metrics["posting_count"] == 0
    assert metrics["compensation"]["median"] is None
    assert metrics["skills"] == []
    assert metrics["top_employers"] == []


def test_skill_evidence_ids_match_the_skill_count():
    items = [
        posting("a", description="SQL and Python required"),
        posting("b", description="PostgreSQL required"),
        posting("c", description="Excel required"),
    ]
    metrics = compute_market_metrics(items, "INR", "annual")
    sql = next(item for item in metrics["skills"] if item["skill"] == "SQL")
    postgres = next(item for item in metrics["skills"] if item["skill"] == "PostgreSQL")
    assert sql["posting_count"] == len(sql["supporting_posting_ids"]) == 1
    assert postgres["posting_count"] == len(postgres["supporting_posting_ids"]) == 1


def test_confidence_uses_skill_evidence_not_entire_sample():
    from talent_market_scout.analytics import confidence_for_sample_size
    assert confidence_for_sample_size(3, 49) == "Low"
    assert confidence_for_sample_size(15, 49) == "Medium"
    assert confidence_for_sample_size(35, 49) == "High"


def test_employer_count_includes_all_distinct_labels_not_only_top_ten():
    items = [posting(f"p{i}", company=f"Employer {i}") for i in range(13)]
    metrics = compute_market_metrics(items, "USD", "annual")
    assert metrics["distinct_employer_count"] == 13
    assert len(metrics["top_employers"]) == 10


def test_salary_outlier_is_flagged_but_retained_and_linked_to_source():
    salary_values = [
        ("a", 104000),
        ("b", 156000),
        ("c", 20800),
        ("d", 140000),
        ("e", 147760),
        ("f", 187179),
        ("g", 139300),
    ]
    items = [
        posting(pid, salary_min=value, salary_max=value, salary_is_predicted=False, source="Adzuna")
        for pid, value in salary_values
    ]
    metrics = compute_market_metrics(items, "USD", "annual")
    salary = metrics["compensation"]
    assert salary["disclosed_postings"] == 7
    assert salary["minimum"] == 20800
    assert salary["statistical_outlier_postings"] == 1
    assert salary["statistical_outlier_posting_ids"] == ["c"]
    assert "retained" in salary["outlier_detection_method"]
    assert salary["salary_period_is_assumed"] is True
    assert any("Potential salary outlier" in warning for warning in metrics["data_quality_warnings"])


def test_adzuna_description_snippet_limitation_is_reported():
    metrics = compute_market_metrics(
        [posting("snippet-1", source="Adzuna", description="React and Java")],
        "USD",
        "annual",
    )
    assert any("snippet-length or truncated" in warning for warning in metrics["data_quality_warnings"])



def test_expanded_data_analyst_skill_taxonomy_detects_business_tools_and_methods():
    items = [
        posting(
            "da-1",
            title="Data Analyst",
            description=(
                "Advanced Microsoft Excel, VLOOKUP, pivot tables, Power BI, DAX, Power Query, "
                "Tableau, SQL Server, SAP, Salesforce, ServiceMax, KPI dashboards, data modeling, "
                "data cleaning, A/B testing, BigQuery and Google Analytics GA4."
            ),
        ),
        posting(
            "da-2",
            title="Senior Data Analyst",
            description="Excel and Power BI, PostgreSQL, Tableau, Salesforce and statistical analysis.",
        ),
    ]
    metrics = compute_market_metrics(items, "INR", "annual")
    values = {skill: len(ids) for skill, ids in metrics["skill_supporting_posting_ids"].items()}
    for skill in (
        "Power Query", "DAX", "Microsoft SQL Server",
        "SAP", "ServiceMax", "KPI Reporting", "Data Modeling", "Data Cleaning",
        "A/B Testing", "BigQuery", "Google Analytics", "Statistical Analysis", "PostgreSQL",
    ):
        assert values.get(skill, 0) == 1, (skill, values)
    assert values["Excel"] == 2
    assert values["Power BI"] == 2
    assert values["Tableau"] == 2
    assert values["Salesforce"] == 2


def test_skill_taxonomy_does_not_detect_r_from_ordinary_words():
    metrics = compute_market_metrics(
        [posting("no-r", description="Analyst supports reporting, customer relations and operations.")],
        "INR",
        "annual",
    )
    assert "R" not in {item["skill"] for item in metrics["skills"]}


def test_single_salary_observation_is_reported_without_market_percentiles():
    metrics = compute_market_metrics(
        [posting("only-salary", salary_min=700000, salary_max=700000, source="Adzuna", salary_period_source="configured_assumption")],
        "INR",
        "annual",
    )
    salary = metrics["compensation"]
    assert salary["disclosed_postings"] == 1
    assert salary["median"] is None
    assert salary["percentile_25"] is None
    assert salary["percentile_75"] is None
    assert salary["minimum"] is None
    assert salary["maximum"] is None
    assert salary["distribution_statistics_withheld"] is True
    assert salary["salary_observations"] == [{
        "posting_id": "only-salary",
        "midpoint": 700000.0,
        "salary_min": 700000,
        "salary_max": 700000,
        "period": "annual",
        "period_is_assumed": True,
    }]
    assert any("fewer than five" in warning for warning in metrics["data_quality_warnings"])
