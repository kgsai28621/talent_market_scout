from talent_market_scout.relevance import (
    canonicalize_role,
    classify_posting_title,
    classify_and_filter_postings,
    filter_role_relevant_postings,
    match_posting_title,
    normalize_location_scope,
    search_variants_for_role,
)


def test_software_specialization_is_canonical_and_search_terms_are_constrained():
    assert canonicalize_role("software") == "Software Engineer"
    assert match_posting_title("Senior Software Engineer", "Senior Software Engineer")[0]
    assert search_variants_for_role("Senior Software Engineer")[0] == "Senior Software Engineer"
    variants = search_variants_for_role("Software Engineer", ["Engineering Specialist", "Software Developer"])
    assert "Engineering Specialist" not in variants
    assert "Software Developer" in variants


def test_software_engineer_title_rules_reject_adjacent_occupations():
    titles = [
        ("Associate Engineer, Software Engineering", True),
        ("Lead Software Engineer - Java", True),
        ("Senior Hardware Engineer", False),
        ("Data Platform Engineering Lead", False),
        ("Senior Software Engineering Manager", False),
        ("Frontend Engineer - AI Trainer", False),
        ("Spanish Interpreters - Dallas, TX", False),
        ("Senior Boomi Developer", False),
    ]
    for title, expected in titles:
        assert match_posting_title(title, "Software Engineer")[0] is expected


def test_data_analyst_title_rules_exclude_data_scientist_and_data_engineer():
    assert match_posting_title("Clinical Data Analyst II", "Data Analyst")[0]
    assert match_posting_title("Business Intelligence Analyst", "Data Analyst")[0]
    assert not match_posting_title("Senior Data Scientist", "Data Analyst")[0]
    assert not match_posting_title("Data Platform Engineer", "Data Analyst")[0]
    assert not match_posting_title("Senior Finance Operations Specialist", "Data Analyst")[0]


def test_filter_returns_auditable_rejection_reasons():
    postings = [
        {"posting_id": "1", "title": "Software Engineer", "company": "A"},
        {"posting_id": "2", "title": "Clinical Pharmacist", "company": "B"},
    ]
    relevant, rejected = filter_role_relevant_postings(postings, "Software Engineer")
    assert [item["posting_id"] for item in relevant] == ["1"]
    assert rejected[0]["posting_id"] == "2"
    assert "does not match" in rejected[0]["reason"]


def test_statewide_texas_answer_is_normalized():
    assert normalize_location_scope("all of Texas") == "Texas, USA"



def test_data_analyst_titles_are_split_into_core_adjacent_and_non_match():
    cases = [
        ("Data Analyst", "core"),
        ("Senior Analyst/Associate - Data Analyst", "core"),
        ("SC Business Intelligence Analyst", "adjacent"),
        ("BI Analyst", "adjacent"),
        ("Accounting and Reporting Analyst (General Accounting)", "adjacent"),
        ("Trade & Transaction Reporting Analyst", "adjacent"),
        ("Service Master Data Analyst", "adjacent"),
        ("Senior Data Scientist", "non_match"),
        ("Data Platform Engineer", "non_match"),
    ]
    for title, expected in cases:
        actual, reason = classify_posting_title(title, "Data Analyst")
        assert actual == expected, (title, actual, reason)
        assert reason


def test_software_engineer_titles_have_separate_adjacent_signals():
    assert classify_posting_title("Senior Software Engineer", "Software Engineer")[0] == "core"
    assert classify_posting_title("Software Development Engineer II", "Software Engineer")[0] == "core"
    assert classify_posting_title("Python Backend Engineer", "Software Engineer")[0] == "adjacent"
    assert classify_posting_title("Full Stack Developer", "Software Engineer")[0] == "adjacent"
    assert classify_posting_title("SDET - Software Development Engineer in Test", "Software Engineer")[0] == "adjacent"
    assert classify_posting_title("Spanish Interpreter", "Software Engineer")[0] == "non_match"


def test_classifier_returns_three_auditable_buckets():
    posts = [
        {"posting_id": "1", "title": "Data Analyst"},
        {"posting_id": "2", "title": "Business Intelligence Analyst"},
        {"posting_id": "3", "title": "Clinical Pharmacist"},
    ]
    core, adjacent, non_match = classify_and_filter_postings(posts, "Data Analyst")
    assert [x["posting_id"] for x in core] == ["1"]
    assert [x["posting_id"] for x in adjacent] == ["2"]
    assert [x["posting_id"] for x in non_match] == ["3"]
    assert core[0]["relevance_class"] == "core"
    assert adjacent[0]["relevance_class"] == "adjacent"
    assert non_match[0]["relevance_class"] == "non_match"


def test_mixed_occupation_titles_are_adjacent_not_core():
    mixed_titles = [
        "Junior Software Engineer (Git)/Junior Data Scientist – Remote",
        "Junior Data Warehouse Developer/Junior Software Engineer – Remote",
    ]
    for title in mixed_titles:
        classification, reason = classify_posting_title(title, "Software Engineer")
        assert classification == "adjacent", (title, classification, reason)
        assert "adjacent occupation rule" in reason
