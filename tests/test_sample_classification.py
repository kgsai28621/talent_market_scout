"""Integrity checks for the committed offline-rebuilt live sample partitions."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(sample: str, filename: str):
    return json.loads((ROOT / "samples" / sample / filename).read_text(encoding="utf-8"))


def test_live_sample_partitions_cover_raw_postings_without_overlap():
    for sample in ("clear_request", "ambiguous_request"):
        raw = _load(sample, "raw_postings.json")
        core = _load(sample, "postings.json")
        adjacent = _load(sample, "adjacent_postings.json")
        non_match = _load(sample, "rejected_postings.json")

        raw_ids = {str(item.get("posting_id")) for item in raw}
        core_ids = {str(item.get("posting_id")) for item in core}
        adjacent_ids = {str(item.get("posting_id")) for item in adjacent}
        non_match_ids = {str(item.get("posting_id")) for item in non_match}

        assert len(raw_ids) == len(raw)
        assert core_ids.isdisjoint(adjacent_ids)
        assert core_ids.isdisjoint(non_match_ids)
        assert adjacent_ids.isdisjoint(non_match_ids)
        assert core_ids | adjacent_ids | non_match_ids == raw_ids
        assert all(item.get("relevance_class") == "core" for item in core)
        assert all(item.get("relevance_class") == "adjacent" for item in adjacent)
        assert all(item.get("relevance_class") == "non_match" for item in non_match)


def test_data_analyst_sample_keeps_reporting_analyst_roles_adjacent():
    adjacent = _load("clear_request", "adjacent_postings.json")
    titles = [str(item.get("title", "")).casefold() for item in adjacent]
    assert any("accounting" in title and "reporting analyst" in title for title in titles)
    assert any("transaction reporting analyst" in title for title in titles)


def test_rebuilt_sample_reports_use_core_counts_for_salary_denominators():
    for sample in ("clear_request", "ambiguous_request"):
        brief = _load(sample, "brief.json")
        core = _load(sample, "postings.json")
        assert brief["compensation"]["total_postings"] == len(core)
        assert "unique_postings_retrieved" not in brief["demand_volume"]
        assert brief["demand_volume"]["unique_core_postings_analysed"] == len(core)
        assert brief["demand_volume"]["adjacent_match_postings"] == len(_load(sample, "adjacent_postings.json"))


def test_latest_live_samples_flag_mixed_software_occupation_titles_as_adjacent():
    core = _load("ambiguous_request", "postings.json")
    adjacent = _load("ambiguous_request", "adjacent_postings.json")
    mixed_ids = {
        "adzuna:6004381209",  # Software Engineer / Data Scientist
        "adzuna:6004381133",  # Data Warehouse Developer / Software Engineer
    }
    assert mixed_ids.isdisjoint({str(item.get("posting_id")) for item in core})
    adjacent_by_id = {str(item.get("posting_id")): item for item in adjacent}
    assert mixed_ids.issubset(adjacent_by_id)
    assert all("adjacent occupation rule" in adjacent_by_id[pid]["relevance_reason"] for pid in mixed_ids)


def test_latest_clear_sample_withholds_distribution_from_one_salary_observation():
    brief = _load("clear_request", "brief.json")
    salary = brief["compensation"]
    assert salary["disclosed_postings"] == 1
    assert salary["median"] is None
    assert salary["percentile_25"] is None
    assert salary["percentile_75"] is None
    assert salary["distribution_statistics_withheld"] is True
    assert salary["salary_observations"][0]["midpoint"] == 700000.0
    assert brief["recommendations"]["salary_band"] == "Not enough disclosed salary data"
