from talent_market_scout.config import Settings
from talent_market_scout.jobs_api import AdzunaClient


def test_demo_mode_returns_explicitly_synthetic_india_jobs():
    client = AdzunaClient(Settings(demo_mode=True))
    result = client.search_jobs("Data Analyst", "Bengaluru, Karnataka, India", "in", results_per_page=50)
    client.close()
    assert result["source"] == "DEMO_FIXTURE"
    assert result["is_synthetic"] is True
    assert len(result["postings"]) >= 15
    assert all(item["is_synthetic"] is True for item in result["postings"])


def test_demo_mode_returns_software_engineer_texas_sample():
    client = AdzunaClient(Settings(demo_mode=True))
    result = client.search_jobs("Software Engineer", "Austin, Texas, USA", "us", results_per_page=50)
    client.close()
    assert result["source"] == "DEMO_FIXTURE"
    assert len(result["postings"]) >= 10
    assert all("Texas" in item["location"] for item in result["postings"])
