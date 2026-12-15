import json

import httpx
import pytest

from talent_market_scout.config import Settings
from talent_market_scout.jobs_api import AdzunaClient, JobAPIError


def test_retries_temporary_503_and_returns_success(monkeypatch):
    calls = {"count": 0}

    def handler(request):
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(503, text="<html><title>Temporarily unavailable</title></html>", request=request)
        return httpx.Response(200, json={"results": [], "count": 0}, request=request)

    monkeypatch.setattr("talent_market_scout.jobs_api.time.sleep", lambda _: None)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        adzuna_app_id="test-id",
        adzuna_app_key="test-key",
        adzuna_max_retries=2,
    )
    api = AdzunaClient(settings, client=client)
    result = api.search_jobs("Software Engineer", "Texas, USA", "us")
    assert calls["count"] == 2
    assert result["postings"] == []
    client.close()


def test_final_503_error_is_sanitized_and_bounded(monkeypatch):
    def handler(request):
        return httpx.Response(
            503,
            text="<html><head><title>Uh oh</title></head><body>Service unavailable</body></html>",
            request=request,
        )

    monkeypatch.setattr("talent_market_scout.jobs_api.time.sleep", lambda _: None)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        adzuna_app_id="test-id",
        adzuna_app_key="test-key",
        adzuna_max_retries=1,
    )
    api = AdzunaClient(settings, client=client)
    with pytest.raises(JobAPIError) as exc:
        api.search_jobs("Software Engineer", "Texas, USA", "us")
    message = str(exc.value)
    assert "HTTP 503" in message
    assert "<html>" not in message
    assert "Service unavailable" in message
    client.close()
