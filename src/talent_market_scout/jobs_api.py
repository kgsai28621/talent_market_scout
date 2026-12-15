"""Adzuna API client and deterministic offline-fixture adapter."""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import PROJECT_ROOT, Settings


class JobAPIError(RuntimeError):
    """Raised when the configured job provider cannot be queried."""


COUNTRY_CURRENCY = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nz": "NZD",
    "sg": "SGD",
    "za": "ZAR",
    "pl": "PLN",
    "br": "BRL",
    "at": "EUR",
}


class AdzunaClient:
    """Small, defensive wrapper around Adzuna's public job-search API.

    The demo adapter intentionally serves synthetic fixture records. Every record
    carries ``source='DEMO_FIXTURE'`` and ``is_synthetic=True`` so it cannot be
    mistaken for evidence from a real employer or job advertisement.
    """

    API_ROOT = "https://api.adzuna.com/v1/api"

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.settings = settings
        self._client = client or httpx.Client(timeout=settings.adzuna_timeout_seconds)
        self._owns_client = client is None
        self._fixtures = self._load_fixtures()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _load_fixtures(self) -> list[dict[str, Any]]:
        fixture_path = PROJECT_ROOT / "fixtures" / "demo_postings.json"
        if not fixture_path.exists():
            return []
        try:
            return json.loads(fixture_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

    def search_jobs(
        self,
        query: str,
        location: str,
        country_code: str,
        page: int = 1,
        results_per_page: int | None = None,
        max_days_old: int | None = None,
    ) -> dict[str, Any]:
        """Search jobs and return normalized postings plus provider metadata."""
        query = query.strip()
        location = location.strip()
        country_code = country_code.strip().lower()
        if not query:
            raise JobAPIError("Search query cannot be empty.")
        if len(country_code) != 2:
            raise JobAPIError("country_code must be a two-letter Adzuna country code.")
        page = max(1, min(int(page), 50))
        per_page = max(1, min(int(results_per_page or self.settings.adzuna_results_per_page), 50))
        days = max(1, int(max_days_old or self.settings.adzuna_max_days_old))

        if self.settings.demo_mode:
            return self._search_demo(query, location, country_code, page, per_page)

        if not self.settings.adzuna_app_id or not self.settings.adzuna_app_key:
            raise JobAPIError(
                "Adzuna credentials are missing. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env, "
                "or set DEMO_MODE=true to run the clearly-labelled synthetic demo."
            )

        url = f"{self.API_ROOT}/jobs/{country_code}/search/{page}"
        params = {
            "app_id": self.settings.adzuna_app_id,
            "app_key": self.settings.adzuna_app_key,
            "results_per_page": per_page,
            "what": query,
            "where": location,
            "max_days_old": days,
            "sort_by": "date",
            "content-type": "application/json",
        }
        payload = None
        retryable_statuses = {429, 500, 502, 503, 504}
        for attempt in range(self.settings.adzuna_max_retries + 1):
            try:
                response = self._client.get(url, params=params, headers={"Accept": "application/json"})
                if response.status_code in retryable_statuses:
                    if attempt < self.settings.adzuna_max_retries:
                        time.sleep(self.settings.adzuna_retry_base_delay_seconds * (2 ** attempt))
                        continue
                    message = self._extract_error_message(response)
                    raise JobAPIError(f"Adzuna returned HTTP {response.status_code} after {attempt + 1} attempt(s): {message}")
                response.raise_for_status()
                payload = response.json()
                break
            except httpx.TimeoutException as exc:
                if attempt < self.settings.adzuna_max_retries:
                    time.sleep(self.settings.adzuna_retry_base_delay_seconds * (2 ** attempt))
                    continue
                raise JobAPIError(f"Adzuna request timed out after {attempt + 1} attempt(s). Check the connection and retry.") from exc
            except httpx.HTTPStatusError as exc:
                message = self._extract_error_message(exc.response)
                raise JobAPIError(f"Adzuna returned HTTP {exc.response.status_code}: {message}") from exc
            except httpx.RequestError as exc:
                if attempt < self.settings.adzuna_max_retries:
                    time.sleep(self.settings.adzuna_retry_base_delay_seconds * (2 ** attempt))
                    continue
                raise JobAPIError(f"Adzuna request failed after {attempt + 1} attempt(s): {type(exc).__name__}") from exc
            except ValueError as exc:
                raise JobAPIError("Adzuna returned an unreadable JSON response.") from exc
        if payload is None:
            raise JobAPIError("Adzuna request did not return a usable response.")

        raw_results = payload.get("results") or []
        postings = [
            self._normalise_adzuna_posting(item, country_code)
            for item in raw_results
            if isinstance(item, dict)
        ]
        return {
            "query": query,
            "location": location,
            "country_code": country_code,
            "source": "Adzuna",
            "is_synthetic": False,
            "provider_total_count": payload.get("count"),
            "page": page,
            "postings": postings,
        }

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict):
                return re.sub(r"\s+", " ", str(payload.get("exception") or payload.get("message") or "Provider error")).strip()[:300]
        except ValueError:
            pass
        # Some provider errors are HTML pages; never dump a complete page into the report.
        text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", response.text)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(re.sub(r"\s+", " ", text)).strip()
        return (text or "Provider returned a non-JSON error page.")[:300]

    def _normalise_adzuna_posting(self, item: dict[str, Any], country_code: str) -> dict[str, Any]:
        company = item.get("company") or {}
        location = item.get("location") or {}
        category = item.get("category") or {}
        raw_id = str(item.get("id") or "").strip()
        stable_id = raw_id or self._fallback_id(
            str(item.get("title") or ""),
            str(company.get("display_name") or ""),
            str(location.get("display_name") or ""),
        )
        return {
            "posting_id": f"adzuna:{stable_id}",
            "title": str(item.get("title") or "Untitled posting"),
            "company": str(company.get("display_name") or "Not disclosed"),
            "location": str(location.get("display_name") or "Not specified"),
            "description": str(item.get("description") or "")[:3500],
            "posted_at": item.get("created"),
            "source_url": item.get("redirect_url"),
            "source": "Adzuna",
            "is_synthetic": False,
            "country_code": country_code,
            "currency": COUNTRY_CURRENCY.get(country_code, "UNKNOWN"),
            "salary_min": self._as_float(item.get("salary_min")),
            "salary_max": self._as_float(item.get("salary_max")),
            "salary_is_predicted": self._as_bool(item.get("salary_is_predicted", False)),
            # Adzuna's search response exposes min/max but not a salary-period field.
            # The period assumption is explicitly configurable and reported in output.
            "salary_period": self.settings.adzuna_default_salary_period,
            "salary_period_source": "configured_assumption",
            "category": str(category.get("label") or ""),
            "contract_type": item.get("contract_type"),
            "contract_time": item.get("contract_time"),
        }

    def _search_demo(
        self, query: str, location: str, country_code: str, page: int, per_page: int
    ) -> dict[str, Any]:
        query_tokens = [token.lower() for token in re.findall(r"[a-zA-Z0-9+#.]+", query) if len(token) > 1]
        location_tokens = [token.lower() for token in re.findall(r"[a-zA-Z0-9]+", location) if len(token) > 2]
        filtered: list[dict[str, Any]] = []
        for item in self._fixtures:
            text = " ".join(
                [str(item.get("title", "")), str(item.get("description", "")), str(item.get("category", ""))]
            ).lower()
            loc = str(item.get("location", "")).lower()
            if str(item.get("country_code", "")).lower() != country_code:
                continue
            if query_tokens and not any(token in text for token in query_tokens):
                continue
            if location_tokens and not all(
                token in loc or token in location.lower() for token in location_tokens
            ):
                # Permit regional aliases in demo fixtures, e.g. Texas matches Austin, Texas.
                if not any(token in loc for token in location_tokens):
                    continue
            filtered.append(dict(item))

        start = (page - 1) * per_page
        page_items = filtered[start : start + per_page]
        return {
            "query": query,
            "location": location,
            "country_code": country_code,
            "source": "DEMO_FIXTURE",
            "is_synthetic": True,
            "provider_total_count": len(filtered),
            "page": page,
            "postings": page_items,
        }

    @staticmethod
    def _fallback_id(*parts: str) -> str:
        value = "|".join(part.strip().lower() for part in parts)
        return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _as_float(value: Any) -> float | None:
        try:
            return float(value) if value is not None and value != "" else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _as_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        return bool(value)


def posting_fingerprint(posting: dict[str, Any]) -> str:
    """Use provider ID when available, otherwise hash stable descriptive fields."""
    if posting.get("posting_id"):
        return str(posting["posting_id"])
    raw = "|".join(
        str(posting.get(key, "")).strip().lower()
        for key in ("title", "company", "location", "posted_at")
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
