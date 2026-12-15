"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"
    ollama_num_ctx: int = 4096
    ollama_temperature: float = 0.0

    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    adzuna_country: str = "in"
    adzuna_results_per_page: int = 25
    adzuna_max_days_old: int = 30
    adzuna_timeout_seconds: float = 20.0
    adzuna_max_retries: int = 2
    adzuna_retry_base_delay_seconds: float = 0.5
    adzuna_default_salary_period: str = "annual"

    demo_mode: bool = False
    min_postings_target: int = 15
    max_search_retries: int = 2
    max_tool_calls_per_attempt: int = 3
    analysis_batch_size: int = 10
    graph_max_concurrency: int = 1
    enable_plan_approval: bool = False
    output_dir: Path = PROJECT_ROOT / "outputs"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", cls.ollama_base_url),
            ollama_model=os.getenv("OLLAMA_MODEL", cls.ollama_model),
            ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", str(cls.ollama_num_ctx))),
            ollama_temperature=float(os.getenv("OLLAMA_TEMPERATURE", str(cls.ollama_temperature))),
            adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
            adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
            adzuna_country=os.getenv("ADZUNA_COUNTRY", cls.adzuna_country).lower(),
            adzuna_results_per_page=max(1, min(50, int(os.getenv("ADZUNA_RESULTS_PER_PAGE", "25")))),
            adzuna_max_days_old=max(1, int(os.getenv("ADZUNA_MAX_DAYS_OLD", "30"))),
            adzuna_timeout_seconds=float(os.getenv("ADZUNA_TIMEOUT_SECONDS", "20")),
            adzuna_max_retries=max(0, min(3, int(os.getenv("ADZUNA_MAX_RETRIES", "2")))),
            adzuna_retry_base_delay_seconds=max(0.1, min(5.0, float(os.getenv("ADZUNA_RETRY_BASE_DELAY_SECONDS", "0.5")))),
            adzuna_default_salary_period=os.getenv("ADZUNA_DEFAULT_SALARY_PERIOD", "annual").lower(),
            demo_mode=os.getenv("DEMO_MODE", "false").lower() in {"1", "true", "yes"},
            min_postings_target=max(1, int(os.getenv("MIN_POSTINGS_TARGET", "15"))),
            max_search_retries=max(0, min(2, int(os.getenv("MAX_SEARCH_RETRIES", "2")))),
            max_tool_calls_per_attempt=max(1, int(os.getenv("MAX_TOOL_CALLS_PER_ATTEMPT", "3"))),
            analysis_batch_size=max(1, min(100, int(os.getenv("ANALYSIS_BATCH_SIZE", "10")))),
            graph_max_concurrency=max(1, min(8, int(os.getenv("GRAPH_MAX_CONCURRENCY", "1")))),
            enable_plan_approval=os.getenv("ENABLE_PLAN_APPROVAL", "false").lower() in {"1", "true", "yes"},
            output_dir=Path(os.getenv("OUTPUT_DIR", str(PROJECT_ROOT / "outputs"))),
        )
