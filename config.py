from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


class SecretRedactingFilter(logging.Filter):
    """Scrubs Google API keys and bearer tokens from log records."""

    PATTERNS = [
        re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
        re.compile(r"Bearer\s+[a-zA-Z0-9\-_.]+", re.IGNORECASE),
    ]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for pattern in self.PATTERNS:
            msg = pattern.sub("[REDACTED_SECRET]", msg)
        record.msg = msg
        record.args = ()
        return True


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("job_applier")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretRedactingFilter())
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class PersonalInfo(BaseModel):
    full_name: str
    headline: str = ""
    email: str
    phone: str = ""
    location: str = ""
    linkedin: str = ""
    portfolio: str = ""


class Preferences(BaseModel):
    target_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    minimum_match_score: int = Field(default=70, ge=0, le=100)
    pdf_page_size: Literal["A4", "LETTER"] = "A4"
    work_authorization: str = ""
    notice_period: str = ""
    availability: str = ""


class UserProfile(BaseModel):
    personal: PersonalInfo
    preferences: Preferences


BASE_DIR = Path(__file__).resolve().parent


def _resolve_data_dir() -> Path:
    raw = os.getenv("JOB_APPLIER_DATA_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return BASE_DIR


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class AppConfig(BaseModel):
    gemini_api_key: str
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: float = 60.0
    polite_delay_seconds: float = 3.0
    enable_playwright: bool = True
    user_agent: str = "JobApplierCLI/1.0 (+personal-job-search-assistant)"
    master_resume_path: Path = BASE_DIR / "master_resume.md"
    profile_path: Path = BASE_DIR / "profile.yaml"
    jobs_dir: Path = BASE_DIR / "jobs"
    output_dir: Path = BASE_DIR / "output"
    tracker_path: Path = BASE_DIR / "tracker.csv"
    credentials_path: Path = BASE_DIR / "credentials.json"
    token_path: Path = BASE_DIR / "token.json"
    profile: UserProfile


def load_config(
    profile_path: Path | None = None,
    master_resume_path: Path | None = None,
    min_score_override: int | None = None,
) -> AppConfig:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and paste your Google AI Studio key."
        )

    resolved_profile = profile_path if profile_path is not None else BASE_DIR / "profile.yaml"
    resolved_resume = (
        master_resume_path if master_resume_path is not None else BASE_DIR / "master_resume.md"
    )

    if not resolved_profile.exists():
        raise FileNotFoundError(f"Profile file not found: {resolved_profile}")

    if not resolved_resume.exists():
        raise FileNotFoundError(f"Master resume not found: {resolved_resume}")

    raw_yaml: dict[str, Any] = yaml.safe_load(resolved_profile.read_text(encoding="utf-8")) or {}
    try:
        profile = UserProfile(**raw_yaml)
    except ValidationError as exc:
        raise ValueError(f"Invalid profile.yaml schema:\n{exc}") from exc

    if min_score_override is not None:
        profile.preferences.minimum_match_score = min_score_override

    env_page_size = os.getenv("PDF_PAGE_SIZE", "").strip().upper()
    if env_page_size in {"A4", "LETTER"}:
        profile.preferences.pdf_page_size = env_page_size  # type: ignore[assignment]

    data_dir = _resolve_data_dir()
    return AppConfig(
        gemini_api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash").strip(),
        gemini_timeout_seconds=float(os.getenv("GEMINI_TIMEOUT_SECONDS", "60.0")),
        polite_delay_seconds=float(os.getenv("POLITE_DELAY_SECONDS", "3.0")),
        enable_playwright=_env_bool("ENABLE_PLAYWRIGHT", True),
        master_resume_path=resolved_resume,
        profile_path=resolved_profile,
        jobs_dir=data_dir / "jobs",
        output_dir=data_dir / "output",
        tracker_path=data_dir / "tracker.csv",
        credentials_path=data_dir / "credentials.json",
        token_path=data_dir / "token.json",
        profile=profile,
    )
