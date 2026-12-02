from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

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
    email: str
    phone: str = ""
    location: str = ""
    linkedin: str = ""
    portfolio: str = ""


class Preferences(BaseModel):
    target_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    minimum_match_score: int = Field(default=70, ge=0, le=100)
    work_authorization: str = ""
    notice_period: str = ""
    availability: str = ""


class UserProfile(BaseModel):
    personal: PersonalInfo
    preferences: Preferences


class AppConfig(BaseModel):
    gemini_api_key: str
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = "gemini-2.5-flash"
    polite_delay_seconds: float = 3.0
    user_agent: str = "JobApplierCLI/1.0 (+personal-job-search-assistant)"
    master_resume_path: Path = Path("master_resume.md")
    profile_path: Path = Path("profile.yaml")
    output_dir: Path = Path("output")
    tracker_path: Path = Path("tracker.csv")
    credentials_path: Path = Path("credentials.json")
    token_path: Path = Path("token.json")
    profile: UserProfile


def load_config(
    profile_path: Path = Path("profile.yaml"),
    master_resume_path: Path = Path("master_resume.md"),
    min_score_override: int | None = None,
) -> AppConfig:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and paste your Google AI Studio key."
        )

    if not profile_path.exists():
        raise FileNotFoundError(f"Profile file not found: {profile_path}")

    if not master_resume_path.exists():
        raise FileNotFoundError(f"Master resume not found: {master_resume_path}")

    raw_yaml: dict[str, Any] = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    try:
        profile = UserProfile(**raw_yaml)
    except ValidationError as exc:
        raise ValueError(f"Invalid profile.yaml schema:\n{exc}") from exc

    if min_score_override is not None:
        profile.preferences.minimum_match_score = min_score_override

    return AppConfig(
        gemini_api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash").strip(),
        polite_delay_seconds=float(os.getenv("POLITE_DELAY_SECONDS", "3.0")),
        master_resume_path=master_resume_path,
        profile_path=profile_path,
        profile=profile,
    )
