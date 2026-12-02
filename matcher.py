from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from config import UserProfile
from extractor import GeminiRunner, JobDetails

logger = logging.getLogger("job_applier.matcher")


class MatchResult(BaseModel):
    score: int = Field(ge=0, le=100)
    reason: str
    matching_strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class JobMatcher:
    def __init__(self, gemini: GeminiRunner) -> None:
        self.gemini = gemini

    def score_match(
        self,
        job: JobDetails,
        master_resume_md: str,
        profile: UserProfile,
    ) -> MatchResult:
        system = (
            "You are an objective recruiter evaluating candidate fit. "
            "Compare the candidate's master resume and preferences against the job opening.\n"
            "IMPORTANT SCORING RULES:\n"
            "1. The candidate is explicitly open to PAN India relocation and immediate joining. Do NOT deduct points for any Indian city or state.\n"
            "2. The candidate welcomes roles from Assistant Manager – Service and Area Service Manager up to Regional Service Operations Manager. Do NOT penalize Assistant Manager or Area Manager roles as 'overqualified' or a seniority mismatch.\n"
            "Scoring guide: 85-100 strong direct domain/functional match; 70-84 solid match with minor skill gaps; "
            "50-69 partial overlap; <50 poor domain fit."
        )
        user_msg = (
            f"Candidate Preferences:\n"
            f"- Target Roles: {', '.join(profile.preferences.target_roles)}\n"
            f"- Preferred Locations: {', '.join(profile.preferences.preferred_locations)}\n\n"
            f"Job Details:\n{job.model_dump_json(indent=2)}\n\n"
            f"Master Resume:\n{master_resume_md}"
        )
        return self.gemini.generate_structured(
            system_instruction=system,
            user_prompt=user_msg,
            schema=MatchResult,
            temperature=0.0,
        )

