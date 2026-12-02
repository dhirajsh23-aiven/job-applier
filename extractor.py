from __future__ import annotations

import json
import logging
import re
from typing import Literal, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

logger = logging.getLogger("job_applier.extractor")

T = TypeVar("T", bound=BaseModel)


def is_transient_gemini_error(exc: BaseException) -> bool:
    if isinstance(exc, genai_errors.APIError):
        return exc.code in {429, 500, 502, 503, 504}
    return isinstance(exc, (ConnectionError, TimeoutError))


class GeminiRunner:
    """Shared wrapper around google-genai with automatic model fallback and retries."""

    def __init__(self, api_key: str, primary_model: str, fallback_model: str) -> None:
        self.client = genai.Client(api_key=api_key)
        self.primary_model = primary_model
        self.fallback_model = fallback_model

    @retry(
        retry=retry_if_exception(is_transient_gemini_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        reraise=True,
    )
    def _generate_with_model(
        self,
        model_name: str,
        system_instruction: str,
        user_prompt: str,
        schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
    ) -> str:
        config_kwargs: dict = {
            "system_instruction": system_instruction,
            "temperature": temperature,
        }
        if schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = schema

        response = self.client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        if not response.text:
            raise ValueError(f"Empty response returned by {model_name}")
        return response.text

    def generate_text(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        try:
            return self._generate_with_model(
                self.primary_model, system_instruction, user_prompt, None, temperature
            )
        except Exception as primary_exc:
            if self.fallback_model and self.fallback_model != self.primary_model:
                logger.warning(
                    "Primary model %s failed (%s); falling back to %s",
                    self.primary_model,
                    primary_exc,
                    self.fallback_model,
                )
                return self._generate_with_model(
                    self.fallback_model, system_instruction, user_prompt, None, temperature
                )
            raise

    def generate_structured(
        self,
        system_instruction: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> T:
        raw_text = ""
        try:
            raw_text = self._generate_with_model(
                self.primary_model, system_instruction, user_prompt, schema, temperature
            )
        except Exception as primary_exc:
            if self.fallback_model and self.fallback_model != self.primary_model:
                logger.warning(
                    "Primary model %s failed (%s); falling back to %s",
                    self.primary_model,
                    primary_exc,
                    self.fallback_model,
                )
                raw_text = self._generate_with_model(
                    self.fallback_model, system_instruction, user_prompt, schema, temperature
                )
            else:
                raise
        return schema.model_validate_json(strip_markdown_fences(raw_text))


class ClassificationResult(BaseModel):
    is_job_opening: bool
    reason: str


class JobDetails(BaseModel):
    job_title: str = "Unknown Role"
    company: str = "Unknown Company"
    location: str = "Not specified"
    remote_type: Literal["remote", "hybrid", "onsite", "unknown"] = "unknown"
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    application_method: Literal["email", "form", "dm", "unknown"] = "unknown"
    contact_email: str | None = None
    apply_url: str | None = None
    deadline: str | None = None


def strip_markdown_fences(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def parse_job_details_json(raw_text: str, fallback_url: str) -> JobDetails:
    """Parses and validates structured job JSON returned by Gemini."""
    cleaned = strip_markdown_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse extraction JSON: {exc}\nRaw: {raw_text[:300]}") from exc

    for key in ("contact_email", "apply_url", "deadline"):
        if key in data and isinstance(data[key], str) and not data[key].strip():
            data[key] = None

    if str(data.get("remote_type", "")).lower() not in {"remote", "hybrid", "onsite", "unknown"}:
        data["remote_type"] = "unknown"
    else:
        data["remote_type"] = str(data["remote_type"]).lower()

    if str(data.get("application_method", "")).lower() not in {"email", "form", "dm", "unknown"}:
        data["application_method"] = "unknown"
    else:
        data["application_method"] = str(data["application_method"]).lower()

    if not data.get("apply_url"):
        data["apply_url"] = fallback_url

    try:
        return JobDetails(**data)
    except ValidationError as exc:
        raise ValueError(f"Extraction JSON failed schema validation:\n{exc}") from exc


class JobExtractor:
    def __init__(self, gemini: GeminiRunner) -> None:
        self.gemini = gemini

    def classify(self, page_text: str) -> ClassificationResult:
        system = (
            "You classify web page text to determine if it describes an active job opening "
            "or hiring post (including social media hiring posts)."
        )
        return self.gemini.generate_structured(
            system_instruction=system,
            user_prompt=f"Classify this page text:\n\n{page_text[:12000]}",
            schema=ClassificationResult,
            temperature=0.0,
        )

    def extract(self, page_text: str, source_url: str) -> JobDetails:
        system = (
            "You are a precise job-post parser. Extract structured details from the provided job text.\n"
            "Rules:\n"
            "- Set application_method to 'email' ONLY if an email address is explicitly given to send resumes/applications to.\n"
            "- Set application_method to 'dm' if the poster asks candidates to DM/message them on LinkedIn/X.\n"
            "- Set application_method to 'form' if an ATS link, careers portal, or Easy Apply button is indicated.\n"
            "- Never hallucinate an email address."
        )
        user_msg = f"Source URL: {source_url}\n\nJob Page Text:\n{page_text[:18000]}"
        raw_model = self.gemini.generate_structured(
            system_instruction=system,
            user_prompt=user_msg,
            schema=JobDetails,
            temperature=0.0,
        )
        return parse_job_details_json(raw_model.model_dump_json(), fallback_url=source_url)
