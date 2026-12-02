from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from extractor import parse_job_details_json
from resume_builder import (
    EducationEntry,
    ExperienceEntry,
    FactVerificationReport,
    SkillCategory,
    TailoredResumeData,
    verify_tailored_claims,
)
from tracker import ApplicationTracker


def test_parse_job_details_json_handles_fences_and_defaults() -> None:
    raw_llm_output = """```json
    {
      "job_title": "Regional Service Operations Manager",
      "company": "Acme Appliances India",
      "location": "Guwahati, Assam",
      "remote_type": "ONSITE",
      "required_skills": ["ASC Network Management", "SLA Governance", "SAP ERP"],
      "nice_to_have": ["Power BI"],
      "responsibilities": ["Lead multi-state service network across North-East India"],
      "application_method": "EMAIL",
      "contact_email": "careers@acme-appliances.example.com",
      "apply_url": "",
      "deadline": ""
    }
    ```"""
    parsed = parse_job_details_json(raw_llm_output, fallback_url="https://acme-appliances.example.com/jobs/1")

    assert parsed.job_title == "Regional Service Operations Manager"
    assert parsed.company == "Acme Appliances India"
    assert parsed.remote_type == "onsite"
    assert parsed.application_method == "email"
    assert parsed.contact_email == "careers@acme-appliances.example.com"
    assert parsed.apply_url == "https://acme-appliances.example.com/jobs/1"
    assert parsed.deadline is None


def test_parse_job_details_json_rejects_malformed_json() -> None:
    with pytest.raises(ValueError, match="Failed to parse extraction JSON"):
        parse_job_details_json("{not valid json", fallback_url="https://example.com")


def test_tracker_detects_duplicate_urls_and_company_role(tmp_path: Path) -> None:
    csv_file = tmp_path / "tracker.csv"
    tracker = ApplicationTracker(csv_file)

    tracker.record(
        company="Finolex Cables Limited",
        role="Service Manager",
        link="https://jobs.example.com/role/123/",
        match_score=91,
        application_method="email",
        status="drafted",
        output_folder="output/finolex_cables_limited_service_manager_2026-12-02",
    )

    assert tracker.is_duplicate_url("HTTPS://JOBS.EXAMPLE.COM/role/123") is True
    assert tracker.is_duplicate_url("https://jobs.example.com/role/999") is False
    assert tracker.is_duplicate_company_role("  finolex cables limited ", "service manager") is True
    assert tracker.is_duplicate_company_role("Finolex Cables Limited", "Regional Sales Manager") is False

    reloaded = ApplicationTracker(csv_file)
    assert reloaded.is_duplicate_url("https://jobs.example.com/role/123") is True
    assert reloaded.is_duplicate_company_role("Finolex Cables Limited", "Service Manager") is True


def _sample_tailored_resume(extra_hallucinated_bullet: str | None = None) -> TailoredResumeData:
    bullets = [
        "Reduced complaint TAT by 30% through workflow redesign, SOP implementation, and structured team coaching."
    ]
    if extra_hallucinated_bullet:
        bullets.append(extra_hallucinated_bullet)

    return TailoredResumeData(
        full_name="Dhiraj Kumar Sarma",
        contact_line="Tezpur, Assam | +91-88761 75776 | dhirajsh23@gmail.com",
        summary="Service Operations Manager with 10+ years leading multi-state after-sales networks.",
        experience=[
            ExperienceEntry(
                title="Service Manager",
                company="Finolex Cables Limited",
                dates="Nov 2021 – Apr 2024",
                location="Guwahati, Assam",
                bullets=bullets,
            )
        ],
        skills=[SkillCategory(category="Systems & Coverage", items=["SAP ERP (Service Module)", "Power BI"])],
        education=[
            EducationEntry(
                degree="Diploma in Electronics & Telecommunication Engineering",
                institution="H.R.H. P.O.W.I.E.T, Jorhat",
                dates="2013",
            )
        ],
    )


def test_verify_tailored_claims_passes_when_supported() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_structured.return_value = FactVerificationReport(
        verified=True, unsupported_claims=[]
    )

    report = verify_tailored_claims(
        gemini=mock_gemini,
        master_resume_md="Service Manager at Finolex Cables Limited. Reduced complaint TAT by 30%.",
        tailored=_sample_tailored_resume(),
    )
    assert report.verified is True
    assert report.unsupported_claims == []


def test_verify_tailored_claims_flags_hallucinated_metric_or_skill() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_structured.return_value = FactVerificationReport(
        verified=False,
        unsupported_claims=[
            "Claimed Salesforce CRM experience and 50% cost reduction not present in master_resume.md"
        ],
    )

    tailored = _sample_tailored_resume(
        extra_hallucinated_bullet="Implemented Salesforce CRM and cut regional warranty spend by 50%."
    )
    report = verify_tailored_claims(
        gemini=mock_gemini,
        master_resume_md="Service Manager at Finolex Cables Limited. Reduced complaint TAT by 30%.",
        tailored=tailored,
    )
    assert report.verified is False
    assert len(report.unsupported_claims) == 1
