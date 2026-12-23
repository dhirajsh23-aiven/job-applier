from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from config import AppConfig, PersonalInfo, Preferences, UserProfile, load_config
from extractor import (
    ClassificationResult,
    GeminiRunner,
    JobDetails,
    JobExtractor,
    MultiJobExtraction,
    parse_job_details_json,
)
from fetcher import FetchResult, PageFetcher
from gmail_drafts import (
    SIGNATURE_FOOTER,
    GmailDraftCreator,
    _format_body_with_signature,
    format_signature_footer,
)
from main import process_link
from matcher import JobMatcher, MatchResult
from resume_builder import (
    CertificationEntry,
    EducationEntry,
    ExperienceEntry,
    FactVerificationReport,
    ProjectItem,
    ResumeBuilder,
    SkillCategory,
    TailoredResumeData,
    _scrub_unsupported_claims,
    verify_tailored_claims,
)
from tracker import CSV_HEADERS, ApplicationTracker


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


def test_scrub_unsupported_claims_cleans_nested_sections() -> None:
    tailored = TailoredResumeData(
        full_name="Dhiraj Kumar Sarma",
        contact_line="Tezpur, Assam | +91-98648 70730 | dhirajsh23@gmail.com",
        summary="Experienced Service Manager skilled in Salesforce CRM and SLA governance.",
        experience=[
            ExperienceEntry(
                title="Service Manager",
                company="Finolex Cables Limited",
                dates="Nov 2021 – Apr 2024",
                location="Guwahati, Assam",
                bullets=[
                    "Reduced complaint TAT by 30% through workflow redesign.",
                    "Deployed Salesforce CRM across 40 ASCs.",
                ],
            )
        ],
        skills=[
            SkillCategory(category="Systems", items=["SAP ERP", "Salesforce CRM"]),
        ],
        projects=[
            ProjectItem(
                name="Job-Applier",
                dates="2026",
                bullets=["Automated PDF generation with Python."],
            )
        ],
        certifications=[
            CertificationEntry(
                name="AI Tools Workshop",
                issuer="be10x",
                date="2026",
                details="Automated presentation design",
            )
        ],
        education=[
            EducationEntry(
                degree="Diploma in Electronics & Telecommunication Engineering",
                institution="H.R.H. P.O.W.I.E.T, Jorhat",
                dates="2013",
            )
        ],
    )

    cleaned = _scrub_unsupported_claims(tailored, ["Salesforce CRM"])
    assert "Salesforce CRM" not in cleaned.summary
    assert len(cleaned.experience[0].bullets) == 1
    assert cleaned.skills[0].items == ["SAP ERP"]


def test_render_pdf_with_projects_and_certifications(tmp_path: Path) -> None:
    tailored = _sample_tailored_resume().model_copy(
        update={
            "projects": [
                ProjectItem(
                    name="Job-Applier",
                    dates="2026",
                    bullets=["Built automated ATS resume pipeline in Python."],
                )
            ],
            "certifications": [
                CertificationEntry(
                    name="AI Tools & Claude Workshop",
                    issuer="be10x",
                    date="October 11, 2026",
                )
            ],
        }
    )
    out_pdf = tmp_path / "resume.pdf"
    ResumeBuilder.render_pdf(tailored, out_pdf)
    assert out_pdf.exists()
    assert out_pdf.stat().st_size > 500


def test_format_body_with_signature_strips_multiline_ai_signoff() -> None:
    raw_body = (
        "Hiring Team, V-Guard\n\n"
        "I bring 10+ years of regional service operations experience.\n\n"
        "Best regards,\n"
        "Dhiraj Kumar Sarma\n"
        "+91-98648 70730\n"
        "dhirajsh23@gmail.com"
    )
    formatted = _format_body_with_signature(raw_body)
    assert formatted.count("Dhiraj Kumar Sarma") == 1
    assert formatted.endswith(SIGNATURE_FOOTER)
    assert _format_body_with_signature(formatted) == formatted


def test_job_details_model_normalizes_case_and_blanks() -> None:
    job = JobDetails(
        job_title="Service Manager",
        company="Acme",
        remote_type="HYBRID",
        application_method="EMAIL",
        contact_email="  hr@acme.example.com ",
        apply_url="   ",
        deadline="",
    )
    assert job.remote_type == "hybrid"
    assert job.application_method == "email"
    assert job.contact_email == "hr@acme.example.com"
    assert job.apply_url is None
    assert job.deadline is None


def test_tracker_allows_retry_for_failed_rows_and_migrates_headerless_csv(tmp_path: Path) -> None:
    csv_file = tmp_path / "tracker.csv"
    # Simulate legacy headerless 8-column tracker.csv with one failed row and one drafted row
    csv_file.write_text(
        "2026-12-03,Unknown Company,Unknown Role,https://jobs.example.com/failed,,unknown,failed,\n"
        "2026-12-03,Atomberg,Assistant Manager,https://jobs.example.com/ok,95,email,drafted,output/atomberg\n",
        encoding="utf-8",
    )

    tracker = ApplicationTracker(csv_file)
    assert tracker.is_duplicate_url("https://jobs.example.com/failed") is False
    assert tracker.is_duplicate_url("https://jobs.example.com/ok") is True

    tracker.record(
        company="Millennium India",
        role="Battery Service Manager",
        link="file:///D:/jobs/clip_1.txt",
        match_score=85,
        application_method="email",
        status="drafted",
        output_folder="output/millennium",
        content_hash="abc123",
    )
    assert tracker.is_duplicate_hash("abc123") is True
    first_line = csv_file.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == ",".join(CSV_HEADERS)


def test_process_link_returns_no_pdf_when_skipped_low_score(tmp_path: Path) -> None:
    profile = UserProfile(
        personal=PersonalInfo(full_name="Dhiraj Kumar Sarma", email="dhirajsh23@gmail.com"),
        preferences=Preferences(target_roles=["Service Manager"], minimum_match_score=70),
    )
    config = AppConfig(
        gemini_api_key="test-key",
        output_dir=tmp_path / "output",
        tracker_path=tmp_path / "tracker.csv",
        profile=profile,
    )
    fetcher = MagicMock()
    fetcher.fetch.return_value = FetchResult(url="https://example.com/job/1", text="Sales manager role " * 30, method="requests")
    extractor = MagicMock()
    extractor.classify.return_value = ClassificationResult(is_job_opening=True, reason="Active job post")
    extractor.extract_all.return_value = [
        JobDetails(
            job_title="Sales Manager",
            company="Solar Corp",
            application_method="email",
            contact_email="hr@solar.example.com",
        )
    ]
    matcher = MagicMock()
    matcher.score_match.return_value = MatchResult(score=45, reason="Pure sales role")
    builder = MagicMock()
    tracker = ApplicationTracker(config.tracker_path)

    result = process_link(
        url="https://example.com/job/1",
        config=config,
        master_resume_md="# Master Resume",
        fetcher=fetcher,
        extractor=extractor,
        matcher=matcher,
        builder=builder,
        tracker=tracker,
        gmail_client=None,
        dry_run=True,
    )

    assert result.status == "skipped_low_score"
    assert result.pdf_path is None
    assert result.match_score == 45
    builder.render_pdf.assert_not_called()


def test_fetcher_extracts_json_ld_job_posting_and_mailto_before_stripping() -> None:
    html = """
    <html>
      <head>
        <script type="application/ld+json">
          {
            "@context": "https://schema.org/",
            "@graph": [
              {
                "@type": "JobPosting",
                "title": "Regional Service Manager",
                "hiringOrganization": {"@type": "Organization", "name": "Volt Appliances"},
                "jobLocation": {"@type": "Place", "address": {"addressLocality": "Guwahati", "addressRegion": "Assam", "addressCountry": "IN"}},
                "employmentType": "FULL_TIME",
                "url": "https://volt.example.com/careers/rsm",
                "description": "<p>Manage ASC network and SLA compliance.</p>"
              }
            ]
          }
        </script>
      </head>
      <body>
        <header>Nav Links</header>
        <main><p>Apply now to join our team.</p></main>
        <footer><a href="mailto:careers@volt.example.com?subject=RSM">Email HR</a></footer>
      </body>
    </html>
    """
    cleaned = PageFetcher._extract_clean_text(html)
    assert "[STRUCTURED JOBPOSTING METADATA]" in cleaned
    assert "Title: Regional Service Manager" in cleaned
    assert "Company: Volt Appliances" in cleaned
    assert "Location: Guwahati, Assam, IN" in cleaned
    assert "[CONTACT EMAILS FOUND]" in cleaned
    assert "careers@volt.example.com" in cleaned
    assert "Nav Links" not in cleaned


def test_extractor_extract_all_and_matcher_select_best_role() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_structured.return_value = MultiJobExtraction(
        roles=[
            JobDetails(
                job_title="Field Service Technician",
                company="Millennium India",
                role_clarity="clear",
                functional_domain="technical_support",
            ),
            JobDetails(
                job_title="Battery Service Manager",
                company="Millennium India",
                application_method="email",
                contact_email="service@millenniumindia.com",
                role_clarity="clear",
                functional_domain="service_operations",
            ),
        ]
    )
    extractor = JobExtractor(gemini=mock_gemini)
    roles = extractor.extract_all("Hiring Notice...", source_url="file:///flyer.txt", target_roles=["Service Manager"])
    assert len(roles) == 2
    assert roles[1].apply_url == "file:///flyer.txt"

    matcher_gemini = MagicMock()
    matcher_gemini.generate_structured.side_effect = [
        MatchResult(score=45, reason="Technician level"),
        MatchResult(score=88, reason="Strong service management match"),
    ]
    profile = UserProfile(
        personal=PersonalInfo(full_name="Dhiraj Kumar Sarma", email="dhirajsh23@gmail.com"),
        preferences=Preferences(target_roles=["Service Manager"]),
    )
    best_job, best_match = JobMatcher(gemini=matcher_gemini).select_best_role_match(
        roles, master_resume_md="# Resume", profile=profile
    )
    assert best_job.job_title == "Battery Service Manager"
    assert best_match.score == 88


def test_render_pdf_a4_compacts_long_resume_and_saves_json_artifacts(tmp_path: Path) -> None:
    long_bullets = [f"Managed regional ASC network metric #{i} with 30% TAT reduction." for i in range(1, 22)]
    tailored = _sample_tailored_resume().model_copy(
        update={
            "experience": [
                ExperienceEntry(
                    title=f"Service Role {idx}",
                    company="Test Corp",
                    dates="2020 - 2025",
                    location="Guwahati, Assam",
                    bullets=long_bullets,
                )
                for idx in range(1, 4)
            ]
        }
    )
    out_pdf = tmp_path / "compact.pdf"
    pages = ResumeBuilder.render_pdf(tailored, out_pdf, page_size="A4", max_pages=2)
    assert out_pdf.exists()
    assert pages >= 1

    profile = UserProfile(
        personal=PersonalInfo(
            full_name="Test Candidate",
            headline="Operations Lead",
            email="candidate@example.com",
            phone="+91-99999 00000",
            linkedin="https://linkedin.com/in/test-candidate",
        ),
        preferences=Preferences(target_roles=["Operations Lead"], minimum_match_score=70, pdf_page_size="A4"),
    )
    footer = format_signature_footer(profile)
    assert "Operations Lead" in footer
    assert "candidate@example.com" in footer

    formatted = _format_body_with_signature("Excited to apply.\n\nRegards,\nTest Candidate", profile=profile)
    assert formatted.count("Test Candidate") == 1
    assert formatted.endswith(footer)

    config = AppConfig(
        gemini_api_key="test-key",
        output_dir=tmp_path / "output",
        tracker_path=tmp_path / "tracker.csv",
        profile=profile,
    )
    fetcher = MagicMock()
    fetcher.fetch.return_value = FetchResult(url="https://example.com/job/ambig", text="On-roll role " * 30, method="requests")
    extractor = MagicMock()
    extractor.classify.return_value = ClassificationResult(is_job_opening=True, reason="Hiring post")
    extractor.extract_all.return_value = [
        JobDetails(
            job_title="On-Roll Position",
            company="V-Guard",
            application_method="email",
            contact_email="hr@vguard.example.com",
            role_clarity="ambiguous",
            functional_domain="unknown",
        )
    ]
    matcher = MagicMock()
    matcher.score_match.return_value = MatchResult(
        score=82,
        reason="Industry overlap; department unstated",
        matching_strengths=["Electrical industry"],
        gaps=["Department not specified"],
    )
    builder = MagicMock()
    builder.generate_tailored_resume.return_value = _sample_tailored_resume()
    builder.generate_cover_note.return_value = "Application for On-Roll Position at V-Guard."
    builder.render_pdf.side_effect = lambda t, p, page_size="A4": ResumeBuilder.render_pdf(t, p, page_size=page_size)
    gmail_client = MagicMock()
    tracker = ApplicationTracker(config.tracker_path)

    result = process_link(
        url="https://example.com/job/ambig",
        config=config,
        master_resume_md="# Master Resume",
        fetcher=fetcher,
        extractor=extractor,
        matcher=matcher,
        builder=builder,
        tracker=tracker,
        gmail_client=gmail_client,
        dry_run=False,
    )

    assert result.status == "drafted"
    assert result.review_needed is True
    assert result.output_folder is not None
    assert (result.output_folder / "tailored_resume.json").exists()
    assert (result.output_folder / "match_report.json").exists()
    assert (result.output_folder / "resume.pdf").exists()


def test_load_config_resolves_base_dir_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "persistent_data"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestKey1234567890")
    monkeypatch.setenv("JOB_APPLIER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("ENABLE_PLAYWRIGHT", "false")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "45.5")
    monkeypatch.setenv("PDF_PAGE_SIZE", "LETTER")

    cfg = load_config()
    assert cfg.profile_path.exists()
    assert cfg.master_resume_path.exists()
    assert cfg.jobs_dir == data_dir.resolve() / "jobs"
    assert cfg.output_dir == data_dir.resolve() / "output"
    assert cfg.tracker_path == data_dir.resolve() / "tracker.csv"
    assert cfg.token_path == data_dir.resolve() / "token.json"
    assert cfg.enable_playwright is False
    assert cfg.gemini_timeout_seconds == 45.5
    assert cfg.profile.preferences.pdf_page_size == "LETTER"


def test_fetcher_returns_clean_block_reason_when_playwright_disabled() -> None:
    fetcher = PageFetcher(user_agent="TestAgent/1.0", polite_delay=0.0, enable_playwright=False)
    with (
        patch.object(fetcher, "_is_allowed_by_robots", return_value=True),
        patch.object(fetcher, "_fetch_static", return_value=("<html><body>Loading...</body></html>", "https://example.com/js")),
    ):
        res = fetcher.fetch("https://example.com/js")

    assert res.blocked_reason is not None
    assert "Playwright is disabled" in res.blocked_reason


def test_gemini_runner_configures_http_timeout_ms() -> None:
    with patch("extractor.genai.Client") as mock_client_cls:
        GeminiRunner(
            api_key="test-key",
            primary_model="gemini-3.5-flash-lite",
            fallback_model="gemini-3.8-flash",
            timeout_seconds=42.0,
        )
    _, kwargs = mock_client_cls.call_args
    assert kwargs["http_options"].timeout == 42000


def test_gmail_draft_creator_fails_fast_when_headless_and_token_missing(tmp_path: Path) -> None:
    creds_path = tmp_path / "credentials.json"
    creds_path.write_text('{"installed": {"client_id": "x"}}', encoding="utf-8")
    token_path = tmp_path / "token.json"

    creator = GmailDraftCreator(creds_path, token_path, allow_interactive_oauth=False)
    with pytest.raises(RuntimeError, match="interactive OAuth is disabled"):
        creator._get_service()


def test_cloud_bot_bootstrap_preserves_existing_token_and_formats_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cloud_bot

    creds_path = tmp_path / "data" / "credentials.json"
    token_path = tmp_path / "data" / "token.json"
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text('{"token": "fresh-refreshed-token"}', encoding="utf-8")

    monkeypatch.setenv("GOOGLE_CREDENTIALS_JSON", '{"installed": {"client_id": "abc"}}')
    monkeypatch.setenv("GOOGLE_TOKEN_JSON", '{"token": "older-env-token"}')

    cloud_bot._bootstrap_google_oauth_files(creds_path, token_path)
    assert json.loads(creds_path.read_text(encoding="utf-8"))["installed"]["client_id"] == "abc"
    assert json.loads(token_path.read_text(encoding="utf-8"))["token"] == "fresh-refreshed-token"

    tracker_csv = tmp_path / "tracker.csv"
    tracker_csv.write_text(
        "date,company,role,link,match_score,application_method,status,output_folder,content_hash\n"
        "2026-12-03,Atomberg,Assistant Manager,https://example.com/1,95,email,drafted,out/1,h1\n"
        "2026-12-03,Solar Corp,Sales Lead,https://example.com/2,45,unknown,skipped,,h2\n",
        encoding="utf-8",
    )
    stats = cloud_bot._format_tracker_stats(tracker_csv)
    assert "Tracker Summary (2 total)" in stats
    assert "drafted: 1, skipped: 1" in stats
    assert "Atomberg" in stats


def test_cloud_bot_handles_pdf_document_and_skips_stale_attachment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cloud_bot

    cloud_bot.PROCESSED_HASHES.clear()
    monkeypatch.setenv("ALLOWED_TELEGRAM_USER_ID", "12345")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestKey1234567890")
    monkeypatch.setenv("JOB_APPLIER_DATA_DIR", str(tmp_path / "data"))

    fake_doc_file = MagicMock()
    fake_doc_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"%PDF-1.4 fake pdf bytes"))
    fake_document = SimpleNamespace(
        mime_type="application/pdf",
        file_size=1024,
        get_file=AsyncMock(return_value=fake_doc_file),
    )
    fake_msg = MagicMock()
    fake_msg.text = None
    fake_msg.caption = None
    fake_msg.photo = None
    fake_msg.document = fake_document
    fake_msg.reply_text = AsyncMock()
    fake_msg.reply_document = AsyncMock()
    fake_update = SimpleNamespace(effective_user=SimpleNamespace(id=12345), message=fake_msg)

    with (
        patch.object(
            cloud_bot,
            "_extract_text_from_flyer",
            return_value="Hiring Sales Executive in Solar Corp. Experience: 5 years in B2B sales.",
        ),
        patch.object(
            cloud_bot,
            "_run_pipeline_sync",
            return_value=("Skipped (Score 45/100 below threshold)", None, "skipped_low_score"),
        ),
    ):
        asyncio.run(cloud_bot.handle_message(fake_update, MagicMock()))

    fake_msg.reply_document.assert_not_called()
    assert any("Skipped (Score 45/100" in call.args[0] for call in fake_msg.reply_text.call_args_list)


def test_matcher_rubric_includes_transferable_service_leadership_rule() -> None:
    mock_gemini = MagicMock()
    mock_gemini.generate_structured.return_value = MatchResult(
        score=79,
        reason="Strong regional service leadership match; product line is new.",
        matching_strengths=["10+ yrs service operations", "AMC/spare parts revenue"],
        gaps=["Air Compressors & PSA Oxygen Generators product familiarity"],
    )
    profile = UserProfile(
        personal=PersonalInfo(full_name="Dhiraj Kumar Sarma", email="dhirajsh23@gmail.com"),
        preferences=Preferences(target_roles=["Regional Service Manager"]),
    )
    job = JobDetails(
        job_title="Regional Service Manager (RSM)",
        company="Airox Technologies",
        location="Varanasi, Uttar Pradesh",
        required_skills=["Air Compressors", "AMC/CMC management"],
    )

    result = JobMatcher(gemini=mock_gemini).score_match(job, "# Master Resume", profile)
    assert result.score == 79
    _, kwargs = mock_gemini.generate_structured.call_args
    assert "TRANSFERABLE SERVICE LEADERSHIP" in kwargs["system_instruction"]


def test_cloud_bot_health_endpoints_and_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    import cloud_bot

    monkeypatch.setenv("ALLOWED_TELEGRAM_USER_ID", "999")
    assert cloud_bot._is_authorized(SimpleNamespace(effective_user=SimpleNamespace(id=999))) is True
    assert cloud_bot._is_authorized(SimpleNamespace(effective_user=SimpleNamespace(id=111))) is False

    app = cloud_bot._build_application("123456:TESTTOKEN")
    assert app.concurrent_updates > 0

    async def _check_tornado() -> None:
        from tornado.httpserver import HTTPServer
        import urllib.request

        tornado_app = cloud_bot._build_tornado_app(app.bot, app.update_queue, secret_token="sec")
        server = HTTPServer(tornado_app)
        server.listen(0, address="127.0.0.1")
        port = list(server._sockets.values())[0].getsockname()[1]
        try:
            def _get(path: str) -> tuple[int, str]:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                    return resp.status, resp.read().decode("utf-8")

            status_root, body_root = await asyncio.to_thread(_get, "/")
            status_hz, body_hz = await asyncio.to_thread(_get, "/healthz")
            assert status_root == 200 and '"status":"ok"' in body_root
            assert status_hz == 200 and '"status":"ok"' in body_hz
        finally:
            server.stop()
            await server.close_all_connections()

    asyncio.run(_check_tornado())
