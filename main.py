from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

from config import AppConfig, load_config, setup_logging
from extractor import GeminiRunner, JobExtractor
from fetcher import PageFetcher
from gmail_drafts import GmailDraftCreator, _format_body_with_signature
from matcher import JobMatcher
from resume_builder import ResumeBuilder
from tracker import ApplicationTracker

logger = setup_logging()


def slugify(value: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    return (cleaned or "unknown")[:max_len]


def read_links(links_file: Path) -> list[str]:
    if not links_file.exists():
        raise FileNotFoundError(f"Links file not found: {links_file}")
    urls: list[str] = []
    for raw_line in links_file.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)
    return urls


def process_link(
    url: str,
    config: AppConfig,
    master_resume_md: str,
    fetcher: PageFetcher,
    extractor: JobExtractor,
    matcher: JobMatcher,
    builder: ResumeBuilder,
    tracker: ApplicationTracker,
    gmail_client: GmailDraftCreator | None,
    dry_run: bool,
) -> None:
    logger.info("=" * 60)
    logger.info("Processing URL: %s", url)

    if tracker.is_duplicate_url(url):
        logger.info("SKIPPED (duplicate URL already in tracker): %s", url)
        return

    fetch_res = fetcher.fetch(url)
    if fetch_res.blocked_reason:
        logger.warning("SKIPPED (fetch blocked/failed): %s — %s", url, fetch_res.blocked_reason)
        tracker.record("Unknown Company", "Unknown Role", url, "", "unknown", "skipped")
        return

    classification = extractor.classify(fetch_res.text)
    if not classification.is_job_opening:
        logger.info("SKIPPED (not a job opening): %s — %s", url, classification.reason)
        tracker.record("Unknown Company", "Unknown Role", url, "", "unknown", "skipped")
        return

    job = extractor.extract(fetch_res.text, source_url=url)
    logger.info(
        "Extracted: %s at %s | Method: %s | Contact: %s",
        job.job_title,
        job.company,
        job.application_method,
        job.contact_email or "N/A",
    )

    if tracker.is_duplicate_company_role(job.company, job.job_title):
        logger.info(
            "SKIPPED (duplicate company+role already in tracker): %s — %s",
            job.company,
            job.job_title,
        )
        return

    match = matcher.score_match(job, master_resume_md, config.profile)
    min_score = config.profile.preferences.minimum_match_score
    logger.info("Match score: %d/100 (Threshold: %d) — %s", match.score, min_score, match.reason)

    if match.score < min_score:
        logger.info("SKIPPED (below minimum score %d): %s at %s", min_score, job.job_title, job.company)
        tracker.record(
            job.company,
            job.job_title,
            url,
            match.score,
            job.application_method,
            "skipped",
        )
        return

    tailored_resume = builder.generate_tailored_resume(job, master_resume_md, config.profile)
    cover_note = _format_body_with_signature(builder.generate_cover_note(job, tailored_resume, config.profile))

    folder_name = f"{slugify(job.company)}_{slugify(job.job_title)}_{date.today().isoformat()}"
    out_folder = config.output_dir / folder_name
    out_folder.mkdir(parents=True, exist_ok=True)

    pdf_path = out_folder / "resume.pdf"
    cover_path = out_folder / "cover_note.txt"
    builder.render_pdf(tailored_resume, pdf_path)
    cover_path.write_text(cover_note + "\n", encoding="utf-8-sig")
    logger.info("Saved artifacts to %s", out_folder)

    if job.application_method == "email" and job.contact_email:
        subject = f"Application: {job.job_title} - {config.profile.personal.full_name}"
        if dry_run:
            logger.info(
                "[DRY-RUN] Would create Gmail draft to '%s' | Subject: '%s' | Attachment: %s",
                job.contact_email,
                subject,
                pdf_path,
            )
            status = "drafted"
        else:
            assert gmail_client is not None
            gmail_client.create_draft(
                to_email=job.contact_email,
                subject=subject,
                body_text=cover_note,
                attachment_pdf=pdf_path,
            )
            status = "drafted"
    else:
        manual_md = builder.generate_manual_application_packet(
            job, tailored_resume, cover_note, config.profile
        )
        manual_path = out_folder / "manual_apply_guide.md"
        manual_path.write_text(manual_md + "\n", encoding="utf-8-sig")
        target_link = job.apply_url or url
        print(
            f"\n[MANUAL ACTION REQUIRED] {job.job_title} @ {job.company}\n"
            f"  Apply URL : {target_link}\n"
            f"  Method    : {job.application_method}\n"
            f"  Materials : {out_folder}/ (resume.pdf, cover_note.txt, manual_apply_guide.md)\n"
        )
        status = "manual_needed"

    tracker.record(
        company=job.company,
        role=job.job_title,
        link=url,
        match_score=match.score,
        application_method=job.application_method,
        status=status,
        output_folder=str(out_folder),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="job-applier",
        description="Extract job openings, tailor verified resumes, and prepare Gmail drafts.",
    )
    parser.add_argument("--links", type=Path, required=True, help="Path to text file with one URL per line.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full pipeline without creating Gmail drafts.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=None,
        help="Override minimum_match_score from profile.yaml (0-100).",
    )
    parser.add_argument("--profile", type=Path, default=Path("profile.yaml"), help="Path to profile.yaml")
    parser.add_argument("--resume", type=Path, default=Path("master_resume.md"), help="Path to master_resume.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(
            profile_path=args.profile,
            master_resume_path=args.resume,
            min_score_override=args.min_score,
        )
        urls = read_links(args.links)
    except Exception as exc:
        logger.error("Startup configuration error: %s", exc)
        return 1

    if not urls:
        logger.warning("No URLs found in %s.", args.links)
        return 0

    master_resume_md = config.master_resume_path.read_text(encoding="utf-8-sig")
    gemini = GeminiRunner(
        api_key=config.gemini_api_key,
        primary_model=config.gemini_model,
        fallback_model=config.gemini_fallback_model,
    )
    fetcher = PageFetcher(user_agent=config.user_agent, polite_delay=config.polite_delay_seconds)
    extractor = JobExtractor(gemini=gemini)
    matcher = JobMatcher(gemini=gemini)
    builder = ResumeBuilder(gemini=gemini)
    tracker = ApplicationTracker(config.tracker_path)
    gmail_client = (
        None
        if args.dry_run
        else GmailDraftCreator(config.credentials_path, config.token_path)
    )

    for url in urls:
        try:
            process_link(
                url=url,
                config=config,
                master_resume_md=master_resume_md,
                fetcher=fetcher,
                extractor=extractor,
                matcher=matcher,
                builder=builder,
                tracker=tracker,
                gmail_client=gmail_client,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            logger.error("FAILED processing %s: %s", url, exc)
            tracker.record("Unknown Company", "Unknown Role", url, "", "unknown", "failed")

    logger.info("Batch complete. Summary saved in %s", config.tracker_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

