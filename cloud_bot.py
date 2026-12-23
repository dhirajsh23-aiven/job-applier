from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import logging
import os
import signal
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from config import load_config

if TYPE_CHECKING:
    from extractor import GeminiRunner
    from main import ProcessResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("job_applier.cloud")

PROCESSED_HASHES: set[str] = set()
_PIPELINE_LOCK = threading.Lock()
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def _get_allowed_user_id() -> int:
    raw = os.environ.get("ALLOWED_TELEGRAM_USER_ID", "").strip()
    if not raw:
        raise RuntimeError("ALLOWED_TELEGRAM_USER_ID is missing.")
    return int(raw)


def _is_authorized(update: Update) -> bool:
    user = update.effective_user
    allowed_id = _get_allowed_user_id()
    if not user:
        logger.warning("Ignored update with no effective_user.")
        return False
    if user.id != allowed_id:
        logger.warning("Ignored update from unauthorized user_id=%s", user.id)
        return False
    return True


def _bootstrap_google_oauth_files(credentials_path: Path, token_path: Path) -> None:
    """Materialize valid JSON credentials and token files from env vars without clobbering refreshed tokens."""
    specs = [
        ("GOOGLE_CREDENTIALS_JSON", credentials_path, True),
        ("GOOGLE_TOKEN_JSON", token_path, False),
    ]
    for env_name, target_path, overwrite_existing in specs:
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            continue
        if target_path.exists() and not overwrite_existing:
            continue
        parsed = json.loads(raw)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(parsed), encoding="utf-8")


def _extract_text_from_flyer(file_bytes: bytes, mime_type: str, gemini: GeminiRunner) -> str:
    """Use Gemini multimodal OCR with primary -> fallback model retry to transcribe hiring flyers/PDFs."""
    from google.genai import types

    prompt = (
        "Transcribe ALL text and details from this hiring poster/flyer/document accurately. "
        "Include Company Name, All Open Roles, Locations, Experience Required, Salary, "
        "Contact Person, Phone Numbers, and Email Addresses. Output clean structured plain text."
    )
    last_exc: Exception | None = None
    for model_name in [gemini.primary_model, gemini.fallback_model]:
        if not model_name:
            continue
        try:
            logger.info("Running Gemini Vision OCR (%s) with model: %s", mime_type, model_name)
            response = gemini.client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                    prompt,
                ],
            )
            text = (response.text or "").strip()
            if text:
                return text
        except Exception as exc:
            logger.warning("Vision model %s failed: %s", model_name, exc)
            last_exc = exc
    raise RuntimeError(f"Gemini Vision OCR failed on all models: {last_exc}")


# Backward-compatible alias
_extract_text_from_flyer_image = _extract_text_from_flyer


def _format_tracker_stats(tracker_path: Path, recent_limit: int = 5) -> str:
    if not tracker_path.exists():
        return "No tracker records yet."
    with tracker_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return "No tracker records yet."

    has_header = rows[0][:4] == ["date", "company", "role", "link"]
    data_rows = rows[1:] if has_header else rows
    data_rows = [r for r in data_rows if any(c.strip() for c in r)]
    if not data_rows:
        return "No tracker records yet."

    counts = Counter((r[6].strip().lower() if len(r) > 6 and r[6].strip() else "unknown") for r in data_rows)
    counts_str = ", ".join(f"{status}: {cnt}" for status, cnt in sorted(counts.items()))
    recent_lines = []
    for r in data_rows[-recent_limit:]:
        date_str = r[0] if len(r) > 0 else ""
        company = r[1] if len(r) > 1 else ""
        role = r[2] if len(r) > 2 else ""
        score = r[4] if len(r) > 4 else ""
        status = r[6] if len(r) > 6 else ""
        score_part = f" ({score}/100)" if score else ""
        recent_lines.append(f"- {date_str}: {role} @ {company}{score_part} [{status}]")

    return f"Tracker Summary ({len(data_rows)} total)\nCounts: {counts_str}\n\nRecent:\n" + "\n".join(recent_lines)


def _format_telegram_summary(result: ProcessResult, user_email: str) -> str:
    extra_lines: list[str] = []
    if result.review_needed:
        extra_lines.append("Note: Role department was ambiguous in the posting — please review draft before sending.")
    if result.matching_strengths:
        extra_lines.append(f"Strengths: {', '.join(result.matching_strengths[:3])}")
    if result.gaps:
        extra_lines.append(f"Gaps: {', '.join(result.gaps[:3])}")
    extra_block = ("\n" + "\n".join(extra_lines)) if extra_lines else ""

    if result.status == "drafted":
        return (
            f"Gmail Draft Created!\n"
            f"Role: {result.role} @ {result.company}\n"
            f"Match Score: {result.match_score}/100{extra_block}\n"
            f"Check Gmail Drafts ({user_email}) to review and send."
        )
    if result.status == "manual_needed":
        return (
            f"Manual Application Prepared ({result.application_method})\n"
            f"Role: {result.role} @ {result.company}\n"
            f"Match Score: {result.match_score}/100{extra_block}\n"
            f"Folder: {result.output_folder}"
        )
    if result.status == "skipped_low_score":
        return (
            f"Skipped (Score {result.match_score}/100 below threshold)\n"
            f"Role: {result.role} @ {result.company}\n"
            f"Reason: {result.reason}{extra_block}"
        )
    if result.status == "skipped_blocked":
        return (
            f"Could not fetch this URL automatically ({result.reason}).\n"
            f"Please copy-paste the job text or send a screenshot instead."
        )
    if result.status == "skipped_not_job":
        return f"Skipped (not detected as an active job opening): {result.reason}"
    if result.status == "skipped_duplicate":
        return f"Skipped (duplicate): {result.reason}"
    return f"Status: {result.status} | {result.role} @ {result.company}"


def _run_pipeline_sync(raw_text: str) -> tuple[str, Path | None, str]:
    """Run the full job-applier pipeline synchronously in a worker thread."""
    from extractor import GeminiRunner, JobExtractor
    from fetcher import PageFetcher
    from gmail_drafts import GmailDraftCreator
    from main import process_link
    from matcher import JobMatcher
    from resume_builder import ResumeBuilder
    from tracker import ApplicationTracker

    with _PIPELINE_LOCK:
        config = load_config()
        _bootstrap_google_oauth_files(config.credentials_path, config.token_path)
        master_resume_md = config.master_resume_path.read_text(encoding="utf-8-sig")

        gemini = GeminiRunner(
            api_key=config.gemini_api_key,
            primary_model=config.gemini_model,
            fallback_model=config.gemini_fallback_model,
            timeout_seconds=config.gemini_timeout_seconds,
        )
        fetcher = PageFetcher(
            user_agent=config.user_agent,
            polite_delay=config.polite_delay_seconds,
            enable_playwright=config.enable_playwright,
        )
        extractor = JobExtractor(gemini=gemini)
        matcher = JobMatcher(gemini=gemini)
        builder = ResumeBuilder(gemini=gemini)
        tracker = ApplicationTracker(config.tracker_path)
        gmail_client = GmailDraftCreator(
            config.credentials_path,
            config.token_path,
            allow_interactive_oauth=False,
        )

        cleaned = raw_text.strip()
        if cleaned.startswith(("http://", "https://")) and "\n" not in cleaned:
            target_url = cleaned
        else:
            config.jobs_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            job_file = config.jobs_dir / f"mobile_{ts}.txt"
            job_file.write_text(cleaned, encoding="utf-8")
            target_url = job_file.resolve().as_uri()

        try:
            result = process_link(
                url=target_url,
                config=config,
                master_resume_md=master_resume_md,
                fetcher=fetcher,
                extractor=extractor,
                matcher=matcher,
                builder=builder,
                tracker=tracker,
                gmail_client=gmail_client,
                dry_run=False,
            )
        finally:
            fetcher.close()

        summary = _format_telegram_summary(result, config.profile.personal.email)
        return summary, result.pdf_path, result.status


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    await update.message.reply_text(
        "Job-Applier Cloud Bot is active!\n\n"
        "Send or forward any:\n"
        "1. Job URL (https://...)\n"
        "2. Copied job post text\n"
        "3. Hiring poster / flyer image or PDF document\n\n"
        "Commands: /status (recent application summary)\n"
        "I will score it, tailor your ATS resume, and save a ready-to-review Gmail draft."
    )


async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    config = load_config()
    await update.message.reply_text(_format_tracker_stats(config.tracker_path))


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return

    msg = update.message
    if not msg:
        return

    try:
        raw_text = (msg.text or msg.caption or "").strip()

        media_bytes: bytes | None = None
        media_mime: str | None = None
        if msg.photo:
            await msg.reply_text("Reading hiring flyer image with Gemini Vision...")
            photo_file = await msg.photo[-1].get_file()
            media_bytes = bytes(await photo_file.download_as_bytearray())
            media_mime = "image/jpeg"
        elif msg.document and msg.document.mime_type:
            mime = msg.document.mime_type.lower()
            if mime.startswith("image/") or mime == "application/pdf":
                if msg.document.file_size and msg.document.file_size > MAX_UPLOAD_BYTES:
                    await msg.reply_text("File is too large (>15 MB). Please send a smaller flyer image or PDF.")
                    return
                await msg.reply_text(f"Reading uploaded {mime} flyer with Gemini Vision...")
                doc_file = await msg.document.get_file()
                media_bytes = bytes(await doc_file.download_as_bytearray())
                media_mime = mime

        if media_bytes is not None and media_mime is not None:
            from extractor import GeminiRunner

            config = load_config()
            gemini = GeminiRunner(
                api_key=config.gemini_api_key,
                primary_model=config.gemini_model,
                fallback_model=config.gemini_fallback_model,
                timeout_seconds=config.gemini_timeout_seconds,
            )
            extracted = await asyncio.to_thread(_extract_text_from_flyer, media_bytes, media_mime, gemini)
            logger.info("Extracted %d chars from %s", len(extracted), media_mime)
            raw_text = f"{raw_text}\n\n{extracted}".strip() if raw_text else extracted

        if len(raw_text) < 25:
            await msg.reply_text("Please send a job URL, job description text, or a clear hiring flyer image/PDF.")
            return

        content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        if content_hash in PROCESSED_HASHES:
            await msg.reply_text("Already processed this exact job post/flyer.")
            return

        await msg.reply_text("Scoring match, building tailored resume.pdf & creating Gmail draft...")
        summary, pdf_path, result_status = await asyncio.to_thread(_run_pipeline_sync, raw_text)
        if result_status != "skipped_blocked":
            PROCESSED_HASHES.add(content_hash)
        await msg.reply_text(summary)
        if pdf_path and pdf_path.exists():
            with pdf_path.open("rb") as f:
                await msg.reply_document(
                    document=f,
                    filename=pdf_path.name,
                    caption="Tailored ATS Resume attached to your Gmail draft.",
                )
    except Exception as exc:
        logger.exception("Handler failed")
        err_detail = f"{type(exc).__name__}: {exc}"
        await msg.reply_text(f"Error:\n{err_detail[:3500]}")


def _build_tornado_app(bot: Any, update_queue: asyncio.Queue, secret_token: str | None) -> Any:
    import tornado.web
    from telegram.ext._utils.webhookhandler import TelegramHandler

    class HealthHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_status(200)
            self.set_header("Content-Type", "application/json")
            self.write('{"status":"ok"}')

        def head(self) -> None:
            self.set_status(200)

    return tornado.web.Application(
        [
            (r"/", HealthHandler),
            (r"/healthz/?", HealthHandler),
            (
                r"/webhook/?",
                TelegramHandler,
                {
                    "bot": bot,
                    "update_queue": update_queue,
                    "secret_token": secret_token,
                },
            ),
        ]
    )


def _build_application(bot_token: str):
    app = (
        ApplicationBuilder()
        .token(bot_token)
        .concurrent_updates(True)
        .build()
    )
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("status", status_cmd))
    app.add_handler(
        MessageHandler(
            (filters.TEXT | filters.PHOTO | filters.Document.IMAGE | filters.Document.PDF)
            & ~filters.COMMAND,
            handle_message,
        )
    )
    return app


async def _serve_webhook(
    bot_token: str,
    webhook_url: str,
    port: int,
    webhook_secret: str | None,
) -> None:
    from tornado.httpserver import HTTPServer

    app = _build_application(bot_token)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    async with app:
        await app.start()
        tornado_app = _build_tornado_app(app.bot, app.update_queue, webhook_secret)
        http_server = HTTPServer(tornado_app)
        http_server.listen(port, address="0.0.0.0")
        logger.info("Webhook & health server listening on 0.0.0.0:%s", port)

        target_webhook = f"{webhook_url}/webhook"
        for attempt in range(1, 4):
            try:
                await app.bot.set_webhook(url=target_webhook, secret_token=webhook_secret)
                logger.info("Telegram webhook registered -> %s", target_webhook)
                break
            except Exception as exc:
                logger.warning("set_webhook attempt %d/3 failed: %s", attempt, exc)
                if attempt == 3:
                    raise
                await asyncio.sleep(2 * attempt)

        try:
            await stop_event.wait()
        finally:
            http_server.stop()
            await http_server.close_all_connections()
            await app.stop()


def main() -> None:
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing.")
    _get_allowed_user_id()
    webhook_url = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
    webhook_secret = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip() or None
    port = int(os.environ.get("PORT", "10000"))

    if webhook_url:
        logger.info("Starting fast-boot webhook mode on port %s -> %s/webhook", port, webhook_url)
        asyncio.run(_serve_webhook(bot_token, webhook_url, port, webhook_secret))
    else:
        logger.info("RENDER_EXTERNAL_URL not set; running polling mode")
        _build_application(bot_token).run_polling()


if __name__ == "__main__":
    main()
