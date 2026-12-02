from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import traceback
from datetime import datetime
from pathlib import Path

from google.genai import types
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from config import load_config
from extractor import GeminiRunner, JobExtractor
from fetcher import PageFetcher
from gmail_drafts import GmailDraftCreator
from main import process_link
from matcher import JobMatcher
from resume_builder import ResumeBuilder
from tracker import ApplicationTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("job_applier.cloud")

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
ALLOWED_USER_ID = int(os.environ["ALLOWED_TELEGRAM_USER_ID"])
WEBHOOK_URL = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
PORT = int(os.environ.get("PORT", "10000"))

PROCESSED_HASHES: set[str] = set()


def _bootstrap_google_oauth_files() -> None:
    """Materialize valid JSON credentials.json and token.json from Render env vars."""
    for env_name, filename in [
        ("GOOGLE_CREDENTIALS_JSON", "credentials.json"),
        ("GOOGLE_TOKEN_JSON", "token.json"),
    ]:
        raw = os.environ.get(env_name, "").strip()
        if raw:
            # Validate JSON before writing so malformed env vars fail with a clear message
            parsed = json.loads(raw)
            Path(filename).write_text(json.dumps(parsed), encoding="utf-8")


def _extract_text_from_flyer_image(image_bytes: bytes, mime_type: str, gemini: GeminiRunner) -> str:
    """Use Gemini Vision with primary -> fallback model retry to transcribe hiring flyers."""
    prompt = (
        "Transcribe ALL text and details from this hiring poster/flyer/screenshot accurately. "
        "Include Company Name, All Open Roles, Locations, Experience Required, Salary, "
        "Contact Person, Phone Numbers, and Email Addresses. Output clean structured plain text."
    )
    last_exc: Exception | None = None
    for model_name in [gemini.primary_model, gemini.fallback_model]:
        try:
            logger.info("Running Gemini Vision OCR with model: %s", model_name)
            response = gemini.client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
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


def _run_pipeline_sync(raw_text: str) -> tuple[str, Path | None]:
    """Run the full job-applier pipeline synchronously in a worker thread."""
    _bootstrap_google_oauth_files()
    config = load_config(min_score_override=70)
    master_resume_md = config.master_resume_path.read_text(encoding="utf-8")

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
    gmail_client = GmailDraftCreator(config.credentials_path, config.token_path)

    cleaned = raw_text.strip()
    if cleaned.startswith(("http://", "https://")) and "\n" not in cleaned:
        target_url = cleaned
    else:
        jobs_dir = Path("jobs")
        jobs_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_file = jobs_dir / f"mobile_{ts}.txt"
        job_file.write_text(cleaned, encoding="utf-8")
        target_url = job_file.resolve().as_uri()

    process_link(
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

    latest_pdf: Path | None = None
    out_dir = Path("output")
    if out_dir.exists():
        pdfs = sorted(out_dir.glob("*/resume.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
        if pdfs:
            latest_pdf = pdfs[0]

    summary = "Processed! Check Gmail Drafts (dhirajsh23@gmail.com) to review and send."
    if config.tracker_path.exists():
        lines = config.tracker_path.read_text(encoding="utf-8").splitlines()
        if len(lines) > 1:
            summary = f"Latest Tracker Entry:\n{lines[-1]}"

    return summary, latest_pdf


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_user or update.effective_user.id != ALLOWED_USER_ID:
        return
    await update.message.reply_text(
        "Job-Applier Cloud Bot is active!\n\n"
        "Send or forward any:\n"
        "1. Job URL (https://...)\n"
        "2. Copied job post text\n"
        "3. Hiring poster / flyer image\n\n"
        "I will score it, tailor your ATS resume, and save a ready-to-review Gmail draft."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_user or update.effective_user.id != ALLOWED_USER_ID:
        return

    msg = update.message
    if not msg:
        return

    try:
        raw_text = (msg.text or msg.caption or "").strip()

        if msg.photo:
            await msg.reply_text("Reading hiring flyer image with Gemini Vision...")
            photo_file = await msg.photo[-1].get_file()
            img_bytes = bytes(await photo_file.download_as_bytearray())
            config = load_config()
            gemini = GeminiRunner(
                api_key=config.gemini_api_key,
                primary_model=config.gemini_model,
                fallback_model=config.gemini_fallback_model,
            )
            extracted = await asyncio.to_thread(_extract_text_from_flyer_image, img_bytes, "image/jpeg", gemini)
            logger.info("Extracted %d chars from image", len(extracted))
            raw_text = f"{raw_text}\n\n{extracted}".strip() if raw_text else extracted

        if len(raw_text) < 25:
            await msg.reply_text("Please send a job URL, job description text, or a clear hiring flyer image.")
            return

        content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        if content_hash in PROCESSED_HASHES:
            await msg.reply_text("Already processed this exact job post/flyer.")
            return

        await msg.reply_text("Scoring match, building tailored resume.pdf & creating Gmail draft...")
        summary, pdf_path = await asyncio.to_thread(_run_pipeline_sync, raw_text)
        PROCESSED_HASHES.add(content_hash)
        await msg.reply_text(summary)
        if pdf_path and pdf_path.exists():
            with pdf_path.open("rb") as f:
                await msg.reply_document(document=f, filename=pdf_path.name, caption="Tailored ATS Resume attached to your Gmail draft.")
    except Exception as exc:
        logger.exception("Handler failed")
        err_detail = f"{type(exc).__name__}: {exc}"
        await msg.reply_text(f"Error:\n{err_detail[:3500]}")


def main() -> None:
    app = ApplicationBuilder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(MessageHandler((filters.TEXT | filters.PHOTO) & ~filters.COMMAND, handle_message))

    if WEBHOOK_URL:
        logger.info("Starting webhook on port %s -> %s/webhook", PORT, WEBHOOK_URL)
        app.run_webhook(
            listen="0.0.0.0",
            port=PORT,
            url_path="webhook",
            webhook_url=f"{WEBHOOK_URL}/webhook",
        )
    else:
        logger.info("RENDER_EXTERNAL_URL not set; running polling mode")
        app.run_polling()


if __name__ == "__main__":
    main()

