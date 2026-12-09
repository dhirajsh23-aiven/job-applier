from __future__ import annotations

import base64
import logging
import re
from email.message import EmailMessage
from pathlib import Path
from typing import TYPE_CHECKING

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

if TYPE_CHECKING:
    from config import UserProfile

logger = logging.getLogger("job_applier.gmail")

SCOPES = ["https://www.googleapis.com/auth/gmail.compose"]

SIGNATURE_FOOTER = (
    "Best regards,\n"
    "Dhiraj Kumar Sarma\n"
    "Regional Service Operations Manager\n"
    "+91-98648 70730 | +91-88761 75776\n"
    "dhirajsh23@gmail.com\n"
    "https://www.linkedin.com/in/dhiraj-sarma-71847013a"
)

_CLOSING_PHRASES = {
    "regards",
    "best regards",
    "warm regards",
    "kind regards",
    "sincerely",
    "thanks",
    "thanks & regards",
    "thank you",
}

_TRAILING_CONTACT_PATTERNS = (
    re.compile(r"^(\+?\d[\d\s\-|()]{7,})$"),
    re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$"),
    re.compile(r"^(https?://)?(www\.)?linkedin\.com/", re.IGNORECASE),
)


def format_signature_footer(profile: UserProfile | None = None) -> str:
    if profile is None:
        return SIGNATURE_FOOTER
    p = profile.personal
    lines = ["Best regards,", p.full_name]
    if p.headline:
        lines.append(p.headline)
    if p.phone:
        lines.append(p.phone)
    if p.email:
        lines.append(p.email)
    if p.linkedin:
        lines.append(p.linkedin)
    return "\n".join(line.strip() for line in lines if line and line.strip())


def _is_trailing_signature_line(line: str, extra_tokens: set[str] | None = None) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    lower = stripped.lower().rstrip(",.:")
    if lower in _CLOSING_PHRASES:
        return True
    known_names = {"dhiraj kumar sarma", "dhiraj sarma", "regional service operations manager"}
    if extra_tokens:
        known_names.update(extra_tokens)
    if lower in known_names:
        return True
    return any(pattern.match(stripped) for pattern in _TRAILING_CONTACT_PATTERNS)


def _format_body_with_signature(body_text: str, profile: UserProfile | None = None) -> str:
    footer = format_signature_footer(profile)
    cleaned = body_text.strip()
    if footer in cleaned:
        return cleaned

    extra_tokens: set[str] = set()
    if profile is not None:
        for val in (profile.personal.full_name, profile.personal.headline):
            if val and val.strip():
                extra_tokens.add(val.strip().lower())

    lines = cleaned.splitlines()
    # Strip trailing AI-generated sign-off/contact lines without touching body prose
    while lines and len(lines[-1].strip()) <= 80 and _is_trailing_signature_line(lines[-1], extra_tokens):
        lines.pop()

    cleaned = "\n".join(lines).strip()
    return f"{cleaned}\n\n{footer}"


class GmailDraftCreator:
    def __init__(
        self,
        credentials_path: Path,
        token_path: Path,
        allow_interactive_oauth: bool = True,
    ) -> None:
        self.credentials_path = credentials_path
        self.token_path = token_path
        self.allow_interactive_oauth = allow_interactive_oauth
        self._service = None

    def _get_service(self):
        if self._service is not None:
            return self._service

        if not self.credentials_path.exists():
            raise FileNotFoundError(
                f"Gmail OAuth credentials not found at {self.credentials_path}. "
                "Download OAuth Desktop client JSON from Google Cloud Console and save as credentials.json."
            )

        creds: Credentials | None = None
        if self.token_path.exists():
            creds = Credentials.from_authorized_user_file(str(self.token_path), SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except RefreshError as exc:
                    if not self.allow_interactive_oauth:
                        raise RuntimeError(
                            "Gmail OAuth refresh token expired or revoked (if your Google Cloud OAuth app is in "
                            "'Testing' mode, tokens expire every 7 days). Re-run locally to regenerate token.json "
                            "and update GOOGLE_TOKEN_JSON."
                        ) from exc
                    logger.warning("Gmail token refresh failed (%s); starting interactive OAuth flow.", exc)
                    creds = None

            if not creds or not creds.valid:
                if not self.allow_interactive_oauth:
                    raise RuntimeError(
                        f"Valid Gmail OAuth token not found at {self.token_path} and interactive OAuth is disabled "
                        "in headless/cloud mode. Generate token.json locally and set GOOGLE_TOKEN_JSON."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(str(self.credentials_path), SCOPES)
                creds = flow.run_local_server(port=0)

            self.token_path.parent.mkdir(parents=True, exist_ok=True)
            self.token_path.write_text(creds.to_json(), encoding="utf-8")

        self._service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        return self._service

    def create_draft(
        self,
        to_email: str,
        subject: str,
        body_text: str,
        attachment_pdf: Path | None = None,
        profile: UserProfile | None = None,
    ) -> str:
        service = self._get_service()

        msg = EmailMessage()
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content(_format_body_with_signature(body_text, profile=profile))

        if attachment_pdf and attachment_pdf.exists():
            pdf_bytes = attachment_pdf.read_bytes()
            msg.add_attachment(
                pdf_bytes,
                maintype="application",
                subtype="pdf",
                filename=attachment_pdf.name,
            )

        encoded_message = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
        draft_payload = {"message": {"raw": encoded_message}}

        created = service.users().drafts().create(userId="me", body=draft_payload).execute()
        draft_id = created.get("id", "unknown")
        logger.info("Created Gmail draft (ID: %s) to %s", draft_id, to_email)
        return draft_id


