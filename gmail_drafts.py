from __future__ import annotations

import base64
import logging
from email.message import EmailMessage
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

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


def _format_body_with_signature(body_text: str) -> str:
    cleaned = body_text.strip()
    if SIGNATURE_FOOTER in cleaned:
        return cleaned
    lines = cleaned.splitlines()
    if lines and lines[-1].strip().lower() == "dhiraj kumar sarma":
        lines.pop()
        if lines and lines[-1].strip().lower().rstrip(",") in ("regards", "best regards", "sincerely", "warm regards"):
            lines.pop()
        cleaned = "\n".join(lines).strip()
    return f"{cleaned}\n\n{SIGNATURE_FOOTER}"


class GmailDraftCreator:
    def __init__(self, credentials_path: Path, token_path: Path) -> None:
        self.credentials_path = credentials_path
        self.token_path = token_path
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
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(str(self.credentials_path), SCOPES)
                creds = flow.run_local_server(port=0)
            self.token_path.write_text(creds.to_json(), encoding="utf-8")

        self._service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        return self._service

    def create_draft(
        self,
        to_email: str,
        subject: str,
        body_text: str,
        attachment_pdf: Path | None = None,
    ) -> str:
        service = self._get_service()

        msg = EmailMessage()
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content(_format_body_with_signature(body_text))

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


