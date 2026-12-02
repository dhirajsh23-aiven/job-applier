from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlparse, urlunparse

logger = logging.getLogger("job_applier.tracker")

CSV_HEADERS = [
    "date",
    "company",
    "role",
    "link",
    "match_score",
    "application_method",
    "status",
    "output_folder",
]


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    clean_path = parsed.path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), clean_path, "", "", ""))


def normalize_company_role(company: str, role: str) -> tuple[str, str]:
    return (company.strip().lower(), role.strip().lower())


@dataclass
class TrackerRow:
    date_str: str
    company: str
    role: str
    link: str
    match_score: int | str
    application_method: str
    status: str
    output_folder: str


class ApplicationTracker:
    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self._seen_urls: set[str] = set()
        self._seen_company_roles: set[tuple[str, str]] = set()
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_HEADERS)
            return

        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                link = row.get("link", "")
                if link:
                    self._seen_urls.add(normalize_url(link))
                company = row.get("company", "")
                role = row.get("role", "")
                if company and role and company != "Unknown Company":
                    self._seen_company_roles.add(normalize_company_role(company, role))

    def is_duplicate_url(self, url: str) -> bool:
        return normalize_url(url) in self._seen_urls

    def is_duplicate_company_role(self, company: str, role: str) -> bool:
        if not company or not role or company == "Unknown Company":
            return False
        return normalize_company_role(company, role) in self._seen_company_roles

    def record(
        self,
        company: str,
        role: str,
        link: str,
        match_score: int | str,
        application_method: str,
        status: str,
        output_folder: str = "",
    ) -> None:
        today_str = date.today().isoformat()
        try:
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        today_str,
                        company,
                        role,
                        link,
                        match_score,
                        application_method,
                        status,
                        output_folder,
                    ]
                )
        except PermissionError:
            logger.error(
                "Could not write to %s because it is open in another program (e.g. Excel). Please close it!",
                self.csv_path,
            )
            return

        if link:
            self._seen_urls.add(normalize_url(link))
        if company and role and company != "Unknown Company":
            self._seen_company_roles.add(normalize_company_role(company, role))
