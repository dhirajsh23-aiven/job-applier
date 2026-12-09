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
    "content_hash",
]

NON_BLOCKING_STATUSES = {"failed"}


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
    content_hash: str = ""


class ApplicationTracker:
    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self._seen_urls: set[str] = set()
        self._seen_company_roles: set[tuple[str, str]] = set()
        self._seen_hashes: set[str] = set()
        self._load_existing()

    def _index_row(self, row: dict[str, str]) -> None:
        status = (row.get("status") or "").strip().lower()
        if status in NON_BLOCKING_STATUSES:
            return
        link = row.get("link", "")
        if link:
            self._seen_urls.add(normalize_url(link))
        company = row.get("company", "")
        role = row.get("role", "")
        if company and role and company not in {"Unknown Company", "null"}:
            self._seen_company_roles.add(normalize_company_role(company, role))
        content_hash = (row.get("content_hash") or "").strip()
        if content_hash:
            self._seen_hashes.add(content_hash)

    def _load_existing(self) -> None:
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_HEADERS)
            return

        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        if not rows:
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_HEADERS)
            return

        has_header = rows[0][:4] == CSV_HEADERS[:4]
        data_rows = rows[1:] if has_header else rows
        needs_migration = (not has_header) or (rows[0] != CSV_HEADERS)

        normalized_rows: list[list[str]] = []
        for raw_row in data_rows:
            if not any(cell.strip() for cell in raw_row):
                continue
            padded = (raw_row + [""] * len(CSV_HEADERS))[: len(CSV_HEADERS)]
            normalized_rows.append(padded)
            row_dict = dict(zip(CSV_HEADERS, padded))
            self._index_row(row_dict)

        if needs_migration:
            try:
                with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(CSV_HEADERS)
                    writer.writerows(normalized_rows)
            except PermissionError:
                logger.warning("Could not migrate %s headers because the file is locked.", self.csv_path)

    def is_duplicate_url(self, url: str) -> bool:
        return normalize_url(url) in self._seen_urls

    def is_duplicate_company_role(self, company: str, role: str) -> bool:
        if not company or not role or company in {"Unknown Company", "null"}:
            return False
        return normalize_company_role(company, role) in self._seen_company_roles

    def is_duplicate_hash(self, content_hash: str) -> bool:
        cleaned = content_hash.strip()
        return bool(cleaned) and cleaned in self._seen_hashes

    def record(
        self,
        company: str,
        role: str,
        link: str,
        match_score: int | str,
        application_method: str,
        status: str,
        output_folder: str = "",
        content_hash: str = "",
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
                        content_hash,
                    ]
                )
        except PermissionError:
            logger.error(
                "Could not write to %s because it is open in another program (e.g. Excel). Please close it!",
                self.csv_path,
            )
            return

        self._index_row(
            {
                "company": company,
                "role": role,
                "link": link,
                "status": status,
                "content_hash": content_hash,
            }
        )
