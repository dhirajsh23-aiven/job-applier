from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger("job_applier.fetcher")

DEFAULT_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

LOGIN_WALL_INDICATORS = (
    "authwall",
    "login",
    "signin",
    "sign in to view",
    "join linkedin",
    "captcha",
    "verify you are human",
    "access denied",
    "enable javascript and cookies",
)

MIN_MEANINGFUL_TEXT_LEN = 350


@dataclass
class FetchResult:
    url: str
    text: str
    method: str
    blocked_reason: str | None = None


class FetchError(Exception):
    """Transient network error eligible for retry."""


class PageFetcher:
    def __init__(
        self,
        user_agent: str,
        polite_delay: float = 3.0,
        browser_user_agent: str = DEFAULT_BROWSER_USER_AGENT,
        enable_playwright: bool = True,
    ) -> None:
        self.user_agent = user_agent
        self.browser_user_agent = browser_user_agent
        self.polite_delay = polite_delay
        self.enable_playwright = enable_playwright
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._last_request_ts: float = 0.0
        self._pw_cm: Any = None
        self._pw_instance: Any = None
        self._pw_browser: Any = None

    def __enter__(self) -> PageFetcher:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._pw_browser is not None:
            try:
                self._pw_browser.close()
            except Exception:
                pass
            self._pw_browser = None
        if self._pw_cm is not None:
            try:
                self._pw_cm.__exit__(None, None, None)
            except Exception:
                pass
            self._pw_cm = None
            self._pw_instance = None

    def _sleep_politely(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.polite_delay:
            time.sleep(self.polite_delay - elapsed)
        self._last_request_ts = time.monotonic()

    def _is_allowed_by_robots(self, url: str) -> bool:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base not in self._robots_cache:
            robots_url = f"{base}/robots.txt"
            rp = RobotFileParser()
            rp.set_url(robots_url)
            try:
                resp = requests.get(
                    robots_url,
                    headers={"User-Agent": self.user_agent},
                    timeout=8,
                )
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                    self._robots_cache[base] = rp
                else:
                    self._robots_cache[base] = None
            except requests.RequestException:
                self._robots_cache[base] = None

        cached = self._robots_cache[base]
        if cached is None:
            return True
        return cached.can_fetch(self.user_agent, url)

    @staticmethod
    def _iter_json_ld_job_postings(node: Any) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if isinstance(node, list):
            for item in node:
                found.extend(PageFetcher._iter_json_ld_job_postings(item))
        elif isinstance(node, dict):
            raw_type = node.get("@type", "")
            types = raw_type if isinstance(raw_type, list) else [raw_type]
            if any(str(t).lower() == "jobposting" for t in types):
                found.append(node)
            if "@graph" in node:
                found.extend(PageFetcher._iter_json_ld_job_postings(node["@graph"]))
        return found

    @staticmethod
    def _format_json_ld_job(posting: dict[str, Any]) -> str:
        lines: list[str] = ["[STRUCTURED JOBPOSTING METADATA]"]
        if posting.get("title"):
            lines.append(f"Title: {posting['title']}")

        org = posting.get("hiringOrganization")
        if isinstance(org, dict) and org.get("name"):
            lines.append(f"Company: {org['name']}")
        elif isinstance(org, str) and org.strip():
            lines.append(f"Company: {org}")

        locs = posting.get("jobLocation")
        loc_list = locs if isinstance(locs, list) else ([locs] if locs else [])
        loc_strings: list[str] = []
        for loc in loc_list:
            if isinstance(loc, dict):
                addr = loc.get("address", {})
                if isinstance(addr, dict):
                    parts = [
                        str(addr.get("addressLocality") or "").strip(),
                        str(addr.get("addressRegion") or "").strip(),
                        str(addr.get("addressCountry") or "").strip(),
                    ]
                    joined = ", ".join(p for p in parts if p)
                    if joined:
                        loc_strings.append(joined)
        if loc_strings:
            lines.append(f"Location: {' | '.join(loc_strings)}")

        if posting.get("employmentType"):
            lines.append(f"Employment Type: {posting['employmentType']}")
        if posting.get("jobLocationType"):
            lines.append(f"Remote Type: {posting['jobLocationType']}")
        if posting.get("validThrough"):
            lines.append(f"Deadline: {posting['validThrough']}")
        if posting.get("url"):
            lines.append(f"Apply URL: {posting['url']}")

        desc = posting.get("description")
        if isinstance(desc, str) and desc.strip():
            clean_desc = BeautifulSoup(desc, "lxml").get_text(separator="\n")
            desc_lines = [ln.strip() for ln in clean_desc.splitlines() if ln.strip()]
            if desc_lines:
                lines.append("Structured Description:")
                lines.extend(desc_lines)

        return "\n".join(lines) if len(lines) > 1 else ""

    @staticmethod
    def _extract_clean_text(html: str) -> str:
        soup = BeautifulSoup(html, "lxml")

        structured_blocks: list[str] = []
        for script in soup.find_all("script", attrs={"type": lambda v: bool(v and "ld+json" in v.lower())}):
            raw_json = script.string or script.get_text()
            if not raw_json or not raw_json.strip():
                continue
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            for posting in PageFetcher._iter_json_ld_job_postings(parsed):
                formatted = PageFetcher._format_json_ld_job(posting)
                if formatted:
                    structured_blocks.append(formatted)

        mailto_emails: list[str] = []
        for anchor in soup.find_all("a", href=True):
            href = str(anchor["href"]).strip()
            if href.lower().startswith("mailto:"):
                addr = href[7:].split("?")[0].strip()
                if addr and addr not in mailto_emails:
                    mailto_emails.append(addr)

        for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
            tag.decompose()
        lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
        non_empty = [line for line in lines if line]
        body_text = "\n".join(non_empty)

        prefix_sections = list(structured_blocks)
        if mailto_emails:
            prefix_sections.append("[CONTACT EMAILS FOUND]\n" + ", ".join(mailto_emails))
        if prefix_sections:
            return "\n\n".join(prefix_sections) + ("\n\n" + body_text if body_text else "")
        return body_text

    @staticmethod
    def _detect_login_or_block(text: str, final_url: str) -> str | None:
        lower_url = final_url.lower()
        if any(k in lower_url for k in ("/login", "/signin", "authwall", "checkpoint")):
            return f"Redirected to login/auth wall ({final_url})"

        sample = text[:2000].lower()
        if len(text) < 600:
            for indicator in LOGIN_WALL_INDICATORS:
                if indicator in sample:
                    return f"Login or bot wall detected ('{indicator}')"
        return None

    @retry(
        retry=retry_if_exception_type(FetchError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.5, min=2, max=12),
        reraise=True,
    )
    def _fetch_static(self, url: str) -> tuple[str, str]:
        self._sleep_politely()
        try:
            resp = requests.get(
                url,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept-Language": "en-US,en;q=0.9",
                },
                timeout=15,
                allow_redirects=True,
            )
        except requests.Timeout as exc:
            raise FetchError(f"Timeout fetching {url}") from exc
        except requests.ConnectionError as exc:
            raise FetchError(f"Connection error fetching {url}") from exc

        if resp.status_code in (401, 403):
            return "", f"HTTP {resp.status_code} (Access denied / login required)"
        if resp.status_code >= 500 or resp.status_code == 429:
            raise FetchError(f"Transient HTTP {resp.status_code} for {url}")
        resp.raise_for_status()
        return resp.text, resp.url

    def _ensure_playwright_browser(self) -> Any:
        if self._pw_browser is not None:
            return self._pw_browser
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Run: pip install playwright && playwright install chromium"
            ) from exc

        self._pw_cm = sync_playwright()
        self._pw_instance = self._pw_cm.__enter__()
        self._pw_browser = self._pw_instance.chromium.launch(headless=True)
        return self._pw_browser

    def _fetch_playwright(self, url: str) -> tuple[str, str]:
        try:
            from playwright.sync_api import TimeoutError as PlaywrightTimeout
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Run: pip install playwright && playwright install chromium"
            ) from exc

        self._sleep_politely()
        browser = self._ensure_playwright_browser()
        context = browser.new_context(
            user_agent=self.browser_user_agent,
            locale="en-US",
        )
        page = context.new_page()
        try:
            page.goto(url, wait_until="networkidle", timeout=25000)
            page.wait_for_timeout(1500)
            return page.content(), page.url
        except PlaywrightTimeout:
            logger.warning("Playwright networkidle timed out for %s; grabbing partial DOM.", url)
            return page.content(), page.url
        finally:
            context.close()

    def fetch(self, url: str) -> FetchResult:
        parsed = urlparse(url)
        if parsed.scheme == "file":
            raw_path = unquote(parsed.path)
            if raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
                raw_path = raw_path[1:]
            local_file = Path(raw_path)
            if not local_file.exists():
                return FetchResult(url=url, text="", method="local_file", blocked_reason=f"File not found: {local_file}")
            content = local_file.read_text(encoding="utf-8", errors="ignore")
            clean = self._extract_clean_text(content) if "<html" in content.lower() else content.strip()
            return FetchResult(url=url, text=clean[:25000], method="local_file")

        if not self._is_allowed_by_robots(url):
            return FetchResult(
                url=url,
                text="",
                method="none",
                blocked_reason="Disallowed by site's robots.txt",
            )

        html, final_or_err = self._fetch_static(url)
        if not html and final_or_err.startswith("HTTP "):
            return FetchResult(url=url, text="", method="requests", blocked_reason=final_or_err)

        text = self._extract_clean_text(html)
        block_reason = self._detect_login_or_block(text, final_or_err)
        if block_reason:
            return FetchResult(url=url, text=text, method="requests", blocked_reason=block_reason)

        if len(text) >= MIN_MEANINGFUL_TEXT_LEN:
            return FetchResult(url=url, text=text[:25000], method="requests")

        if not self.enable_playwright:
            return FetchResult(
                url=url,
                text=text,
                method="requests",
                blocked_reason="Static content too sparse and Playwright is disabled (ENABLE_PLAYWRIGHT=false)",
            )

        logger.info("Static content sparse (%d chars); falling back to Playwright for %s", len(text), url)
        try:
            pw_html, pw_final_url = self._fetch_playwright(url)
        except RuntimeError as exc:
            return FetchResult(
                url=url,
                text=text,
                method="requests",
                blocked_reason=str(exc),
            )
        pw_text = self._extract_clean_text(pw_html)
        pw_block = self._detect_login_or_block(pw_text, pw_final_url)
        if pw_block:
            return FetchResult(url=url, text=pw_text, method="playwright", blocked_reason=pw_block)

        if len(pw_text) < 120:
            return FetchResult(
                url=url,
                text=pw_text,
                method="playwright",
                blocked_reason="Page rendered empty or unreadable content",
            )

        return FetchResult(url=url, text=pw_text[:25000], method="playwright")
