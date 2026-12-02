from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger("job_applier.fetcher")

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
    def __init__(self, user_agent: str, polite_delay: float = 3.0) -> None:
        self.user_agent = user_agent
        self.polite_delay = polite_delay
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._last_request_ts: float = 0.0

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
    def _extract_clean_text(html: str) -> str:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
            tag.decompose()
        lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
        non_empty = [line for line in lines if line]
        return "\n".join(non_empty)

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

    def _fetch_playwright(self, url: str) -> tuple[str, str]:
        try:
            from playwright.sync_api import TimeoutError as PlaywrightTimeout
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Run: pip install playwright && playwright install chromium"
            ) from exc

        self._sleep_politely()
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(user_agent=self.user_agent)
            page = context.new_page()
            try:
                page.goto(url, wait_until="networkidle", timeout=25000)
                page.wait_for_timeout(1500)
                html = page.content()
                final_url = page.url
                return html, final_url
            except PlaywrightTimeout:
                logger.warning("Playwright networkidle timed out for %s; grabbing partial DOM.", url)
                return page.content(), page.url
            finally:
                context.close()
                browser.close()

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

        logger.info("Static content sparse (%d chars); falling back to Playwright for %s", len(text), url)
        pw_html, pw_final_url = self._fetch_playwright(url)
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
