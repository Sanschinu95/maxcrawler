"""
scraper.py — Async Page Fetcher, HTML Parser, Link Classifier & Content Scorer

Components:
  • PageFetcher  — aiohttp with timeout, redirect cap, User-Agent rotation
  • PageParser   — BeautifulSoup extraction: title, clean text, word count, hrefs
  • LinkClassifier — nav / contextual / footer detection via DOM position
  • ContentScorer  — heuristic 0.0–1.0 based on text density, word count, link ratio
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urljoin, urlparse

import aiohttp
from bs4 import BeautifulSoup, Comment, Tag

from storage import normalize_url, url_hash

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

# Honest bot User-Agent — many sites (e.g. Wikipedia) block spoofed browser UAs
# via TLS fingerprinting and require proper bot identification.
BOT_USER_AGENT = (
    "MaxCrawler/1.0 (Research Project; https://github.com/maxcrawler) "
    "Python/aiohttp"
)

USER_AGENTS = [
    BOT_USER_AGENT,
]

DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=30, connect=10)
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MB cap

# Tags whose text content is never useful
STRIP_TAGS = {"script", "style", "noscript", "svg", "math", "iframe", "object", "embed"}

# Regions considered navigation
NAV_TAGS = {"nav", "header"}
FOOTER_TAGS = {"footer"}

# Elements with these roles/classes often contain nav links
NAV_INDICATORS = re.compile(
    r"(navbar|nav-bar|navigation|menu|sidebar|breadcrumb|topbar|header-link)",
    re.IGNORECASE,
)
FOOTER_INDICATORS = re.compile(
    r"(footer|foot|bottom-bar|copyright|site-info)", re.IGNORECASE
)


# ──────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────

@dataclass
class ExtractedLink:
    """A single link extracted from a page."""
    url: str
    url_hash: str
    anchor_text: str
    is_internal: bool
    link_type: str  # "nav" | "contextual" | "footer"


@dataclass
class ParsedPage:
    """Result of parsing a single HTML page."""
    url: str
    url_hash: str
    title: str
    raw_html: str
    clean_text: str
    word_count: int
    links: list[ExtractedLink] = field(default_factory=list)
    content_score: float = 0.0


@dataclass
class FetchResult:
    """Result of fetching a URL."""
    url: str
    final_url: str  # after redirects
    status_code: int
    content_type: str
    html: str
    success: bool
    error: Optional[str] = None
    raw_bytes: Optional[bytes] = None  # Raw response bytes (used for PDFs)
    is_pdf: bool = False  # True when content is application/pdf


# ──────────────────────────────────────────────
# PageFetcher — async HTTP client
# ──────────────────────────────────────────────

class PageFetcher:
    """Async page fetcher using aiohttp with safety limits."""

    def __init__(
        self,
        timeout: aiohttp.ClientTimeout = DEFAULT_TIMEOUT,
        max_redirects: int = MAX_REDIRECTS,
        max_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self._timeout = timeout
        self._max_redirects = max_redirects
        self._max_bytes = max_bytes
        self._session: Optional[aiohttp.ClientSession] = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=self._timeout,
                headers={
                    "User-Agent": BOT_USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.9",
                },
                max_field_size=16384,
            )
        return self._session

    async def fetch(self, url: str) -> FetchResult:
        """Fetch a URL and return the HTML body.

        Handles:
        • Timeout / connection errors
        • Non-HTML content types → skip
        • Infinite redirects → capped at MAX_REDIRECTS
        • Oversized responses → capped at MAX_RESPONSE_BYTES
        """
        session = await self._ensure_session()
        try:
            async with session.get(
                url,
                allow_redirects=True,
                max_redirects=self._max_redirects,
            ) as response:
                content_type = response.headers.get("Content-Type", "")

                # Check if this is a PDF
                if "application/pdf" in content_type:
                    body_bytes = await response.content.read(self._max_bytes)
                    return FetchResult(
                        url=url,
                        final_url=str(response.url),
                        status_code=response.status,
                        content_type=content_type,
                        html="",
                        success=response.status == 200,
                        error=None if response.status == 200 else f"HTTP {response.status}",
                        raw_bytes=body_bytes,
                        is_pdf=True,
                    )

                # Accept text/html, application/xhtml, and text/plain (some sites
                # like Wikipedia may serve text/plain depending on request headers)
                allowed_types = ("text/html", "application/xhtml", "text/plain")
                if not any(t in content_type for t in allowed_types):
                    return FetchResult(
                        url=url,
                        final_url=str(response.url),
                        status_code=response.status,
                        content_type=content_type,
                        html="",
                        success=False,
                        error=f"Non-HTML content type: {content_type}",
                    )

                # Read with size cap
                body_bytes = await response.content.read(self._max_bytes)
                # Detect encoding
                encoding = response.charset or "utf-8"
                try:
                    html = body_bytes.decode(encoding, errors="replace")
                except (LookupError, UnicodeDecodeError):
                    html = body_bytes.decode("utf-8", errors="replace")

                return FetchResult(
                    url=url,
                    final_url=str(response.url),
                    status_code=response.status,
                    content_type=content_type,
                    html=html,
                    success=response.status == 200,
                    error=None if response.status == 200 else f"HTTP {response.status}",
                )

        except aiohttp.TooManyRedirects:
            logger.warning("Too many redirects: %s", url)
            return FetchResult(
                url=url, final_url=url, status_code=0,
                content_type="", html="", success=False,
                error="Too many redirects",
            )
        except aiohttp.ClientError as exc:
            logger.warning("Client error fetching %s: %s", url, exc)
            return FetchResult(
                url=url, final_url=url, status_code=0,
                content_type="", html="", success=False,
                error=str(exc),
            )
        except Exception as exc:
            logger.error("Unexpected error fetching %s: %s", url, exc)
            return FetchResult(
                url=url, final_url=url, status_code=0,
                content_type="", html="", success=False,
                error=str(exc),
            )

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None


# ──────────────────────────────────────────────
# LinkClassifier — detect nav / contextual / footer
# ──────────────────────────────────────────────

class LinkClassifier:
    """Classify an <a> tag's link_type based on its DOM position."""

    @staticmethod
    def classify(tag: Tag) -> str:
        """Return 'nav', 'footer', or 'contextual' for an <a> tag."""
        # Walk up ancestors looking for semantic containers
        for parent in tag.parents:
            if not isinstance(parent, Tag):
                continue
            parent_name = parent.name.lower()
            # Check tag name
            if parent_name in NAV_TAGS:
                return "nav"
            if parent_name in FOOTER_TAGS:
                return "footer"
            # Check class / id attributes
            classes = " ".join(parent.get("class", []))
            tag_id = parent.get("id", "")
            combined = f"{classes} {tag_id}"
            if NAV_INDICATORS.search(combined):
                return "nav"
            if FOOTER_INDICATORS.search(combined):
                return "footer"
            # Check role attribute
            role = parent.get("role", "").lower()
            if role in ("navigation", "banner"):
                return "nav"
            if role == "contentinfo":
                return "footer"
        return "contextual"


# ──────────────────────────────────────────────
# PageParser — HTML → structured data
# ──────────────────────────────────────────────

class PageParser:
    """Parse raw HTML into structured page data."""

    def __init__(self) -> None:
        self._classifier = LinkClassifier()

    def parse(self, url: str, html: str) -> ParsedPage:
        """Parse HTML and return a ParsedPage with clean text, links, and score."""
        page_hash = url_hash(url)
        source_domain = urlparse(url).netloc.lower()

        soup = BeautifulSoup(html, "html.parser")

        title = self._extract_title(soup)
        clean_text = self._extract_clean_text(soup)
        word_count = len(clean_text.split())
        links = self._extract_links(soup, url, source_domain)

        content_score = ContentScorer.score(
            clean_text=clean_text,
            word_count=word_count,
            link_count=len(links),
            title=title,
        )

        return ParsedPage(
            url=normalize_url(url),
            url_hash=page_hash,
            title=title,
            raw_html=html,
            clean_text=clean_text,
            word_count=word_count,
            links=links,
            content_score=content_score,
        )

    # -- internals ----------------------------------------------------

    @staticmethod
    def _extract_title(soup: BeautifulSoup) -> str:
        """Extract <title> or first <h1>."""
        if soup.title and soup.title.string:
            return soup.title.string.strip()
        h1 = soup.find("h1")
        if h1:
            return h1.get_text(strip=True)
        return ""

    @staticmethod
    def _extract_clean_text(soup: BeautifulSoup) -> str:
        """Extract visible body text, stripping boilerplate tags and comments."""
        # Remove unwanted tags entirely
        for tag_name in STRIP_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()

        # Remove HTML comments
        for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
            comment.extract()

        # Get body text (or full doc if no body tag)
        body = soup.body if soup.body else soup
        text = body.get_text(separator="\n", strip=True)

        # Collapse whitespace
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)

    def _extract_links(
        self, soup: BeautifulSoup, base_url: str, source_domain: str
    ) -> list[ExtractedLink]:
        """Extract and classify all <a href=...> links."""
        links: list[ExtractedLink] = []
        seen_urls: set[str] = set()

        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"].strip()
            if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue

            # Resolve relative URLs
            abs_url = urljoin(base_url, href)
            # Normalize
            abs_url = normalize_url(abs_url)

            # Only keep http(s)
            parsed = urlparse(abs_url)
            if parsed.scheme not in ("http", "https"):
                continue

            # Deduplicate within this page
            if abs_url in seen_urls:
                continue
            seen_urls.add(abs_url)

            target_domain = parsed.netloc.lower()
            is_internal = target_domain == source_domain

            anchor_text = a_tag.get_text(strip=True)[:200]  # cap anchor length
            link_type = self._classifier.classify(a_tag)

            links.append(
                ExtractedLink(
                    url=abs_url,
                    url_hash=url_hash(abs_url),
                    anchor_text=anchor_text,
                    is_internal=is_internal,
                    link_type=link_type,
                )
            )

        return links


# ──────────────────────────────────────────────
# ContentScorer — heuristic page quality scorer
# ──────────────────────────────────────────────

class ContentScorer:
    """Score a page from 0.0 (junk) to 1.0 (high-value content).

    Heuristics:
      1. Word count signal (longer content → higher value, diminishing returns)
      2. Text density (ratio of text length to total HTML)
      3. Link density penalty (high link-to-word ratio = nav/listing page)
      4. Title presence bonus
      5. Paragraph structure bonus (pages with <p> tags score higher)
    """

    # Tunable weights
    W_WORD_COUNT = 0.30
    W_TEXT_DENSITY = 0.25
    W_LINK_DENSITY = 0.20
    W_TITLE = 0.10
    W_STRUCTURE = 0.15

    @classmethod
    def score(
        cls,
        clean_text: str,
        word_count: int,
        link_count: int,
        title: str,
        html_length: int = 0,
    ) -> float:
        """Compute a composite content quality score in [0.0, 1.0]."""
        # 1. Word count signal (0-1 scale, saturates ~2000 words)
        wc_score = min(word_count / 2000.0, 1.0) if word_count > 0 else 0.0

        # 2. Text density: ratio of clean text chars to raw HTML chars
        text_len = len(clean_text)
        if html_length > 0:
            density = min(text_len / html_length, 1.0)
        else:
            # Fallback: estimate from word count
            density = min(word_count / 500.0, 1.0) if word_count > 0 else 0.0

        # 3. Link density penalty (links per 100 words)
        if word_count > 0:
            links_per_100 = (link_count / word_count) * 100
            link_penalty = max(0.0, 1.0 - (links_per_100 / 30.0))
        else:
            link_penalty = 0.0

        # 4. Title presence
        title_bonus = 1.0 if title.strip() else 0.0

        # 5. Paragraph structure (approximate by counting double newlines)
        para_count = clean_text.count("\n\n") + 1
        structure = min(para_count / 5.0, 1.0)

        # Weighted composite
        raw = (
            cls.W_WORD_COUNT * wc_score
            + cls.W_TEXT_DENSITY * density
            + cls.W_LINK_DENSITY * link_penalty
            + cls.W_TITLE * title_bonus
            + cls.W_STRUCTURE * structure
        )

        return round(max(0.0, min(1.0, raw)), 4)
