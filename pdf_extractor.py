"""
pdf_extractor.py — PDF Text Extraction & Link Discovery for MaxCrawler

Extracts:
  • Full text content from PDF documents (via PyMuPDF / fitz)
  • Annotated hyperlinks (URI-type link annotations on each page)
  • Inline URL patterns from the text body (http/https URLs)
  • PDF-to-PDF link chains (detected by .pdf extension)

Provides a ParsedPage compatible output so the crawler pipeline
can treat PDFs identically to HTML pages.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urljoin, urlparse

import fitz  # PyMuPDF

from storage import normalize_url, url_hash

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# URL regex for finding inline links in PDF text
# ──────────────────────────────────────────────

URL_PATTERN = re.compile(
    r'https?://[^\s<>"\')\]\},;!]+',
    re.IGNORECASE,
)

# Common file extensions that are NOT useful pages
SKIP_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".svg", ".ico", ".webp",
    ".mp3", ".mp4", ".avi", ".mov", ".wmv", ".flv", ".wav",
    ".zip", ".rar", ".7z", ".tar", ".gz",
    ".exe", ".msi", ".dmg", ".deb", ".rpm",
    ".css", ".js", ".woff", ".woff2", ".ttf", ".eot",
}


# ──────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────

@dataclass
class PDFLink:
    """A link discovered inside a PDF document."""
    url: str
    url_hash: str
    anchor_text: str
    is_internal: bool
    link_type: str  # "annotation" | "inline" | "pdf-ref"
    is_pdf: bool  # True if target URL ends with .pdf


@dataclass
class PDFContent:
    """Extracted content from a PDF file."""
    url: str
    url_hash: str
    title: str
    clean_text: str
    word_count: int
    page_count: int
    links: list[PDFLink] = field(default_factory=list)
    content_score: float = 0.0
    metadata: dict = field(default_factory=dict)


# ──────────────────────────────────────────────
# PDFExtractor
# ──────────────────────────────────────────────

class PDFExtractor:
    """Extract text, metadata, and links from PDF bytes."""

    def extract(self, pdf_bytes: bytes, source_url: str) -> Optional[PDFContent]:
        """Parse a PDF from raw bytes and return structured content.

        Args:
            pdf_bytes: Raw PDF file content
            source_url: The URL this PDF was downloaded from

        Returns:
            PDFContent with text, links, and metadata, or None on failure.
        """
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:
            logger.warning("Failed to open PDF from %s: %s", source_url[:80], exc)
            return None

        try:
            return self._process_document(doc, source_url)
        except Exception as exc:
            logger.error("Error extracting PDF %s: %s", source_url[:80], exc)
            return None
        finally:
            doc.close()

    def _process_document(self, doc: fitz.Document, source_url: str) -> PDFContent:
        """Process an opened PyMuPDF document."""
        source_domain = urlparse(source_url).netloc.lower()
        h = url_hash(source_url)

        # Extract metadata
        metadata = doc.metadata or {}
        title = (metadata.get("title") or "").strip()

        # Extract text and links from all pages
        all_text_parts: list[str] = []
        all_links: list[PDFLink] = []
        seen_urls: set[str] = set()

        for page_num in range(len(doc)):
            page = doc[page_num]

            # --- Text extraction ---
            page_text = page.get_text("text")
            if page_text.strip():
                all_text_parts.append(page_text.strip())

            # --- Annotation links (clickable hyperlinks in the PDF) ---
            for link in page.get_links():
                uri = link.get("uri", "")
                if not uri:
                    continue
                self._add_link(
                    uri, source_url, source_domain,
                    anchor_text=f"PDF link (page {page_num + 1})",
                    link_type="annotation",
                    seen_urls=seen_urls,
                    links_out=all_links,
                )

            # --- Inline URL patterns in text ---
            for match in URL_PATTERN.finditer(page_text):
                url_str = match.group(0).rstrip(".,;:!?)")
                self._add_link(
                    url_str, source_url, source_domain,
                    anchor_text=f"Text URL (page {page_num + 1})",
                    link_type="inline",
                    seen_urls=seen_urls,
                    links_out=all_links,
                )

        # Combine text
        clean_text = "\n\n".join(all_text_parts)
        word_count = len(clean_text.split())

        # If no title from metadata, use first meaningful line
        if not title and clean_text:
            first_lines = clean_text.split("\n")
            for line in first_lines:
                stripped = line.strip()
                if len(stripped) > 5 and len(stripped) < 200:
                    title = stripped
                    break

        # Content score for PDFs
        content_score = self._score_pdf(word_count, len(all_links), len(doc))

        return PDFContent(
            url=normalize_url(source_url),
            url_hash=h,
            title=title or "Untitled PDF",
            clean_text=clean_text,
            word_count=word_count,
            page_count=len(doc),
            links=all_links,
            content_score=content_score,
            metadata={
                "author": metadata.get("author", ""),
                "subject": metadata.get("subject", ""),
                "creator": metadata.get("creator", ""),
                "producer": metadata.get("producer", ""),
                "page_count": len(doc),
            },
        )

    def _add_link(
        self,
        raw_url: str,
        source_url: str,
        source_domain: str,
        anchor_text: str,
        link_type: str,
        seen_urls: set[str],
        links_out: list[PDFLink],
    ) -> None:
        """Validate, normalize, deduplicate, and add a link."""
        # Resolve relative URLs against the PDF source
        abs_url = urljoin(source_url, raw_url)
        abs_url = normalize_url(abs_url)

        parsed = urlparse(abs_url)
        if parsed.scheme not in ("http", "https"):
            return

        # Skip known non-page extensions (images, media, etc.)
        path_lower = parsed.path.lower()
        ext = "." + path_lower.rsplit(".", 1)[-1] if "." in path_lower else ""
        if ext in SKIP_EXTENSIONS:
            return

        # Dedup within this document
        if abs_url in seen_urls:
            return
        seen_urls.add(abs_url)

        target_domain = parsed.netloc.lower()
        is_internal = target_domain == source_domain
        is_pdf = path_lower.endswith(".pdf")

        # Mark PDF-to-PDF references with a special type
        actual_type = "pdf-ref" if is_pdf else link_type

        links_out.append(PDFLink(
            url=abs_url,
            url_hash=url_hash(abs_url),
            anchor_text=anchor_text,
            is_internal=is_internal,
            link_type=actual_type,
            is_pdf=is_pdf,
        ))

    @staticmethod
    def _score_pdf(word_count: int, link_count: int, page_count: int) -> float:
        """Heuristic quality score for a PDF document.

        Factors:
          • Word count (more text = higher quality, saturates ~3000)
          • Page count (multi-page docs tend to be more substantial)
          • Link density (many links relative to words = index/TOC page)
        """
        # Word signal (0-1)
        wc_score = min(word_count / 3000.0, 1.0) if word_count > 0 else 0.0

        # Page count signal (0-1, multi-page bonus)
        page_score = min(page_count / 10.0, 1.0) if page_count > 0 else 0.0

        # Link density penalty
        if word_count > 0:
            links_per_100 = (link_count / word_count) * 100
            link_penalty = max(0.0, 1.0 - (links_per_100 / 20.0))
        else:
            link_penalty = 0.0

        raw = 0.40 * wc_score + 0.30 * page_score + 0.30 * link_penalty
        return round(max(0.0, min(1.0, raw)), 4)
