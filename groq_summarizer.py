"""
groq_summarizer.py — Hybrid Summarization Engine for MaxCrawler

Components:
  • GroqClient         — OpenAI-compatible API client for Groq (llama-3.3-70b-versatile)
                         with round-robin API key rotation across multiple keys
  • ExtractSummarizer  — Extractive fallback via sumy (top 3 sentences)
  • HybridRouter       — Routes pages to Groq or extractive based on content_score + word_count
  • SummaryResult      — Strict JSON schema output
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import aiohttp
from sumy.nlp.stemmers import Stemmer
from sumy.nlp.tokenizers import Tokenizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.lsa import LsaSummarizer
from sumy.utils import get_stop_words

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_TEMPERATURE = 0.1

# Hybrid routing thresholds
GROQ_SCORE_THRESHOLD = 0.5
GROQ_WORD_THRESHOLD = 500

# Retry / backoff
MAX_RETRIES = 3
BASE_BACKOFF = 2.0  # seconds

# Max input text sent to Groq (chars) — ~8k tokens
MAX_INPUT_CHARS = 24_000

SUMY_LANGUAGE = "english"
SUMY_SENTENCE_COUNT = 3

# ──────────────────────────────────────────────
# Prompt Template
# ──────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a structured data extraction engine. "
    "Given the text of a web page, produce ONLY a valid JSON object with the schema below. "
    "Do NOT include markdown, code fences, preamble, or any explanation. "
    "Return ONLY the raw JSON object.\n\n"
    "Schema:\n"
    "{\n"
    '  "summary": "2-3 sentence distillation of page content",\n'
    '  "topics": ["topic1", "topic2", "topic3"],\n'
    '  "entities": {\n'
    '    "orgs": [],\n'
    '    "people": [],\n'
    '    "dates": []\n'
    "  },\n"
    '  "sentiment": "positive|neutral|negative",\n'
    '  "content_score": 0.0\n'
    "}"
)


# ──────────────────────────────────────────────
# API Key Loader
# ──────────────────────────────────────────────

def load_groq_api_keys(explicit_keys: Optional[list[str]] = None) -> list[str]:
    """Load Groq API keys from explicit list, CLI arg, or environment variables.

    Checks GROQ_API_KEY_1, GROQ_API_KEY_2, ... GROQ_API_KEY_N in .env / os env.
    Falls back to a single GROQ_API_KEY if the numbered variants aren't set.
    """
    if explicit_keys:
        keys = [k for k in explicit_keys if k and k.strip()]
        if keys:
            return keys

    keys: list[str] = []
    # Numbered keys: GROQ_API_KEY_1 .. GROQ_API_KEY_20
    for i in range(1, 21):
        val = os.environ.get(f"GROQ_API_KEY_{i}", "").strip()
        if val:
            keys.append(val)

    # Fallback to single key
    if not keys:
        single = os.environ.get("GROQ_API_KEY", "").strip()
        if single:
            keys.append(single)

    return keys


# ──────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────

@dataclass
class SummaryResult:
    """Structured output from summarization (matches JSON schema)."""
    summary: str = ""
    topics: list[str] = field(default_factory=list)
    entities: dict[str, list[str]] = field(default_factory=lambda: {
        "orgs": [], "people": [], "dates": []
    })
    sentiment: str = "neutral"
    content_score: float = 0.0
    source: str = "extractive"  # "groq" | "extractive"

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "topics": self.topics,
            "entities": self.entities,
            "sentiment": self.sentiment,
            "content_score": self.content_score,
        }


# ──────────────────────────────────────────────
# Extractive Summarizer (sumy)
# ──────────────────────────────────────────────

class ExtractSummarizer:
    """Fallback summarizer using sumy's LSA algorithm."""

    def __init__(
        self,
        language: str = SUMY_LANGUAGE,
        sentence_count: int = SUMY_SENTENCE_COUNT,
    ) -> None:
        self._language = language
        self._sentence_count = sentence_count
        self._stemmer = Stemmer(language)
        self._summarizer = LsaSummarizer(self._stemmer)
        self._summarizer.stop_words = get_stop_words(language)

    def summarize(self, text: str, content_score: float = 0.0) -> SummaryResult:
        """Produce a simple extractive summary (top N sentences)."""
        if not text or not text.strip():
            return SummaryResult(
                summary="No content available.",
                content_score=content_score,
                source="extractive",
            )

        try:
            parser = PlaintextParser.from_string(text, Tokenizer(self._language))
            sentences = self._summarizer(parser.document, self._sentence_count)
            summary_text = " ".join(str(s) for s in sentences)
        except Exception as exc:
            logger.warning("Extractive summarization failed: %s", exc)
            # Fallback: first 3 sentences by splitting on period
            parts = text.split(". ")[:3]
            summary_text = ". ".join(parts).strip()
            if summary_text and not summary_text.endswith("."):
                summary_text += "."

        return SummaryResult(
            summary=summary_text,
            content_score=content_score,
            source="extractive",
        )


# ──────────────────────────────────────────────
# Groq API Client — Round-Robin Multi-Key
# ──────────────────────────────────────────────

class GroqClient:
    """Async client for Groq's OpenAI-compatible chat completions API.

    Features:
      • Round-robin rotation across multiple API keys
      • On 429 rate-limit → immediately rotates to next key before backoff
      • Exponential backoff on server errors (5xx) and network issues
      • Input truncation to stay within context window
      • Strict JSON output parsing with fallback
    """

    def __init__(self, api_keys: list[str]) -> None:
        if not api_keys:
            raise ValueError("At least one Groq API key is required")
        self._api_keys = api_keys
        self._key_cycle = itertools.cycle(api_keys)
        self._current_key = next(self._key_cycle)
        self._session: Optional[aiohttp.ClientSession] = None
        logger.info("GroqClient initialized with %d API key(s)", len(api_keys))

    def _rotate_key(self) -> str:
        """Advance to the next API key in the round-robin cycle."""
        self._current_key = next(self._key_cycle)
        key_suffix = self._current_key[-6:]
        logger.debug("Rotated to Groq key ending ...%s", key_suffix)
        return self._current_key

    async def _get_session(self) -> aiohttp.ClientSession:
        """Return a session — header auth is set per-request, not per-session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=60),
            )
        return self._session

    async def summarize(
        self, text: str, content_score: float = 0.0
    ) -> SummaryResult:
        """Send text to Groq and parse the structured JSON response."""
        # Truncate to fit context window
        truncated = text[:MAX_INPUT_CHARS]
        if len(text) > MAX_INPUT_CHARS:
            logger.debug(
                "Input truncated from %d to %d chars for Groq",
                len(text), MAX_INPUT_CHARS,
            )

        payload = {
            "model": GROQ_MODEL,
            "temperature": GROQ_TEMPERATURE,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Analyze the following web page text and return the "
                        f"JSON object as specified.\n\n---\n{truncated}\n---"
                    ),
                },
            ],
        }

        raw_response = await self._call_with_retry(payload)
        return self._parse_response(raw_response, content_score)

    async def _call_with_retry(self, payload: dict) -> str:
        """POST to Groq with round-robin key rotation and exponential backoff.

        Strategy:
          1. Try current key
          2. On 429 → rotate key immediately, then backoff
          3. On 5xx → backoff with same key, then retry
          4. On network error → backoff, retry
          5. After MAX_RETRIES total failures → raise
        """
        session = await self._get_session()
        url = f"{GROQ_BASE_URL}/chat/completions"

        last_error: Optional[Exception] = None
        total_keys = len(self._api_keys)

        for attempt in range(MAX_RETRIES * total_keys):
            headers = {
                "Authorization": f"Bearer {self._current_key}",
                "Content-Type": "application/json",
            }
            key_suffix = self._current_key[-6:]

            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    body = await resp.text()

                    if resp.status == 200:
                        data = json.loads(body)
                        return data["choices"][0]["message"]["content"]

                    if resp.status == 429:
                        # Rate limited — rotate key immediately
                        logger.warning(
                            "Groq 429 rate limited (key ...%s, attempt %d) — rotating key",
                            key_suffix, attempt + 1,
                        )
                        self._rotate_key()
                        wait = BASE_BACKOFF * (2 ** (attempt // total_keys))
                        wait = min(wait, 30.0)
                        await asyncio.sleep(wait)
                        continue

                    if resp.status >= 500:
                        wait = BASE_BACKOFF * (2 ** (attempt // total_keys))
                        wait = min(wait, 30.0)
                        logger.warning(
                            "Groq %d (key ...%s, attempt %d) — retrying in %.1fs",
                            resp.status, key_suffix, attempt + 1, wait,
                        )
                        await asyncio.sleep(wait)
                        continue

                    # Non-retryable HTTP error (4xx except 429)
                    logger.error("Groq API error %d: %s", resp.status, body[:500])
                    raise RuntimeError(f"Groq API error {resp.status}: {body[:200]}")

            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last_error = exc
                self._rotate_key()
                wait = BASE_BACKOFF * (2 ** (attempt // total_keys))
                wait = min(wait, 30.0)
                logger.warning(
                    "Groq network error (key ...%s, attempt %d): %s — retrying in %.1fs",
                    key_suffix, attempt + 1, exc, wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"Groq API failed after {MAX_RETRIES * total_keys} attempts "
            f"across {total_keys} key(s): {last_error}"
        )

    @staticmethod
    def _parse_response(raw: str, content_score: float) -> SummaryResult:
        """Parse the raw Groq response into a SummaryResult.

        Handles cases where the model wraps JSON in markdown code fences.
        """
        cleaned = raw.strip()

        # Strip markdown code fences if present
        fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Last resort: try to find a JSON object in the text
            obj_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if obj_match:
                try:
                    data = json.loads(obj_match.group())
                except json.JSONDecodeError:
                    logger.error("Failed to parse Groq JSON: %s", cleaned[:300])
                    return SummaryResult(
                        summary=cleaned[:500],
                        content_score=content_score,
                        source="groq",
                    )
            else:
                logger.error("No JSON object found in Groq response: %s", cleaned[:300])
                return SummaryResult(
                    summary=cleaned[:500],
                    content_score=content_score,
                    source="groq",
                )

        # Build result with safe access
        entities_raw = data.get("entities", {})
        if not isinstance(entities_raw, dict):
            entities_raw = {}

        return SummaryResult(
            summary=data.get("summary", ""),
            topics=data.get("topics", [])[:10],
            entities={
                "orgs": entities_raw.get("orgs", []),
                "people": entities_raw.get("people", []),
                "dates": entities_raw.get("dates", []),
            },
            sentiment=data.get("sentiment", "neutral"),
            content_score=data.get("content_score", content_score),
            source="groq",
        )

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None


# ──────────────────────────────────────────────
# HybridRouter — decides Groq vs. extractive
# ──────────────────────────────────────────────

class HybridRouter:
    """Routes summarization to Groq (rich content) or extractive (low-value).

    Routing rule:
      content_score > 0.5 AND word_count > 500 → Groq
      otherwise → extractive

    If Groq fails, falls back to extractive automatically.
    """

    def __init__(
        self,
        groq_api_keys: Optional[list[str]] = None,
        score_threshold: float = GROQ_SCORE_THRESHOLD,
        word_threshold: int = GROQ_WORD_THRESHOLD,
    ) -> None:
        self._groq: Optional[GroqClient] = None
        if groq_api_keys:
            self._groq = GroqClient(groq_api_keys)
        self._extractive = ExtractSummarizer()
        self._score_threshold = score_threshold
        self._word_threshold = word_threshold

    @classmethod
    def from_env(
        cls,
        score_threshold: float = GROQ_SCORE_THRESHOLD,
        word_threshold: int = GROQ_WORD_THRESHOLD,
    ) -> "HybridRouter":
        """Create a HybridRouter loading API keys from environment variables."""
        keys = load_groq_api_keys()
        if keys:
            logger.info("Loaded %d Groq API key(s) from environment", len(keys))
        else:
            logger.warning("No Groq API keys found — will use extractive only")
        return cls(
            groq_api_keys=keys or None,
            score_threshold=score_threshold,
            word_threshold=word_threshold,
        )

    def _should_use_groq(self, content_score: float, word_count: int) -> bool:
        """Decide if the page warrants Groq summarization."""
        if self._groq is None:
            return False
        return content_score > self._score_threshold and word_count > self._word_threshold

    async def summarize(
        self,
        text: str,
        content_score: float = 0.0,
        word_count: int = 0,
    ) -> SummaryResult:
        """Summarize text using the appropriate backend."""
        if self._should_use_groq(content_score, word_count):
            logger.info(
                "Routing to Groq (score=%.2f, words=%d)", content_score, word_count
            )
            try:
                result = await self._groq.summarize(text, content_score)  # type: ignore[union-attr]
                logger.info("Groq summarization succeeded")
                return result
            except Exception as exc:
                logger.warning(
                    "Groq summarization failed, falling back to extractive: %s", exc
                )
                # Fall through to extractive

        logger.debug(
            "Using extractive summarizer (score=%.2f, words=%d)",
            content_score, word_count,
        )
        return self._extractive.summarize(text, content_score)

    async def close(self) -> None:
        if self._groq:
            await self._groq.close()
