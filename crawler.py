"""
crawler.py — Async Crawl Engine for MaxCrawler

Components:
  • CrawlEngine     — asyncio orchestrator: worker pool, priority queue, lifecycle
  • PriorityQueue   — heapq-based URL queue with depth-aware scoring
  • RobotsManager   — async robots.txt fetcher, parser, and cache
  • DomainThrottle  — adaptive per-domain politeness delays
  • BackgroundWorker — non-blocking content processing pipeline
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import aiohttp

from embedder import Embedder
from graph_builder import CrawlGraph
from groq_summarizer import HybridRouter, load_groq_api_keys
from pdf_extractor import PDFExtractor, PDFLink
from scraper import ExtractedLink, PageFetcher, PageParser, ParsedPage
from storage import StorageManager, normalize_url, url_hash

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

DEFAULT_WORKERS = 5
DEFAULT_DEPTH = 3
DEFAULT_MAX_PAGES = 100
DEFAULT_SCORE_THRESHOLD = 0.3
DEFAULT_POLITENESS_DELAY = 1.0  # seconds between requests to same domain
MIN_POLITENESS_DELAY = 0.5
MAX_POLITENESS_DELAY = 10.0
ROBOTS_FETCH_TIMEOUT = 10  # seconds
USER_AGENT_NAME = "MaxCrawler/1.0"


# ──────────────────────────────────────────────
# PriorityQueue — depth-aware URL scheduling
# ──────────────────────────────────────────────

@dataclass(order=True)
class QueueItem:
    """Priority queue entry. Lower priority value = higher urgency.

    Priority formula: depth * 10 - parent_score * 5
    (shallow pages from high-scoring parents get crawled first)
    """
    priority: float
    url: str = field(compare=False)
    url_hash: str = field(compare=False)
    depth: int = field(compare=False)
    parent_score: float = field(compare=False, default=0.0)


class PriorityQueue:
    """Thread-safe-ish heapq wrapper for URL scheduling."""

    def __init__(self) -> None:
        self._heap: list[QueueItem] = []
        self._seen: set[str] = set()
        self._lock = asyncio.Lock()

    async def push(
        self, url: str, depth: int, parent_score: float = 0.0
    ) -> bool:
        """Add a URL to the queue. Returns False if already seen."""
        h = url_hash(url)
        async with self._lock:
            if h in self._seen:
                return False
            self._seen.add(h)
            priority = depth * 10.0 - parent_score * 5.0
            heapq.heappush(
                self._heap,
                QueueItem(
                    priority=priority,
                    url=normalize_url(url),
                    url_hash=h,
                    depth=depth,
                    parent_score=parent_score,
                ),
            )
            return True

    async def pop(self) -> Optional[QueueItem]:
        """Pop the highest-priority URL."""
        async with self._lock:
            if self._heap:
                return heapq.heappop(self._heap)
            return None

    async def size(self) -> int:
        async with self._lock:
            return len(self._heap)

    def is_seen(self, url: str) -> bool:
        return url_hash(url) in self._seen

    @property
    def total_seen(self) -> int:
        return len(self._seen)


# ──────────────────────────────────────────────
# RobotsManager — robots.txt fetcher + cache
# ──────────────────────────────────────────────

class RobotsManager:
    """Async robots.txt handler with per-domain caching.

    Fetches and caches robots.txt for each domain, respects
    Crawl-delay directives, and checks URL allowability.
    """

    def __init__(self) -> None:
        self._cache: dict[str, RobotFileParser] = {}
        self._crawl_delays: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def is_allowed(self, url: str, session: aiohttp.ClientSession) -> bool:
        """Check if a URL is allowed by its domain's robots.txt."""
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        robots_url = f"{parsed.scheme}://{domain}/robots.txt"

        async with self._lock:
            if domain not in self._cache:
                await self._fetch_robots(domain, robots_url, session)

        parser = self._cache.get(domain)
        if parser is None:
            return True  # If we can't fetch robots.txt, allow by default

        try:
            return parser.can_fetch(USER_AGENT_NAME, url)
        except Exception:
            return True  # Malformed robots.txt → allow

    async def get_crawl_delay(self, domain: str) -> Optional[float]:
        """Return the robots.txt Crawl-delay for this domain, if any."""
        return self._crawl_delays.get(domain)

    async def _fetch_robots(
        self, domain: str, robots_url: str, session: aiohttp.ClientSession
    ) -> None:
        """Fetch and parse robots.txt for a domain."""
        parser = RobotFileParser()
        try:
            timeout = aiohttp.ClientTimeout(total=ROBOTS_FETCH_TIMEOUT)
            async with session.get(robots_url, timeout=timeout) as resp:
                if resp.status == 200:
                    text = await resp.text()
                    parser.parse(text.splitlines())
                    # Extract crawl-delay
                    delay = parser.crawl_delay(USER_AGENT_NAME)
                    if delay:
                        self._crawl_delays[domain] = min(
                            float(delay), MAX_POLITENESS_DELAY
                        )
                    logger.debug("robots.txt loaded for %s", domain)
                else:
                    # No robots.txt → allow everything
                    parser.allow_all = True  # type: ignore[attr-defined]
                    logger.debug("No robots.txt for %s (HTTP %d)", domain, resp.status)

        except Exception as exc:
            logger.debug("Failed to fetch robots.txt for %s: %s", domain, exc)
            parser.allow_all = True  # type: ignore[attr-defined]

        self._cache[domain] = parser

    def get_robots_text(self, domain: str) -> Optional[str]:
        """Return the cached robots.txt rules as a string (for storage)."""
        parser = self._cache.get(domain)
        if parser:
            try:
                return str(parser)
            except Exception:
                pass
        return None


# ──────────────────────────────────────────────
# DomainThrottle — per-domain rate limiter
# ──────────────────────────────────────────────

class DomainThrottle:
    """Tracks last request time per domain and enforces politeness delays."""

    def __init__(self, default_delay: float = DEFAULT_POLITENESS_DELAY) -> None:
        self._default_delay = default_delay
        self._last_request: dict[str, float] = {}
        self._delays: dict[str, float] = {}
        self._lock = asyncio.Lock()

    def set_delay(self, domain: str, delay: float) -> None:
        """Set a custom delay for a domain (e.g. from robots.txt)."""
        self._delays[domain] = max(MIN_POLITENESS_DELAY, min(delay, MAX_POLITENESS_DELAY))

    async def wait(self, domain: str) -> None:
        """Wait until enough time has passed since last request to this domain."""
        async with self._lock:
            delay = self._delays.get(domain, self._default_delay)
            last = self._last_request.get(domain, 0.0)
            elapsed = time.monotonic() - last
            if elapsed < delay:
                wait_time = delay - elapsed
                await asyncio.sleep(wait_time)
            self._last_request[domain] = time.monotonic()

    def adapt_delay(self, domain: str, response_time: float) -> None:
        """Adaptively adjust delay based on server response time.

        Slow servers (>2s response) → increase delay.
        Fast servers (<0.5s response) → decrease delay (gently).
        """
        current = self._delays.get(domain, self._default_delay)
        if response_time > 2.0:
            new_delay = min(current * 1.5, MAX_POLITENESS_DELAY)
        elif response_time < 0.5:
            new_delay = max(current * 0.9, MIN_POLITENESS_DELAY)
        else:
            new_delay = current
        self._delays[domain] = new_delay


# ──────────────────────────────────────────────
# BackgroundWorker — content processing pipeline
# ──────────────────────────────────────────────

class BackgroundWorker:
    """Processes crawled pages in the background without blocking the crawl loop.

    Pipeline:
      1. Summarize (Groq or extractive via HybridRouter)
      2. Generate embedding + semantic dedup
      3. Write to content.db (pages + links + semantic_edges)
      4. Update graph with node data + edges
      5. Update index.db with topics/entities (if Groq returned them)
    """

    def __init__(
        self,
        storage: StorageManager,
        summarizer: HybridRouter,
        embedder: Embedder,
        graph: CrawlGraph,
    ) -> None:
        self._storage = storage
        self._summarizer = summarizer
        self._embedder = embedder
        self._graph = graph
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None
        self._processed = 0
        self._running = False

    def start(self) -> None:
        """Start the background processing loop."""
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Background content worker started")

    async def stop(self) -> None:
        """Signal stop and wait for the queue to drain."""
        self._running = False
        if self._task:
            # Wait for remaining items
            try:
                await asyncio.wait_for(self._queue.join(), timeout=60)
            except asyncio.TimeoutError:
                logger.warning("Background worker drain timed out, %d items remaining",
                               self._queue.qsize())
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Background worker stopped (%d pages processed)", self._processed)

    async def enqueue(self, page: ParsedPage) -> None:
        """Add a parsed page to the background processing queue."""
        await self._queue.put({
            "url": page.url,
            "url_hash": page.url_hash,
            "title": page.title,
            "raw_html": page.raw_html,
            "clean_text": page.clean_text,
            "word_count": page.word_count,
            "content_score": page.content_score,
            "links": page.links,
        })

    async def _run_loop(self) -> None:
        """Main processing loop — pulls from queue and processes."""
        while self._running or not self._queue.empty():
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=2.0)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

            try:
                await self._process_item(item)
                self._processed += 1
            except Exception as exc:
                logger.error(
                    "Background worker error processing %s: %s",
                    item.get("url", "?")[:80], exc,
                )
            finally:
                self._queue.task_done()

    async def _process_item(self, item: dict[str, Any]) -> None:
        """Full content processing pipeline for one page."""
        url = item["url"]
        h = item["url_hash"]
        clean_text = item["clean_text"]
        content_score = item["content_score"]
        word_count = item["word_count"]
        links: list[ExtractedLink] = item["links"]

        logger.debug("Processing content for: %s", url[:80])

        # 1. Summarize
        summary_result = await self._summarizer.summarize(
            clean_text, content_score=content_score, word_count=word_count
        )

        # 2. Embed + dedup
        embedding_result = self._embedder.process(
            h, clean_text,
            metadata={"url": url, "score": content_score},
        )

        if embedding_result.dedup.is_duplicate:
            # Mark as skipped in index.db
            self._storage.index.mark_skipped(h)
            logger.info("Skipped duplicate: %s (sim=%.3f with %s)",
                        url[:60],
                        embedding_result.dedup.similarity,
                        embedding_result.dedup.duplicate_of[:12] if embedding_result.dedup.duplicate_of else "?")
            return

        # 3. Write to content.db → pages
        self._storage.content.upsert_page(
            h, url,
            title=item["title"],
            raw_html=item["raw_html"],
            clean_text=clean_text,
            summary=summary_result.summary,
            sentiment=summary_result.sentiment,
            word_count=word_count,
            embedding=embedding_result.serialized,
        )

        # 4. Write to content.db → links
        link_records = []
        for lk in links:
            link_records.append({
                "source_hash": h,
                "target_hash": lk.url_hash,
                "anchor_text": lk.anchor_text,
                "is_internal": lk.is_internal,
                "link_type": lk.link_type,
            })
        if link_records:
            self._storage.content.insert_links(link_records)

        # 5. Update index.db → topics + entities (if Groq produced them)
        if summary_result.topics:
            topics_data = [{"topic": t, "weight": 1.0} for t in summary_result.topics]
            self._storage.index.insert_topics(h, topics_data)

        if summary_result.entities:
            self._storage.index.insert_entities(h, summary_result.entities)

        # 6. Update graph node
        domain = urlparse(url).netloc.lower()
        content_type = "pdf" if url.lower().endswith(".pdf") else "html"
        self._graph.add_node(
            h,
            url=url,
            domain=domain,
            summary=summary_result.summary,
            topics=summary_result.topics,
            sentiment=summary_result.sentiment,
            content_score=content_score,
            content_type=content_type,
        )

        # 7. Add link edges to graph
        for lk in links:
            self._graph.add_link_edge(
                h, lk.url_hash,
                anchor_text=lk.anchor_text,
                is_internal=lk.is_internal,
                link_type=lk.link_type,
            )

        # 8. Write semantic edges to content.db (from ChromaDB similar results)
        similar = self._embedder._store.query_similar(
            embedding_result.vector, n_results=3, exclude_id=h
        )
        for match in similar:
            if match["similarity"] >= 0.5:  # only store meaningful edges
                self._storage.content.insert_semantic_edge(
                    h, match["id"], match["similarity"]
                )
                self._graph.add_semantic_edge(h, match["id"], match["similarity"])

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    @property
    def processed(self) -> int:
        return self._processed


# ──────────────────────────────────────────────
# CrawlEngine — main orchestrator
# ──────────────────────────────────────────────

class CrawlEngine:
    """Async crawl engine with configurable worker pool.

    Orchestrates: fetching → parsing → index.db writes → queue management
    while the BackgroundWorker handles content processing in parallel.
    """

    def __init__(
        self,
        seed_urls: list[str],
        output_dir: Path,
        *,
        max_depth: int = DEFAULT_DEPTH,
        max_pages: int = DEFAULT_MAX_PAGES,
        num_workers: int = DEFAULT_WORKERS,
        groq_api_keys: Optional[list[str]] = None,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        politeness_delay: float = DEFAULT_POLITENESS_DELAY,
    ) -> None:
        self._seed_urls = [normalize_url(u) for u in seed_urls]
        self._output_dir = Path(output_dir)
        self._max_depth = max_depth
        self._max_pages = max_pages
        self._num_workers = num_workers
        self._score_threshold = score_threshold

        # Core components
        self._storage = StorageManager(self._output_dir)
        self._fetcher = PageFetcher()
        self._parser = PageParser()
        self._queue = PriorityQueue()
        self._robots = RobotsManager()
        self._throttle = DomainThrottle(politeness_delay)

        # Content processing
        self._summarizer = HybridRouter(
            groq_api_keys=groq_api_keys,
            score_threshold=score_threshold,
        )
        self._embedder = Embedder(self._output_dir)
        self._graph = CrawlGraph()
        self._pdf_extractor = PDFExtractor()

        self._bg_worker: Optional[BackgroundWorker] = None
        self._crawled_count = 0
        self._start_time = 0.0

    # -- public API ---------------------------------------------------

    async def run(self) -> dict[str, Any]:
        """Execute the full crawl and return summary statistics."""
        logger.info(
            "Starting crawl: seeds=%d, depth=%d, max_pages=%d, workers=%d",
            len(self._seed_urls), self._max_depth,
            self._max_pages, self._num_workers,
        )
        self._start_time = time.monotonic()

        # Initialize subsystems
        self._storage.open()
        self._embedder.open()

        self._bg_worker = BackgroundWorker(
            self._storage, self._summarizer, self._embedder, self._graph
        )
        self._bg_worker.start()

        try:
            # Seed the queue
            for seed_url in self._seed_urls:
                await self._queue.push(seed_url, depth=0, parent_score=1.0)
                domain = urlparse(seed_url).netloc.lower()
                self._storage.index.upsert_domain(domain)

            # Launch worker pool
            workers = [
                asyncio.create_task(self._worker(i))
                for i in range(self._num_workers)
            ]

            # Wait for all workers to finish
            await asyncio.gather(*workers)

            # Drain the background worker
            await self._bg_worker.stop()

            # Final graph analysis
            self._graph.run_analysis()

        except Exception as exc:
            logger.error("Crawl engine error: %s", exc)
            raise

        finally:
            await self._cleanup()

        elapsed = time.monotonic() - self._start_time
        stats = self._build_stats(elapsed)
        logger.info("Crawl complete in %.1fs — %s", elapsed, stats)
        return stats

    # -- worker loop --------------------------------------------------

    async def _worker(self, worker_id: int) -> None:
        """Single crawl worker — pulls URLs from queue and processes them."""
        logger.debug("Worker %d started", worker_id)

        while True:
            # Check termination conditions
            if self._crawled_count >= self._max_pages:
                break

            item = await self._queue.pop()
            if item is None:
                # Queue empty — wait a bit for background to add more, then check again
                await asyncio.sleep(0.5)
                # Check if all work is done
                qsize = await self._queue.size()
                if qsize == 0 and self._bg_worker and self._bg_worker.pending == 0:
                    break
                continue

            if item.depth > self._max_depth:
                continue

            try:
                await self._process_url(item, worker_id)
            except Exception as exc:
                logger.error(
                    "Worker %d error on %s: %s",
                    worker_id, item.url[:80], exc,
                )
                self._storage.index.mark_failed(item.url_hash)

        logger.debug("Worker %d finished", worker_id)

    async def _process_url(self, item: QueueItem, worker_id: int) -> None:
        """Process a single URL: check robots, fetch, parse, enqueue children."""
        url = item.url
        h = item.url_hash
        domain = urlparse(url).netloc.lower()

        # Skip if already crawled (another worker might have processed it)
        status = self._storage.index.get_url_status(h)
        if status in ("crawled", "failed", "skipped"):
            return

        # Register URL in index.db
        self._storage.index.upsert_url(url, depth=item.depth, status="pending")

        # Check robots.txt
        session = await self._fetcher._ensure_session()
        if not await self._robots.is_allowed(url, session):
            logger.info("Blocked by robots.txt: %s", url[:80])
            self._storage.index.mark_skipped(h)
            return

        # Apply per-domain politeness delay
        robots_delay = await self._robots.get_crawl_delay(domain)
        if robots_delay:
            self._throttle.set_delay(domain, robots_delay)
        await self._throttle.wait(domain)

        # Fetch
        t0 = time.monotonic()
        fetch_result = await self._fetcher.fetch(url)
        response_time = time.monotonic() - t0

        # Adapt politeness based on response time
        self._throttle.adapt_delay(domain, response_time)

        if not fetch_result.success:
            logger.info(
                "Fetch failed [w%d]: %s — %s",
                worker_id, url[:60], fetch_result.error,
            )
            self._storage.index.mark_failed(h)
            return

        # ─── PDF branch ───────────────────────────────────────────
        if fetch_result.is_pdf and fetch_result.raw_bytes:
            pdf_content = self._pdf_extractor.extract(fetch_result.raw_bytes, fetch_result.final_url)
            if pdf_content is None:
                logger.info("[w%d] PDF extraction failed: %s", worker_id, url[:60])
                self._storage.index.mark_failed(h)
                return

            # Convert PDFLinks → ExtractedLinks for the rest of the pipeline
            extracted_links = [
                ExtractedLink(
                    url=pl.url,
                    url_hash=pl.url_hash,
                    anchor_text=pl.anchor_text,
                    is_internal=pl.is_internal,
                    link_type=pl.link_type,
                )
                for pl in pdf_content.links
            ]

            # Build a ParsedPage from PDF content for the background worker
            page = ParsedPage(
                url=pdf_content.url,
                url_hash=pdf_content.url_hash,
                title=pdf_content.title,
                raw_html="",  # No HTML for PDFs
                clean_text=pdf_content.clean_text,
                word_count=pdf_content.word_count,
                links=extracted_links,
                content_score=pdf_content.content_score,
            )

            self._storage.index.mark_crawled(h, page.content_score)
            self._storage.index.upsert_domain(domain)
            self._storage.index.increment_domain_count(domain, page.content_score)

            self._crawled_count += 1

            logger.info(
                "[w%d] Crawled PDF %d/%d: %s (score=%.2f, words=%d, links=%d, pages=%d)",
                worker_id, self._crawled_count, self._max_pages,
                url[:60], page.content_score, page.word_count,
                len(page.links), pdf_content.page_count,
            )

            await self._enqueue_children(page.links, item.depth, page.content_score)

            if self._bg_worker:
                await self._bg_worker.enqueue(page)
            return

        # ─── HTML branch ──────────────────────────────────────────
        # Parse
        page = self._parser.parse(fetch_result.final_url, fetch_result.html)

        # Update index.db immediately (non-blocking for crawl loop)
        self._storage.index.mark_crawled(h, page.content_score)
        self._storage.index.upsert_domain(domain)
        self._storage.index.increment_domain_count(domain, page.content_score)

        # Store robots rules if we have them
        robots_text = self._robots.get_robots_text(domain)
        if robots_text:
            self._storage.index.upsert_domain(domain, robots_rules=robots_text)

        self._crawled_count += 1

        logger.info(
            "[w%d] Crawled %d/%d: %s (score=%.2f, words=%d, links=%d)",
            worker_id, self._crawled_count, self._max_pages,
            url[:60], page.content_score, page.word_count, len(page.links),
        )

        # Enqueue child URLs
        await self._enqueue_children(page.links, item.depth, page.content_score)

        # Send to background worker for content processing
        if self._bg_worker:
            await self._bg_worker.enqueue(page)

    async def _enqueue_children(
        self,
        links: list[ExtractedLink],
        parent_depth: int,
        parent_score: float,
    ) -> None:
        """Add discovered child URLs to the priority queue."""
        child_depth = parent_depth + 1
        if child_depth > self._max_depth:
            return

        for link in links:
            # Only follow http/https
            parsed = urlparse(link.url)
            if parsed.scheme not in ("http", "https"):
                continue

            # Skip if already in index
            if self._storage.index.is_seen(link.url):
                continue

            await self._queue.push(link.url, child_depth, parent_score)

    # -- cleanup & stats ----------------------------------------------

    async def _cleanup(self) -> None:
        """Clean up all resources."""
        await self._fetcher.close()
        await self._summarizer.close()
        self._embedder.close()
        self._storage.close()
        logger.info("All resources cleaned up")

    def _build_stats(self, elapsed: float) -> dict[str, Any]:
        """Build final crawl statistics."""
        graph_stats = self._graph.get_summary_stats()
        return {
            "elapsed_seconds": round(elapsed, 2),
            "pages_crawled": self._crawled_count,
            "urls_discovered": self._queue.total_seen,
            "pages_per_second": round(self._crawled_count / max(elapsed, 0.1), 2),
            "graph_nodes": graph_stats["nodes"],
            "graph_edges": graph_stats["edges"],
            "communities": graph_stats["communities"],
            "vectors_stored": self._embedder.vector_count,
            "bg_processed": self._bg_worker.processed if self._bg_worker else 0,
        }

    @property
    def graph(self) -> CrawlGraph:
        """Access the crawl graph (for visualization after crawl)."""
        return self._graph
