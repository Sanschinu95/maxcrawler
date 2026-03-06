"""
storage.py — Dual-Database Architecture for MaxCrawler

Two SQLite databases:
  • index.db  — Fast lookup & indexing (WAL mode, kept hot during crawl)
  • content.db — Rich content storage (async background writes)

Shared key between both DBs: url_hash (SHA256 of normalized URL).
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional
from urllib.parse import urldefrag, urlparse

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# URL Hash Utility
# ──────────────────────────────────────────────

def normalize_url(url: str) -> str:
    """Normalize a URL for consistent hashing.

    • Strips fragment
    • Lower-cases scheme + host
    • Removes trailing slash (unless path is just '/')
    """
    url = url.strip()
    url, _ = urldefrag(url)
    parsed = urlparse(url)

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") if parsed.path != "/" else "/"
    query = parsed.query
    normalized = f"{scheme}://{netloc}{path}"
    if query:
        normalized += f"?{query}"
    return normalized


def url_hash(url: str) -> str:
    """Return SHA-256 hex digest of the normalized URL."""
    return hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()


# ──────────────────────────────────────────────
# Schema Definitions
# ──────────────────────────────────────────────

INDEX_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS url_index (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    url             TEXT UNIQUE NOT NULL,
    url_hash        TEXT UNIQUE NOT NULL,
    domain          TEXT NOT NULL,
    depth           INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'pending',
    content_score   REAL DEFAULT 0.0,
    crawled_at      TIMESTAMP,
    last_seen       TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_url_hash   ON url_index(url_hash);
CREATE INDEX IF NOT EXISTS idx_status     ON url_index(status);
CREATE INDEX IF NOT EXISTS idx_domain     ON url_index(domain);

CREATE TABLE IF NOT EXISTS topic_index (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    url_hash        TEXT NOT NULL,
    topic           TEXT NOT NULL,
    weight          REAL DEFAULT 1.0,
    FOREIGN KEY (url_hash) REFERENCES url_index(url_hash)
);

CREATE INDEX IF NOT EXISTS idx_topic_hash ON topic_index(url_hash);

CREATE TABLE IF NOT EXISTS entity_index (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    url_hash        TEXT NOT NULL,
    entity_type     TEXT NOT NULL,
    entity_value    TEXT NOT NULL,
    FOREIGN KEY (url_hash) REFERENCES url_index(url_hash)
);

CREATE INDEX IF NOT EXISTS idx_entity_hash ON entity_index(url_hash);

CREATE TABLE IF NOT EXISTS domain_index (
    domain          TEXT PRIMARY KEY,
    page_count      INTEGER DEFAULT 0,
    avg_score       REAL DEFAULT 0.0,
    last_crawled    TIMESTAMP,
    crawl_delay     REAL DEFAULT 1.0,
    robots_rules    TEXT
);
"""

CONTENT_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    url_hash        TEXT UNIQUE NOT NULL,
    url             TEXT NOT NULL,
    title           TEXT,
    raw_html        TEXT,
    clean_text      TEXT,
    summary         TEXT,
    sentiment       TEXT,
    word_count      INTEGER DEFAULT 0,
    embedding       BLOB
);

CREATE INDEX IF NOT EXISTS idx_pages_hash ON pages(url_hash);

CREATE TABLE IF NOT EXISTS links (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_hash     TEXT NOT NULL,
    target_hash     TEXT NOT NULL,
    anchor_text     TEXT,
    is_internal     INTEGER DEFAULT 0,
    link_type       TEXT DEFAULT 'contextual'
);

CREATE INDEX IF NOT EXISTS idx_links_source ON links(source_hash);
CREATE INDEX IF NOT EXISTS idx_links_target ON links(target_hash);

CREATE TABLE IF NOT EXISTS semantic_edges (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    hash_a          TEXT NOT NULL,
    hash_b          TEXT NOT NULL,
    similarity      REAL NOT NULL,
    discovered_at   TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_sem_a ON semantic_edges(hash_a);
CREATE INDEX IF NOT EXISTS idx_sem_b ON semantic_edges(hash_b);
"""


# ──────────────────────────────────────────────
# Base Database Manager
# ──────────────────────────────────────────────

class _BaseDB:
    """Thin wrapper around sqlite3 with WAL mode and helpers."""

    def __init__(self, db_path: Path, schema_sql: str) -> None:
        self._db_path = db_path
        self._schema_sql = schema_sql
        self._conn: Optional[sqlite3.Connection] = None

    # -- lifecycle ----------------------------------------------------

    def open(self) -> None:
        """Open the database and apply schema."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            timeout=30,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(self._schema_sql)
        self._conn.commit()
        logger.info("Opened database: %s", self._db_path)

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            try:
                self._conn.close()
            except sqlite3.Error as exc:
                logger.warning("Error closing %s: %s", self._db_path, exc)
            finally:
                self._conn = None
            logger.info("Closed database: %s", self._db_path)

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError(f"Database not open: {self._db_path}")
        return self._conn

    # -- helpers ------------------------------------------------------

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        try:
            cursor = self.conn.execute(sql, params)
            return cursor
        except sqlite3.Error as exc:
            logger.error("SQL error on %s: %s | SQL: %s", self._db_path, exc, sql)
            raise

    def executemany(self, sql: str, seq: list[tuple]) -> None:
        try:
            self.conn.executemany(sql, seq)
        except sqlite3.Error as exc:
            logger.error("SQL executemany error on %s: %s", self._db_path, exc)
            raise

    def commit(self) -> None:
        try:
            self.conn.commit()
        except sqlite3.Error as exc:
            logger.error("Commit failed on %s: %s", self._db_path, exc)
            raise

    def fetchone(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        return self.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.execute(sql, params).fetchall()

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager for atomic write batches."""
        conn = self.conn
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


# ──────────────────────────────────────────────
# IndexDB — fast lookup, always hot during crawl
# ──────────────────────────────────────────────

class IndexDB(_BaseDB):
    """Manages index.db — URL registry, topics, entities, and domain metadata."""

    def __init__(self, output_dir: Path) -> None:
        super().__init__(output_dir / "index.db", INDEX_DB_SCHEMA)

    # -- url_index CRUD -----------------------------------------------

    def upsert_url(
        self,
        url: str,
        *,
        depth: int = 0,
        status: str = "pending",
        content_score: float = 0.0,
    ) -> str:
        """Insert or update a URL in the index. Returns the url_hash."""
        h = url_hash(url)
        domain = urlparse(url).netloc.lower()
        now = datetime.now(timezone.utc).isoformat()

        self.execute(
            """
            INSERT INTO url_index (url, url_hash, domain, depth, status,
                                   content_score, last_seen)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url_hash) DO UPDATE SET
                status       = CASE WHEN excluded.status IN ('crawled','failed')
                                    THEN excluded.status
                                    ELSE url_index.status END,
                content_score = CASE WHEN excluded.content_score > 0
                                     THEN excluded.content_score
                                     ELSE url_index.content_score END,
                depth        = MIN(url_index.depth, excluded.depth),
                last_seen    = excluded.last_seen
            """,
            (url, h, domain, depth, status, content_score, now),
        )
        self.commit()
        return h

    def mark_crawled(self, url_hash_val: str, content_score: float = 0.0) -> None:
        """Mark a URL as crawled with its content score."""
        now = datetime.now(timezone.utc).isoformat()
        self.execute(
            """
            UPDATE url_index
            SET status = 'crawled', content_score = ?, crawled_at = ?, last_seen = ?
            WHERE url_hash = ?
            """,
            (content_score, now, now, url_hash_val),
        )
        self.commit()

    def mark_failed(self, url_hash_val: str) -> None:
        """Mark a URL as failed."""
        now = datetime.now(timezone.utc).isoformat()
        self.execute(
            "UPDATE url_index SET status = 'failed', last_seen = ? WHERE url_hash = ?",
            (now, url_hash_val),
        )
        self.commit()

    def mark_skipped(self, url_hash_val: str) -> None:
        """Mark a URL as skipped (e.g. semantic duplicate)."""
        now = datetime.now(timezone.utc).isoformat()
        self.execute(
            "UPDATE url_index SET status = 'skipped', last_seen = ? WHERE url_hash = ?",
            (now, url_hash_val),
        )
        self.commit()

    def is_seen(self, url: str) -> bool:
        """Check if a URL has already been registered (any status)."""
        h = url_hash(url)
        row = self.fetchone("SELECT 1 FROM url_index WHERE url_hash = ?", (h,))
        return row is not None

    def is_crawled(self, url: str) -> bool:
        """Check if a URL has been fully crawled."""
        h = url_hash(url)
        row = self.fetchone(
            "SELECT 1 FROM url_index WHERE url_hash = ? AND status = 'crawled'", (h,)
        )
        return row is not None

    def get_url_status(self, url_hash_val: str) -> Optional[str]:
        """Return the status string for a url_hash, or None if not found."""
        row = self.fetchone(
            "SELECT status FROM url_index WHERE url_hash = ?", (url_hash_val,)
        )
        return row["status"] if row else None

    def get_pending_count(self) -> int:
        """Return the number of pending URLs."""
        row = self.fetchone("SELECT COUNT(*) as cnt FROM url_index WHERE status = 'pending'")
        return row["cnt"] if row else 0

    def get_crawled_count(self) -> int:
        """Return the number of crawled URLs."""
        row = self.fetchone("SELECT COUNT(*) as cnt FROM url_index WHERE status = 'crawled'")
        return row["cnt"] if row else 0

    def get_all_urls(self, status: Optional[str] = None) -> list[dict[str, Any]]:
        """Return all URLs, optionally filtered by status."""
        if status:
            rows = self.fetchall(
                "SELECT * FROM url_index WHERE status = ?", (status,)
            )
        else:
            rows = self.fetchall("SELECT * FROM url_index")
        return [dict(r) for r in rows]

    # -- topic_index CRUD ---------------------------------------------

    def insert_topics(self, url_hash_val: str, topics: list[dict[str, Any]]) -> None:
        """Insert topics for a url_hash. Each topic dict has 'topic' and optional 'weight'."""
        data = [(url_hash_val, t["topic"], t.get("weight", 1.0)) for t in topics]
        self.executemany(
            "INSERT INTO topic_index (url_hash, topic, weight) VALUES (?, ?, ?)", data
        )
        self.commit()

    def get_topics(self, url_hash_val: str) -> list[dict[str, Any]]:
        rows = self.fetchall(
            "SELECT topic, weight FROM topic_index WHERE url_hash = ?",
            (url_hash_val,),
        )
        return [dict(r) for r in rows]

    # -- entity_index CRUD --------------------------------------------

    def insert_entities(
        self, url_hash_val: str, entities: dict[str, list[str]]
    ) -> None:
        """Insert entities. `entities` maps entity_type → list of values.

        Example: {"orgs": ["Google"], "people": ["Sundar Pichai"]}
        """
        data = []
        for etype, values in entities.items():
            for val in values:
                data.append((url_hash_val, etype, val))
        if data:
            self.executemany(
                "INSERT INTO entity_index (url_hash, entity_type, entity_value) "
                "VALUES (?, ?, ?)",
                data,
            )
            self.commit()

    def get_entities(self, url_hash_val: str) -> dict[str, list[str]]:
        rows = self.fetchall(
            "SELECT entity_type, entity_value FROM entity_index WHERE url_hash = ?",
            (url_hash_val,),
        )
        result: dict[str, list[str]] = {}
        for r in rows:
            result.setdefault(r["entity_type"], []).append(r["entity_value"])
        return result

    # -- domain_index CRUD --------------------------------------------

    def upsert_domain(
        self,
        domain: str,
        *,
        crawl_delay: Optional[float] = None,
        robots_rules: Optional[str] = None,
    ) -> None:
        """Register or update a domain entry."""
        now = datetime.now(timezone.utc).isoformat()
        self.execute(
            """
            INSERT INTO domain_index (domain, page_count, avg_score, last_crawled,
                                      crawl_delay, robots_rules)
            VALUES (?, 0, 0.0, ?, ?, ?)
            ON CONFLICT(domain) DO UPDATE SET
                last_crawled = excluded.last_crawled,
                crawl_delay  = COALESCE(excluded.crawl_delay, domain_index.crawl_delay),
                robots_rules = COALESCE(excluded.robots_rules, domain_index.robots_rules)
            """,
            (domain, now, crawl_delay or 1.0, robots_rules),
        )
        self.commit()

    def increment_domain_count(self, domain: str, score: float) -> None:
        """Increment page_count and update running avg_score for a domain."""
        self.execute(
            """
            UPDATE domain_index
            SET page_count  = page_count + 1,
                avg_score   = (avg_score * page_count + ?) / (page_count + 1),
                last_crawled = ?
            WHERE domain = ?
            """,
            (score, datetime.now(timezone.utc).isoformat(), domain),
        )
        self.commit()

    def get_domain(self, domain: str) -> Optional[dict[str, Any]]:
        row = self.fetchone("SELECT * FROM domain_index WHERE domain = ?", (domain,))
        return dict(row) if row else None

    def get_crawl_delay(self, domain: str) -> float:
        """Return the learned crawl delay for a domain (default 1.0s)."""
        row = self.fetchone(
            "SELECT crawl_delay FROM domain_index WHERE domain = ?", (domain,)
        )
        return float(row["crawl_delay"]) if row else 1.0

    def get_robots_rules(self, domain: str) -> Optional[str]:
        row = self.fetchone(
            "SELECT robots_rules FROM domain_index WHERE domain = ?", (domain,)
        )
        return row["robots_rules"] if row else None


# ──────────────────────────────────────────────
# ContentDB — rich content, async background writes
# ──────────────────────────────────────────────

class ContentDB(_BaseDB):
    """Manages content.db — full page content, links, and semantic edges."""

    def __init__(self, output_dir: Path) -> None:
        super().__init__(output_dir / "content.db", CONTENT_DB_SCHEMA)

    # -- pages CRUD ---------------------------------------------------

    def upsert_page(
        self,
        url_hash_val: str,
        url: str,
        *,
        title: str = "",
        raw_html: str = "",
        clean_text: str = "",
        summary: str = "",
        sentiment: str = "neutral",
        word_count: int = 0,
        embedding: Optional[bytes] = None,
    ) -> None:
        """Insert or update a full page record."""
        self.execute(
            """
            INSERT INTO pages (url_hash, url, title, raw_html, clean_text,
                               summary, sentiment, word_count, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url_hash) DO UPDATE SET
                title      = excluded.title,
                raw_html   = excluded.raw_html,
                clean_text = excluded.clean_text,
                summary    = excluded.summary,
                sentiment  = excluded.sentiment,
                word_count = excluded.word_count,
                embedding  = excluded.embedding
            """,
            (
                url_hash_val, url, title, raw_html, clean_text,
                summary, sentiment, word_count, embedding,
            ),
        )
        self.commit()

    def get_page(self, url_hash_val: str) -> Optional[dict[str, Any]]:
        row = self.fetchone("SELECT * FROM pages WHERE url_hash = ?", (url_hash_val,))
        return dict(row) if row else None

    def get_all_pages(self) -> list[dict[str, Any]]:
        rows = self.fetchall("SELECT * FROM pages")
        return [dict(r) for r in rows]

    # -- links CRUD ---------------------------------------------------

    def insert_links(self, links: list[dict[str, Any]]) -> None:
        """Bulk insert link records.

        Each dict: {source_hash, target_hash, anchor_text, is_internal, link_type}
        """
        data = [
            (
                lk["source_hash"],
                lk["target_hash"],
                lk.get("anchor_text", ""),
                int(lk.get("is_internal", False)),
                lk.get("link_type", "contextual"),
            )
            for lk in links
        ]
        self.executemany(
            """
            INSERT INTO links (source_hash, target_hash, anchor_text,
                               is_internal, link_type)
            VALUES (?, ?, ?, ?, ?)
            """,
            data,
        )
        self.commit()

    def get_links_from(self, source_hash: str) -> list[dict[str, Any]]:
        rows = self.fetchall(
            "SELECT * FROM links WHERE source_hash = ?", (source_hash,)
        )
        return [dict(r) for r in rows]

    def get_links_to(self, target_hash: str) -> list[dict[str, Any]]:
        rows = self.fetchall(
            "SELECT * FROM links WHERE target_hash = ?", (target_hash,)
        )
        return [dict(r) for r in rows]

    # -- semantic_edges CRUD ------------------------------------------

    def insert_semantic_edge(
        self, hash_a: str, hash_b: str, similarity: float
    ) -> None:
        """Record a semantic similarity edge between two pages."""
        now = datetime.now(timezone.utc).isoformat()
        self.execute(
            """
            INSERT INTO semantic_edges (hash_a, hash_b, similarity, discovered_at)
            VALUES (?, ?, ?, ?)
            """,
            (hash_a, hash_b, similarity, now),
        )
        self.commit()

    def get_semantic_edges(self, min_similarity: float = 0.0) -> list[dict[str, Any]]:
        rows = self.fetchall(
            "SELECT * FROM semantic_edges WHERE similarity >= ?", (min_similarity,)
        )
        return [dict(r) for r in rows]


# ──────────────────────────────────────────────
# Convenience: StorageManager (owns both DBs)
# ──────────────────────────────────────────────

class StorageManager:
    """Top-level handle that owns IndexDB + ContentDB with shared lifecycle."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.index = IndexDB(self.output_dir)
        self.content = ContentDB(self.output_dir)

    def open(self) -> None:
        self.index.open()
        self.content.open()
        logger.info(
            "StorageManager ready — output_dir=%s", self.output_dir.resolve()
        )

    def close(self) -> None:
        self.index.close()
        self.content.close()
        logger.info("StorageManager closed.")

    def __enter__(self) -> "StorageManager":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
