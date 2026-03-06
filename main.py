"""
main.py — CLI Entry Point for MaxCrawler

Usage:
  python main.py --seed-url https://news.ycombinator.com --depth 2 --max-pages 50

All modules are wired here: storage, scraper, summarizer, embedder,
graph builder, crawler engine, and visualizer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# ──────────────────────────────────────────────
# Ensure project root is on sys.path
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from crawler import CrawlEngine
from groq_summarizer import load_groq_api_keys
from visualizer import GraphVisualizer


# ──────────────────────────────────────────────
# CLI Argument Parser
# ──────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="MaxCrawler",
        description=(
            "MaxCrawler — Research-grade async web crawler with AI summarization, "
            "semantic deduplication, and interactive graph visualization."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic crawl
  python main.py --seed-url https://news.ycombinator.com --depth 2 --max-pages 50

  # Deep crawl with more workers
  python main.py --seed-url https://example.com --depth 3 --max-pages 200 --workers 8

  # Multiple seed URLs
  python main.py --seed-url https://news.ycombinator.com --seed-url https://lobste.rs --depth 2

  # Custom output directory and Groq key
  python main.py --seed-url https://example.com --output-dir ./my_crawl --groq-api-key gsk_xxx
        """,
    )

    parser.add_argument(
        "--seed-url",
        action="append",
        required=True,
        dest="seed_urls",
        metavar="URL",
        help="Seed URL(s) to start crawling from (can be specified multiple times)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        metavar="N",
        help="Maximum crawl depth from seed URL (default: 2)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=100,
        metavar="N",
        help="Maximum number of pages to crawl (default: 100)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        metavar="DIR",
        help="Directory for databases, graph, and output files (default: ./output)",
    )
    parser.add_argument(
        "--groq-api-key",
        action="append",
        dest="groq_api_keys",
        metavar="KEY",
        help="Groq API key(s) for AI summarization (can be specified multiple times). "
             "Also reads GROQ_API_KEY_1..N from .env",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.5,
        metavar="F",
        help="Minimum content_score for Groq summarization (default: 0.5)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        metavar="N",
        help="Number of concurrent crawl workers (default: 5)",
    )
    parser.add_argument(
        "--politeness-delay",
        type=float,
        default=1.0,
        metavar="F",
        help="Base politeness delay in seconds between requests to same domain (default: 1.0)",
    )
    parser.add_argument(
        "--no-graph",
        action="store_true",
        help="Skip generating the interactive graph visualization",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        metavar="FILE",
        help="Optional log file path (logs always go to stderr too)",
    )

    return parser


# ──────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────

def setup_logging(level: str, log_file: str | None = None) -> None:
    """Configure structured logging for all MaxCrawler modules."""
    fmt = "%(asctime)s | %(levelname)-7s | %(name)-18s | %(message)s"
    datefmt = "%H:%M:%S"

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stderr),
    ]

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_path), encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
        force=True,
    )

    # Suppress noisy third-party loggers
    for noisy in [
        "urllib3", "aiohttp", "chromadb", "sentence_transformers",
        "httpcore", "httpx", "charset_normalizer",
    ]:
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ──────────────────────────────────────────────
# Banner
# ──────────────────────────────────────────────

BANNER = r"""
  __  __            ____                    _
 |  \/  | __ ___  _/ ___|_ __ __ ___      _| | ___ _ __
 | |\/| |/ _` \ \/ / |   | '__/ _` \ \ /\ / / |/ _ \ '__|
 | |  | | (_| |>  <| |___| | | (_| |\ V  V /| |  __/ |
 |_|  |_|\__,_/_/\_\\____|_|  \__,_| \_/\_/ |_|\___|_|

  Research-Grade Async Web Crawler v1.0
"""


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

async def async_main(args: argparse.Namespace) -> None:
    """Async entry point — runs the crawl engine and generates outputs."""
    logger = logging.getLogger("maxcrawler.main")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve Groq API keys: CLI args + .env
    groq_keys = load_groq_api_keys(args.groq_api_keys)
    if groq_keys:
        logger.info("Groq API: %d key(s) loaded (round-robin enabled)", len(groq_keys))
    else:
        logger.warning(
            "No Groq API keys provided — will use extractive summarization only. "
            "Set GROQ_API_KEY_1..N in .env or use --groq-api-key"
        )

    # Print config summary
    logger.info("=" * 60)
    logger.info("Seed URLs:    %s", args.seed_urls)
    logger.info("Max depth:    %d", args.depth)
    logger.info("Max pages:    %d", args.max_pages)
    logger.info("Workers:      %d", args.workers)
    logger.info("Output dir:   %s", output_dir)
    logger.info("Score thresh: %.2f", args.score_threshold)
    logger.info("Politeness:   %.1fs", args.politeness_delay)
    logger.info("=" * 60)

    # Build and run the engine
    engine = CrawlEngine(
        seed_urls=args.seed_urls,
        output_dir=output_dir,
        max_depth=args.depth,
        max_pages=args.max_pages,
        num_workers=args.workers,
        groq_api_keys=groq_keys or None,
        score_threshold=args.score_threshold,
        politeness_delay=args.politeness_delay,
    )

    stats = await engine.run()

    # Generate graph visualization
    if not args.no_graph:
        logger.info("Generating interactive graph visualization...")
        viz = GraphVisualizer(engine.graph, output_dir)
        graph_path = viz.render()
        logger.info("Graph saved to: %s", graph_path)
    else:
        logger.info("Graph visualization skipped (--no-graph)")

    # Save stats
    stats_path = output_dir / "crawl_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, default=str)
    logger.info("Stats saved to: %s", stats_path)

    # Print final summary
    print("\n" + "=" * 60)
    print("  CRAWL COMPLETE")
    print("=" * 60)
    print(f"  Pages crawled:     {stats['pages_crawled']}")
    print(f"  URLs discovered:   {stats['urls_discovered']}")
    print(f"  Elapsed time:      {stats['elapsed_seconds']}s")
    print(f"  Pages/second:      {stats['pages_per_second']}")
    print(f"  Graph nodes:       {stats['graph_nodes']}")
    print(f"  Graph edges:       {stats['graph_edges']}")
    print(f"  Communities:       {stats['communities']}")
    print(f"  Vectors stored:    {stats['vectors_stored']}")
    print(f"  BG processed:      {stats['bg_processed']}")
    print("=" * 60)
    print(f"\n  Output directory:  {output_dir}")
    print(f"  Index DB:          {output_dir / 'index.db'}")
    print(f"  Content DB:        {output_dir / 'content.db'}")
    if not args.no_graph:
        print(f"  Graph HTML:        {output_dir / 'graph.html'}")
    print(f"  Crawl stats:       {stats_path}")
    print()


def main() -> None:
    """Synchronous entry point."""
    # Load .env file from project root
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    print(BANNER)

    parser = build_parser()
    args = parser.parse_args()

    setup_logging(args.log_level, args.log_file)

    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("\n\nCrawl interrupted by user.")
        sys.exit(1)
    except Exception as exc:
        logging.getLogger("maxcrawler.main").exception("Fatal error: %s", exc)
        sys.exit(2)


if __name__ == "__main__":
    main()
