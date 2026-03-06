"""
webapp.py — Frontend Web UI for MaxCrawler

A Flask web application that provides:
  • Input form for seed URLs and crawl configuration
  • Real-time crawl progress (via SSE)
  • Browsable results: pages, links, graph stats
  • Embedded graph visualization
  • Export / download crawl data
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
    Response,
)

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from crawler import CrawlEngine
from groq_summarizer import load_groq_api_keys
from visualizer import GraphVisualizer

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Flask App
# ──────────────────────────────────────────────

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "templates"),
    static_folder=str(PROJECT_ROOT / "static"),
)

# Global crawl state
crawl_state = {
    "running": False,
    "stats": None,
    "error": None,
    "progress": [],
    "output_dir": str(PROJECT_ROOT / "output"),
}


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def index():
    """Main page — crawl form + results."""
    stats = None
    stats_path = Path(crawl_state["output_dir"]) / "crawl_stats.json"
    if stats_path.exists():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    graph_exists = (Path(crawl_state["output_dir"]) / "graph.html").exists()

    return render_template(
        "index.html",
        crawl_running=crawl_state["running"],
        stats=stats,
        graph_exists=graph_exists,
        error=crawl_state["error"],
    )


@app.route("/crawl", methods=["POST"])
def start_crawl():
    """Start a new crawl from form data."""
    if crawl_state["running"]:
        return jsonify({"error": "A crawl is already running"}), 409

    # Parse form data
    seed_urls_raw = request.form.get("seed_urls", "").strip()
    if not seed_urls_raw:
        return jsonify({"error": "No seed URLs provided"}), 400

    seed_urls = [u.strip() for u in seed_urls_raw.splitlines() if u.strip()]
    if not seed_urls:
        return jsonify({"error": "No valid seed URLs provided"}), 400

    depth = int(request.form.get("depth", 2))
    max_pages = int(request.form.get("max_pages", 100))
    workers = int(request.form.get("workers", 5))
    politeness = float(request.form.get("politeness_delay", 1.0))
    score_threshold = float(request.form.get("score_threshold", 0.5))

    # Clamp values
    depth = max(1, min(depth, 10))
    max_pages = max(1, min(max_pages, 5000))
    workers = max(1, min(workers, 20))
    politeness = max(0.1, min(politeness, 10.0))

    output_dir = Path(crawl_state["output_dir"])

    # Load Groq keys
    groq_keys = load_groq_api_keys(None)

    # Reset state
    crawl_state["running"] = True
    crawl_state["error"] = None
    crawl_state["stats"] = None
    crawl_state["progress"] = []

    # Run crawl in background thread
    def run_crawl():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            engine = CrawlEngine(
                seed_urls=seed_urls,
                output_dir=output_dir,
                max_depth=depth,
                max_pages=max_pages,
                num_workers=workers,
                groq_api_keys=groq_keys or None,
                score_threshold=score_threshold,
                politeness_delay=politeness,
            )
            stats = loop.run_until_complete(engine.run())

            # Generate visualization
            viz = GraphVisualizer(engine.graph, output_dir)
            viz.render()

            crawl_state["stats"] = stats

            # Save stats
            stats_path = output_dir / "crawl_stats.json"
            with open(stats_path, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2, default=str)

        except Exception as exc:
            logger.exception("Crawl error: %s", exc)
            crawl_state["error"] = str(exc)
        finally:
            crawl_state["running"] = False
            loop.close()

    thread = threading.Thread(target=run_crawl, daemon=True)
    thread.start()

    return redirect(url_for("index"))


@app.route("/status")
def crawl_status():
    """Return current crawl status as JSON."""
    stats_path = Path(crawl_state["output_dir"]) / "crawl_stats.json"
    stats = crawl_state["stats"]
    if stats is None and stats_path.exists():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    return jsonify({
        "running": crawl_state["running"],
        "stats": stats,
        "error": crawl_state["error"],
    })


@app.route("/graph")
def view_graph():
    """Serve the generated graph.html."""
    graph_path = Path(crawl_state["output_dir"]) / "graph.html"
    if not graph_path.exists():
        return "No graph generated yet. Run a crawl first.", 404
    return send_from_directory(
        str(Path(crawl_state["output_dir"])),
        "graph.html",
    )


@app.route("/stats")
def view_stats():
    """Serve crawl stats as JSON."""
    stats_path = Path(crawl_state["output_dir"]) / "crawl_stats.json"
    if not stats_path.exists():
        return jsonify({"error": "No stats available yet"}), 404
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    return jsonify(stats)


@app.route("/lib/<path:filename>")
def serve_lib(filename):
    """Serve lib/ static assets (vis-network.js, etc.)."""
    return send_from_directory(str(PROJECT_ROOT / "lib"), filename)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    """Run the Flask dev server."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)-18s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ["urllib3", "aiohttp", "chromadb", "sentence_transformers"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    port = int(os.environ.get("PORT", 5000))
    print(f"\n  MaxCrawler Web UI → http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    main()
