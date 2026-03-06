# MaxCrawler

**Research-Grade Async Web Crawler with AI Summarization, PDF Extraction, Semantic Deduplication & Interactive Graph Visualization**

MaxCrawler is a modular Python-based web crawler that goes far beyond simple page fetching. It crawls websites (HTML and PDF), summarizes content using AI (Groq LLM) or extractive methods, generates semantic embeddings for deduplication, builds a directed graph of the web topology, detects communities, computes PageRank, and renders an interactive visualization — all through an async pipeline with a web UI.

---

## Features

- **Async Crawl Engine** — Concurrent worker pool with priority queue, depth-aware scheduling, and adaptive per-domain rate limiting
- **robots.txt Compliance** — Fetches and respects robots.txt rules and Crawl-delay directives per domain
- **HTML + PDF Support** — Parses HTML pages (BeautifulSoup) and extracts text/links from PDFs (PyMuPDF), including PDF-to-PDF link chains
- **AI Summarization** — Hybrid router: high-value pages go to Groq LLM (llama-3.3-70b), low-value pages use extractive LSA (sumy), with automatic fallback
- **Semantic Embeddings** — Sentence-transformers (all-MiniLM-L6-v2) generates 384-dim vectors for every page
- **Semantic Deduplication** — Near-duplicate detection via cosine similarity (threshold 0.85) prevents indexing redundant content
- **Graph Analysis** — NetworkX directed graph with PageRank scoring and Louvain community detection
- **Interactive Visualization** — Self-contained HTML graph (vis-network.js) with search, filtering, hover tooltips, community coloring, and PDF node shapes
- **Dual SQLite Storage** — WAL-mode databases: `index.db` (URL index, topics, entities, domains) and `content.db` (pages, links, semantic edges)
- **Web UI** — Flask-based frontend for configuring and launching crawls, viewing stats, and exploring the graph
- **CLI Interface** — Full-featured argparse CLI for scripted/automated usage

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        main.py / webapp.py                      │
│                     (CLI or Web UI entry point)                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                  ┌────────▼────────┐
                  │  crawler.py     │
                  │  CrawlEngine    │
                  │  (orchestrator) │
                  └──┬──┬──┬──┬──┬─┘
                     │  │  │  │  │
        ┌────────────┘  │  │  │  └────────────┐
        │               │  │  │               │
  ┌─────▼─────┐  ┌─────▼──▼──▼─────┐  ┌──────▼──────┐
  │ scraper.py │  │ Background      │  │ pdf_        │
  │ PageFetcher│  │ Worker Pipeline │  │ extractor.py│
  │ PageParser │  │                 │  │ PDFExtractor│
  └─────┬──────┘  │  ┌───────────┐ │  └─────────────┘
        │         │  │groq_      │ │
        │         │  │summarizer │ │
        │         │  └───────────┘ │
        │         │  ┌───────────┐ │
        │         │  │embedder.py│ │
        │         │  └───────────┘ │
        │         │  ┌───────────┐ │
        │         │  │graph_     │ │
        │         │  │builder.py │ │
        │         └──┴───────────┴─┘
        │
  ┌─────▼──────┐       ┌──────────────┐
  │ storage.py │       │ visualizer.py│
  │ IndexDB    │       │ vis-network  │
  │ ContentDB  │       │ HTML output  │
  └────────────┘       └──────────────┘
```

### Module Breakdown

| Module | Purpose | Key Classes |
|---|---|---|
| **main.py** | CLI entry point, wires all modules | `build_parser()`, `async_main()` |
| **webapp.py** | Flask web UI for browser-based usage | Flask `app`, `/crawl`, `/graph`, `/status` |
| **crawler.py** | Async crawl orchestrator with worker pool | `CrawlEngine`, `PriorityQueue`, `RobotsManager`, `DomainThrottle`, `BackgroundWorker` |
| **scraper.py** | HTTP fetching, HTML parsing, link classification | `PageFetcher`, `PageParser`, `LinkClassifier`, `ContentScorer` |
| **pdf_extractor.py** | PDF text extraction and link discovery | `PDFExtractor`, `PDFLink`, `PDFContent` |
| **groq_summarizer.py** | Hybrid LLM + extractive summarization | `HybridRouter`, `GroqClient`, `ExtractSummarizer` |
| **embedder.py** | Sentence embeddings and semantic dedup | `Embedder`, `EmbeddingEngine`, `VectorStore`, `SemanticDedup` |
| **storage.py** | Dual SQLite database layer (WAL mode) | `StorageManager`, `IndexDB`, `ContentDB` |
| **graph_builder.py** | NetworkX graph with PageRank + Louvain | `CrawlGraph` |
| **visualizer.py** | Interactive HTML graph visualization | `GraphVisualizer` |

---

## How It Works — Step by Step

### 1. Initialization
- Seed URLs are loaded into a **priority queue** (depth 0, highest priority)
- `StorageManager` opens two SQLite databases in WAL mode
- `Embedder` loads the sentence-transformers model (all-MiniLM-L6-v2)
- `HybridRouter` initializes Groq API clients with round-robin key rotation
- `BackgroundWorker` starts its async processing loop

### 2. Crawl Loop (async worker pool)
Each of the N workers (default 5) runs this loop concurrently:

1. **Dequeue** — Pop the highest-priority URL from the priority queue
2. **robots.txt check** — Fetch and cache robots.txt per domain, skip disallowed URLs
3. **Politeness delay** — Wait per-domain delay (adaptive: slow servers get longer waits)
4. **Fetch** — Download via aiohttp with timeout, redirect cap, and 10MB size limit
5. **Content detection** — Route to HTML parser or PDF extractor based on Content-Type
6. **Parse** — Extract title, clean text, word count, and all hyperlinks
7. **Classify links** — Each `<a>` tag is classified as `nav`, `footer`, or `contextual` based on DOM ancestry
8. **Score** — Heuristic 0.0–1.0 quality score based on text density, word count, link ratio, title, and paragraph structure
9. **Index** — Write URL status, domain info to `index.db`
10. **Enqueue children** — Add discovered links to the priority queue (if depth < max)
11. **Background processing** — Send parsed page to the background worker

### 3. Background Content Pipeline
For each crawled page (runs asynchronously, doesn't block crawling):

1. **Summarize** — High-quality pages (score ≥ threshold) → Groq LLM (returns summary, topics, entities, sentiment). Low-quality pages → extractive LSA summarizer. Automatic fallback if Groq fails.
2. **Embed** — Generate 384-dim embedding vector from page text
3. **Dedup** — Check cosine similarity against all existing vectors. If similarity ≥ 0.85 with any existing page, mark as duplicate and skip
4. **Store** — Write page content, summary, links, and embedding to `content.db`
5. **Topics/Entities** — Store extracted topics and entities in `index.db`
6. **Graph update** — Add node (with community color, PageRank) and edges (hyperlink + semantic) to the in-memory NetworkX graph
7. **Periodic analysis** — Every 50 new nodes, re-run PageRank and Louvain community detection

### 4. Finalization
After all workers complete:

1. **Drain** background worker queue (60s timeout)
2. **Final graph analysis** — Run PageRank + Louvain one last time
3. **Render visualization** — Select top 200 nodes by PageRank, build self-contained HTML with vis-network.js
4. **Save stats** — Write `crawl_stats.json` with page count, timing, graph metrics

### 5. PDF Handling
When the fetcher detects `application/pdf`:

1. Download raw bytes (up to 10MB)
2. Open with PyMuPDF (fitz)
3. Extract text from all pages
4. Discover annotated hyperlinks (clickable links embedded in the PDF)
5. Find inline URL patterns via regex in the text body
6. Detect PDF-to-PDF references (marked as `pdf-ref` link type)
7. Score the PDF and feed it into the same background pipeline as HTML pages

---

## Installation

```bash
# Clone the repository
git clone https://github.com/maxcrawler/MaxCrawler.git
cd MaxCrawler

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate
# Activate (Linux/macOS)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (required for extractive summarization)
python -c "import nltk; nltk.download('punkt_tab')"
```

### Environment Variables

Create a `.env` file in the project root:

```env
# Groq API keys (optional — enables AI summarization)
# Get keys from https://console.groq.com
GROQ_API_KEY_1=gsk_your_key_here
GROQ_API_KEY_2=gsk_optional_second_key
GROQ_API_KEY_3=gsk_optional_third_key
```

Multiple keys enable round-robin rotation to avoid rate limits. Without Groq keys, the crawler falls back to extractive summarization only.

---

## Usage

### CLI Mode

```bash
# Basic crawl
python main.py --seed-url https://en.wikipedia.org/wiki/Neuroscience --depth 2 --max-pages 50

# Multiple seed URLs with more workers
python main.py --seed-url https://news.ycombinator.com --seed-url https://lobste.rs --depth 2 --max-pages 200 --workers 8

# Deep crawl with custom output directory
python main.py --seed-url https://example.com --depth 3 --max-pages 500 --output-dir ./my_crawl

# Skip graph generation
python main.py --seed-url https://example.com --depth 2 --no-graph
```

#### CLI Options

| Option | Default | Description |
|---|---|---|
| `--seed-url URL` | (required) | Seed URL(s) to crawl (can be repeated) |
| `--depth N` | 2 | Maximum crawl depth from seed |
| `--max-pages N` | 100 | Maximum pages to crawl |
| `--workers N` | 5 | Concurrent crawl workers |
| `--output-dir DIR` | `./output` | Output directory for databases and files |
| `--politeness-delay F` | 1.0 | Base delay (seconds) between requests to same domain |
| `--score-threshold F` | 0.5 | Minimum content score for Groq summarization |
| `--groq-api-key KEY` | (from .env) | Groq API key(s) — can be repeated |
| `--no-graph` | false | Skip graph visualization |
| `--log-level` | INFO | Logging level (DEBUG/INFO/WARNING/ERROR) |
| `--log-file FILE` | None | Optional log file path |

### Web UI Mode

```bash
python webapp.py
```

Open **http://localhost:5000** in your browser. The web UI provides:

- Input form for seed URLs (one per line, supports HTML and PDF URLs)
- Configuration for depth, max pages, workers, politeness, and score threshold
- One-click crawl start with auto-refreshing progress
- Stats dashboard showing pages crawled, URLs discovered, graph metrics
- Embedded interactive graph visualization
- Links to raw stats JSON and full-screen graph view

---

## Output Files

After a crawl, the output directory contains:

```
output/
├── index.db           # URL index, topics, entities, domains (SQLite)
├── content.db         # Page content, summaries, links, semantic edges (SQLite)
├── graph.html         # Interactive graph visualization (self-contained HTML)
├── crawl_stats.json   # Crawl statistics and metrics
└── vector_store/
    ├── index.json     # Vector metadata (URL hash → index mapping)
    └── vectors.npy    # Embedding vectors (NumPy array, 384-dim each)
```

### Database Schemas

**index.db:**
- `url_index` — URL, hash, depth, status, content_score, timestamps
- `topic_index` — Topics extracted per page with weights
- `entity_index` — Named entities extracted per page
- `domain_index` — Per-domain stats (page count, avg score, robots rules)

**content.db:**
- `pages` — Full content, summary, sentiment, word count, embedding blob
- `links` — Source→target hyperlinks with anchor text, type, internal flag
- `semantic_edges` — Cosine similarity edges between content-similar pages

---

## Graph Visualization

The generated `graph.html` is a self-contained interactive visualization:

- **Node color** → Louvain community membership (20 distinct colors)
- **Node size** → PageRank score (higher rank = larger node)
- **Node shape** → Dot (HTML) or Triangle (PDF)
- **Edge style** → Solid gray (hyperlink) or dashed gold (semantic similarity)
- **Search** — Filter nodes by URL or domain
- **Filters** — Toggle All / HTML / PDF / Semantic-edges-only views
- **Hover** — Rich tooltip with URL, summary, topics, score, sentiment, PageRank, community
- **Double-click** — Opens the original URL in a new tab
- **Performance** — Caps at 200 nodes / 600 edges (top by PageRank), physics auto-disabled after stabilization

---

## Tech Stack

| Component | Technology |
|---|---|
| Async HTTP | aiohttp |
| HTML Parsing | BeautifulSoup4 |
| PDF Extraction | PyMuPDF (fitz) |
| AI Summarization | Groq API (llama-3.3-70b-versatile) |
| Extractive Summarization | sumy (LSA algorithm) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Similarity | scikit-learn (cosine similarity) |
| Graph Analysis | NetworkX + python-louvain |
| Graph Visualization | vis-network.js |
| Storage | SQLite (WAL mode, dual database) |
| Web UI | Flask |
| Environment | python-dotenv |

---

## Project Structure

```
MaxCrawler/
├── main.py              # CLI entry point
├── webapp.py            # Flask web UI
├── crawler.py           # Async crawl engine orchestrator
├── scraper.py           # HTTP fetcher, HTML parser, link classifier
├── pdf_extractor.py     # PDF text/link extraction (PyMuPDF)
├── groq_summarizer.py   # Hybrid AI + extractive summarization
├── embedder.py          # Sentence embeddings & semantic dedup
├── storage.py           # Dual SQLite database layer
├── graph_builder.py     # NetworkX graph + PageRank + Louvain
├── visualizer.py        # vis-network.js HTML renderer
├── requirements.txt     # Python dependencies
├── .env                 # API keys (not committed)
├── templates/
│   └── index.html       # Flask web UI template
├── lib/
│   ├── vis-9.1.2/       # vis-network.js library
│   └── tom-select/      # Tom Select UI library
└── output/              # Crawl output (databases, graph, vectors)
```

---

## License

This project is for research and educational purposes.
