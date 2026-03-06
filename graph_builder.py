"""
graph_builder.py — Graph Construction & Analysis for MaxCrawler

Components:
  • CrawlGraph     — networkx DiGraph wrapper with typed node/edge schemas
  • GraphAnalyzer  — PageRank computation + Louvain community detection
  • Runs analysis every N nodes (default 50) for incremental updates
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

import community as community_louvain  # python-louvain
import networkx as nx

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

ANALYSIS_INTERVAL = 50  # re-run PageRank + Louvain every N new nodes
PAGERANK_ALPHA = 0.85   # damping factor
PAGERANK_MAX_ITER = 100


# ──────────────────────────────────────────────
# CrawlGraph — networkx wrapper
# ──────────────────────────────────────────────

class CrawlGraph:
    """Directed graph of crawled pages with structured node/edge attributes.

    Node schema:
      url, domain, summary, topics, sentiment, content_score,
      depth, in_degree, out_degree, community, pagerank, crawled_at

    Edge schema:
      source, target, anchor_text, is_internal, link_type
    """

    def __init__(self, analysis_interval: int = ANALYSIS_INTERVAL) -> None:
        self._graph = nx.DiGraph()
        self._analysis_interval = analysis_interval
        self._nodes_since_analysis = 0
        self._communities: dict[str, int] = {}
        self._pageranks: dict[str, float] = {}

    # -- properties ---------------------------------------------------

    @property
    def graph(self) -> nx.DiGraph:
        """Access the underlying networkx DiGraph."""
        return self._graph

    @property
    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self._graph.number_of_edges()

    @property
    def communities(self) -> dict[str, int]:
        """Map of url_hash → community ID (from last Louvain run)."""
        return self._communities

    @property
    def pageranks(self) -> dict[str, float]:
        """Map of url_hash → PageRank score (from last computation)."""
        return self._pageranks

    # -- node operations ----------------------------------------------

    def add_node(
        self,
        url_hash: str,
        *,
        url: str = "",
        domain: str = "",
        summary: str = "",
        topics: Optional[list[str]] = None,
        sentiment: str = "neutral",
        content_score: float = 0.0,
        depth: int = 0,
        crawled_at: str = "",
    ) -> None:
        """Add or update a node in the crawl graph."""
        if not crawled_at:
            crawled_at = datetime.now(timezone.utc).isoformat()

        self._graph.add_node(
            url_hash,
            url=url,
            domain=domain,
            summary=summary,
            topics=topics or [],
            sentiment=sentiment,
            content_score=content_score,
            depth=depth,
            in_degree=0,
            out_degree=0,
            community=self._communities.get(url_hash, 0),
            pagerank=self._pageranks.get(url_hash, 0.0),
            crawled_at=crawled_at,
        )

        self._nodes_since_analysis += 1

        # Trigger periodic analysis
        if self._nodes_since_analysis >= self._analysis_interval:
            self.run_analysis()
            self._nodes_since_analysis = 0

    def update_node(self, url_hash: str, **attrs: Any) -> None:
        """Update specific attributes of an existing node."""
        if url_hash in self._graph:
            self._graph.nodes[url_hash].update(attrs)

    def has_node(self, url_hash: str) -> bool:
        return url_hash in self._graph

    def get_node(self, url_hash: str) -> Optional[dict[str, Any]]:
        """Return node attributes or None."""
        if url_hash in self._graph:
            return dict(self._graph.nodes[url_hash])
        return None

    # -- edge operations ----------------------------------------------

    def add_link_edge(
        self,
        source_hash: str,
        target_hash: str,
        *,
        anchor_text: str = "",
        is_internal: bool = True,
        link_type: str = "contextual",
    ) -> None:
        """Add a directed edge representing a hyperlink."""
        # Ensure both nodes exist (create stubs if needed)
        if not self.has_node(source_hash):
            self._graph.add_node(source_hash)
        if not self.has_node(target_hash):
            self._graph.add_node(target_hash)

        self._graph.add_edge(
            source_hash,
            target_hash,
            anchor_text=anchor_text,
            is_internal=is_internal,
            link_type=link_type,
            edge_type="hyperlink",
        )

    def add_semantic_edge(
        self,
        hash_a: str,
        hash_b: str,
        similarity: float,
    ) -> None:
        """Add an undirected semantic similarity edge (stored as two directed edges).

        These edges are separate from hyperlink edges and represent
        content similarity discovered by the embedder.
        """
        # Only add if both nodes exist in the graph
        if not self.has_node(hash_a) or not self.has_node(hash_b):
            logger.debug(
                "Skipping semantic edge — missing node(s): %s, %s",
                hash_a[:12], hash_b[:12],
            )
            return

        # Add bidirectional semantic edges
        for src, tgt in [(hash_a, hash_b), (hash_b, hash_a)]:
            if not self._graph.has_edge(src, tgt) or \
               self._graph[src][tgt].get("edge_type") != "semantic":
                self._graph.add_edge(
                    src, tgt,
                    edge_type="semantic",
                    similarity=similarity,
                    anchor_text="",
                    is_internal=True,
                    link_type="semantic",
                )

    def get_edges(self, source_hash: Optional[str] = None) -> list[dict[str, Any]]:
        """Return edges, optionally filtered by source node."""
        if source_hash:
            edges = self._graph.out_edges(source_hash, data=True)
        else:
            edges = self._graph.edges(data=True)
        return [
            {"source": u, "target": v, **data}
            for u, v, data in edges
        ]

    # -- analysis (PageRank + Louvain) --------------------------------

    def run_analysis(self) -> None:
        """Run PageRank and Louvain community detection on the current graph.

        Updates node attributes in place: `pagerank`, `community`,
        `in_degree`, `out_degree`.
        """
        if self.node_count == 0:
            return

        logger.info(
            "Running graph analysis (%d nodes, %d edges)",
            self.node_count, self.edge_count,
        )

        # PageRank
        self._compute_pagerank()

        # Louvain community detection (works on undirected graph)
        self._compute_communities()

        # Update degree values
        self._update_degrees()

        logger.info(
            "Analysis complete — %d communities detected, top PageRank=%.4f",
            len(set(self._communities.values())) if self._communities else 0,
            max(self._pageranks.values()) if self._pageranks else 0.0,
        )

    def _compute_pagerank(self) -> None:
        """Compute PageRank scores for all nodes."""
        try:
            self._pageranks = nx.pagerank(
                self._graph,
                alpha=PAGERANK_ALPHA,
                max_iter=PAGERANK_MAX_ITER,
            )
            # Write back to node attrs
            for node_id, pr in self._pageranks.items():
                if node_id in self._graph:
                    self._graph.nodes[node_id]["pagerank"] = round(pr, 6)

        except nx.PowerIterationFailedConvergence:
            logger.warning("PageRank did not converge — using uniform scores")
            uniform = 1.0 / max(self.node_count, 1)
            self._pageranks = {n: uniform for n in self._graph.nodes}
            for node_id in self._graph.nodes:
                self._graph.nodes[node_id]["pagerank"] = round(uniform, 6)

    def _compute_communities(self) -> None:
        """Run Louvain community detection on the undirected projection."""
        try:
            undirected = self._graph.to_undirected()

            # Remove isolates for cleaner communities
            connected = undirected.copy()
            isolates = list(nx.isolates(connected))
            connected.remove_nodes_from(isolates)

            if connected.number_of_nodes() > 0:
                partition = community_louvain.best_partition(connected)
                self._communities = partition
                # Assign isolates to their own community
                max_comm = max(partition.values()) + 1 if partition else 0
                for iso in isolates:
                    self._communities[iso] = max_comm
                    max_comm += 1
            else:
                # All nodes are isolates
                self._communities = {n: i for i, n in enumerate(self._graph.nodes)}

            # Write back to node attrs
            for node_id, comm in self._communities.items():
                if node_id in self._graph:
                    self._graph.nodes[node_id]["community"] = comm

        except Exception as exc:
            logger.warning("Louvain community detection failed: %s", exc)
            self._communities = {n: 0 for n in self._graph.nodes}
            for node_id in self._graph.nodes:
                self._graph.nodes[node_id]["community"] = 0

    def _update_degrees(self) -> None:
        """Update in_degree and out_degree on every node."""
        for node_id in self._graph.nodes:
            self._graph.nodes[node_id]["in_degree"] = self._graph.in_degree(node_id)
            self._graph.nodes[node_id]["out_degree"] = self._graph.out_degree(node_id)

    # -- export helpers -----------------------------------------------

    def get_all_nodes(self) -> list[dict[str, Any]]:
        """Return all nodes with their full attribute dicts."""
        return [
            {"url_hash": n, **self._graph.nodes[n]}
            for n in self._graph.nodes
        ]

    def get_summary_stats(self) -> dict[str, Any]:
        """Return high-level graph statistics."""
        communities = set(self._communities.values()) if self._communities else set()
        return {
            "nodes": self.node_count,
            "edges": self.edge_count,
            "communities": len(communities),
            "density": round(nx.density(self._graph), 6) if self.node_count > 1 else 0.0,
            "avg_pagerank": (
                round(sum(self._pageranks.values()) / len(self._pageranks), 6)
                if self._pageranks else 0.0
            ),
            "top_nodes": sorted(
                self._pageranks.items(), key=lambda x: x[1], reverse=True
            )[:10] if self._pageranks else [],
        }

    def to_serializable(self) -> dict[str, Any]:
        """Export graph to a JSON-serializable dict (for saving/debugging)."""
        return {
            "nodes": self.get_all_nodes(),
            "edges": self.get_edges(),
            "stats": self.get_summary_stats(),
        }
