"""
visualizer.py — High-Performance Interactive Graph Visualization for MaxCrawler

Produces a lightweight, self-contained HTML file that loads fast even for
large graphs (10k+ nodes) by:
  • Showing only the top N nodes by PageRank (default 200)
  • Using vis-network directly (no pyvis overhead / bloated HTML)
  • Disabling physics after stabilization for snappy interaction
  • Dark-themed, responsive layout with search, filter & tooltip
  • PDF nodes shown as triangles, HTML nodes as dots
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, unquote

from graph_builder import CrawlGraph

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Color Palette — 20 distinct community colors
# ──────────────────────────────────────────────

COMMUNITY_COLORS = [
    "#6366f1", "#f43f5e", "#10b981", "#f59e0b", "#3b82f6",
    "#ec4899", "#14b8a6", "#f97316", "#8b5cf6", "#06b6d4",
    "#84cc16", "#ef4444", "#a855f7", "#22c55e", "#eab308",
    "#0ea5e9", "#d946ef", "#64748b", "#fb923c", "#2dd4bf",
]

MAX_DISPLAY_NODES = 200
MAX_DISPLAY_EDGES = 600


class GraphVisualizer:
    """Renders a CrawlGraph to fast-loading, self-contained HTML."""

    def __init__(
        self,
        graph: CrawlGraph,
        output_dir: Path,
        filename: str = "graph.html",
        max_nodes: int = MAX_DISPLAY_NODES,
        max_edges: int = MAX_DISPLAY_EDGES,
    ) -> None:
        self._crawl_graph = graph
        self._output_path = Path(output_dir) / filename
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._max_nodes = max_nodes
        self._max_edges = max_edges

    def render(self) -> Path:
        """Build and save the interactive graph visualization."""
        g = self._crawl_graph.graph
        if g.number_of_nodes() == 0:
            logger.warning("Graph is empty — skipping visualization")
            return self._output_path

        logger.info(
            "Rendering graph: %d total nodes, %d total edges",
            g.number_of_nodes(), g.number_of_edges(),
        )

        # Select top nodes by PageRank for fast rendering
        pageranks = self._crawl_graph.pageranks
        if pageranks:
            sorted_nodes = sorted(pageranks.items(), key=lambda x: x[1], reverse=True)
            top_node_ids = {nid for nid, _ in sorted_nodes[:self._max_nodes]}
        else:
            top_node_ids = set(list(g.nodes)[:self._max_nodes])

        # Build node data
        pr_values = [pageranks.get(n, 0) for n in top_node_ids]
        pr_min = min(pr_values) if pr_values else 0
        pr_max = max(pr_values) if pr_values else 1
        pr_range = pr_max - pr_min if pr_max > pr_min else 1.0

        nodes_data = []
        for node_id in top_node_ids:
            attrs = g.nodes.get(node_id, {})
            community = attrs.get("community", 0)
            pr = pageranks.get(node_id, 0.0)
            normalized_pr = (pr - pr_min) / pr_range
            size = 8 + normalized_pr * 42
            url = attrs.get("url", "")
            content_type = attrs.get("content_type", "html")

            nodes_data.append({
                "id": node_id,
                "label": self._short_label(url) if url else node_id[:12],
                "color": COMMUNITY_COLORS[community % len(COMMUNITY_COLORS)],
                "size": round(size, 1),
                "community": community,
                "url": url,
                "domain": attrs.get("domain", ""),
                "summary": attrs.get("summary", "")[:200],
                "topics": attrs.get("topics", [])[:5],
                "score": round(attrs.get("content_score", 0.0), 2),
                "sentiment": attrs.get("sentiment", "neutral"),
                "pagerank": round(pr, 6),
                "depth": attrs.get("depth", 0),
                "contentType": content_type,
            })

        # Build edge data (only edges between visible nodes, capped)
        edges_data = []
        for u, v, data in g.edges(data=True):
            if u in top_node_ids and v in top_node_ids:
                edges_data.append({
                    "from": u, "to": v,
                    "type": data.get("edge_type", "hyperlink"),
                    "anchor": data.get("anchor_text", "")[:60],
                    "similarity": round(data.get("similarity", 0), 3),
                    "linkType": data.get("link_type", "contextual"),
                    "internal": data.get("is_internal", True),
                })
                if len(edges_data) >= self._max_edges:
                    break

        communities = self._crawl_graph.communities
        stats = {
            "totalNodes": g.number_of_nodes(),
            "totalEdges": g.number_of_edges(),
            "displayedNodes": len(nodes_data),
            "displayedEdges": len(edges_data),
            "communities": len(set(communities.values())) if communities else 0,
        }

        html_content = self._build_html(nodes_data, edges_data, stats)
        self._output_path.write_text(html_content, encoding="utf-8")

        logger.info(
            "Graph saved: %d/%d nodes, %d/%d edges → %s",
            len(nodes_data), g.number_of_nodes(),
            len(edges_data), g.number_of_edges(),
            self._output_path,
        )
        return self._output_path

    @staticmethod
    def _short_label(url: str) -> str:
        parsed = urlparse(url)
        domain = parsed.netloc.replace("www.", "")
        path = unquote(parsed.path.rstrip("/"))
        if not path or path == "/":
            return domain
        segments = path.split("/")
        last = segments[-1] if segments[-1] else (segments[-2] if len(segments) > 1 else "")
        if len(last) > 25:
            last = last[:22] + "..."
        return f"{domain}/{last}" if last else domain

    def _build_html(self, nodes: list[dict], edges: list[dict], stats: dict) -> str:
        nodes_json = json.dumps(nodes, ensure_ascii=False)
        edges_json = json.dumps(edges, ensure_ascii=False)
        stats_json = json.dumps(stats)
        colors_json = json.dumps(COMMUNITY_COLORS)

        # Use a raw string template to avoid f-string brace issues with JS
        return (
            '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
            '<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">\n'
            '<title>MaxCrawler — Graph</title>\n'
            '<style>\n'
            '* { margin:0; padding:0; box-sizing:border-box; }\n'
            'body { background:#0f172a; color:#e2e8f0; font-family:Inter,system-ui,sans-serif; overflow:hidden; }\n'
            '#graph-container { width:100vw; height:100vh; }\n'
            '#controls { position:fixed; top:12px; left:12px; z-index:100; background:rgba(15,23,42,0.92);\n'
            '  border:1px solid #334155; border-radius:12px; padding:14px; width:280px;\n'
            '  backdrop-filter:blur(12px); box-shadow:0 8px 32px rgba(0,0,0,0.4); }\n'
            '#controls h2 { font-size:15px; color:#60a5fa; margin-bottom:10px; }\n'
            '.stat { font-size:11px; color:#94a3b8; margin:2px 0; }\n'
            '.stat b { color:#e2e8f0; }\n'
            '#search-box { width:100%; padding:7px 10px; margin-top:8px; background:#1e293b;\n'
            '  border:1px solid #475569; border-radius:6px; color:#e2e8f0; font-size:12px; outline:none; }\n'
            '#search-box:focus { border-color:#6366f1; }\n'
            '#filter-row { display:flex; gap:6px; margin-top:8px; flex-wrap:wrap; }\n'
            '.fbtn { padding:3px 8px; font-size:10px; border-radius:4px; border:1px solid #475569;\n'
            '  background:#1e293b; color:#94a3b8; cursor:pointer; }\n'
            '.fbtn:hover,.fbtn.active { background:#6366f1; color:#fff; border-color:#6366f1; }\n'
            '#tooltip { display:none; position:fixed; z-index:200; background:rgba(15,23,42,0.95);\n'
            '  border:1px solid #475569; border-radius:10px; padding:14px; max-width:360px;\n'
            '  backdrop-filter:blur(12px); box-shadow:0 8px 24px rgba(0,0,0,0.5); font-size:12px; pointer-events:none; }\n'
            '.tt-url { color:#60a5fa; font-weight:600; word-break:break-all; }\n'
            '.tt-row { margin:3px 0; } .tt-lbl { color:#94a3b8; } .tt-val { color:#e2e8f0; }\n'
            '.tt-topics { color:#fbbf24; }\n'
            '.legend { display:flex; gap:10px; margin-top:10px; flex-wrap:wrap; }\n'
            '.legend-item { display:flex; align-items:center; gap:4px; font-size:10px; color:#94a3b8; }\n'
            '.legend-dot { width:8px; height:8px; border-radius:50%; }\n'
            '</style>\n'
            '<script src="lib/vis-9.1.2/vis-network.min.js"></script>\n'
            '</head>\n<body>\n'
            '<div id="graph-container"></div>\n'
            '<div id="controls">\n'
            '  <h2>MaxCrawler Graph</h2>\n'
            '  <div class="stat">Nodes: <b id="s-n"></b> / <b id="s-tn"></b></div>\n'
            '  <div class="stat">Edges: <b id="s-e"></b> / <b id="s-te"></b></div>\n'
            '  <div class="stat">Communities: <b id="s-c"></b></div>\n'
            '  <input id="search-box" type="text" placeholder="Search nodes by URL or domain..." />\n'
            '  <div id="filter-row">\n'
            '    <button class="fbtn active" data-f="all">All</button>\n'
            '    <button class="fbtn" data-f="html">HTML</button>\n'
            '    <button class="fbtn" data-f="pdf">PDF</button>\n'
            '    <button class="fbtn" data-f="semantic">Semantic Edges</button>\n'
            '  </div>\n'
            '  <div class="legend" id="legend"></div>\n'
            '</div>\n'
            '<div id="tooltip">\n'
            '  <div class="tt-url" id="tt-url"></div>\n'
            '  <div class="tt-row"><span class="tt-lbl">Domain: </span><span class="tt-val" id="tt-dom"></span></div>\n'
            '  <div class="tt-row"><span class="tt-lbl">Summary: </span><span class="tt-val" id="tt-sum"></span></div>\n'
            '  <div class="tt-row"><span class="tt-lbl">Topics: </span><span class="tt-topics" id="tt-top"></span></div>\n'
            '  <div class="tt-row"><span class="tt-lbl">Score: </span><span class="tt-val" id="tt-sc"></span></div>\n'
            '  <div class="tt-row"><span class="tt-lbl">Sentiment: </span><span class="tt-val" id="tt-se"></span></div>\n'
            '  <div class="tt-row"><span class="tt-lbl">PageRank: </span><span class="tt-val" id="tt-pr"></span></div>\n'
            '  <div class="tt-row"><span class="tt-lbl">Community: </span><span class="tt-val" id="tt-co"></span></div>\n'
            '  <div class="tt-row"><span class="tt-lbl">Type: </span><span class="tt-val" id="tt-ty"></span></div>\n'
            '</div>\n'
            '<script>\n'
            '(function(){\n'
            f'var N={nodes_json};\n'
            f'var E={edges_json};\n'
            f'var S={stats_json};\n'
            f'var CC={colors_json};\n'
            'document.getElementById("s-n").textContent=S.displayedNodes;\n'
            'document.getElementById("s-tn").textContent=S.totalNodes;\n'
            'document.getElementById("s-e").textContent=S.displayedEdges;\n'
            'document.getElementById("s-te").textContent=S.totalEdges;\n'
            'document.getElementById("s-c").textContent=S.communities;\n'
            'var cs=new Set(N.map(function(n){return n.community}));\n'
            'var lg=document.getElementById("legend");\n'
            'Array.from(cs).sort(function(a,b){return a-b}).slice(0,12).forEach(function(c){\n'
            '  var d=document.createElement("div");d.className="legend-item";\n'
            '  d.innerHTML=\'<div class="legend-dot" style="background:\'+CC[c%CC.length]+\'"></div>C\'+c;\n'
            '  lg.appendChild(d);\n'
            '});\n'
            'var vn=new vis.DataSet(N.map(function(n){return{\n'
            '  id:n.id, label:n.label,\n'
            '  color:{background:n.color,border:n.color,highlight:{background:"#fff",border:n.color}},\n'
            '  size:n.size, shape:n.contentType==="pdf"?"triangle":"dot",\n'
            '  borderWidth:2, font:{size:10,color:"#e2e8f0",face:"Inter,system-ui,sans-serif"}, _data:n\n'
            '}}));\n'
            'var ve=new vis.DataSet(E.map(function(e,i){var s=e.type==="semantic";return{\n'
            '  id:i, from:e.from, to:e.to,\n'
            '  color:{color:s?"#fbbf24":"#475569",opacity:s?0.8:0.4},\n'
            '  width:s?Math.max(1,e.similarity*4):1, dashes:s,\n'
            '  arrows:{to:{enabled:true,scaleFactor:0.4}}, _data:e\n'
            '}}));\n'
            'var container=document.getElementById("graph-container");\n'
            'var network=new vis.Network(container,{nodes:vn,edges:ve},{\n'
            '  physics:{enabled:true,solver:"forceAtlas2Based",forceAtlas2Based:{\n'
            '    gravitationalConstant:-60,centralGravity:0.008,springLength:100,springConstant:0.04,damping:0.5},\n'
            '    stabilization:{enabled:true,iterations:150,updateInterval:25}},\n'
            '  interaction:{hover:true,tooltipDelay:50,navigationButtons:true,keyboard:{enabled:true},zoomView:true},\n'
            '  edges:{smooth:{type:"continuous",forceDirection:"none"}}\n'
            '});\n'
            'network.once("stabilizationIterationsDone",function(){network.setOptions({physics:{enabled:false}})});\n'
            'var tt=document.getElementById("tooltip");\n'
            'network.on("hoverNode",function(ev){\n'
            '  var node=vn.get(ev.node);if(!node||!node._data)return;var d=node._data;\n'
            '  document.getElementById("tt-url").textContent=d.url||d.id.slice(0,32);\n'
            '  document.getElementById("tt-dom").textContent=d.domain;\n'
            '  document.getElementById("tt-sum").textContent=d.summary||"\\u2014";\n'
            '  document.getElementById("tt-top").textContent=(d.topics||[]).join(", ")||"\\u2014";\n'
            '  document.getElementById("tt-sc").textContent=d.score;\n'
            '  document.getElementById("tt-se").textContent=d.sentiment;\n'
            '  document.getElementById("tt-pr").textContent=d.pagerank;\n'
            '  document.getElementById("tt-co").textContent=d.community;\n'
            '  document.getElementById("tt-ty").textContent=d.contentType||"html";\n'
            '  tt.style.display="block";\n'
            '});\n'
            'network.on("blurNode",function(){tt.style.display="none"});\n'
            'document.addEventListener("mousemove",function(ev){\n'
            '  if(tt.style.display==="block"){tt.style.left=(ev.clientX+16)+"px";tt.style.top=(ev.clientY+16)+"px";}\n'
            '});\n'
            'network.on("doubleClick",function(ev){\n'
            '  if(ev.nodes.length>0){var node=vn.get(ev.nodes[0]);if(node&&node._data&&node._data.url)window.open(node._data.url,"_blank");}\n'
            '});\n'
            'document.getElementById("search-box").addEventListener("input",function(){\n'
            '  var q=this.value.toLowerCase().trim();\n'
            '  if(!q){vn.forEach(function(n){vn.update({id:n.id,hidden:false})});return;}\n'
            '  vn.forEach(function(n){var d=n._data;\n'
            '    var m=(d.url&&d.url.toLowerCase().indexOf(q)>=0)||(d.domain&&d.domain.toLowerCase().indexOf(q)>=0)||(d.label&&d.label.toLowerCase().indexOf(q)>=0);\n'
            '    vn.update({id:n.id,hidden:!m});\n'
            '  });\n'
            '});\n'
            'document.querySelectorAll(".fbtn").forEach(function(btn){\n'
            '  btn.addEventListener("click",function(){\n'
            '    document.querySelectorAll(".fbtn").forEach(function(b){b.classList.remove("active")});\n'
            '    this.classList.add("active"); var f=this.dataset.f;\n'
            '    if(f==="all"){vn.forEach(function(n){vn.update({id:n.id,hidden:false})});ve.forEach(function(e){ve.update({id:e.id,hidden:false})});}\n'
            '    else if(f==="semantic"){vn.forEach(function(n){vn.update({id:n.id,hidden:false})});ve.forEach(function(e){ve.update({id:e.id,hidden:e._data.type!=="semantic"})});}\n'
            '    else{vn.forEach(function(n){var ct=n._data.contentType||"html";vn.update({id:n.id,hidden:ct!==f})});}\n'
            '  });\n'
            '});\n'
            '})();\n'
            '</script>\n'
            '</body>\n</html>'
        )
