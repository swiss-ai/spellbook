"""True DAG lineage graph builder, Mermaid exporter, and interactive HTML viewer.

Builds a deduplicated ``{nodes, edges}`` DAG from ``manifest.json`` records
(preserving ``@selector`` labels on converging edges) and renders either:
- ``mermaid``: ``flowchart LR`` markup ready for GitHub PRs and Markdown docs
- ``html``: self-contained, zero-dependency interactive DAG viewer with pan/zoom,
  filtering, node inspector, and two-node layered diff (semantic / exec / env)
"""

from __future__ import annotations

import html
import json
from collections import deque
from typing import Any

from spellbook.store.manifest import Store


def _dag_edges_for_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract raw upstream edge descriptors from a manifest."""
    target = str(manifest["id"])
    edges: list[dict[str, Any]] = []

    parent = manifest.get("parent")
    if parent:
        parent_str = str(parent)
        up_id = parent_str.split("@", 1)[0]
        if up_id and up_id != target:
            edges.append(
                {
                    "source": up_id,
                    "target": target,
                    "label": "parent",
                    "kind": "parent",
                    "input_name": None,
                    "selector": None,
                }
            )

    for input_name, ref in sorted(manifest.get("input_refs", {}).items()):
        ref_str = str(ref)
        if "@" in ref_str:
            up_id, selector = ref_str.split("@", 1)
            label = f"{input_name}@{selector}"
        else:
            up_id, selector = ref_str, None
            label = input_name
        if "/" in up_id:
            continue
        if up_id and up_id != target:
            edges.append(
                {
                    "source": up_id,
                    "target": target,
                    "label": label,
                    "kind": "input",
                    "input_name": input_name,
                    "selector": selector,
                }
            )
    return edges


def _compute_depths(node_ids: list[str], edges: list[dict[str, Any]]) -> dict[str, int]:
    """Compute longest-path topological depth per node (handles arbitrary DAGs cleanly)."""
    indeg: dict[str, int] = dict.fromkeys(node_ids, 0)
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for e in edges:
        src, dst = e["source"], e["target"]
        if src in adj and dst in indeg:
            adj[src].append(dst)
            indeg[dst] += 1

    depth: dict[str, int] = dict.fromkeys(node_ids, 0)
    q: deque[str] = deque(nid for nid in node_ids if indeg[nid] == 0)
    while q:
        cur = q.popleft()
        for nxt in adj[cur]:
            depth[nxt] = max(depth[nxt], depth[cur] + 1)
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    return depth


def build_dag(store: Store, ref: str | None = None) -> dict[str, Any]:
    """Build a deduplicated experiment lineage DAG for ``store`` (or connected to ``ref``)."""
    manifests = store.iter_manifests()
    by_id: dict[str, dict[str, Any]] = {str(m["id"]): m for m in manifests}

    all_edges: list[dict[str, Any]] = []
    seen_edge_keys: set[tuple[str, str, str, str]] = set()
    parents_of: dict[str, list[str]] = {rid: [] for rid in by_id}
    children_of: dict[str, list[str]] = {rid: [] for rid in by_id}

    for rid, m in by_id.items():
        for edge in _dag_edges_for_manifest(m):
            src = edge["source"]
            if src not in by_id:
                continue
            key = (src, rid, str(edge.get("kind", "")), edge["label"])
            if key in seen_edge_keys:
                continue
            seen_edge_keys.add(key)
            all_edges.append(edge)
            parents_of[rid].append(src)
            children_of[src].append(rid)

    focus_id: str | None = None
    if ref is not None:
        focus = store.find_manifest(ref.split("@", 1)[0])
        focus_id = str(focus["id"])
        connected: set[str] = {focus_id}
        stack = [focus_id]
        while stack:
            cur = stack.pop()
            for up in parents_of.get(cur, []):
                if up not in connected:
                    connected.add(up)
                    stack.append(up)
        stack = [focus_id]
        while stack:
            cur = stack.pop()
            for ch in children_of.get(cur, []):
                if ch not in connected:
                    connected.add(ch)
                    stack.append(ch)
    else:
        connected = set(by_id)

    kept_ids = [rid for rid in by_id if rid in connected]
    kept_edges = [e for e in all_edges if e["source"] in connected and e["target"] in connected]
    depths = _compute_depths(kept_ids, kept_edges)

    nodes: list[dict[str, Any]] = []
    for rid in kept_ids:
        m = by_id[rid]
        nodes.append(
            {
                "id": rid,
                "name": str(m.get("name", "")),
                "kind": str(m.get("kind", "")),
                "status": str(m.get("status", "PREPARED")),
                "strictness": str(m.get("strictness", "")),
                "depth": depths.get(rid, 0),
                "focus": rid == focus_id,
                "hashes": dict(m.get("hashes", {})),
                "parent": m.get("parent"),
                "input_refs": dict(m.get("input_refs", {})),
                "inputs": dict(m.get("inputs", {})),
                "spec": m.get("spec", {}),
                "exec_spec": m.get("exec_spec", {}),
                "env": m.get("env", {}),
                "overlays": list(m.get("overlays", [])),
                "artifacts": dict(m.get("artifacts", {})),
                "jobs": list(m.get("jobs", [])),
                "source": m.get("source"),
                "wandb": m.get("wandb"),
                "created_at": str(m.get("created_at", "")),
                "run_dir": str(m.get("run_dir", "")),
                "schema_version": m.get("schema_version"),
            }
        )

    nodes.sort(key=lambda n: (n["depth"], n["created_at"], n["id"]))
    return {
        "focus": focus_id,
        "store_root": str(store.root),
        "nodes": nodes,
        "edges": kept_edges,
    }


def _mermaid_node_id(run_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in run_id)
    return f"n_{safe}"


def _mermaid_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', "'")
        .replace("|", "/")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def format_ascii_tree(dag: dict[str, Any]) -> str:
    """Render a DAG dict as a compact terminal ASCII tree."""
    nodes = dag.get("nodes", [])
    if not nodes:
        return "(no runs in store)"
    by_id = {n["id"]: n for n in nodes}
    children_of: dict[str, list[tuple[str, str]]] = {nid: [] for nid in by_id}
    has_parent: set[str] = set()
    for edge in dag.get("edges", []):
        children_of[edge["source"]].append((str(edge["label"]), edge["target"]))
        has_parent.add(edge["target"])
    roots = [nid for nid in by_id if nid not in has_parent]
    if not roots:
        roots = [dag["focus"]] if dag.get("focus") in by_id else [nodes[0]["id"]]

    lines: list[str] = []

    def _walk(
        rid: str, edge: str | None, prefix: str, is_last: bool, is_root: bool, seen: set[str]
    ) -> None:
        node = by_id[rid]
        edge_lbl = f"[{edge}] " if edge else ""
        wb_id = (node.get("wandb") or {}).get("run_id")
        wb_tag = f" [wandb:{wb_id}]" if wb_id else ""
        marker = " *" if node.get("focus") else ""
        label = (
            f"{edge_lbl}#{rid} {node['name']} ({node['kind']}, {node['status']}){wb_tag}{marker}"
        )
        if is_root:
            lines.append(label)
            child_prefix = ""
        else:
            lines.append(prefix + ("└── " if is_last else "├── ") + label)
            child_prefix = prefix + ("    " if is_last else "│   ")
        kids = [(lbl, cid) for lbl, cid in children_of[rid] if cid not in seen]
        for idx, (lbl, cid) in enumerate(kids):
            _walk(cid, lbl, child_prefix, idx == len(kids) - 1, False, seen | {rid})

    for idx, root_id in enumerate(roots):
        if idx > 0:
            lines.append("")
        _walk(root_id, None, "", True, True, set())
    return "\n".join(lines)


def _status_class(status: str) -> str:
    upper = status.upper()
    if upper == "COMPLETED":
        return "completed"
    if upper in ("RUNNING", "SUBMITTED"):
        return "running"
    if upper in ("FAILED", "SIGNALED", "CANCELLED"):
        return "failed"
    return "prepared"


def format_mermaid(dag: dict[str, Any]) -> str:
    """Render a DAG dict as a GitHub-compatible Mermaid ``flowchart LR`` diagram."""
    nodes = dag.get("nodes", [])
    edges = dag.get("edges", [])
    if not nodes:
        return 'flowchart LR\n  empty["No runs in store"]'

    lines: list[str] = ["flowchart LR"]
    for node in nodes:
        nid = _mermaid_node_id(node["id"])
        title = _mermaid_escape(f"#{node['id']} {node['name']}")
        meta = _mermaid_escape(f"{node['kind']} [{node['status']}]")
        wb_id = (node.get("wandb") or {}).get("run_id")
        if wb_id:
            wb_line = _mermaid_escape(f"wandb: {wb_id}")
            lines.append(f'  {nid}["{title}\\n{meta}\\n{wb_line}"]')
        else:
            lines.append(f'  {nid}["{title}\\n{meta}"]')

    if edges:
        lines.append("")
    for edge in edges:
        src = _mermaid_node_id(edge["source"])
        dst = _mermaid_node_id(edge["target"])
        label = _mermaid_escape(str(edge["label"]))
        if edge.get("kind") == "parent":
            lines.append(f"  {src} -.->|{label}| {dst}")
        else:
            lines.append(f"  {src} -->|{label}| {dst}")

    lines += [
        "",
        "  classDef completed fill:#E6F4EE,stroke:#1B7A56,color:#103B2B,stroke-width:1.5px",
        "  classDef running fill:#E8F0FC,stroke:#1D5FB8,color:#102E5C,stroke-width:1.5px",
        "  classDef failed fill:#FBEAEC,stroke:#C03238,color:#5C1317,stroke-width:1.5px",
        "  classDef prepared fill:#F1F4F7,stroke:#687785,color:#1F2B37,stroke-width:1.5px",
        "  classDef focus stroke-width:3px",
    ]
    for node in nodes:
        nid = _mermaid_node_id(node["id"])
        cls = _status_class(str(node.get("status", "")))
        lines.append(f"  class {nid} {cls}")
        if node.get("focus"):
            lines.append(f"  class {nid} focus")
    return "\n".join(lines)


def format_html(dag: dict[str, Any]) -> str:
    """Render a self-contained, zero-dependency interactive HTML DAG viewer."""
    mermaid_src = format_mermaid(dag)
    payload_json = json.dumps(dag, sort_keys=True).replace("</", "<\\/").replace("<!--", "<\\!--")
    mermaid_json = json.dumps(mermaid_src).replace("</", "<\\/").replace("<!--", "<\\!--")
    store_label = html.escape(str(dag.get("store_root", "")))
    focus_label = f"Focus #{html.escape(str(dag['focus']))}" if dag.get("focus") else "All runs"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Spellbook Experiment DAG</title>
<style>
  :root {{
    color-scheme: light;
    --paper: #F6F7F4;
    --grid: #E4E8EC;
    --surface: #FFFFFF;
    --hint-bg: rgba(255, 255, 255, 0.92);
    --ink: #16202A;
    --muted: #5B6B7A;
    --rule: #D6DCE2;
    --ok: #1B7A56;
    --ok-bg: #E6F4EE;
    --active: #1D5FB8;
    --active-bg: #E8F0FC;
    --err: #C03238;
    --err-bg: #FBEAEC;
    --idle: #687785;
    --idle-bg: #EFF2F5;
    --node-prepared: #FFFFFF;
    --edge-input: #5B6B7A;
    --edge-parent: #8D9AA6;
    --pill-bg: #F6F7F4;
    --pill-stroke: #D6DCE2;
    --pill-text: #435364;
    --select: #16202A;
    --compare: #8A4B08;
    --compare-bg: #FEF4E6;
    --wandb-bg: #FEF3C7;
    --wandb-fg: #92400E;
    --wandb-border: #D97706;
    --font-ui: "IBM Plex Sans", "Inter", system-ui, -apple-system, sans-serif;
    --font-mono: "IBM Plex Mono", "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;
  }}
  :root[data-theme="dark"] {{
    color-scheme: dark;
    --paper: #0F141A;
    --grid: #1A232D;
    --surface: #161E27;
    --hint-bg: rgba(22, 30, 39, 0.92);
    --ink: #E6EDF3;
    --muted: #8B9AA8;
    --rule: #283442;
    --ok: #48C794;
    --ok-bg: #122B23;
    --active: #67A7F9;
    --active-bg: #13253D;
    --err: #F06A70;
    --err-bg: #34171B;
    --idle: #93A2B1;
    --idle-bg: #1E2834;
    --node-prepared: #161E27;
    --edge-input: #7D8E9E;
    --edge-parent: #536273;
    --pill-bg: #161E27;
    --pill-stroke: #2D3B4A;
    --pill-text: #C2CDD8;
    --select: #E6EDF3;
    --compare: #E5A04B;
    --compare-bg: #2E2212;
    --wandb-bg: #3B2A0E;
    --wandb-fg: #FCD34D;
    --wandb-border: #B45309;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    height: 100%;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--font-ui);
    font-size: 14px;
    line-height: 1.45;
  }}
  .shell {{
    display: grid;
    grid-template-rows: auto 1fr;
    height: 100vh;
    overflow: hidden;
  }}
  header.topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    padding: 10px 16px;
    background: var(--surface);
    border-bottom: 1px solid var(--rule);
  }}
  .brand {{
    display: flex;
    align-items: baseline;
    gap: 10px;
    margin-right: auto;
  }}
  .brand h1 {{
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    letter-spacing: -0.01em;
  }}
  .brand .meta {{
    font-size: 12px;
    color: var(--muted);
    font-family: var(--font-mono);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  input.search {{
    width: 210px;
    padding: 6px 10px;
    border: 1px solid var(--rule);
    border-radius: 6px;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--font-ui);
    font-size: 13px;
  }}
  input.search:focus {{
    outline: 2px solid var(--active);
    outline-offset: 1px;
    background: var(--surface);
  }}
  .pill-group {{
    display: inline-flex;
    gap: 4px;
  }}
  button.btn, a.btn {{
    padding: 5px 10px;
    border: 1px solid var(--rule);
    border-radius: 6px;
    background: var(--surface);
    color: var(--ink);
    font-family: var(--font-ui);
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
  }}
  button.btn:hover, a.btn:hover {{ background: var(--paper); }}
  button.btn:focus-visible, a.btn:focus-visible {{ outline: 2px solid var(--active); outline-offset: 1px; }}
  a.btn.wandb-btn {{
    background: var(--wandb-bg);
    border-color: var(--wandb-border);
    color: var(--wandb-fg);
  }}
  a.btn.wandb-btn:hover {{ filter: brightness(0.96); }}
  button.btn.active {{
    background: var(--ink);
    border-color: var(--ink);
    color: var(--surface);
  }}
  main.workspace {{
    display: grid;
    grid-template-columns: 1fr 390px;
    min-height: 0;
  }}
  @media (max-width: 900px) {{
    main.workspace {{
      grid-template-columns: 1fr;
      grid-template-rows: 58% 42%;
    }}
    aside.drawer {{ border-left: none; border-top: 1px solid var(--rule); }}
  }}
  section.stage {{
    position: relative;
    overflow: hidden;
    background-color: var(--paper);
    background-image:
      linear-gradient(to right, var(--grid) 1px, transparent 1px),
      linear-gradient(to bottom, var(--grid) 1px, transparent 1px);
    background-size: 28px 28px;
    cursor: grab;
  }}
  section.stage.dragging {{ cursor: grabbing; }}
  svg#dag-svg {{
    width: 100%;
    height: 100%;
    display: block;
    user-select: none;
  }}
  .stage-hint {{
    position: absolute;
    left: 14px;
    bottom: 12px;
    padding: 5px 10px;
    border: 1px solid var(--rule);
    border-radius: 6px;
    background: var(--hint-bg);
    color: var(--muted);
    font-size: 12px;
    pointer-events: none;
  }}
  .zoom-controls {{
    position: absolute;
    right: 14px;
    bottom: 12px;
    display: flex;
    gap: 4px;
  }}
  .empty-state {{
    position: absolute;
    inset: 0;
    display: grid;
    place-items: center;
    padding: 24px;
    text-align: center;
  }}
  .empty-box {{
    max-width: 420px;
    padding: 20px 24px;
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 8px;
  }}
  .empty-box h2 {{ margin: 0 0 8px; font-size: 16px; }}
  .empty-box p {{ margin: 0 0 12px; color: var(--muted); }}
  .empty-box code {{
    display: block;
    padding: 8px 10px;
    background: var(--paper);
    border-radius: 5px;
    font-family: var(--font-mono);
    font-size: 12px;
  }}
  aside.drawer {{
    background: var(--surface);
    border-left: 1px solid var(--rule);
    overflow-y: auto;
    padding: 16px 18px;
  }}
  .drawer h2 {{
    margin: 0 0 4px;
    font-size: 16px;
    font-weight: 600;
    word-break: break-word;
  }}
  .drawer .sub {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 14px;
    color: var(--muted);
    font-size: 12px;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }}
  .badge.completed {{ background: var(--ok-bg); color: var(--ok); }}
  .badge.running {{ background: var(--active-bg); color: var(--active); }}
  .badge.failed {{ background: var(--err-bg); color: var(--err); }}
  .badge.prepared {{ background: var(--idle-bg); color: var(--idle); }}
  .section {{
    border-top: 1px solid var(--rule);
    padding: 12px 0;
  }}
  .section h3 {{
    margin: 0 0 8px;
    font-size: 13px;
    font-weight: 600;
    color: var(--ink);
  }}
  .kv {{
    display: grid;
    grid-template-columns: 110px 1fr;
    gap: 4px 10px;
    font-size: 12px;
  }}
  .kv dt {{ color: var(--muted); }}
  .kv dd {{
    margin: 0;
    font-family: var(--font-mono);
    word-break: break-all;
  }}
  pre.code {{
    margin: 0;
    padding: 9px 10px;
    background: var(--paper);
    border: 1px solid var(--rule);
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 11.5px;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .drawer-actions {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 12px;
  }}
  .diff-row {{
    padding: 6px 8px;
    margin-bottom: 6px;
    border-radius: 5px;
    background: var(--paper);
    border-left: 3px solid var(--compare);
    font-family: var(--font-mono);
    font-size: 11.5px;
    word-break: break-word;
  }}
  .diff-key {{ font-weight: 600; color: var(--ink); }}
  .diff-old {{ color: var(--err); }}
  .diff-new {{ color: var(--ok); }}
  .toast {{
    position: fixed;
    right: 16px;
    top: 56px;
    padding: 6px 12px;
    border-radius: 6px;
    background: var(--ink);
    color: var(--surface);
    font-size: 12px;
    opacity: 0;
    transition: opacity 0.16s ease;
    pointer-events: none;
  }}
  .toast.show {{ opacity: 1; }}
  .node-group {{ cursor: pointer; }}
  .node-group.dimmed {{ opacity: 0.22; }}
  .edge-group.dimmed {{ opacity: 0.15; }}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <h1>Spellbook Experiment DAG</h1>
      <span class="meta" title="{store_label}">{focus_label}</span>
    </div>
    <div class="controls">
      <input id="search" class="search" type="search" placeholder="Filter by hash, name, kind, or W&B..." aria-label="Filter runs" />
      <div class="pill-group" role="group" aria-label="Status filter">
        <button class="btn active" data-status="ALL">All</button>
        <button class="btn" data-status="COMPLETED">Completed</button>
        <button class="btn" data-status="RUNNING">Active</button>
        <button class="btn" data-status="FAILED">Failed</button>
        <button class="btn" data-status="PREPARED">Prepared</button>
      </div>
      <button id="copy-mermaid" class="btn">Copy Mermaid</button>
      <button id="theme-toggle" class="btn" aria-label="Toggle color theme">Dark</button>
    </div>
  </header>

  <main class="workspace">
    <section id="stage" class="stage">
      <svg id="dag-svg" aria-label="Experiment lineage graph"></svg>
      <div class="stage-hint">Drag to pan, scroll to zoom. Click a run to inspect, Shift+click a second run to diff.</div>
      <div class="zoom-controls">
        <button id="zoom-out" class="btn" aria-label="Zoom out">-</button>
        <button id="zoom-fit" class="btn">Fit</button>
        <button id="zoom-in" class="btn" aria-label="Zoom in">+</button>
      </div>
    </section>

    <aside id="drawer" class="drawer">
      <h2>Select a run</h2>
      <p style="color: var(--muted); margin-top: 6px;">
        Click any node in the graph to inspect its hashes, spec, overlays, artifacts, and jobs.
        Shift+click a second node to compare semantic, exec, and environment changes.
      </p>
    </aside>
  </main>
</div>
<div id="toast" class="toast" role="status" aria-live="polite"></div>

<script>
const DAG = {payload_json};
const MERMAID_TEXT = {mermaid_json};

const NODE_W = 244;
const NODE_H = 74;
const COL_GAP = 108;
const ROW_GAP = 32;
const PAD = 48;

function cssVar(name) {{
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}}

function getThemePalette() {{
  return {{
    ink: cssVar("--ink"),
    muted: cssVar("--muted"),
    select: cssVar("--select"),
    compare: cssVar("--compare"),
    compareBg: cssVar("--compare-bg"),
    edgeInput: cssVar("--edge-input"),
    edgeParent: cssVar("--edge-parent"),
    pillBg: cssVar("--pill-bg"),
    pillStroke: cssVar("--pill-stroke"),
    pillText: cssVar("--pill-text"),
    wandbBg: cssVar("--wandb-bg"),
    wandbFg: cssVar("--wandb-fg"),
    wandbBorder: cssVar("--wandb-border"),
    status: {{
      completed: {{ fill: cssVar("--ok-bg"), stroke: cssVar("--ok"), dot: cssVar("--ok") }},
      running:   {{ fill: cssVar("--active-bg"), stroke: cssVar("--active"), dot: cssVar("--active") }},
      failed:    {{ fill: cssVar("--err-bg"), stroke: cssVar("--err"), dot: cssVar("--err") }},
      prepared:  {{ fill: cssVar("--node-prepared"), stroke: cssVar("--idle"), dot: cssVar("--idle") }},
    }},
  }};
}}

function applyTheme(theme) {{
  document.documentElement.setAttribute("data-theme", theme);
  const btn = document.getElementById("theme-toggle");
  if (btn) btn.textContent = theme === "dark" ? "Light" : "Dark";
  try {{ localStorage.setItem("sb-dag-theme", theme); }} catch (_e) {{}}
}}

function initTheme() {{
  let saved = null;
  try {{ saved = localStorage.getItem("sb-dag-theme"); }} catch (_e) {{}}
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(saved || (prefersDark ? "dark" : "light"));
}}

function statusBucket(status) {{
  const s = (status || "").toUpperCase();
  if (s === "COMPLETED") return "completed";
  if (s === "RUNNING" || s === "SUBMITTED") return "running";
  if (s === "FAILED" || s === "SIGNALED" || s === "CANCELLED") return "failed";
  return "prepared";
}}

function escapeHtml(str) {{
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}}

function showToast(msg) {{
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(window.__sbToast);
  window.__sbToast = setTimeout(() => t.classList.remove("show"), 1800);
}}

function copyText(text, label) {{
  if (navigator.clipboard && navigator.clipboard.writeText) {{
    navigator.clipboard.writeText(text).then(() => showToast(label)).catch(() => showToast("Copy failed"));
  }} else {{
    showToast("Clipboard unavailable");
  }}
}}

function flatDiff(a, b, prefix = "") {{
  const out = [];
  const keys = Array.from(new Set([...Object.keys(a || {{}}), ...Object.keys(b || {{}})])).sort();
  for (const k of keys) {{
    const key = prefix ? `${{prefix}}.${{k}}` : k;
    const va = a ? a[k] : undefined;
    const vb = b ? b[k] : undefined;
    const bothObj = va && vb && typeof va === "object" && typeof vb === "object" && !Array.isArray(va) && !Array.isArray(vb);
    if (bothObj) {{
      out.push(...flatDiff(va, vb, key));
    }} else if (JSON.stringify(va) !== JSON.stringify(vb)) {{
      out.push([key, va, vb]);
    }}
  }}
  return out;
}}

function computeLayout() {{
  const cols = new Map();
  for (const node of DAG.nodes) {{
    const d = node.depth || 0;
    if (!cols.has(d)) cols.set(d, []);
    cols.get(d).push(node);
  }}
  const maxRows = Math.max(1, ...Array.from(cols.values()).map((c) => c.length));
  const totalH = maxRows * NODE_H + (maxRows - 1) * ROW_GAP;
  const pos = new Map();
  const sortedDepths = Array.from(cols.keys()).sort((a, b) => a - b);
  for (const d of sortedDepths) {{
    const group = cols.get(d);
    const colH = group.length * NODE_H + (group.length - 1) * ROW_GAP;
    const yStart = PAD + (totalH - colH) / 2;
    const x = PAD + d * (NODE_W + COL_GAP);
    group.forEach((node, idx) => {{
      pos.set(node.id, {{ x, y: yStart + idx * (NODE_H + ROW_GAP) }});
    }});
  }}
  const maxDepth = sortedDepths.length ? sortedDepths[sortedDepths.length - 1] : 0;
  const width = PAD * 2 + (maxDepth + 1) * NODE_W + maxDepth * COL_GAP;
  const height = PAD * 2 + totalH;
  return {{ pos, width, height }};
}}

const state = {{
  selectedId: null,
  compareId: null,
  query: "",
  statusFilter: "ALL",
  tx: 0,
  ty: 0,
  scale: 1,
}};

const byId = new Map(DAG.nodes.map((n) => [n.id, n]));
const svg = document.getElementById("dag-svg");
const stage = document.getElementById("stage");
const drawer = document.getElementById("drawer");
const layout = computeLayout();
let viewportG = null;

function applyTransform() {{
  if (viewportG) {{
    viewportG.setAttribute("transform", `translate(${{state.tx}}, ${{state.ty}}) scale(${{state.scale}})`);
  }}
}}

function fitView() {{
  const rect = stage.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const sx = (rect.width - 40) / Math.max(layout.width, 1);
  const sy = (rect.height - 60) / Math.max(layout.height, 1);
  state.scale = Math.min(1.15, Math.max(0.25, Math.min(sx, sy)));
  state.tx = (rect.width - layout.width * state.scale) / 2;
  state.ty = (rect.height - layout.height * state.scale) / 2;
  applyTransform();
}}

function matchesFilter(node) {{
  const q = state.query.trim().toLowerCase();
  const bucket = statusBucket(node.status);
  if (state.statusFilter !== "ALL") {{
    const target = state.statusFilter.toLowerCase();
    if (bucket !== target) return false;
  }}
  if (!q) return true;
  const wb = node.wandb || {{}};
  const hay = `${{node.id}} ${{node.name}} ${{node.kind}} ${{node.status}} ${{wb.entity || ""}} ${{wb.project || ""}} ${{wb.run_id || ""}} ${{wb.name || ""}}`.toLowerCase();
  return hay.includes(q);
}}

function svgEl(tag, attrs = {{}}) {{
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}}

function renderGraph() {{
  svg.innerHTML = "";
  stage.querySelectorAll(".empty-state").forEach((el) => el.remove());
  if (!DAG.nodes.length) {{
    const box = document.createElement("div");
    box.className = "empty-state";
    box.innerHTML = `
      <div class="empty-box">
        <h2>No runs in this store yet</h2>
        <p>Prepare or submit an experiment file to populate the lineage graph.</p>
        <code>uv run sb submit examples/v2_quickstart.py --dry-run</code>
      </div>`;
    stage.appendChild(box);
    return;
  }}

  const pal = getThemePalette();
  const defs = svgEl("defs");
  for (const [id, color] of [["arrow-input", pal.edgeInput], ["arrow-parent", pal.edgeParent]]) {{
    const marker = svgEl("marker", {{
      id,
      viewBox: "0 0 10 10",
      refX: "9",
      refY: "5",
      markerWidth: "7",
      markerHeight: "7",
      orient: "auto-start-reverse",
    }});
    marker.appendChild(svgEl("path", {{ d: "M 0 1.5 L 10 5 L 0 8.5 z", fill: color }}));
    defs.appendChild(marker);
  }}
  svg.appendChild(defs);

  viewportG = svgEl("g");
  svg.appendChild(viewportG);

  const visibleIds = new Set(DAG.nodes.filter(matchesFilter).map((n) => n.id));

  // Edges
  for (const edge of DAG.edges) {{
    const p1 = layout.pos.get(edge.source);
    const p2 = layout.pos.get(edge.target);
    if (!p1 || !p2) continue;
    const x1 = p1.x + NODE_W;
    const y1 = p1.y + NODE_H / 2;
    const x2 = p2.x;
    const y2 = p2.y + NODE_H / 2;
    const dx = Math.max(48, Math.abs(x2 - x1) * 0.45);
    const isParent = edge.kind === "parent";

    const g = svgEl("g", {{
      class: visibleIds.has(edge.source) && visibleIds.has(edge.target) ? "edge-group" : "edge-group dimmed",
    }});
    const path = svgEl("path", {{
      d: `M ${{x1}} ${{y1}} C ${{x1 + dx}} ${{y1}}, ${{x2 - dx}} ${{y2}}, ${{x2}} ${{y2}}`,
      fill: "none",
      stroke: isParent ? pal.edgeParent : pal.edgeInput,
      "stroke-width": isParent ? "1.5" : "1.8",
      "stroke-dasharray": isParent ? "5 4" : "none",
      "marker-end": isParent ? "url(#arrow-parent)" : "url(#arrow-input)",
    }});
    g.appendChild(path);

    const mx = (x1 + x2) / 2;
    const my = (y1 + y2) / 2 - 6;
    const lblText = edge.label || "";
    if (lblText) {{
      const pillW = Math.min(160, lblText.length * 6.4 + 12);
      g.appendChild(svgEl("rect", {{
        x: mx - pillW / 2,
        y: my - 10,
        width: pillW,
        height: 16,
        rx: 4,
        fill: pal.pillBg,
        stroke: pal.pillStroke,
        "stroke-width": "0.8",
      }}));
      const text = svgEl("text", {{
        x: mx,
        y: my + 1.5,
        "text-anchor": "middle",
        "font-family": "var(--font-mono)",
        "font-size": "10.5",
        fill: pal.pillText,
      }});
      text.textContent = lblText;
      g.appendChild(text);
    }}
    viewportG.appendChild(g);
  }}

  // Nodes
  for (const node of DAG.nodes) {{
    const p = layout.pos.get(node.id);
    if (!p) continue;
    const bucket = statusBucket(node.status);
    const st = pal.status[bucket];
    const isSel = node.id === state.selectedId;
    const isCmp = node.id === state.compareId;

    const g = svgEl("g", {{
      class: visibleIds.has(node.id) ? "node-group" : "node-group dimmed",
      transform: `translate(${{p.x}}, ${{p.y}})`,
      tabindex: "0",
      role: "button",
      "aria-label": `${{node.name}} #${{node.id}} (${{node.status}})`,
    }});

    g.appendChild(svgEl("rect", {{
      width: NODE_W,
      height: NODE_H,
      rx: 8,
      fill: isCmp ? pal.compareBg : st.fill,
      stroke: isSel ? pal.select : (isCmp ? pal.compare : st.stroke),
      "stroke-width": isSel || isCmp || node.focus ? "2.5" : "1.4",
    }}));

    g.appendChild(svgEl("circle", {{
      cx: 16,
      cy: 22,
      r: 4.5,
      fill: st.dot,
    }}));

    const nameText = svgEl("text", {{
      x: 28,
      y: 26,
      "font-size": "13",
      "font-weight": "600",
      fill: pal.ink,
    }});
    nameText.textContent = node.name.length > 23 ? node.name.slice(0, 22) + "..." : node.name;
    g.appendChild(nameText);

    const idText = svgEl("text", {{
      x: 14,
      y: 46,
      "font-family": "var(--font-mono)",
      "font-size": "11.5",
      fill: pal.muted,
    }});
    idText.textContent = `#${{node.id}}  ${{node.kind}}`;
    g.appendChild(idText);

    const statusText = svgEl("text", {{
      x: 14,
      y: 63,
      "font-size": "11",
      fill: st.dot,
      "font-weight": "600",
    }});
    statusText.textContent = node.status + (node.jobs && node.jobs.length ? ` (${{node.jobs.length}} job${{node.jobs.length === 1 ? "" : "s"}})` : "");
    g.appendChild(statusText);

    if (node.wandb && (node.wandb.run_id || node.wandb.project || node.wandb.url)) {{
      g.appendChild(svgEl("rect", {{
        x: NODE_W - 48,
        y: 50,
        width: 38,
        height: 16,
        rx: 4,
        fill: pal.wandbBg,
        stroke: pal.wandbBorder,
        "stroke-width": "0.9",
      }}));
      const wbText = svgEl("text", {{
        x: NODE_W - 29,
        y: 61.5,
        "text-anchor": "middle",
        "font-family": "var(--font-mono)",
        "font-size": "9.5",
        "font-weight": "700",
        fill: pal.wandbFg,
      }});
      wbText.textContent = "W&B";
      g.appendChild(wbText);
    }}

    g.addEventListener("click", (ev) => {{
      ev.stopPropagation();
      if (ev.shiftKey && state.selectedId && state.selectedId !== node.id) {{
        state.compareId = node.id;
      }} else {{
        state.selectedId = node.id;
        if (state.compareId === node.id) state.compareId = null;
      }}
      renderGraph();
      renderDrawer();
    }});
    g.addEventListener("keydown", (ev) => {{
      if (ev.key === "Enter" || ev.key === " ") {{
        ev.preventDefault();
        state.selectedId = node.id;
        renderGraph();
        renderDrawer();
      }}
    }});
    viewportG.appendChild(g);
  }}
  applyTransform();
}}

function renderDiffView(a, b) {{
  const semA = {{ kind: a.kind, parent: a.parent, input_refs: a.input_refs, spec: a.spec }};
  const semB = {{ kind: b.kind, parent: b.parent, input_refs: b.input_refs, spec: b.spec }};
  const envA = {{ edf: a.env, overlays: a.overlays }};
  const envB = {{ edf: b.env, overlays: b.overlays }};
  const tiers = [
    ["Semantic diff", flatDiff(semA, semB)],
    ["Execution diff", flatDiff(a.exec_spec, b.exec_spec)],
    ["Environment diff", flatDiff(envA, envB)],
  ];

  const blocks = tiers.map(([title, rows]) => {{
    if (!rows.length) {{
      return `<div class="section"><h3>${{title}}</h3><div style="color:var(--muted);font-size:12px;">No differences</div></div>`;
    }}
    const htmlRows = rows.map(([k, va, vb]) => `
      <div class="diff-row">
        <div class="diff-key">${{escapeHtml(k)}}</div>
        <div class="diff-old">- ${{escapeHtml(JSON.stringify(va))}}</div>
        <div class="diff-new">+ ${{escapeHtml(JSON.stringify(vb))}}</div>
      </div>`).join("");
    return `<div class="section"><h3>${{title}} (${{rows.length}})</h3>${{htmlRows}}</div>`;
  }}).join("");

  drawer.innerHTML = `
    <h2>Diff: #${{escapeHtml(a.id)}} vs #${{escapeHtml(b.id)}}</h2>
    <div class="sub">
      <span>${{escapeHtml(a.name)}}</span>
      <span>to</span>
      <span>${{escapeHtml(b.name)}}</span>
    </div>
    <div class="drawer-actions">
      <button id="clear-compare" class="btn">Back to run</button>
      <button id="copy-diff-cmd" class="btn">Copy sb diff</button>
    </div>
    ${{blocks}}
  `;
  document.getElementById("clear-compare").onclick = () => {{
    state.compareId = null;
    renderGraph();
    renderDrawer();
  }};
  document.getElementById("copy-diff-cmd").onclick = () =>
    copyText(`uv run sb diff ${{a.id}} ${{b.id}}`, "Copied sb diff command");
}}

function renderDrawer() {{
  if (state.selectedId && state.compareId) {{
    renderDiffView(byId.get(state.selectedId), byId.get(state.compareId));
    return;
  }}
  const node = byId.get(state.selectedId);
  if (!node) return;
  const bucket = statusBucket(node.status);
  const hashes = node.hashes || {{}};
  const jobsHtml = (node.jobs && node.jobs.length)
    ? `<pre class="code">${{escapeHtml(JSON.stringify(node.jobs, null, 2))}}</pre>`
    : `<div style="color:var(--muted);font-size:12px;">Not submitted yet</div>`;
  const sourceHtml = node.source
    ? `<div class="section"><h3>Frozen source</h3><pre class="code">${{escapeHtml(JSON.stringify(node.source, null, 2))}}</pre></div>`
    : "";
  const wb = node.wandb || null;
  const wbUrl = wb && typeof wb.url === "string" && /^https?:\\/\\//.test(wb.url) ? wb.url : null;
  const wandbBtnHtml = wbUrl
    ? `<a class="btn wandb-btn" href="${{escapeHtml(wbUrl)}}" target="_blank" rel="noopener noreferrer">Open in W&amp;B</a>`
    : "";
  const wandbHtml = wb
    ? `<div class="section">
        <h3>Weights &amp; Biases</h3>
        <dl class="kv">
          <dt>entity</dt><dd>${{escapeHtml(wb.entity || "-")}}</dd>
          <dt>project</dt><dd>${{escapeHtml(wb.project || "-")}}</dd>
          <dt>run_id</dt><dd>${{escapeHtml(wb.run_id || "-")}}</dd>
          <dt>name</dt><dd>${{escapeHtml(wb.name || "-")}}</dd>
          <dt>resume</dt><dd>${{escapeHtml(wb.resume || "-")}}</dd>
          ${{wbUrl ? `<dt>url</dt><dd><a href="${{escapeHtml(wbUrl)}}" target="_blank" rel="noopener noreferrer" style="color:var(--active);">${{escapeHtml(wbUrl)}}</a></dd>` : ""}}
        </dl>
      </div>`
    : "";

  drawer.innerHTML = `
    <h2>${{escapeHtml(node.name)}}</h2>
    <div class="sub">
      <span class="badge ${{bucket}}">${{escapeHtml(node.status)}}</span>
      <span>#${{escapeHtml(node.id)}}</span>
      <span>${{escapeHtml(node.kind)}}</span>
    </div>
    <div class="drawer-actions">
      <button id="copy-show" class="btn">Copy sb show</button>
      <button id="copy-rerun" class="btn">Copy sb rerun</button>
      ${{wandbBtnHtml}}
    </div>
    ${{wandbHtml}}
    <div class="section">
      <h3>Hashes (${{escapeHtml(node.strictness || "exec")}})</h3>
      <dl class="kv">
        <dt>semantic</dt><dd>${{escapeHtml(hashes.semantic || "-")}}</dd>
        <dt>exec</dt><dd>${{escapeHtml(hashes.exec || "-")}}</dd>
        <dt>full</dt><dd>${{escapeHtml(hashes.full || "-")}}</dd>
        <dt>created</dt><dd>${{escapeHtml(node.created_at || "-")}}</dd>
        <dt>run_dir</dt><dd>${{escapeHtml(node.run_dir || "-")}}</dd>
      </dl>
    </div>
    <div class="section">
      <h3>Inputs & artifacts</h3>
      <pre class="code">${{escapeHtml(JSON.stringify({{ input_refs: node.input_refs, artifacts: node.artifacts }}, null, 2))}}</pre>
    </div>
    <div class="section">
      <h3>Spec</h3>
      <pre class="code">${{escapeHtml(JSON.stringify(node.spec, null, 2))}}</pre>
    </div>
    <div class="section">
      <h3>Exec spec</h3>
      <pre class="code">${{escapeHtml(JSON.stringify(node.exec_spec, null, 2))}}</pre>
    </div>
    <div class="section">
      <h3>Jobs</h3>
      ${{jobsHtml}}
    </div>
    ${{sourceHtml}}
  `;
  document.getElementById("copy-show").onclick = () =>
    copyText(`uv run sb show ${{node.id}}`, "Copied sb show command");
  document.getElementById("copy-rerun").onclick = () =>
    copyText(`uv run sb rerun ${{node.id}}`, "Copied sb rerun command");
}}

// Pan & zoom
let dragging = false;
let dragStart = {{ x: 0, y: 0 }};
stage.addEventListener("pointerdown", (ev) => {{
  if (ev.target.closest(".node-group") || ev.target.closest(".zoom-controls")) return;
  dragging = true;
  stage.classList.add("dragging");
  dragStart = {{ x: ev.clientX - state.tx, y: ev.clientY - state.ty }};
}});
window.addEventListener("pointermove", (ev) => {{
  if (!dragging) return;
  state.tx = ev.clientX - dragStart.x;
  state.ty = ev.clientY - dragStart.y;
  applyTransform();
}});
window.addEventListener("pointerup", () => {{
  dragging = false;
  stage.classList.remove("dragging");
}});
stage.addEventListener("wheel", (ev) => {{
  ev.preventDefault();
  const rect = stage.getBoundingClientRect();
  const mx = ev.clientX - rect.left;
  const my = ev.clientY - rect.top;
  const factor = ev.deltaY < 0 ? 1.12 : 0.89;
  const nextScale = Math.min(2.4, Math.max(0.2, state.scale * factor));
  state.tx = mx - (mx - state.tx) * (nextScale / state.scale);
  state.ty = my - (my - state.ty) * (nextScale / state.scale);
  state.scale = nextScale;
  applyTransform();
}}, {{ passive: false }});

document.getElementById("zoom-in").onclick = () => {{ state.scale = Math.min(2.4, state.scale * 1.2); applyTransform(); }};
document.getElementById("zoom-out").onclick = () => {{ state.scale = Math.max(0.2, state.scale / 1.2); applyTransform(); }};
document.getElementById("zoom-fit").onclick = fitView;
document.getElementById("copy-mermaid").onclick = () => copyText(MERMAID_TEXT, "Copied Mermaid diagram");
document.getElementById("theme-toggle").onclick = () => {{
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(cur === "dark" ? "light" : "dark");
  renderGraph();
}};

initTheme();

document.getElementById("search").addEventListener("input", (ev) => {{
  state.query = ev.target.value;
  renderGraph();
}});
document.querySelectorAll("[data-status]").forEach((btn) => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("[data-status]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.statusFilter = btn.getAttribute("data-status") || "ALL";
    renderGraph();
  }});
}});

if (DAG.focus && byId.has(DAG.focus)) {{
  state.selectedId = DAG.focus;
}} else if (DAG.nodes.length) {{
  state.selectedId = DAG.nodes[0].id;
}}
renderGraph();
renderDrawer();
fitView();
window.addEventListener("resize", fitView);
</script>
</body>
</html>
"""
