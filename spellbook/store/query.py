"""Lineage queries: list, show, layered diff, and parent/input tree."""

from __future__ import annotations

from typing import Any

from spellbook.store.manifest import Store


def _flat_diff(
    a: dict[str, Any], b: dict[str, Any], prefix: str = ""
) -> dict[str, tuple[Any, Any]]:
    diffs: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(a) | set(b)):
        full_key = f"{prefix}.{key}" if prefix else key
        va = a.get(key)
        vb = b.get(key)
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.update(_flat_diff(va, vb, full_key))
        elif va != vb:
            diffs[full_key] = (va, vb)
    return diffs


def list_runs(store: Store) -> list[dict[str, Any]]:
    """Return compact summaries of all runs in ``store``."""
    rows: list[dict[str, Any]] = []
    for m in store.iter_manifests():
        hashes = m.get("hashes", {})
        rows.append(
            {
                "id": m.get("id", ""),
                "name": m.get("name", ""),
                "kind": m.get("kind", ""),
                "status": m.get("status", ""),
                "strictness": m.get("strictness", ""),
                "parent": m.get("parent"),
                "input_refs": m.get("input_refs", {}),
                "hashes": hashes,
                "created_at": m.get("created_at", ""),
                "run_dir": m.get("run_dir", ""),
            }
        )
    return rows


def show_run(store: Store, ref: str) -> dict[str, Any]:
    """Return the full manifest for ``ref`` (exact hash prefix or ``hash@selector``)."""
    hash_part = ref.split("@", 1)[0]
    manifest = store.find_manifest(hash_part)
    if "@" in ref:
        resolved = store.resolve_ref(ref)
        out = dict(manifest)
        out["resolved_ref"] = {"ref": resolved.ref, "path": str(resolved.path)}
        return out
    return manifest


def diff_runs(store: Store, ref_a: str, ref_b: str) -> dict[str, Any]:
    """Return a structured diff between two runs grouped by hash tier (semantic / exec / env)."""
    ma = store.find_manifest(ref_a.split("@", 1)[0])
    mb = store.find_manifest(ref_b.split("@", 1)[0])

    semantic_a = {
        "kind": ma.get("kind"),
        "parent": ma.get("parent"),
        "input_refs": ma.get("input_refs", {}),
        "spec": ma.get("spec", {}),
    }
    semantic_b = {
        "kind": mb.get("kind"),
        "parent": mb.get("parent"),
        "input_refs": mb.get("input_refs", {}),
        "spec": mb.get("spec", {}),
    }

    env_a = {
        "edf": ma.get("env", {}),
        "overlays": {
            ov["mount"]: {"tree_sha": ov["tree_sha"], "patches": ov.get("patch_sha256s", {})}
            for ov in ma.get("overlays", [])
        },
    }
    env_b = {
        "edf": mb.get("env", {}),
        "overlays": {
            ov["mount"]: {"tree_sha": ov["tree_sha"], "patches": ov.get("patch_sha256s", {})}
            for ov in mb.get("overlays", [])
        },
    }

    return {
        "a": {"id": ma["id"], "name": ma["name"], "hashes": ma.get("hashes", {})},
        "b": {"id": mb["id"], "name": mb["name"], "hashes": mb.get("hashes", {})},
        "semantic": {k: list(v) for k, v in _flat_diff(semantic_a, semantic_b).items()},
        "exec": {
            k: list(v)
            for k, v in _flat_diff(ma.get("exec_spec", {}), mb.get("exec_spec", {})).items()
        },
        "env": {k: list(v) for k, v in _flat_diff(env_a, env_b).items()},
    }


def format_diff(diff: dict[str, Any]) -> str:
    a, b = diff["a"], diff["b"]
    lines = [f"Diff: #{a['id']} ({a['name']}) -> #{b['id']} ({b['name']})"]
    any_change = False
    for section in ("semantic", "exec", "env"):
        entries = diff.get(section, {})
        if not entries:
            continue
        any_change = True
        lines.append(f"\n[{section}]")
        for key, (va, vb) in entries.items():
            lines.append(f"  {key}: {va!r} -> {vb!r}")
    if not any_change:
        lines.append("  (no differences)")
    return "\n".join(lines)


def _upstream_ids(manifest: dict[str, Any]) -> list[tuple[str, str]]:
    """Return list of ``(edge_label, upstream_run_id)`` edges for a manifest."""
    edges: list[tuple[str, str]] = []
    parent = manifest.get("parent")
    if parent:
        edges.append(("parent", str(parent).split("@", 1)[0]))
    for input_name, ref in sorted(manifest.get("input_refs", {}).items()):
        ref_str = str(ref)
        if "/" in ref_str:
            continue
        edges.append((f"in:{input_name}", ref_str.split("@", 1)[0]))
    return edges


def lineage_tree(store: Store, ref: str | None = None) -> dict[str, Any]:
    """Build the parent/input lineage graph (whole store, or focused around ``ref``)."""
    manifests = store.iter_manifests()
    by_id: dict[str, dict[str, Any]] = {str(m["id"]): m for m in manifests}

    children_of: dict[str, list[tuple[str, str]]] = {rid: [] for rid in by_id}
    parents_of: dict[str, list[tuple[str, str]]] = {rid: [] for rid in by_id}

    for rid, m in by_id.items():
        for label, up_id in _upstream_ids(m):
            if up_id in by_id:
                children_of[up_id].append((label, rid))
                parents_of[rid].append((label, up_id))

    if ref is not None:
        focus = store.find_manifest(ref.split("@", 1)[0])
        focus_id = str(focus["id"])
        # Walk up to roots connected to focus, then include descendants from focus.
        connected: set[str] = {focus_id}
        stack = [focus_id]
        while stack:
            cur = stack.pop()
            for _, up_id in parents_of.get(cur, []):
                if up_id not in connected:
                    connected.add(up_id)
                    stack.append(up_id)
        stack = [focus_id]
        while stack:
            cur = stack.pop()
            for _, child_id in children_of.get(cur, []):
                if child_id not in connected:
                    connected.add(child_id)
                    stack.append(child_id)
    else:
        focus_id = None
        connected = set(by_id)

    roots = [
        rid
        for rid in by_id
        if rid in connected and not any(up_id in connected for _, up_id in parents_of.get(rid, []))
    ]
    if not roots and focus_id:
        roots = [focus_id]

    def build_node(rid: str, edge: str | None, seen: set[str]) -> dict[str, Any]:
        m = by_id[rid]
        node: dict[str, Any] = {
            "id": rid,
            "name": m.get("name", ""),
            "kind": m.get("kind", ""),
            "status": m.get("status", ""),
            "edge": edge,
            "focus": rid == focus_id,
            "children": [],
        }
        next_seen = seen | {rid}
        for label, child_id in children_of.get(rid, []):
            if child_id in connected and child_id not in next_seen:
                node["children"].append(build_node(child_id, label, next_seen))
        return node

    return {
        "focus": focus_id,
        "roots": [build_node(r, None, set()) for r in roots],
    }


def format_tree(tree: dict[str, Any]) -> str:
    roots = tree.get("roots", [])
    if not roots:
        return "(no runs in store)"
    lines: list[str] = []

    def _render(node: dict[str, Any], prefix: str, is_last: bool, is_root: bool) -> None:
        edge = f"[{node['edge']}] " if node.get("edge") else ""
        marker = " *" if node.get("focus") else ""
        label = f"{edge}#{node['id']} {node['name']} ({node['kind']}, {node['status']}){marker}"
        if is_root:
            lines.append(label)
            child_prefix = ""
        else:
            branch = "└── " if is_last else "├── "
            lines.append(prefix + branch + label)
            child_prefix = prefix + ("    " if is_last else "│   ")
        children = node.get("children", [])
        for idx, child in enumerate(children):
            _render(child, child_prefix, idx == len(children) - 1, False)

    for idx, root in enumerate(roots):
        if idx > 0:
            lines.append("")
        _render(root, "", True, True)
    return "\n".join(lines)
