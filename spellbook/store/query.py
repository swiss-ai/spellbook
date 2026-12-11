"""Lineage queries: list, show, and layered semantic/exec/env diff."""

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
