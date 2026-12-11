"""3-level deterministic hashing (semantic / exec / full) with configurable strictness."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from spellbook.runner.edf import resolve_edf_input
from spellbook.runner.overlays import MaterializedOverlay
from spellbook.runner.step import Step, encode_symbol
from spellbook.schema import sha256_file

Strictness = Literal["semantic", "exec", "full"]

# Env vars that reflect runtime/cache/logging plumbing rather than numerical execution.
_NON_EXEC_ENV_PREFIXES = (
    "WANDB_",
    "HF_TOKEN",
    "XDG_CACHE_",
    "PIP_CACHE_",
    "UV_CACHE_",
    "TORCH_HOME",
    "HF_HOME",
    "HF_HUB_CACHE",
    "VLLM_CACHE_ROOT",
    "SB_",
)


def canonicalize(value: Any) -> Any:
    """Convert nested Python configs into deterministic JSON-serializable structures."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return canonicalize(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {
            str(k): canonicalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [canonicalize(v) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [canonicalize(v) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    return str(value)


def canonical_json(value: Any) -> str:
    return json.dumps(canonicalize(value), sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class HashSet:
    """All three hash tiers computed for every tracked run."""

    semantic: str
    exec: str
    full: str
    semantic_full: str
    exec_full: str
    full_full: str

    def for_strictness(self, strictness: Strictness) -> str:
        if strictness == "semantic":
            return self.semantic
        if strictness == "exec":
            return self.exec
        if strictness == "full":
            return self.full
        raise ValueError(f"Unknown strictness level: {strictness!r}")

    def to_dict(self) -> dict[str, str]:
        return {
            "semantic": self.semantic,
            "exec": self.exec,
            "full": self.full,
        }


def fingerprint_edf(env: str | Path | None) -> dict[str, Any]:
    """Compute a deterministic fingerprint of the base EDF file or raw container image."""
    if env is None:
        return {"kind": "host"}
    edf_path, raw_image = resolve_edf_input(env)
    if edf_path is not None:
        return {
            "kind": "edf",
            "path": str(edf_path),
            "sha256": sha256_file(edf_path),
        }
    return {"kind": "image", "image": raw_image}


def _step_topology(step: Step) -> dict[str, Any]:
    return {
        "name": step.name,
        "host": step.host,
        "nodes": step.nodes,
        "gpus_per_node": step.gpus_per_node,
        "ranks_per_node": step.ranks_per_node,
        "cpus_per_task": step.cpus_per_task,
        "share_node": step.share_node,
        "cwd": step.cwd,
        "srun_args": list(step.srun_args),
        "env": _filter_exec_env(step.env),
        "wait_for": step.wait_for,
        "ready": step.ready.to_dict() if step.ready is not None else None,
        "rank_shim": step.rank_shim.to_dict() if step.rank_shim is not None else None,
    }


def _step_payload_fingerprint(step: Step) -> dict[str, Any]:
    if step.command is not None:
        return {"kind": "command", "command": list(step.command)}
    if step.bash is not None:
        return {"kind": "bash", "sha256": sha256_text(step.bash)}
    if step.python is not None:
        return {"kind": "python", "sha256": sha256_text(step.python)}
    if step.script is not None:
        p = Path(str(step.script))
        return {
            "kind": "script",
            "path": str(p),
            "sha256": sha256_file(p) if p.is_file() else None,
        }
    if step.fn is not None:
        ref = encode_symbol(step.fn)
        file_hash: str | None = None
        target = ref.rsplit(":", 1)[0]
        if (target.endswith(".py") or "/" in target) and Path(target).is_file():
            file_hash = sha256_file(Path(target))
        return {"kind": "fn", "symbol": ref, "file_sha256": file_hash}
    return {"kind": "unknown"}


def _filter_exec_env(env: dict[str, str]) -> dict[str, str]:
    return {
        k: v
        for k, v in sorted(env.items())
        if not any(k.startswith(prefix) for prefix in _NON_EXEC_ENV_PREFIXES)
    }


def compute_hashes(
    *,
    kind: str,
    spec: dict[str, Any],
    exec_spec: dict[str, Any],
    parent_ref: str | None,
    input_refs: dict[str, str],
    steps: list[Step],
    env: dict[str, str],
    edf_fingerprint: dict[str, Any],
    overlays: list[MaterializedOverlay],
    resource_topology: dict[str, Any] | None = None,
    short_len: int = 8,
) -> HashSet:
    """Compute layered ``semantic``, ``exec``, and ``full`` hashes for a run."""
    payload_fingerprints = {s.name: _step_payload_fingerprint(s) for s in steps}
    semantic_payload: dict[str, Any] = {
        "v": 1,
        "kind": kind,
        "spec": spec,
        "parent": parent_ref,
        "inputs": input_refs,
    }
    # For raw custom Runs with no declared spec dict, step payloads define experiment semantics.
    if not spec:
        semantic_payload["payloads"] = payload_fingerprints
    semantic_full = sha256_text(canonical_json(semantic_payload))

    exec_payload = {
        "semantic": semantic_full,
        "exec_spec": exec_spec,
        "resources": resource_topology or {},
        "env": _filter_exec_env(env),
        "steps": [_step_topology(s) for s in steps],
    }
    exec_full = sha256_text(canonical_json(exec_payload))

    full_payload = {
        "exec": exec_full,
        "edf": edf_fingerprint,
        "overlays": [
            {
                "mount": ov.mount,
                "tree_sha": ov.tree_sha,
                "patch_sha256s": ov.patch_sha256s,
            }
            for ov in sorted(overlays, key=lambda o: o.mount)
        ],
        "payloads": payload_fingerprints,
    }
    full_full = sha256_text(canonical_json(full_payload))

    return HashSet(
        semantic=semantic_full[:short_len],
        exec=exec_full[:short_len],
        full=full_full[:short_len],
        semantic_full=semantic_full,
        exec_full=exec_full,
        full_full=full_full,
    )
