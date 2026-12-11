"""Versioned on-disk IR schema helpers, Spellbook provenance, and dataclass serialization."""

from __future__ import annotations

import dataclasses
import datetime
import functools
import hashlib
import importlib.metadata
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

MANIFEST_SCHEMA_VERSION = 1
JOB_SCHEMA_VERSION = 1
WATCHER_SCHEMA_VERSION = 1


class SchemaVersionError(ValueError):
    """Raised when a persisted IR file has an unsupported or newer ``schema_version``."""


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write formatted JSON to ``path`` using a PID/TID-unique temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def now_iso() -> str:
    """Return the current local timestamp formatted as ISO-8601 seconds."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path`` using stdlib ``hashlib.file_digest``."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    return value


def dc_to_dict(obj: Any, *, kind: str | None = None, **overrides: Any) -> dict[str, Any]:
    """Serialize a dataclass into plain JSON-ready dicts, preserving nested ``to_dict()``."""
    out: dict[str, Any] = {}
    if kind is not None:
        out["kind"] = kind
    for field in dataclasses.fields(obj):
        if not field.init or field.name in overrides:
            continue
        val = getattr(obj, field.name)
        if dataclasses.is_dataclass(val) and not isinstance(val, type):
            out[field.name] = val.to_dict() if hasattr(val, "to_dict") else dc_to_dict(val)
        else:
            out[field.name] = _json_value(val)
    out.update(overrides)
    return out


def dc_from_dict(cls: type[T], data: dict[str, Any], **overrides: Any) -> T:
    """Reconstruct a dataclass from a dict, ignoring unknown keys for forward compatibility."""
    dc_cls: Any = cls
    field_names = {f.name for f in dataclasses.fields(dc_cls) if f.init}
    kwargs = {k: v for k, v in data.items() if k in field_names}
    kwargs.update(overrides)
    return dc_cls(**kwargs)


def git_output(repo_dir: Path, args: list[str]) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


@functools.lru_cache(maxsize=1)
def spellbook_provenance() -> dict[str, Any]:
    """Return cached Spellbook package version and git provenance (when in a checkout)."""
    try:
        pkg_version = importlib.metadata.version("spellbook")
    except importlib.metadata.PackageNotFoundError:
        pkg_version = "0.0.0"

    repo_root = Path(__file__).resolve().parent.parent
    git_sha = git_output(repo_root, ["rev-parse", "HEAD"])
    info: dict[str, Any] = {"spellbook_version": pkg_version}
    if git_sha:
        info["spellbook_git_sha"] = git_sha
        dirty_out = git_output(repo_root, ["status", "--porcelain"])
        if dirty_out is not None:
            info["spellbook_dirty"] = bool(dirty_out)
    return info


def stamp_schema(payload: dict[str, Any], *, version: int) -> dict[str, Any]:
    """Return a copy of ``payload`` stamped with ``schema_version`` and provenance."""
    out = dict(payload)
    out["schema_version"] = version
    prov = spellbook_provenance()
    out["spellbook_version"] = prov["spellbook_version"]
    if "spellbook_git_sha" in prov:
        out["spellbook_git_sha"] = prov["spellbook_git_sha"]
    if "spellbook_dirty" in prov:
        out["spellbook_dirty"] = prov["spellbook_dirty"]
    return out


def check_schema_version(
    data: dict[str, Any], *, kind: str, current_version: int
) -> dict[str, Any]:
    """Validate ``schema_version`` (rejecting files newer than this Spellbook install)."""
    raw_version = data.get("schema_version", 0)
    if not isinstance(raw_version, int) or isinstance(raw_version, bool) or raw_version < 0:
        raise SchemaVersionError(
            f"Invalid {kind} schema_version={raw_version!r}; expected a non-negative integer."
        )
    if raw_version > current_version:
        raise SchemaVersionError(
            f"{kind} schema_version={raw_version} is newer than this Spellbook install "
            f"(supports up to v{current_version}); upgrade spellbook to read this file."
        )
    out = dict(data)
    out["schema_version"] = current_version
    return out
