"""Versioned on-disk IR schemas, Spellbook provenance, and read-side migrators.

Persisted files written by Spellbook (``manifest.json``, ``job.json``, and
watcher ``state.json``) stamp ``schema_version`` plus Spellbook version/git
provenance. Readers run pure dict migrators (``0 -> 1 -> ...``) so historical
runs stay readable, diffable, and replayable across refactors, while refusing
files written by a newer schema version with a clear upgrade error.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import functools
import hashlib
import importlib.metadata
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

MANIFEST_SCHEMA_VERSION = 1
JOB_SCHEMA_VERSION = 1
WATCHER_SCHEMA_VERSION = 1

# Legacy Python class paths for built-in hooks -> stable logical kinds.
LEGACY_HOOK_SYMBOLS: dict[str, str] = {
    "spellbook.runner.hooks:ManifestTracker": "manifest_tracker",
    "spellbook.runner.hooks:AutoRequeue": "auto_requeue",
    "spellbook.runner.hooks:Vetnode": "vetnode",
}


class SchemaVersionError(ValueError):
    """Raised when a persisted IR file has an unsupported or newer ``schema_version``."""


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write formatted JSON to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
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
    if res.returncode != 0:
        return None
    return res.stdout.strip()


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


MigratorFn = Callable[[dict[str, Any]], dict[str, Any]]


def _run_migrations(
    data: dict[str, Any],
    *,
    kind: str,
    current_version: int,
    migrators: dict[int, MigratorFn],
) -> dict[str, Any]:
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
    migrated = copy.deepcopy(data)
    version = raw_version
    while version < current_version:
        step = migrators.get(version)
        if step is None:
            raise SchemaVersionError(
                f"Missing {kind} schema migrator for v{version} -> v{version + 1}."
            )
        migrated = step(migrated)
        version += 1
        migrated["schema_version"] = version
    return migrated


def _migrate_manifest_v0_to_v1(data: dict[str, Any]) -> dict[str, Any]:
    data.setdefault("status", "PREPARED")
    data.setdefault("hashes", {})
    data.setdefault("input_refs", {})
    data.setdefault("inputs", {})
    data.setdefault("overlays", [])
    data.setdefault("artifacts", {})
    data.setdefault("jobs", [])
    return data


def _migrate_job_v0_to_v1(data: dict[str, Any]) -> dict[str, Any]:
    data.setdefault("resources", {})
    data.setdefault("env", {})
    data.setdefault("inputs", {})
    hooks = data.get("hooks")
    if isinstance(hooks, list):
        upgraded_hooks: list[dict[str, Any]] = []
        for entry in hooks:
            if isinstance(entry, dict) and "kind" not in entry:
                sym = entry.get("symbol")
                if isinstance(sym, str) and sym in LEGACY_HOOK_SYMBOLS:
                    entry = {
                        "kind": LEGACY_HOOK_SYMBOLS[sym],
                        "params": dict(entry.get("params", {})),
                    }
            upgraded_hooks.append(entry)
        data["hooks"] = upgraded_hooks
    return data


def _migrate_watcher_v0_to_v1(data: dict[str, Any]) -> dict[str, Any]:
    data.setdefault("singleton", False)
    data.setdefault("stop_on_done", False)
    return data


_MANIFEST_MIGRATORS: dict[int, MigratorFn] = {0: _migrate_manifest_v0_to_v1}
_JOB_MIGRATORS: dict[int, MigratorFn] = {0: _migrate_job_v0_to_v1}
_WATCHER_MIGRATORS: dict[int, MigratorFn] = {0: _migrate_watcher_v0_to_v1}


def migrate_manifest(data: dict[str, Any]) -> dict[str, Any]:
    """Migrate a ``manifest.json`` dict to ``MANIFEST_SCHEMA_VERSION`` (preserving unknown keys)."""
    return _run_migrations(
        data,
        kind="manifest.json",
        current_version=MANIFEST_SCHEMA_VERSION,
        migrators=_MANIFEST_MIGRATORS,
    )


def migrate_job(data: dict[str, Any]) -> dict[str, Any]:
    """Migrate a ``job.json`` dict to ``JOB_SCHEMA_VERSION`` (preserving unknown keys)."""
    return _run_migrations(
        data,
        kind="job.json",
        current_version=JOB_SCHEMA_VERSION,
        migrators=_JOB_MIGRATORS,
    )


def migrate_watcher_state(data: dict[str, Any]) -> dict[str, Any]:
    """Migrate a watcher ``state.json`` dict to ``WATCHER_SCHEMA_VERSION``."""
    return _run_migrations(
        data,
        kind="watcher state.json",
        current_version=WATCHER_SCHEMA_VERSION,
        migrators=_WATCHER_MIGRATORS,
    )
