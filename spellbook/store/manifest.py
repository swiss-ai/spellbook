"""Filesystem-first experiment store, hash-ref resolution, and tracked ``Run``."""

from __future__ import annotations

import configparser
import dataclasses
import json
import os
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from spellbook.runner.hooks import Hook, ManifestTracker
from spellbook.runner.overlays import MaterializedOverlay, SourceOverlay
from spellbook.runner.shims import RankShim
from spellbook.runner.slurm import Job, Resources
from spellbook.runner.step import Step
from spellbook.schema import (
    JOB_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    SchemaVersionError,
    atomic_write_json,
    check_schema_version,
    git_output,
    now_iso,
    sha256_file,
    stamp_schema,
)
from spellbook.store.cache import CacheState, find_cached_state
from spellbook.store.hashing import (
    HashSet,
    Strictness,
    canonicalize,
    compute_hashes,
    fingerprint_edf,
)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-")
    return slug or "run"


def snapshot_source_file(source_file: Path, dest_dir: Path) -> dict[str, Any]:
    """Copy an originating experiment script into ``dest_dir`` and record provenance."""
    resolved = source_file.expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = dest_dir / resolved.name
    shutil.copy2(resolved, snapshot_path)
    digest = sha256_file(resolved)

    meta: dict[str, Any] = {
        "original_path": str(resolved),
        "snapshot_path": str(snapshot_path),
        "sha256": digest,
    }
    repo_root = git_output(resolved.parent, ["rev-parse", "--show-toplevel"])
    if repo_root:
        meta["git_repo"] = repo_root
        try:
            meta["git_relpath"] = str(resolved.relative_to(Path(repo_root).resolve()))
        except ValueError:
            pass
        commit = git_output(resolved.parent, ["rev-parse", "HEAD"])
        if commit:
            meta["git_commit"] = commit
        branch = git_output(resolved.parent, ["rev-parse", "--abbrev-ref", "HEAD"])
        if branch:
            meta["git_branch"] = branch
        remote = git_output(resolved.parent, ["remote", "get-url", "origin"])
        if remote:
            meta["git_remote"] = remote
        dirty = git_output(resolved.parent, ["status", "--porcelain"])
        if dirty is not None:
            meta["git_dirty"] = bool(dirty)
    return meta


def default_store_root() -> Path:
    """Return the default store root (``$SPELLBOOK_STORE`` or ``$SCRATCH/spellbook``; never ``$HOME``)."""
    if os.environ.get("SPELLBOOK_STORE"):
        return Path(os.environ["SPELLBOOK_STORE"]).expanduser().resolve()
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return (Path(scratch) / "spellbook").resolve()
    user = os.environ.get("USER", "user")
    return Path(f"/tmp/sb-store-{user}").resolve()


@dataclasses.dataclass(frozen=True)
class ResolvedRef:
    """Resolved upstream experiment reference (e.g. ``b904d2@5000`` or ``b904d2@hf``)."""

    ref: str
    run_id: str
    selector: str | None
    path: Path
    manifest: dict[str, Any]

    @property
    def latest_slurm_job_id(self) -> str | None:
        jobs = self.manifest.get("jobs", [])
        for entry in reversed(jobs):
            jid = entry.get("slurm_id")
            if jid and str(jid).isdigit():
                return str(jid)
        return None


def _resolve_checkpoint_step(checkpoints_dir: Path, selector: str) -> Path:
    if selector == "latest":
        latest_txt = checkpoints_dir / "latest_checkpointed_iteration.txt"
        if latest_txt.is_file():
            raw = latest_txt.read_text().strip()
            if raw.isdigit():
                return checkpoints_dir / f"iter_{int(raw):07d}"
            return checkpoints_dir / raw
        candidates = sorted(
            [p for p in checkpoints_dir.iterdir() if p.is_dir()] if checkpoints_dir.is_dir() else []
        )
        if candidates:
            return candidates[-1]
        return checkpoints_dir

    if selector.isdigit():
        step_num = int(selector)
        for candidate_name in (f"iter_{step_num:07d}", f"step_{step_num}", str(step_num)):
            cand = checkpoints_dir / candidate_name
            if cand.exists():
                return cand
        return checkpoints_dir / f"iter_{step_num:07d}"

    return checkpoints_dir / selector


class Store:
    """Append/atomic-write filesystem store on ``$SCRATCH/spellbook/`` (no DB daemon)."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root).expanduser().resolve() if root is not None else default_store_root()
        self.runs_dir = self.root / "runs"
        self.sources_dir = self.root / "sources"

    def ensure_dirs(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.sources_dir.mkdir(parents=True, exist_ok=True)

    def run_dir_for(self, run_id: str, name: str) -> Path:
        return self.runs_dir / f"{run_id}-{_slugify(name)}"

    def read_manifest(self, path: Path) -> dict[str, Any]:
        """Read and validate a single ``manifest.json`` file."""
        raw = json.loads(path.read_text())
        data = check_schema_version(
            raw, kind="manifest.json", current_version=MANIFEST_SCHEMA_VERSION
        )
        data.setdefault("status", "PREPARED")
        data.setdefault("hashes", {})
        data.setdefault("input_refs", {})
        data.setdefault("inputs", {})
        data.setdefault("overlays", [])
        data.setdefault("artifacts", {})
        data.setdefault("jobs", [])
        data.setdefault("run_dir", str(path.parent.resolve()))
        return data

    def iter_manifests(self) -> list[dict[str, Any]]:
        """Scan ``runs/*/manifest.json`` sorted by ``created_at`` (rebuilds truth from disk)."""
        if not self.runs_dir.is_dir():
            return []
        manifests: list[dict[str, Any]] = []
        for entry in sorted(self.runs_dir.iterdir()):
            mpath = entry / "manifest.json"
            if not mpath.is_file():
                continue
            try:
                manifests.append(self.read_manifest(mpath))
            except json.JSONDecodeError:
                continue
            except SchemaVersionError as exc:
                print(f"[spellbook] skipping {mpath}: {exc}", file=sys.stderr)
                continue
        manifests.sort(key=lambda m: str(m.get("created_at", "")))
        return manifests

    def write_manifest(self, run_dir: Path, manifest: dict[str, Any]) -> Path:
        self.ensure_dirs()
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "manifest.json"
        stamped = stamp_schema(manifest, version=MANIFEST_SCHEMA_VERSION)
        atomic_write_json(path, stamped)
        return path

    def find_manifest(self, prefix: str) -> dict[str, Any]:
        """Find a single manifest matching ``prefix`` (priority: exact id -> id prefix -> hash prefix)."""
        needle = prefix.lstrip("#").strip()
        if not needle:
            raise KeyError("Empty run hash reference.")
        manifests = self.iter_manifests()

        exact = [m for m in manifests if str(m.get("id", "")) == needle]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            ids = ", ".join(f"{m['id']} ({m['name']})" for m in exact)
            raise ValueError(f"Ambiguous run id {prefix!r}; matches: {ids}")

        id_prefix = [m for m in manifests if str(m.get("id", "")).startswith(needle)]
        if len(id_prefix) == 1:
            return id_prefix[0]
        if len(id_prefix) > 1:
            ids = ", ".join(f"{m['id']} ({m['name']})" for m in id_prefix)
            raise ValueError(f"Ambiguous hash prefix {prefix!r}; matches: {ids}")

        matches = [
            m
            for m in manifests
            if any(
                str(m.get("hashes", {}).get(tier, "")).startswith(needle)
                for tier in ("semantic", "exec", "full")
            )
        ]
        if not matches:
            raise KeyError(f"No run matching hash prefix {prefix!r} in store {self.root}")
        if len(matches) > 1:
            ids = ", ".join(f"{m['id']} ({m['name']})" for m in matches)
            raise ValueError(f"Ambiguous hash prefix {prefix!r}; matches: {ids}")
        return matches[0]

    def resolve_ref(self, ref: str) -> ResolvedRef:
        """Resolve ``<hash>`` or ``<hash>@<step_or_artifact>`` to a concrete path."""
        if "@" in ref:
            hash_part, selector = ref.split("@", 1)
        else:
            hash_part, selector = ref, None

        manifest = self.find_manifest(hash_part)
        run_id = str(manifest["id"])
        run_dir = Path(manifest["run_dir"])
        artifacts: dict[str, str] = dict(manifest.get("artifacts", {}))
        outputs_dir = Path(artifacts.get("outputs", run_dir / "outputs"))
        checkpoints_dir = Path(artifacts.get("checkpoints", outputs_dir / "checkpoints"))

        if selector is None:
            for preferred in ("hf", "model", "checkpoints", "outputs"):
                if preferred in artifacts:
                    resolved_path = Path(artifacts[preferred])
                    break
            else:
                resolved_path = outputs_dir
        elif selector in artifacts:
            resolved_path = Path(artifacts[selector])
        else:
            resolved_path = _resolve_checkpoint_step(checkpoints_dir, selector)

        canonical_ref = f"{run_id}@{selector}" if selector else run_id
        return ResolvedRef(
            ref=canonical_ref,
            run_id=run_id,
            selector=selector,
            path=resolved_path,
            manifest=manifest,
        )

    def try_resolve_ref(self, value: str) -> ResolvedRef | None:
        """Attempt to resolve ``value`` as a store hash ref; return None if it's a plain path."""
        if "/" in value or Path(value).expanduser().exists():
            return None
        try:
            return self.resolve_ref(value)
        except KeyError:
            return None


def _read_wandb_settings() -> dict[str, str]:
    """Read default W&B settings (entity, base_url) from ``~/.config/wandb/settings``."""
    cfg_dir = os.environ.get("WANDB_CONFIG_DIR")
    settings_path = (
        Path(cfg_dir).expanduser() / "settings"
        if cfg_dir
        else Path.home() / ".config" / "wandb" / "settings"
    )
    if not settings_path.is_file():
        return {}
    parser = configparser.ConfigParser()
    try:
        parser.read(settings_path)
    except configparser.Error:
        return {}
    if not parser.has_section("default"):
        return {}
    return {k: v.strip() for k, v in parser.items("default") if v.strip()}


def _resolve_wandb(
    *,
    name: str,
    run_id: str,
    job_env: dict[str, str],
    wandb_project: str | None,
    wandb_entity: str | None,
    wandb_id: str | None,
    wandb_resume: str | None,
) -> dict[str, str]:
    """Populate W&B env vars on ``job_env`` and return ``manifest['wandb']`` metadata."""
    if not any(
        (
            wandb_project,
            wandb_entity,
            wandb_id,
            wandb_resume,
            job_env.get("WANDB_PROJECT"),
            job_env.get("WANDB_ENTITY"),
            job_env.get("WANDB_RUN_ID"),
        )
    ):
        return {}

    settings = _read_wandb_settings()
    project = wandb_project or job_env.get("WANDB_PROJECT")
    entity = (
        wandb_entity
        or job_env.get("WANDB_ENTITY")
        or os.environ.get("WANDB_ENTITY")
        or settings.get("entity")
    )
    base_url = (
        job_env.get("WANDB_BASE_URL")
        or os.environ.get("WANDB_BASE_URL")
        or settings.get("base_url")
        or "https://wandb.ai"
    ).rstrip("/")

    meta: dict[str, str] = {}
    if project:
        job_env["WANDB_PROJECT"] = project
        meta["project"] = project
    if entity:
        job_env["WANDB_ENTITY"] = entity
        meta["entity"] = entity
    if base_url != "https://wandb.ai":
        job_env.setdefault("WANDB_BASE_URL", base_url)

    resolved_id: str | None = None
    if wandb_id == "auto" or (wandb_id is None and wandb_resume == "allow"):
        resolved_id = f"sb-{run_id}"
        resolved_resume = wandb_resume or "allow"
        job_env["WANDB_RUN_ID"] = resolved_id
        job_env["WANDB_RESUME"] = resolved_resume
        job_env.setdefault("WANDB_NAME", f"{name}-{run_id}")
        meta["run_id"] = resolved_id
        meta["resume"] = resolved_resume
    elif wandb_id:
        resolved_id = wandb_id
        resolved_resume = wandb_resume or "must"
        job_env["WANDB_RUN_ID"] = wandb_id
        job_env["WANDB_RESUME"] = resolved_resume
        meta["run_id"] = wandb_id
        meta["resume"] = resolved_resume
    else:
        if job_env.get("WANDB_RUN_ID"):
            resolved_id = job_env["WANDB_RUN_ID"]
            meta["run_id"] = resolved_id
        if wandb_resume:
            job_env["WANDB_RESUME"] = wandb_resume
            meta["resume"] = wandb_resume

    if job_env.get("WANDB_NAME"):
        meta["name"] = job_env["WANDB_NAME"]
    if entity and project and resolved_id:
        meta["url"] = f"{base_url}/{entity}/{project}/runs/{resolved_id}"
    elif entity and project:
        meta["url"] = f"{base_url}/{entity}/{project}"
    return meta


@dataclasses.dataclass(frozen=True)
class PreparedRun:
    """Materialized, hashed, and rendered Run ready for inspection or submission."""

    run: Run
    run_id: str
    hashes: HashSet
    run_dir: Path
    manifest_path: Path
    launch_path: Path
    job: Job
    manifest: dict[str, Any]
    overlays: list[MaterializedOverlay]


@dataclasses.dataclass
class Run:
    """Tracked, hash-connected experiment definition (Layer 2 over Layer 1 ``Job``/``Step``)."""

    name: str
    kind: str = "custom"
    spec: dict[str, Any] = dataclasses.field(default_factory=dict)
    exec_spec: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Single-step shorthand OR explicit multi-step list:
    steps: list[Step] | None = None
    command: list[str] | tuple[str, ...] | None = None
    bash: str | None = None
    python: str | None = None
    script: str | Path | None = None
    fn: Callable[[Any], Any] | str | None = None
    host: bool = False
    rank_shim: RankShim | None = None
    # Resources, env, hooks, overlays, lineage:
    resources: Resources = dataclasses.field(default_factory=Resources)
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    hooks: list[Hook] = dataclasses.field(default_factory=list)
    overlays: list[SourceOverlay] = dataclasses.field(default_factory=list)
    parent: str | Run | None = None
    inputs: dict[str, str | Run] = dataclasses.field(default_factory=dict)
    strictness: Strictness = "exec"
    track_status: bool = True
    mount_inputs_ro: bool = False
    artifacts: dict[str, str] = dataclasses.field(default_factory=dict)
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_id: str | None = None
    wandb_resume: str | None = None
    source_file: str | Path | None = None
    cache_paths: list[str] = dataclasses.field(default_factory=list)
    cache_target_step: int | None = None

    def __post_init__(self) -> None:
        shorthand_present = any(
            x is not None for x in (self.command, self.bash, self.python, self.script, self.fn)
        )
        if self.steps is not None and shorthand_present:
            raise ValueError(
                f"Run {self.name!r}: pass either steps=[...] OR single-step shorthand "
                "(command/bash/python/script/fn), not both."
            )
        if self.steps is None:
            if not shorthand_present:
                raise ValueError(
                    f"Run {self.name!r}: provide steps=[...] or one of command/bash/python/script/fn."
                )
            self.steps = [
                Step(
                    name="main",
                    command=self.command,
                    bash=self.bash,
                    python=self.python,
                    script=self.script,
                    fn=self.fn,
                    host=self.host,
                    rank_shim=self.rank_shim,
                )
            ]
            self.command = None
            self.bash = None
            self.python = None
            self.script = None
            self.fn = None
        self.env = {str(k): str(v) for k, v in self.env.items()}

    def vary(self, name: str, **overrides: Any) -> Run:
        """Create a child Run linked to ``self`` as ``parent``, merging dict fields cleanly."""
        new_spec = dict(self.spec)
        if "spec" in overrides:
            new_spec.update(overrides.pop("spec"))

        new_exec = dict(self.exec_spec)
        if "exec_spec" in overrides:
            new_exec.update(overrides.pop("exec_spec"))

        new_env = dict(self.env)
        if "env" in overrides:
            new_env.update(overrides.pop("env"))

        new_inputs = dict(self.inputs)
        if "inputs" in overrides:
            new_inputs.update(overrides.pop("inputs"))

        shorthand_keys = {"command", "bash", "python", "script", "fn"}
        replacing_payload = bool(shorthand_keys & set(overrides))
        steps_val = None if replacing_payload else overrides.pop("steps", list(self.steps or []))
        inherited_host = self.steps[0].host if (replacing_payload and self.steps) else self.host
        inherited_shim = (
            self.steps[0].rank_shim if (replacing_payload and self.steps) else self.rank_shim
        )
        # Never inherit an explicit parent W&B run ID (keep "auto" so child derives its own ID).
        default_wandb_id = "auto" if self.wandb_id == "auto" else None

        kwargs: dict[str, Any] = {
            "name": name,
            "kind": overrides.pop("kind", self.kind),
            "spec": new_spec,
            "exec_spec": new_exec,
            "steps": steps_val,
            "host": overrides.pop("host", inherited_host),
            "rank_shim": overrides.pop("rank_shim", inherited_shim),
            "resources": overrides.pop("resources", dataclasses.replace(self.resources)),
            "env": new_env,
            "hooks": overrides.pop("hooks", list(self.hooks)),
            "overlays": overrides.pop("overlays", list(self.overlays)),
            "parent": self,
            "inputs": new_inputs,
            "strictness": overrides.pop("strictness", self.strictness),
            "track_status": overrides.pop("track_status", self.track_status),
            "mount_inputs_ro": overrides.pop("mount_inputs_ro", self.mount_inputs_ro),
            "artifacts": overrides.pop("artifacts", dict(self.artifacts)),
            "wandb_project": overrides.pop("wandb_project", self.wandb_project),
            "wandb_entity": overrides.pop("wandb_entity", self.wandb_entity),
            "wandb_id": overrides.pop("wandb_id", default_wandb_id),
            "wandb_resume": overrides.pop("wandb_resume", self.wandb_resume),
            "source_file": overrides.pop("source_file", self.source_file),
            "cache_paths": overrides.pop("cache_paths", list(self.cache_paths)),
            "cache_target_step": overrides.pop("cache_target_step", self.cache_target_step),
        }
        kwargs.update(overrides)
        return Run(**kwargs)

    def _resolve_parent_id(self, store: Store, *, prepare_upstreams: bool = True) -> str | None:
        if self.parent is None:
            return None
        if isinstance(self.parent, Run):
            if prepare_upstreams:
                return self.parent.prepare(store).run_id
            return self.parent._resolve_identity(store, prepare_upstreams=False)[-1]
        resolved = store.try_resolve_ref(self.parent)
        return resolved.run_id if resolved is not None else self.parent.lstrip("#")

    def _resolve_identity(
        self, active_store: Store, *, prepare_upstreams: bool = True
    ) -> tuple[
        list[MaterializedOverlay],
        str | None,
        dict[str, str],
        dict[str, str],
        list[str],
        dict[str, Any],
        HashSet,
        str,
    ]:
        """Materialize overlays, resolve inputs/parent, and compute 3-level hashes without writing run_dir."""
        active_store.ensure_dirs()
        assert self.steps is not None

        materialized_overlays = [ov.materialize(active_store.sources_dir) for ov in self.overlays]
        parent_id = self._resolve_parent_id(active_store, prepare_upstreams=prepare_upstreams)
        input_refs: dict[str, str] = {}
        input_paths: dict[str, str] = {}
        extra_mounts = list(self.resources.extra_mounts)

        for key, raw_val in sorted(self.inputs.items()):
            if isinstance(raw_val, Run):
                if prepare_upstreams:
                    upstream = raw_val.prepare(active_store)
                    up_id = upstream.run_id
                    resolved_path = str(active_store.resolve_ref(up_id).path)
                else:
                    up_id = raw_val._resolve_identity(active_store, prepare_upstreams=False)[-1]
                    existing = active_store.try_resolve_ref(up_id)
                    resolved_path = (
                        str(existing.path)
                        if existing is not None
                        else str(
                            active_store.run_dir_for(up_id, raw_val.name)
                            / "outputs"
                            / "checkpoints"
                        )
                    )
                input_refs[key] = up_id
                input_paths[key] = resolved_path
            else:
                resolved = active_store.try_resolve_ref(str(raw_val))
                if resolved is not None:
                    input_refs[key] = resolved.ref
                    input_paths[key] = str(resolved.path)
                else:
                    input_refs[key] = str(raw_val)
                    input_paths[key] = str(raw_val)
            if self.mount_inputs_ro and input_paths[key].startswith("/"):
                p = input_paths[key]
                mount_spec = f"{p}:{p}:ro"
                if mount_spec not in extra_mounts:
                    extra_mounts.append(mount_spec)

        for ov in materialized_overlays:
            if ov.ro_mount not in extra_mounts:
                extra_mounts.append(ov.ro_mount)

        edf_fp = fingerprint_edf(self.resources.env)
        resource_topology = {
            "nodes": self.resources.nodes,
            "gpus_per_node": self.resources.gpus_per_node,
            "ranks_per_node": self.resources.ranks_per_node,
            "extra_mounts": list(self.resources.extra_mounts),
        }
        hashes = compute_hashes(
            kind=self.kind,
            spec=self.spec,
            exec_spec=self.exec_spec,
            parent_ref=parent_id,
            input_refs=input_refs,
            steps=self.steps,
            env=self.env,
            edf_fingerprint=edf_fp,
            overlays=materialized_overlays,
            resource_topology=resource_topology,
        )
        run_id = hashes.for_strictness(self.strictness)
        return (
            materialized_overlays,
            parent_id,
            input_refs,
            input_paths,
            extra_mounts,
            edf_fp,
            hashes,
            run_id,
        )

    def check_cache(
        self,
        store: Store | None = None,
        *,
        check_slurm: bool = True,
    ) -> tuple[CacheState, HashSet]:
        """Check whether an equivalent run hash is already completed, active, or resumable."""
        active_store = store or Store()
        _, _, _, _, _, _, hashes, run_id = self._resolve_identity(
            active_store, prepare_upstreams=False
        )
        state = find_cached_state(
            active_store,
            run_id=run_id,
            hashes=hashes,
            strictness=self.strictness,
            expected_paths=self.cache_paths,
            target_step=self.cache_target_step,
            check_slurm=check_slurm,
        )
        return state, hashes

    def prepare(
        self,
        store: Store | None = None,
        *,
        run_dir_override: Path | None = None,
        job_name_override: str | None = None,
        _identity: tuple[Any, ...] | None = None,
    ) -> PreparedRun:
        """Materialize overlays, resolve hash inputs, compute 3-level hashes, and render Job."""
        active_store = store or Store()
        assert self.steps is not None
        (
            materialized_overlays,
            parent_id,
            input_refs,
            input_paths,
            extra_mounts,
            edf_fp,
            hashes,
            run_id,
        ) = _identity if _identity is not None else self._resolve_identity(active_store)
        run_dir = (
            run_dir_override.resolve()
            if run_dir_override is not None
            else active_store.run_dir_for(run_id, self.name)
        )
        outputs_dir = run_dir / "outputs"
        checkpoints_dir = outputs_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        hooks = list(self.hooks)
        if self.track_status and not any(isinstance(h, ManifestTracker) for h in hooks):
            hooks.insert(0, ManifestTracker())

        job_steps = list(self.steps)
        job_env = dict(self.env)
        wandb_meta = _resolve_wandb(
            name=self.name,
            run_id=run_id,
            job_env=job_env,
            wandb_project=self.wandb_project,
            wandb_entity=self.wandb_entity,
            wandb_id=self.wandb_id,
            wandb_resume=self.wandb_resume,
        )

        job_resources = dataclasses.replace(self.resources, extra_mounts=extra_mounts)
        job = Job(
            name=job_name_override or f"{self.name}-{run_id}",
            steps=job_steps,
            resources=job_resources,
            env=job_env,
            hooks=hooks,
            inputs=input_paths,
            run_dir=run_dir,
        )
        launch_path = job.render(run_dir=run_dir)

        # 5. Snapshot originating experiment file (if known) into $SB_RUN_DIR/source/.
        source_meta: dict[str, Any] | None = None
        if self.source_file is not None:
            src_path = Path(self.source_file).expanduser()
            if src_path.is_file():
                source_meta = snapshot_source_file(src_path, run_dir / "source")

        # 6. Write / preserve manifest.json (preserving unknown keys & prior job history).
        existing_manifest: dict[str, Any] = {}
        existing_jobs: list[dict[str, Any]] = []
        existing_status = "PREPARED"
        existing_created_at: str | None = None
        existing_manifest_path = run_dir / "manifest.json"
        if existing_manifest_path.is_file():
            try:
                existing_manifest = active_store.read_manifest(existing_manifest_path)
                existing_jobs = list(existing_manifest.get("jobs", []))
                existing_status = str(existing_manifest.get("status", "PREPARED"))
                existing_created_at = existing_manifest.get("created_at")
            except json.JSONDecodeError:
                pass

        resolved_artifacts: dict[str, str] = {
            "outputs": str(outputs_dir),
            "checkpoints": str(checkpoints_dir),
        }
        for art_name, art_rel in self.artifacts.items():
            art_path = Path(art_rel)
            if not art_path.is_absolute():
                art_path = outputs_dir / art_path
            resolved_artifacts[art_name] = str(art_path)

        manifest: dict[str, Any] = dict(existing_manifest)
        manifest.update(
            {
                "id": run_id,
                "name": self.name,
                "kind": self.kind,
                "strictness": self.strictness,
                "status": existing_status,
                "hashes": hashes.to_dict(),
                "hashes_full": {
                    "semantic": hashes.semantic_full,
                    "exec": hashes.exec_full,
                    "full": hashes.full_full,
                },
                "parent": parent_id,
                "input_refs": input_refs,
                "inputs": input_paths,
                "spec": canonicalize(self.spec),
                "exec_spec": canonicalize(self.exec_spec),
                "env": edf_fp,
                "overlays": [ov.to_dict() for ov in materialized_overlays],
                "artifacts": resolved_artifacts,
                "run_dir": str(run_dir),
                "launch_script": str(launch_path),
                "created_at": existing_created_at or now_iso(),
                "jobs": existing_jobs,
            }
        )
        if wandb_meta:
            manifest["wandb"] = wandb_meta
        if source_meta is not None:
            manifest["source"] = source_meta
        if self.cache_paths or self.cache_target_step is not None:
            manifest["cache"] = {
                "paths": list(self.cache_paths),
                "target_step": self.cache_target_step,
            }
        manifest = stamp_schema(manifest, version=MANIFEST_SCHEMA_VERSION)
        manifest_path = active_store.write_manifest(run_dir, manifest)

        return PreparedRun(
            run=self,
            run_id=run_id,
            hashes=hashes,
            run_dir=run_dir,
            manifest_path=manifest_path,
            launch_path=launch_path,
            job=job,
            manifest=manifest,
            overlays=materialized_overlays,
        )

    def submit(
        self,
        store: Store | None = None,
        *,
        dry_run: bool = False,
        force: bool = False,
        skip_if_completed: bool | None = None,
        skip_if_active: bool = True,
        after: list[str] | None = None,
        singleton: bool = False,
        job_name_override: str | None = None,
    ) -> dict[str, Any]:
        """Prepare and submit the run, hitting the hash cache by default unless ``force=True``."""
        active_store = store or Store()
        use_cache = (not force) if skip_if_completed is None else (skip_if_completed and not force)

        resuming_step: int | None = None
        resume_dir: Path | None = None
        resolved_identity: tuple[Any, ...] | None = None
        if use_cache:
            resolved_identity = self._resolve_identity(active_store, prepare_upstreams=False)
            hashes: HashSet = resolved_identity[6]
            run_id: str = resolved_identity[7]
            cache_state = find_cached_state(
                active_store,
                run_id=run_id,
                hashes=hashes,
                strictness=self.strictness,
                expected_paths=self.cache_paths,
                target_step=self.cache_target_step,
            )
            if cache_state.state == "completed" or (
                skip_if_active and cache_state.state == "active"
            ):
                return {
                    "skipped": True,
                    "cached": cache_state.state == "completed",
                    "active": cache_state.state == "active",
                    "state": cache_state.state,
                    "reason": cache_state.reason,
                    "id": cache_state.run_id,
                    "name": self.name,
                    "cached_name": cache_state.name,
                    "hashes": hashes.to_dict(),
                    "run_dir": str(cache_state.run_dir),
                    "latest_step": cache_state.latest_step,
                    "active_slurm_id": cache_state.active_slurm_id,
                }
            if cache_state.state == "partial":
                resuming_step = cache_state.latest_step
                # Reuse existing partial run_dir so cross-name runs resume from saved checkpoints.
                if cache_state.run_dir is not None and cache_state.run_dir.is_dir():
                    resume_dir = cache_state.run_dir

        # Only reuse cached identity when no upstream Run objects need preparation.
        has_run_upstreams = isinstance(self.parent, Run) or any(
            isinstance(v, Run) for v in self.inputs.values()
        )
        prepared = self.prepare(
            active_store,
            run_dir_override=resume_dir,
            job_name_override=job_name_override,
            _identity=None if has_run_upstreams else resolved_identity,
        )

        after_job_ids: list[str] = []
        for ref in after or []:
            if ref.isdigit():
                after_job_ids.append(ref)
            else:
                resolved = active_store.resolve_ref(ref)
                if resolved.latest_slurm_job_id:
                    after_job_ids.append(resolved.latest_slurm_job_id)

        result = prepared.job.submit(
            run_dir=prepared.run_dir,
            dry_run=dry_run,
            after_job_ids=after_job_ids or None,
            singleton=singleton,
        )
        result["id"] = prepared.run_id
        result["hashes"] = prepared.hashes.to_dict()
        result["strictness"] = self.strictness
        result["parent"] = prepared.manifest["parent"]
        result["input_refs"] = prepared.manifest["input_refs"]
        if resuming_step is not None:
            result["resuming_from_step"] = resuming_step

        if not dry_run and "job_id" in result:
            manifest = dict(prepared.manifest)
            jobs = list(manifest.get("jobs", []))
            jobs.append(
                {
                    "slurm_id": result["job_id"],
                    "status": "SUBMITTED",
                    "submitted_at": now_iso(),
                }
            )
            manifest["jobs"] = jobs
            manifest["status"] = "SUBMITTED"
            active_store.write_manifest(prepared.run_dir, manifest)

        return result


def rerun_run(
    store: Store,
    ref: str,
    *,
    account: str | None = None,
    partition: str | None = None,
    time: str | None = None,
    qos: str | None = None,
    reservation: str | None = None,
    after: list[str] | None = None,
    pass_env: list[str] | None = None,
    env_allowlist: list[str] | None = None,
    inherit_env: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Replay a historical run directly from its versioned IR (``job.json`` + ``manifest.json``)."""
    manifest = store.find_manifest(ref)
    run_id = str(manifest["id"])
    run_dir = Path(manifest["run_dir"])
    job_spec_path = run_dir / "job.json"
    if not job_spec_path.is_file():
        raise FileNotFoundError(
            f"Run #{run_id} ({run_dir}) has no job.json IR; cannot replay without it."
        )

    raw_job = check_schema_version(
        json.loads(job_spec_path.read_text()),
        kind="job.json",
        current_version=JOB_SCHEMA_VERSION,
    )
    job = Job.from_dict(raw_job)

    if account is not None:
        job.resources.account = account
    if partition is not None:
        job.resources.partition = partition
    if time is not None:
        job.resources.time = time
    if qos is not None:
        job.resources.qos = qos
    if reservation is not None:
        job.resources.reservation = reservation
    if env_allowlist is not None:
        job.resources.env_allowlist = list(env_allowlist)
    if pass_env:
        for key in pass_env:
            if key not in job.resources.pass_env:
                job.resources.pass_env.append(key)
    if inherit_env:
        job.resources.inherit_env = True

    after_job_ids: list[str] = []
    for dep in after or []:
        if dep.isdigit():
            after_job_ids.append(dep)
        else:
            resolved = store.resolve_ref(dep)
            if resolved.latest_slurm_job_id:
                after_job_ids.append(resolved.latest_slurm_job_id)

    result = job.submit(
        run_dir=run_dir,
        dry_run=dry_run,
        after_job_ids=after_job_ids or None,
        reuse_existing_edf=True,
        skip_render_on_dry_run=True,
    )
    if dry_run:
        result["sbatch_directives"] = job.sbatch_directives(run_dir / "logs")
    result["id"] = run_id
    result["hashes"] = dict(manifest.get("hashes", {}))
    result["replayed"] = True
    result["source_schema_version"] = raw_job.get("schema_version")

    if not dry_run and "job_id" in result:
        updated = dict(manifest)
        jobs = list(updated.get("jobs", []))
        jobs.append(
            {
                "slurm_id": result["job_id"],
                "status": "SUBMITTED",
                "replayed": True,
                "submitted_at": now_iso(),
            }
        )
        updated["jobs"] = jobs
        updated["status"] = "SUBMITTED"
        store.write_manifest(run_dir, updated)

    return result
