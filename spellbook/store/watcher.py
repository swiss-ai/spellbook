"""Self-scheduling Slurm checkpoint watcher for Layer 2 hash-connected Runs.

Watches a tracked Run's checkpoints directory (by run hash) or an explicit
checkpoint path, and submits downstream Runs (for example Bridge export ->
vLLM/lm-eval) whenever a new checkpoint step appears. Each watcher job
reschedules itself via ``sbatch --begin=now+<interval>minute`` in an ``EXIT``
trap until stopped with ``sb watch stop`` (or until the upstream run completes
when ``stop_on_done=True``).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from spellbook.runner.slurm import (
    CLEAN_SYSTEM_PATH,
    Resources,
    build_sbatch_export_arg,
)
from spellbook.schema import (
    WATCHER_SCHEMA_VERSION,
    atomic_write_json,
    check_schema_version,
    now_iso,
    stamp_schema,
)
from spellbook.store.cache import detect_checkpoint_step
from spellbook.store.manifest import Run, Store, _resolve_checkpoint_step, _slugify

detect_latest_step = detect_checkpoint_step


def resolve_watch_target(store: Store, target: str) -> tuple[str | None, Path]:
    """Resolve ``target`` as either a Store run ref or a direct checkpoint directory."""
    resolved = store.try_resolve_ref(target)
    if resolved is not None:
        ckpt_dir = Path(
            resolved.manifest.get("artifacts", {}).get(
                "checkpoints", str(Path(resolved.manifest["run_dir"]) / "outputs" / "checkpoints")
            )
        )
        return resolved.run_id, ckpt_dir
    return None, Path(target).expanduser().resolve()


def load_checkpoint_factory(path: Path) -> Callable[..., Run | list[Run]]:
    """Load ``on_checkpoint`` callable from a user Python file."""
    resolved = path.expanduser().resolve()
    spec = importlib.util.spec_from_file_location("_sb_watch_factory", resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load watcher factory from {resolved}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(resolved.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        if str(resolved.parent) in sys.path:
            sys.path.remove(str(resolved.parent))
    fn = getattr(mod, "on_checkpoint", None)
    if not callable(fn):
        raise TypeError(
            f"{resolved} must define a callable `on_checkpoint(ckpt_ref, step)` returning a Run or list[Run]."
        )
    return fn


def _invoke_factory(fn: Callable[..., Run | list[Run]], ckpt_ref: str, step: int) -> list[Run]:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if len(params) == 1:
        out = fn(ckpt_ref)
    else:
        out = fn(ckpt_ref, step)
    if isinstance(out, Run):
        return [out]
    if isinstance(out, list) and all(isinstance(r, Run) for r in out):
        return out
    raise TypeError(f"on_checkpoint() must return a Run or list[Run], got {type(out).__name__}.")


def _watcher_dir(store: Store, watcher_id: str) -> Path:
    return store.root / "watchers" / _slugify(watcher_id)


def _read_submitted_steps(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    return {int(line.strip()) for line in path.read_text().splitlines() if line.strip().isdigit()}


def _record_submitted_step(path: Path, step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(f"{step}\n")


def _default_watcher_id(factory_path: Path, run_id: str | None, ckpt_dir: Path) -> str:
    stem = _slugify(factory_path.stem)
    suffix = run_id or _slugify(ckpt_dir.name)
    return f"{stem}-{suffix}"


def watch_check(
    factory_path: str | Path,
    *,
    target: str,
    store: Store | None = None,
    watcher_id: str | None = None,
    step: int | None = None,
    singleton: bool = False,
    stop_on_done: bool = False,
    pass_env: list[str] | None = None,
    env_allowlist: list[str] | None = None,
    inherit_env: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one checkpoint check and submit downstream Run(s) for any unseen step."""
    active_store = store or Store()
    active_store.ensure_dirs()
    factory_file = Path(factory_path).expanduser().resolve()
    run_id, ckpt_dir = resolve_watch_target(active_store, target)
    wid = watcher_id or _default_watcher_id(factory_file, run_id, ckpt_dir)
    wdir = _watcher_dir(active_store, wid)
    state_file = wdir / "submitted_steps.txt"
    stop_file = wdir / "stop"

    latest = step if step is not None else detect_latest_step(ckpt_dir)
    if latest is None:
        if stop_on_done and run_id is not None:
            resolved = active_store.try_resolve_ref(run_id)
            if resolved is not None and resolved.manifest.get("status") == "COMPLETED":
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.touch()
                return {
                    "watcher_id": wid,
                    "target": target,
                    "checkpoint_dir": str(ckpt_dir),
                    "action": "stopped",
                    "reason": "upstream_completed_no_checkpoints",
                }
        return {
            "watcher_id": wid,
            "target": target,
            "checkpoint_dir": str(ckpt_dir),
            "action": "noop",
            "reason": "no_checkpoint",
        }

    submitted = _read_submitted_steps(state_file)
    if step is None and latest in submitted:
        if stop_on_done and run_id is not None:
            resolved = active_store.try_resolve_ref(run_id)
            if resolved is not None and resolved.manifest.get("status") == "COMPLETED":
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.touch()
                return {
                    "watcher_id": wid,
                    "target": target,
                    "step": latest,
                    "action": "stopped",
                    "reason": "upstream_completed",
                }
        return {
            "watcher_id": wid,
            "target": target,
            "step": latest,
            "action": "noop",
            "reason": "already_submitted",
        }

    ckpt_ref = (
        f"{run_id}@{latest}"
        if run_id is not None
        else str(_resolve_checkpoint_step(ckpt_dir, str(latest)))
    )
    factory_fn = load_checkpoint_factory(factory_file)
    downstream_runs = _invoke_factory(factory_fn, ckpt_ref, latest)

    results: list[dict[str, Any]] = []
    prev_job_id: str | None = None
    for idx, run in enumerate(downstream_runs):
        if env_allowlist is not None:
            run.resources.env_allowlist = list(env_allowlist)
        if pass_env:
            for key in pass_env:
                if key not in run.resources.pass_env:
                    run.resources.pass_env.append(key)
        if inherit_env:
            run.resources.inherit_env = True
        use_singleton = singleton and idx == len(downstream_runs) - 1
        after = [prev_job_id] if prev_job_id is not None else None
        res = run.submit(
            active_store,
            dry_run=dry_run,
            skip_if_completed=True,
            after=after,
            singleton=use_singleton,
            job_name_override=f"sb_watch_eval_{wid}" if use_singleton else None,
        )
        results.append(res)
        if not dry_run:
            chained_id = res.get("job_id") or res.get("active_slurm_id")
            if chained_id:
                prev_job_id = str(chained_id)

    if not dry_run:
        _record_submitted_step(state_file, latest)
        if stop_on_done and run_id is not None:
            resolved = active_store.try_resolve_ref(run_id)
            if resolved is not None and resolved.manifest.get("status") == "COMPLETED":
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.touch()

    return {
        "watcher_id": wid,
        "target": target,
        "step": latest,
        "ckpt_ref": ckpt_ref,
        "action": "dry_run" if dry_run else "submitted",
        "runs": results,
    }


def render_watcher_script(
    factory_path: str | Path,
    *,
    target: str,
    store: Store | None = None,
    watcher_id: str | None = None,
    interval_minutes: int = 60,
    account: str | None = None,
    partition: str | None = None,
    qos: str | None = None,
    reservation: str | None = None,
    singleton: bool = False,
    stop_on_done: bool = False,
    pass_env: list[str] | None = None,
    env_allowlist: list[str] | None = None,
    inherit_env: bool = False,
) -> tuple[str, Path, Path]:
    """Render a self-scheduling ``watcher.sh`` under ``<store>/watchers/<watcher_id>/``."""
    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be positive.")
    active_store = store or Store()
    active_store.ensure_dirs()
    factory_file = Path(factory_path).expanduser().resolve()
    run_id, ckpt_dir = resolve_watch_target(active_store, target)
    wid = watcher_id or _default_watcher_id(factory_file, run_id, ckpt_dir)
    wdir = _watcher_dir(active_store, wid)
    log_dir = wdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    script_path = wdir / "watcher.sh"
    stop_file = wdir / "stop"

    res = Resources(
        account=account or os.environ.get("SB_ACCOUNT") or os.environ.get("SBATCH_ACCOUNT"),
        partition=partition or os.environ.get("SB_PARTITION") or os.environ.get("SBATCH_PARTITION"),
        nodes=1,
        gpus_per_node=0,
        cpus_per_task=1,
        time="00:10:00",
        exclusive=False,
        qos=qos,
        reservation=reservation,
        env=None,
        env_allowlist=env_allowlist,
        pass_env=list(pass_env or []),
        inherit_env=inherit_env,
    )

    sbatch_flags = [f"--job-name=sb_watch_{wid}"]
    if res.account:
        sbatch_flags.append(f"--account={res.account}")
    if res.partition:
        sbatch_flags.append(f"--partition={res.partition}")
    sbatch_flags += [
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=1",
        "--time=00:10:00",
        f"--output={log_dir}/watcher-%j.out",
        f"--error={log_dir}/watcher-%j.err",
    ]
    if res.qos:
        sbatch_flags.append(f"--qos={res.qos}")
    if res.reservation:
        sbatch_flags.append(f"--reservation={res.reservation}")
    if not res.inherit_env:
        sbatch_flags.append("--export=NONE")

    check_cmd = [
        sys.executable,
        "-m",
        "spellbook.cli",
        "watch",
        "check",
        str(factory_file),
        "--target",
        target,
        "--name",
        wid,
        "--store",
        str(active_store.root),
    ]
    if singleton:
        check_cmd.append("--singleton")
    if stop_on_done:
        check_cmd.append("--stop-on-done")
    if env_allowlist is not None:
        check_cmd += ["--env-allowlist", ",".join(env_allowlist)]
    for key in pass_env or []:
        check_cmd += ["--pass-env", key]
    if inherit_env:
        check_cmd.append("--inherit-env")

    reschedule_sbatch = ["sbatch", f"--begin=now+{interval_minutes}minute"]
    if not res.inherit_env:
        export_arg = build_sbatch_export_arg(res)
        if export_arg is not None:
            reschedule_sbatch.append(f"--export={export_arg}")
    reschedule_sbatch.append("$THIS_SCRIPT")

    lines = ["#!/usr/bin/env bash"]
    for flag in sbatch_flags:
        lines.append(f"#SBATCH {flag}")
    lines += [
        "",
        "set -euo pipefail",
        "ulimit -c 0",
        "unset SLURM_EXPORT_ENV",
        f"export PATH={shlex.quote(CLEAN_SYSTEM_PATH)}",
        'export PWD="${PWD:-$(pwd)}"',
    ]
    if os.environ.get("SCRATCH"):
        lines.append(f'export SCRATCH="${{SCRATCH:-{os.environ["SCRATCH"]}}}"')
    lines += [
        "",
        f"STOP_FILE={shlex.quote(str(stop_file))}",
        f"THIS_SCRIPT={shlex.quote(str(script_path))}",
        "",
        "reschedule() {",
        '  if [[ -f "$STOP_FILE" ]]; then',
        '    echo "[$(date -Is)] Stop requested — watcher will not reschedule."',
        "    return",
        "  fi",
        f'  {" ".join(reschedule_sbatch[:-1])} "$THIS_SCRIPT"',
        "}",
        "trap reschedule EXIT",
        "",
        'if [[ -f "$STOP_FILE" ]]; then',
        '  echo "[$(date -Is)] Stop requested — exiting."',
        "  exit 0",
        "fi",
        "",
        f'echo "[$(date -Is)] Checking {target} ({ckpt_dir})"',
        shlex.join(check_cmd),
        "",
    ]

    script_path.write_text("\n".join(lines))
    script_path.chmod(0o755)

    meta = stamp_schema(
        {
            "watcher_id": wid,
            "factory": str(factory_file),
            "target": target,
            "run_id": run_id,
            "checkpoint_dir": str(ckpt_dir),
            "interval_minutes": interval_minutes,
            "singleton": singleton,
            "stop_on_done": stop_on_done,
            "script_path": str(script_path),
            "updated_at": now_iso(),
        },
        version=WATCHER_SCHEMA_VERSION,
    )
    atomic_write_json(wdir / "state.json", meta)
    return wid, script_path, stop_file


def watch_start(
    factory_path: str | Path,
    *,
    target: str,
    store: Store | None = None,
    watcher_id: str | None = None,
    interval_minutes: int = 60,
    account: str | None = None,
    partition: str | None = None,
    qos: str | None = None,
    reservation: str | None = None,
    singleton: bool = False,
    stop_on_done: bool = False,
    pass_env: list[str] | None = None,
    env_allowlist: list[str] | None = None,
    inherit_env: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Render and submit a self-scheduling Slurm checkpoint watcher."""
    wid, script_path, stop_file = render_watcher_script(
        factory_path,
        target=target,
        store=store,
        watcher_id=watcher_id,
        interval_minutes=interval_minutes,
        account=account,
        partition=partition,
        qos=qos,
        reservation=reservation,
        singleton=singleton,
        stop_on_done=stop_on_done,
        pass_env=pass_env,
        env_allowlist=env_allowlist,
        inherit_env=inherit_env,
    )
    if not dry_run:
        stop_file.unlink(missing_ok=True)

    res = Resources(
        env_allowlist=env_allowlist,
        pass_env=list(pass_env or []),
        inherit_env=inherit_env,
    )
    sbatch_cmd = ["sbatch", "--parsable"]
    export_arg = build_sbatch_export_arg(res)
    if export_arg is not None:
        sbatch_cmd.append(f"--export={export_arg}")
    sbatch_cmd.append(str(script_path))

    if dry_run:
        return {
            "dry_run": True,
            "watcher_id": wid,
            "script_path": str(script_path),
            "interval_minutes": interval_minutes,
            "sbatch_command": sbatch_cmd,
        }

    submit = subprocess.run(sbatch_cmd, capture_output=True, text=True, check=True)
    job_id = submit.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise ValueError(f"Unexpected sbatch output: {submit.stdout!r}")

    state_path = script_path.parent / "state.json"
    meta = check_schema_version(
        json.loads(state_path.read_text()),
        kind="watcher state.json",
        current_version=WATCHER_SCHEMA_VERSION,
    )
    meta["slurm_id"] = job_id
    meta["status"] = "RUNNING"
    meta["updated_at"] = now_iso()
    atomic_write_json(state_path, stamp_schema(meta, version=WATCHER_SCHEMA_VERSION))
    return {
        "dry_run": False,
        "watcher_id": wid,
        "job_id": job_id,
        "script_path": str(script_path),
        "interval_minutes": interval_minutes,
    }


def watch_stop(
    watcher_id: str,
    *,
    store: Store | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stop a self-scheduling watcher by writing its stop marker and cancelling pending jobs."""
    active_store = store or Store()
    wid = _slugify(watcher_id)
    wdir = _watcher_dir(active_store, wid)
    stop_file = wdir / "stop"
    cmd = ["scancel", f"--name=sb_watch_{wid}"]

    if dry_run:
        return {"dry_run": True, "watcher_id": wid, "stop_file": str(stop_file), "command": cmd}

    wdir.mkdir(parents=True, exist_ok=True)
    stop_file.touch()
    subprocess.run(cmd, capture_output=True, text=True, check=False)
    state_path = wdir / "state.json"
    if state_path.is_file():
        meta = check_schema_version(
            json.loads(state_path.read_text()),
            kind="watcher state.json",
            current_version=WATCHER_SCHEMA_VERSION,
        )
        meta["status"] = "STOPPED"
        meta["updated_at"] = now_iso()
        atomic_write_json(state_path, stamp_schema(meta, version=WATCHER_SCHEMA_VERSION))
    return {"dry_run": False, "watcher_id": wid, "stopped": True}


def watch_list(store: Store | None = None) -> list[dict[str, Any]]:
    """List watchers recorded in ``store``."""
    active_store = store or Store()
    watchers_root = active_store.root / "watchers"
    if not watchers_root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(watchers_root.iterdir()):
        state_path = entry / "state.json"
        if not state_path.is_file():
            continue
        meta = check_schema_version(
            json.loads(state_path.read_text()),
            kind="watcher state.json",
            current_version=WATCHER_SCHEMA_VERSION,
        )
        submitted = sorted(_read_submitted_steps(entry / "submitted_steps.txt"))
        meta["submitted_steps"] = submitted
        meta["stop_requested"] = (entry / "stop").is_file()
        items.append(meta)
    return items
