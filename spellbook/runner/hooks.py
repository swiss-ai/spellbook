"""Host-side composable Hook interface and built-in Alps hooks.

Hooks run on the compute batch host node (never inside containers). Built-in
hooks serialize by stable logical ``kind``; user-defined subclasses placed in
any experiment file serialize via ``encode_symbol`` and are dynamically
imported by ``sb _batch``.
"""

from __future__ import annotations

import dataclasses
import json
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, ClassVar

from spellbook.runner.step import encode_symbol, load_symbol
from spellbook.schema import (
    MANIFEST_SCHEMA_VERSION,
    atomic_write_json,
    dc_from_dict,
    dc_to_dict,
    now_iso,
)

_LEGACY_HOOK_SYMBOLS: dict[str, str] = {
    "spellbook.runner.hooks:ManifestTracker": "manifest_tracker",
    "spellbook.runner.hooks:AutoRequeue": "auto_requeue",
    "spellbook.runner.hooks:Vetnode": "vetnode",
}


class Hook:
    """Base class for host-side job lifecycle hooks."""

    hook_kind: ClassVar[str | None] = None

    def sbatch_flags(self, job: Any) -> list[str]:
        return []

    def pre_step(self, ctx: Any) -> None:
        return None

    def wrap_srun(self, cmd: list[str], step: Any, ctx: Any) -> list[str]:
        return cmd

    def on_signal(self, signum: int, ctx: Any) -> None:
        return None

    def post_step(self, exit_code: int, ctx: Any) -> None:
        return None

    def to_dict(self) -> dict[str, Any]:
        if dataclasses.is_dataclass(self) and not isinstance(self, type):
            params = dc_to_dict(self)
        else:
            params = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        if self.hook_kind is not None:
            return {"kind": self.hook_kind, "params": params}
        return {"symbol": encode_symbol(type(self)), "params": params}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Hook:
        params = dict(data.get("params", {}))
        kind = data.get("kind")
        if kind is not None:
            hook_cls = BUILTIN_HOOKS.get(str(kind))
            if hook_cls is None:
                raise ValueError(f"Unknown built-in hook kind: {kind!r}")
        else:
            symbol = data.get("symbol")
            if not isinstance(symbol, str):
                raise TypeError(f"Hook spec must contain 'kind' or string 'symbol': {data!r}")
            legacy_kind = _LEGACY_HOOK_SYMBOLS.get(symbol)
            if legacy_kind is not None:
                hook_cls = BUILTIN_HOOKS[legacy_kind]
            else:
                resolved = load_symbol(symbol)
                if not isinstance(resolved, type) or not issubclass(resolved, Hook):
                    raise TypeError(f"Resolved symbol {symbol!r} is not a Hook subclass.")
                hook_cls = resolved
        if dataclasses.is_dataclass(hook_cls):
            dc_hook_cls: Any = hook_cls
            return dc_from_dict(dc_hook_cls, params)
        return hook_cls(**params)


@dataclasses.dataclass
class ManifestTracker(Hook):
    """Update ``manifest.json`` status and job timing on the batch host node."""

    hook_kind: ClassVar[str | None] = "manifest_tracker"

    manifest_name: str = "manifest.json"
    _started_monotonic: float = dataclasses.field(default=0.0, init=False, repr=False)

    def _update(self, ctx: Any, status: str, **extra: Any) -> None:
        manifest_path = Path(ctx.run_dir) / self.manifest_name
        data: dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text())
            except json.JSONDecodeError:
                data = {}
        data.setdefault("schema_version", MANIFEST_SCHEMA_VERSION)
        jobs: list[dict[str, Any]] = list(data.get("jobs", []))
        slurm_id = ctx.slurm_job_id
        entry = next((j for j in jobs if j.get("slurm_id") == slurm_id), None)
        if entry is None:
            entry = {"slurm_id": slurm_id}
            jobs.append(entry)
        entry["status"] = status
        entry["updated_at"] = now_iso()
        entry.update(extra)
        data["status"] = status
        data["jobs"] = jobs
        if ctx.artifacts:
            artifacts = dict(data.get("artifacts", {}))
            artifacts.update(ctx.artifacts)
            data["artifacts"] = artifacts
        atomic_write_json(manifest_path, data)

    def pre_step(self, ctx: Any) -> None:
        self._started_monotonic = time.monotonic()
        self._update(ctx, "RUNNING", started_at=now_iso())

    def on_signal(self, signum: int, ctx: Any) -> None:
        self._update(ctx, "SIGNALED", signal=signum)

    def post_step(self, exit_code: int, ctx: Any) -> None:
        duration = (
            round(time.monotonic() - self._started_monotonic, 2) if self._started_monotonic else 0.0
        )
        if getattr(ctx, "signaled", False):
            status = "REQUEUED" if getattr(ctx, "requeued", False) else "SIGNALED"
        else:
            status = "COMPLETED" if exit_code == 0 else "FAILED"
        self._update(
            ctx,
            status,
            exit_code=exit_code,
            duration_s=duration,
            finished_at=now_iso(),
        )


@dataclasses.dataclass
class AutoRequeue(Hook):
    """Trap Slurm preemption/wall-time warning signal and requeue cleanly."""

    hook_kind: ClassVar[str | None] = "auto_requeue"

    lead_sec: int = 120
    grace_sec: int = 90
    signal_name: str = "USR1"

    def sbatch_flags(self, job: Any) -> list[str]:
        return [f"--signal=B:{self.signal_name}@{self.lead_sec}", "--requeue"]

    def on_signal(self, signum: int, ctx: Any) -> None:
        target = getattr(signal, f"SIG{self.signal_name}", signal.SIGUSR1)
        if signum != int(target):
            return
        ctx.log(
            f"[AutoRequeue] caught signal {signum}; terminating active steps ({self.grace_sec}s grace)."
        )
        ctx.terminate_steps(grace_sec=self.grace_sec)
        if ctx.slurm_job_id and ctx.slurm_job_id != "local":
            ctx.log(f"[AutoRequeue] requeuing Slurm job {ctx.slurm_job_id}.")
            res = subprocess.run(["scontrol", "requeue", ctx.slurm_job_id], check=False)
            if res.returncode == 0:
                ctx.requeued = True


@dataclasses.dataclass
class Vetnode(Hook):
    """Run a 1-task-per-node health check before launching the workload steps."""

    hook_kind: ClassVar[str | None] = "vetnode"

    command: list[str] = dataclasses.field(default_factory=lambda: ["nvidia-smi", "-L"])
    timeout_sec: float = 120.0
    fail_open: bool = False

    def pre_step(self, ctx: Any) -> None:
        ctx.log(f"[Vetnode] checking nodes with: {' '.join(self.command)}")
        # Request allocated GPUs per node so Slurm cgroup confinement exposes them to nvidia-smi.
        rc = ctx.srun(
            self.command,
            ranks_per_node=1,
            gpus_per_node=ctx.job.resources.gpus_per_node,
            use_container=False,
            check=False,
            timeout=self.timeout_sec,
        )
        if rc != 0:
            msg = f"[Vetnode] health check failed with exit code {rc}."
            if self.fail_open:
                ctx.log(msg + " Continuing because fail_open=True.")
                return
            raise RuntimeError(msg)


BUILTIN_HOOKS: dict[str, type[Hook]] = {
    "manifest_tracker": ManifestTracker,
    "auto_requeue": AutoRequeue,
    "vetnode": Vetnode,
}
