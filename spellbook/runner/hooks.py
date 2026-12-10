"""Host-side composable Hook interface and built-in Alps hooks.

Hooks run on the compute batch host node (never inside containers). User-defined
subclasses placed in any experiment file serialize cleanly via ``encode_symbol``
and are dynamically imported by ``sb _batch`` without touching Spellbook core.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from spellbook.runner.step import encode_symbol, load_symbol


class Hook:
    """Base class for host-side job lifecycle hooks."""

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
            params = dataclasses.asdict(self)
        else:
            params = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        return {
            "symbol": encode_symbol(type(self)),
            "params": params,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Hook:
        hook_cls = load_symbol(data["symbol"])
        if not isinstance(hook_cls, type) or not issubclass(hook_cls, Hook):
            raise TypeError(f"Resolved symbol {data['symbol']!r} is not a Hook subclass.")
        params = data.get("params", {})
        return hook_cls(**params)


def _now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


@dataclasses.dataclass
class ManifestTracker(Hook):
    """Update ``manifest.json`` status and job timing on the batch host node."""

    manifest_name: str = "manifest.json"
    _started_monotonic: float = dataclasses.field(default=0.0, init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": encode_symbol(type(self)),
            "params": {"manifest_name": self.manifest_name},
        }

    def _update(self, ctx: Any, status: str, **extra: Any) -> None:
        manifest_path = Path(ctx.run_dir) / self.manifest_name
        data: dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text())
            except json.JSONDecodeError:
                data = {}
        jobs: list[dict[str, Any]] = list(data.get("jobs", []))
        slurm_id = ctx.slurm_job_id
        entry = next((j for j in jobs if j.get("slurm_id") == slurm_id), None)
        if entry is None:
            entry = {"slurm_id": slurm_id}
            jobs.append(entry)
        entry["status"] = status
        entry["updated_at"] = _now_iso()
        entry.update(extra)
        data["status"] = status
        data["jobs"] = jobs
        if ctx.artifacts:
            artifacts = dict(data.get("artifacts", {}))
            artifacts.update(ctx.artifacts)
            data["artifacts"] = artifacts
        _atomic_write_json(manifest_path, data)

    def pre_step(self, ctx: Any) -> None:
        self._started_monotonic = time.monotonic()
        self._update(ctx, "RUNNING", started_at=_now_iso())

    def on_signal(self, signum: int, ctx: Any) -> None:
        self._update(ctx, "SIGNALED", signal=signum)

    def post_step(self, exit_code: int, ctx: Any) -> None:
        duration = (
            round(time.monotonic() - self._started_monotonic, 2) if self._started_monotonic else 0.0
        )
        status = "COMPLETED" if exit_code == 0 else "FAILED"
        self._update(
            ctx,
            status,
            exit_code=exit_code,
            duration_s=duration,
            finished_at=_now_iso(),
        )


@dataclasses.dataclass
class AutoRequeue(Hook):
    """Trap Slurm preemption/wall-time warning signal and requeue cleanly."""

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
            subprocess.run(["scontrol", "requeue", ctx.slurm_job_id], check=False)


@dataclasses.dataclass
class Vetnode(Hook):
    """Run a 1-task-per-node health check before launching the workload steps."""

    command: list[str] = dataclasses.field(default_factory=lambda: ["nvidia-smi", "-L"])
    timeout_sec: float = 120.0
    fail_open: bool = False

    def pre_step(self, ctx: Any) -> None:
        ctx.log(f"[Vetnode] checking nodes with: {' '.join(self.command)}")
        rc = ctx.srun(
            self.command,
            ranks_per_node=1,
            gpus_per_node=0,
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


@dataclasses.dataclass
class SlackNotify(Hook):
    """Post lifecycle updates to Slack using a webhook URL stored in an env var.

    Stores only ``webhook_env`` (never the secret URL) so manifests and hashes
    remain safe to share. Network errors are logged and never fail the job.
    """

    webhook_env: str = "SLACK_WEBHOOK_URL"
    on_start: bool = False
    timeout_sec: float = 5.0

    def _post(self, text: str, ctx: Any) -> None:
        url = os.environ.get(self.webhook_env)
        if not url:
            return
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps({"text": text}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                resp.read()
        except Exception as exc:  # noqa: BLE001
            ctx.log(f"[SlackNotify] skipped notification: {exc}")

    def pre_step(self, ctx: Any) -> None:
        if self.on_start:
            self._post(
                f"Started `{ctx.job.name}` (slurm `{ctx.slurm_job_id}`)",
                ctx,
            )

    def on_signal(self, signum: int, ctx: Any) -> None:
        self._post(
            f"Signal `{signum}` on `{ctx.job.name}` (slurm `{ctx.slurm_job_id}`)",
            ctx,
        )

    def post_step(self, exit_code: int, ctx: Any) -> None:
        label = "OK" if exit_code == 0 else f"FAILED (rc={exit_code})"
        self._post(
            f"{label}: `{ctx.job.name}` (slurm `{ctx.slurm_job_id}`) — dir: `{ctx.run_dir}`",
            ctx,
        )
