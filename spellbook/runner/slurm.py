"""Layer 1 Alps/Slurm execution core: Resources, Job, flat launch.sh, sb run & sb alloc."""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from spellbook.runner.edf import (
    DEFAULT_EDF,
    JitCacheMode,
    build_cache_env,
    prepare_edf,
)
from spellbook.runner.hooks import Hook
from spellbook.runner.shims import RayShim
from spellbook.runner.step import Step
from spellbook.schema import (
    JOB_SCHEMA_VERSION,
    atomic_write_json,
    migrate_job,
    stamp_schema,
)

# Minimal safe host variables required by Slurm and Pyxis/Enroot on Alps.
# Login-shell Python/CUDA/NCCL/editor/agent variables are deliberately excluded.
DEFAULT_HOST_ENV_ALLOWLIST: tuple[str, ...] = (
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "TZ",
    "SCRATCH",
    "RITOM",
    "STORE",
    "PROJECT",
    "TMPDIR",
    "EDF_IMAGESTORE",
    "ENROOT_CACHE_PATH",
    "PWD",
)

CLEAN_SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"


def build_clean_host_env(
    *,
    source: Mapping[str, str] | None = None,
    allowlist: Sequence[str] | None = None,
    pass_env: Sequence[str] = (),
    extra: Mapping[str, str] | None = None,
    keep_slurm: bool = True,
    inherit_env: bool = False,
    include_venv_bin: bool = False,
) -> dict[str, str]:
    """Build a scrubbed host environment that blocks login-shell variable leakage.

    Always drops ``SLURM_EXPORT_ENV`` so inner ``srun`` invocations do not inherit
    ``--export=NONE`` from ``sbatch``.
    """
    src = os.environ if source is None else source
    if inherit_env:
        out = dict(src)
        out.pop("SLURM_EXPORT_ENV", None)
        if extra:
            out.update(extra)
        return out

    base_allow = DEFAULT_HOST_ENV_ALLOWLIST if allowlist is None else allowlist
    allowed = {str(k) for k in base_allow} | {str(k) for k in pass_env}
    out: dict[str, str] = {}
    for key, val in src.items():
        if key == "SLURM_EXPORT_ENV":
            continue
        if key in allowed or (keep_slurm and key.startswith("SLURM_")):
            out[key] = val

    if include_venv_bin:
        venv_bin = str(Path(sys.executable).parent)
        out["PATH"] = f"{venv_bin}:{CLEAN_SYSTEM_PATH}"
    else:
        out["PATH"] = CLEAN_SYSTEM_PATH
    if "PWD" in allowed:
        out.setdefault("PWD", os.getcwd())
    if extra:
        out.update(extra)
    return out


def build_sbatch_export_arg(
    resources: Resources,
    *,
    source: Mapping[str, str] | None = None,
) -> str | None:
    """Build ``--export=...`` for ``sbatch`` (``None`` when ``inherit_env=True``)."""
    if resources.inherit_env:
        return None
    src = os.environ if source is None else source
    base_allow = (
        DEFAULT_HOST_ENV_ALLOWLIST if resources.env_allowlist is None else resources.env_allowlist
    )
    seen: set[str] = set()
    keys: list[str] = []
    for k in (*base_allow, *resources.pass_env):
        if k in src and k not in seen:
            seen.add(k)
            keys.append(k)
    return "NONE," + ",".join(keys) if keys else "NONE"


def default_scratch_tmp(subdir: str) -> Path:
    """Return a scratch-backed temporary directory (never under $HOME)."""
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return Path(scratch) / "tmp" / subdir
    user = os.environ.get("USER", "user")
    return Path("/tmp") / f"sb-{user}" / subdir


def _default_account() -> str | None:
    return os.environ.get("SB_ACCOUNT") or os.environ.get("SBATCH_ACCOUNT") or None


def _default_partition() -> str | None:
    return os.environ.get("SB_PARTITION") or os.environ.get("SBATCH_PARTITION") or None


@dataclasses.dataclass
class Resources:
    """Slurm allocation and container defaults for Alps GH200 jobs."""

    account: str | None = dataclasses.field(default_factory=_default_account)
    partition: str | None = dataclasses.field(default_factory=_default_partition)
    nodes: int = 1
    gpus_per_node: int = 4
    ranks_per_node: int | None = None
    cpus_per_task: int | None = None
    time: str = "01:00:00"
    exclusive: bool = True
    mpi: str | None = "pmix"
    network: str | None = "disable_rdzv_get"
    qos: str | None = None
    reservation: str | None = None
    exclude: str | None = None
    env: str | Path | None = DEFAULT_EDF
    extra_mounts: list[str] = dataclasses.field(default_factory=list)
    jit_cache: JitCacheMode = "ritom"
    env_allowlist: list[str] | None = None
    pass_env: list[str] = dataclasses.field(default_factory=list)
    inherit_env: bool = False
    sbatch_args: list[str] = dataclasses.field(default_factory=list)
    srun_args: list[str] = dataclasses.field(default_factory=list)

    def effective_ranks_per_node(self, step: Step | None = None) -> int:
        if step is not None and step.ranks_per_node is not None:
            return step.ranks_per_node
        if step is not None and isinstance(step.rank_shim, RayShim):
            return 1
        if self.ranks_per_node is not None:
            return self.ranks_per_node
        gpus = self.effective_gpus_per_node(step)
        return gpus if gpus > 0 else 1

    def effective_gpus_per_node(self, step: Step | None = None) -> int:
        if step is not None and step.gpus_per_node is not None:
            return step.gpus_per_node
        return self.gpus_per_node

    def effective_cpus_per_task(self, step: Step | None = None) -> int | None:
        if step is not None and step.cpus_per_task is not None:
            return step.cpus_per_task
        if self.cpus_per_task is not None:
            return self.cpus_per_task
        gpus = self.effective_gpus_per_node(step)
        if gpus > 0:
            ranks = self.effective_ranks_per_node(step)
            return max(1, 288 // max(1, ranks))
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "account": self.account,
            "partition": self.partition,
            "nodes": self.nodes,
            "gpus_per_node": self.gpus_per_node,
            "ranks_per_node": self.ranks_per_node,
            "cpus_per_task": self.cpus_per_task,
            "time": self.time,
            "exclusive": self.exclusive,
            "mpi": self.mpi,
            "network": self.network,
            "qos": self.qos,
            "reservation": self.reservation,
            "exclude": self.exclude,
            "env": str(self.env) if self.env is not None else None,
            "extra_mounts": list(self.extra_mounts),
            "jit_cache": self.jit_cache,
            "env_allowlist": list(self.env_allowlist) if self.env_allowlist is not None else None,
            "pass_env": list(self.pass_env),
            "inherit_env": self.inherit_env,
            "sbatch_args": list(self.sbatch_args),
            "srun_args": list(self.srun_args),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Resources:
        raw_allowlist = data.get("env_allowlist")
        return cls(
            account=data.get("account"),
            partition=data.get("partition"),
            nodes=int(data.get("nodes", 1)),
            gpus_per_node=int(data.get("gpus_per_node", 4)),
            ranks_per_node=data.get("ranks_per_node"),
            cpus_per_task=data.get("cpus_per_task"),
            time=data.get("time", "01:00:00"),
            exclusive=bool(data.get("exclusive", True)),
            mpi=data.get("mpi", "pmix"),
            network=data.get("network", "disable_rdzv_get"),
            qos=data.get("qos"),
            reservation=data.get("reservation"),
            exclude=data.get("exclude"),
            env=data.get("env"),
            extra_mounts=list(data.get("extra_mounts", [])),
            jit_cache=data.get("jit_cache", "ritom"),
            env_allowlist=list(raw_allowlist) if raw_allowlist is not None else None,
            pass_env=list(data.get("pass_env", [])),
            inherit_env=bool(data.get("inherit_env", False)),
            sbatch_args=list(data.get("sbatch_args", [])),
            srun_args=list(data.get("srun_args", [])),
        )


def build_srun_command(
    resources: Resources,
    payload: list[str],
    *,
    edf_path: Path | None = None,
    step: Step | None = None,
    job_id: str | None = None,
    nodelist: list[str] | None = None,
    include_allocation_flags: bool = False,
    use_container: bool = True,
) -> list[str]:
    """Build a clean, Alps-safe ``srun`` command argv."""
    cmd: list[str] = ["srun"]

    if job_id is not None:
        cmd.append(f"--jobid={job_id}")

    if include_allocation_flags:
        if resources.account:
            cmd.append(f"--account={resources.account}")
        if resources.partition:
            cmd.append(f"--partition={resources.partition}")
        cmd.append(f"--time={resources.time}")
        if resources.exclusive:
            cmd.append("--exclusive")
        if resources.qos:
            cmd.append(f"--qos={resources.qos}")
        if resources.reservation:
            cmd.append(f"--reservation={resources.reservation}")
        if resources.exclude:
            cmd.append(f"--exclude={resources.exclude}")

    # Node selection
    if nodelist is not None:
        num_nodes = len(nodelist)
        cmd.append(f"--nodes={num_nodes}")
        cmd.append(f"--nodelist={','.join(nodelist)}")
    elif step is not None and isinstance(step.nodes, int):
        num_nodes = step.nodes
        cmd.append(f"--nodes={num_nodes}")
    else:
        num_nodes = resources.nodes
        cmd.append(f"--nodes={num_nodes}")

    gpus = resources.effective_gpus_per_node(step)
    ranks_per_node = resources.effective_ranks_per_node(step)
    ntasks = num_nodes * ranks_per_node
    cmd += [
        f"--ntasks={ntasks}",
        f"--ntasks-per-node={ranks_per_node}",
    ]

    if gpus > 0:
        cmd.append(f"--gres=gpu:{gpus}")
    else:
        cmd.append("--gres=none")

    cpus = resources.effective_cpus_per_task(step)
    if cpus is not None:
        cmd.append(f"--cpus-per-task={cpus}")

    if step is not None and step.share_node:
        cmd += ["--overlap", "--exact"]

    if step is not None and isinstance(step.rank_shim, RayShim):
        cmd.append("--kill-on-bad-exit=1")

    if resources.mpi:
        cmd.append(f"--mpi={resources.mpi}")
    if resources.network:
        cmd.append(f"--network={resources.network}")

    extra_srun = [*resources.srun_args, *(step.srun_args if step is not None else [])]
    if not any(arg == "--export" or arg.startswith("--export=") for arg in extra_srun):
        cmd.append("--export=ALL")

    cmd.append("-l")

    if use_container and edf_path is not None:
        cmd.append(f"--environment={edf_path}")

    cmd.extend(extra_srun)

    cmd.extend(payload)
    return cmd


@dataclasses.dataclass
class Job:
    """A prepared Slurm batch job consisting of one or more unified ``Step``s."""

    name: str
    steps: list[Step]
    resources: Resources = dataclasses.field(default_factory=Resources)
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    hooks: list[Hook] = dataclasses.field(default_factory=list)
    inputs: dict[str, str] = dataclasses.field(default_factory=dict)
    run_dir: Path | None = None
    master_port: int = 29500

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError(f"Job {self.name!r} must contain at least one Step.")
        names = [s.name for s in self.steps]
        if len(names) != len(set(names)):
            raise ValueError(f"Job {self.name!r} contains duplicate step names: {names}")
        name_set = set(names)
        for step in self.steps:
            for dep in step.wait_for:
                if dep not in name_set:
                    raise ValueError(
                        f"Step {step.name!r} depends on unknown step {dep!r} (available: {names})."
                    )
        self._check_acyclic()
        self.env = {str(k): str(v) for k, v in self.env.items()}
        self.inputs = {str(k): str(v) for k, v in self.inputs.items()}
        if self.run_dir is not None:
            self.run_dir = Path(self.run_dir).expanduser().resolve()

    def _check_acyclic(self) -> None:
        deps = {s.name: list(s.wait_for) for s in self.steps}
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node: str) -> None:
            if node in visited:
                return
            if node in visiting:
                raise ValueError(f"Job {self.name!r} has a dependency cycle involving {node!r}.")
            visiting.add(node)
            for dep in deps[node]:
                dfs(dep)
            visiting.remove(node)
            visited.add(node)

        for name in deps:
            dfs(name)

    def needs_batch_runner(self) -> bool:
        """Return True when the job needs host-side ``sb _batch`` orchestration."""
        if self.hooks or len(self.steps) > 1:
            return True
        only = self.steps[0]
        return only.fn is not None or only.is_service

    def sbatch_directives(self, log_dir: Path) -> list[str]:
        res = self.resources
        flags = [f"--job-name={self.name}"]
        if res.account:
            flags.append(f"--account={res.account}")
        if res.partition:
            flags.append(f"--partition={res.partition}")
        flags += [
            f"--nodes={res.nodes}",
            f"--time={res.time}",
            f"--output={log_dir}/slurm-%j.out",
            f"--error={log_dir}/slurm-%j.err",
        ]
        if res.gpus_per_node > 0:
            flags.append(f"--gres=gpu:{res.gpus_per_node}")
        if res.exclusive:
            flags.append("--exclusive")
        if res.qos:
            flags.append(f"--qos={res.qos}")
        if res.reservation:
            flags.append(f"--reservation={res.reservation}")
        if res.exclude:
            flags.append(f"--exclude={res.exclude}")
        if not res.inherit_env and not any(
            a == "--export" or a.startswith("--export=") for a in res.sbatch_args
        ):
            flags.append("--export=NONE")
        for hook in self.hooks:
            flags.extend(hook.sbatch_flags(self))
        flags.extend(res.sbatch_args)
        return flags

    def render(self, run_dir: Path | None = None, *, reuse_existing_edf: bool = False) -> Path:
        """Materialize ``launch.sh``, optional merged EDF, step scripts, and ``job.json``."""
        target_dir = (run_dir or self.run_dir or default_scratch_tmp(f"job-{self.name}")).resolve()
        self.run_dir = target_dir
        log_dir = target_dir / "logs"
        steps_dir = target_dir / "steps"
        target_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        edf_path: Path | None = None
        existing_edf = target_dir / "environment.toml"
        if reuse_existing_edf and existing_edf.is_file():
            edf_path = existing_edf
        elif self.resources.env is not None:
            edf_path = prepare_edf(
                self.resources.env,
                output_path=existing_edf,
                extra_mounts=self.resources.extra_mounts,
                jit_cache=self.resources.jit_cache,
                inject_cache_env=True,
            )

        # Materialize any inline scripts & rank shims for every step.
        step_payloads: dict[str, list[str] | None] = {}
        for step in self.steps:
            payload = step.materialize_payload(steps_dir)
            if payload is not None and step.rank_shim is not None:
                shim_path = step.rank_shim.write(steps_dir / f"{step.name}_shim.py")
                payload = ["python3", str(shim_path), "--", *payload]
            step_payloads[step.name] = payload

        # Write versioned job.json IR (always as inspectable, replayable record).
        job_spec_path = target_dir / "job.json"
        spec_data = self.to_dict()
        spec_data["resolved_edf"] = str(edf_path) if edf_path is not None else None
        spec_data["run_dir"] = str(target_dir)
        atomic_write_json(job_spec_path, stamp_schema(spec_data, version=JOB_SCHEMA_VERSION))

        # Build flat launch.sh
        lines: list[str] = ["#!/usr/bin/env bash"]
        for flag in self.sbatch_directives(log_dir):
            lines.append(f"#SBATCH {flag}")
        lines += [
            "",
            "set -euo pipefail",
            "ulimit -c 0",
            "unset SLURM_EXPORT_ENV",
            "",
        ]
        if not self.resources.inherit_env:
            effective_allow = set(
                DEFAULT_HOST_ENV_ALLOWLIST
                if self.resources.env_allowlist is None
                else self.resources.env_allowlist
            ) | set(self.resources.pass_env)
            flat_host_step = not self.needs_batch_runner() and self.steps[0].host
            clean_path = (
                f"{Path(sys.executable).parent}:{CLEAN_SYSTEM_PATH}"
                if flat_host_step
                else CLEAN_SYSTEM_PATH
            )
            lines.append(f"export PATH={shlex.quote(clean_path)}")
            if "PWD" in effective_allow:
                lines.append('export PWD="${PWD:-$(pwd)}"')
            if "SCRATCH" in effective_allow and os.environ.get("SCRATCH"):
                lines.append(f'export SCRATCH="${{SCRATCH:-{os.environ["SCRATCH"]}}}"')
            if "EDF_IMAGESTORE" in effective_allow and os.environ.get("EDF_IMAGESTORE"):
                lines.append(
                    f'export EDF_IMAGESTORE="${{EDF_IMAGESTORE:-{os.environ["EDF_IMAGESTORE"]}}}"'
                )
        lines.append(f"export SB_RUN_DIR={shlex.quote(str(target_dir))}")
        if edf_path is not None:
            lines.append(f"export SB_EDF={shlex.quote(str(edf_path))}")
        for input_name, input_val in sorted(self.inputs.items()):
            env_key = f"SB_INPUT_{input_name.upper().replace('-', '_')}"
            lines.append(f"export {env_key}={shlex.quote(input_val)}")

        merged_env = build_cache_env(jit_cache=self.resources.jit_cache)
        merged_env.update(self.env)
        for key, val in sorted(merged_env.items()):
            if "${" in val:
                lines.append(f'export {key}="{val}"')
            else:
                lines.append(f"export {key}={shlex.quote(val)}")

        if self.needs_batch_runner():
            lines += [
                "",
                f"exec {shlex.quote(sys.executable)} -m spellbook.cli _batch {shlex.quote(str(job_spec_path))}",
            ]
        else:
            only = self.steps[0]
            payload = step_payloads[only.name]
            assert payload is not None
            for key, val in sorted(only.env.items()):
                lines.append(f"export {key}={shlex.quote(val)}")
            if only.cwd:
                lines.append(f"cd {shlex.quote(only.cwd)}")
            if only.host:
                lines += [
                    "",
                    f"exec {shlex.join(payload)}",
                ]
            else:
                lines += [
                    'export MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)}"',
                    f"export MASTER_PORT={shlex.quote(str(self.master_port))}",
                    "",
                ]
                srun_cmd = build_srun_command(
                    self.resources,
                    payload,
                    edf_path=edf_path,
                    step=only,
                )
                lines.append(f"exec {shlex.join(srun_cmd)}")

        launch_path = target_dir / "launch.sh"
        launch_path.write_text("\n".join(lines) + "\n")
        launch_path.chmod(0o755)
        return launch_path

    def submit(
        self,
        *,
        run_dir: Path | None = None,
        dry_run: bool = False,
        after_job_ids: list[str] | None = None,
        reuse_existing_edf: bool = False,
    ) -> dict[str, Any]:
        """Render ``launch.sh`` and submit it via ``sbatch --parsable``."""
        launch_path = self.render(run_dir=run_dir, reuse_existing_edf=reuse_existing_edf)
        sbatch_cmd = ["sbatch", "--parsable"]
        if not any(
            a == "--export" or a.startswith("--export=") for a in self.resources.sbatch_args
        ):
            export_arg = build_sbatch_export_arg(self.resources)
            if export_arg is not None:
                sbatch_cmd.append(f"--export={export_arg}")
        if after_job_ids:
            dep = ":".join(after_job_ids)
            sbatch_cmd.append(f"--dependency=afterok:{dep}")
        sbatch_cmd.append(str(launch_path))

        if dry_run:
            return {
                "dry_run": True,
                "name": self.name,
                "run_dir": str(self.run_dir),
                "launch_script": str(launch_path),
                "sbatch_command": sbatch_cmd,
            }

        res = subprocess.run(sbatch_cmd, capture_output=True, text=True, check=True)
        job_id = res.stdout.strip().split(";")[0]
        if not job_id.isdigit():
            raise ValueError(f"Unexpected sbatch output: {res.stdout!r}")
        return {
            "dry_run": False,
            "name": self.name,
            "job_id": job_id,
            "run_dir": str(self.run_dir),
            "launch_script": str(launch_path),
            "log_out": str(Path(str(self.run_dir)) / "logs" / f"slurm-{job_id}.out"),
            "log_err": str(Path(str(self.run_dir)) / "logs" / f"slurm-{job_id}.err"),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "steps": [s.to_dict() for s in self.steps],
            "resources": self.resources.to_dict(),
            "env": dict(self.env),
            "hooks": [h.to_dict() for h in self.hooks],
            "inputs": dict(self.inputs),
            "run_dir": str(self.run_dir) if self.run_dir is not None else None,
            "master_port": self.master_port,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Job:
        migrated = migrate_job(data)
        return cls(
            name=migrated["name"],
            steps=[Step.from_dict(s) for s in migrated["steps"]],
            resources=Resources.from_dict(migrated.get("resources", {})),
            env=dict(migrated.get("env", {})),
            hooks=[Hook.from_dict(h) for h in migrated.get("hooks", [])],
            inputs=dict(migrated.get("inputs", {})),
            run_dir=Path(migrated["run_dir"]) if migrated.get("run_dir") else None,
            master_port=int(migrated.get("master_port", 29500)),
        )


def run_ephemeral(
    command: list[str],
    *,
    resources: Resources | None = None,
    alloc_job_id: str | None = None,
    env: dict[str, str] | None = None,
    dry_run: bool = False,
    capture_log: bool = True,
) -> dict[str, Any]:
    """Run a throwaway ``srun`` command (Layer 1 only — zero experiment-store clutter)."""
    res = resources or Resources()
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    ephemeral_dir = default_scratch_tmp("sb-ephemeral")
    edf_path: Path | None = None
    if res.env is not None:
        edf_path = prepare_edf(
            res.env,
            output_path=ephemeral_dir / f"edf-{stamp}-{os.getpid()}.toml",
            extra_mounts=res.extra_mounts,
            jit_cache=res.jit_cache,
            inject_cache_env=True,
        )

    srun_cmd = build_srun_command(
        res,
        command,
        edf_path=edf_path,
        job_id=alloc_job_id,
        include_allocation_flags=(alloc_job_id is None),
    )

    if dry_run:
        return {
            "dry_run": True,
            "alloc_job_id": alloc_job_id,
            "edf": str(edf_path) if edf_path is not None else None,
            "command": srun_cmd,
        }

    extra_env = build_cache_env(jit_cache=res.jit_cache, job_tag=alloc_job_id or str(os.getpid()))
    if env:
        extra_env.update(env)
    proc_env = build_clean_host_env(
        allowlist=res.env_allowlist,
        pass_env=res.pass_env,
        extra=extra_env,
        keep_slurm=(alloc_job_id is None),
        inherit_env=res.inherit_env,
    )

    log_path: Path | None = None
    start = time.monotonic()
    if capture_log:
        ephemeral_dir.mkdir(parents=True, exist_ok=True)
        log_path = ephemeral_dir / f"run-{stamp}-{os.getpid()}.log"
        with log_path.open("w") as log_fh:
            proc = subprocess.Popen(
                srun_cmd,
                env=proc_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                log_fh.write(line)
            rc = proc.wait()
    else:
        rc = subprocess.run(srun_cmd, env=proc_env, check=False).returncode

    return {
        "dry_run": False,
        "exit_code": rc,
        "duration_s": round(time.monotonic() - start, 2),
        "alloc_job_id": alloc_job_id,
        "edf": str(edf_path) if edf_path is not None else None,
        "log_path": str(log_path) if log_path is not None else None,
        "command": srun_cmd,
    }


def _alloc_state_file() -> Path:
    return default_scratch_tmp("sb-allocs") / "allocs.json"


def _load_allocs() -> dict[str, dict[str, Any]]:
    path = _alloc_state_file()
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def _save_allocs(data: dict[str, dict[str, Any]]) -> None:
    path = _alloc_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def alloc_start(
    *,
    resources: Resources | None = None,
    name: str = "sb-alloc",
    wait_ready: bool = True,
    wait_timeout: float = 600.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Start a reusable long-lived interactive Slurm allocation via ``sbatch sleep infinity``."""
    res = resources or Resources(time="05:00:00")
    alloc_dir = default_scratch_tmp("sb-allocs")
    alloc_dir.mkdir(parents=True, exist_ok=True)

    sbatch_cmd = [
        "sbatch",
        "--parsable",
        f"--job-name={name}",
    ]
    if res.account:
        sbatch_cmd.append(f"--account={res.account}")
    if res.partition:
        sbatch_cmd.append(f"--partition={res.partition}")
    sbatch_cmd += [
        f"--nodes={res.nodes}",
        f"--time={res.time}",
        f"--output={alloc_dir}/alloc-%j.out",
        f"--error={alloc_dir}/alloc-%j.err",
    ]
    if res.gpus_per_node > 0:
        sbatch_cmd.append(f"--gres=gpu:{res.gpus_per_node}")
    if res.exclusive:
        sbatch_cmd.append("--exclusive")
    if res.qos:
        sbatch_cmd.append(f"--qos={res.qos}")
    if res.reservation:
        sbatch_cmd.append(f"--reservation={res.reservation}")
    if res.exclude:
        sbatch_cmd.append(f"--exclude={res.exclude}")
    if not res.inherit_env and not any(
        a == "--export" or a.startswith("--export=") for a in res.sbatch_args
    ):
        sbatch_cmd.append("--export=NONE")
    sbatch_cmd.extend(res.sbatch_args)
    sbatch_cmd += ["--wrap", "sleep infinity"]

    if dry_run:
        return {"dry_run": True, "name": name, "command": sbatch_cmd}

    submit = subprocess.run(sbatch_cmd, capture_output=True, text=True, check=True)
    job_id = submit.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise ValueError(f"Unexpected sbatch output: {submit.stdout!r}")

    state = "PENDING"
    if wait_ready:
        deadline = time.monotonic() + wait_timeout
        while time.monotonic() < deadline:
            sq = subprocess.run(
                ["squeue", "-h", "-j", job_id, "-o", "%T"],
                capture_output=True,
                text=True,
                check=False,
            )
            state = sq.stdout.strip() or "UNKNOWN"
            if state == "RUNNING":
                break
            if state in {"CANCELLED", "FAILED", "TIMEOUT", "COMPLETED", "UNKNOWN"}:
                raise RuntimeError(f"Allocation {job_id} entered terminal state: {state}")
            time.sleep(2)
        else:
            raise TimeoutError(
                f"Timed out waiting for allocation {job_id} to start (state={state})."
            )

    record = {
        "job_id": job_id,
        "name": name,
        "state": state,
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "resources": res.to_dict(),
    }
    allocs = _load_allocs()
    allocs[job_id] = record
    _save_allocs(allocs)
    return record


def alloc_stop(job_id: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Cancel a reusable Slurm allocation and remove it from local tracking."""
    cmd = ["scancel", job_id]
    if dry_run:
        return {"dry_run": True, "job_id": job_id, "command": cmd}
    subprocess.run(cmd, check=False)
    allocs = _load_allocs()
    allocs.pop(job_id, None)
    _save_allocs(allocs)
    return {"dry_run": False, "job_id": job_id, "stopped": True}


def alloc_list() -> list[dict[str, Any]]:
    """Return tracked interactive allocations with live Slurm state when available."""
    allocs = _load_allocs()
    if not allocs:
        return []
    job_ids = ",".join(allocs.keys())
    sq = subprocess.run(
        ["squeue", "-h", "-j", job_ids, "-o", "%i %T %N %L"],
        capture_output=True,
        text=True,
        check=False,
    )
    live: dict[str, tuple[str, str, str]] = {}
    if sq.returncode == 0:
        for line in sq.stdout.splitlines():
            parts = line.split(None, 3)
            if len(parts) >= 2:
                live[parts[0]] = (
                    parts[1],
                    parts[2] if len(parts) > 2 else "",
                    parts[3] if len(parts) > 3 else "",
                )
    results: list[dict[str, Any]] = []
    for jid, rec in allocs.items():
        entry = dict(rec)
        if jid in live:
            entry["state"], entry["nodelist"], entry["time_left"] = live[jid]
        else:
            entry["state"] = "ENDED"
        results.append(entry)
    return results
