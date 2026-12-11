"""Host-side ``sb _batch`` orchestration loop and ``BatchContext``.

Runs on the compute batch host node (outside the container). Executes hooks,
manages sequential and concurrent ``Step``s (host bash, host Python ``fn``, or
container ``srun``), polls service readiness probes, and handles signals cleanly.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from spellbook.runner.edf import build_cache_env
from spellbook.runner.slurm import Job, build_clean_host_env, build_srun_command
from spellbook.runner.step import FileReady, HttpReady, ReadyCheck, Step, TcpReady, load_symbol
from spellbook.schema import JOB_SCHEMA_VERSION, check_schema_version


def _resolve_allocated_nodes() -> list[str]:
    nodelist = os.environ.get("SLURM_NODELIST", "").strip()
    if not nodelist:
        return ["localhost"]
    try:
        res = subprocess.run(
            ["scontrol", "show", "hostnames", nodelist],
            capture_output=True,
            text=True,
            check=True,
        )
        nodes = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        return nodes or ["localhost"]
    except (FileNotFoundError, subprocess.CalledProcessError):
        return [nodelist]


def _probe_once(check: ReadyCheck, *, host: str, run_dir: Path) -> bool:
    if isinstance(check, FileReady):
        target = Path(check.path.format(run_dir=str(run_dir)))
        return target.is_file() and target.stat().st_size > 0
    if isinstance(check, TcpReady):
        target_host = check.host or host
        try:
            with socket.create_connection((target_host, check.port), timeout=2.0):
                return True
        except OSError:
            return False
    if isinstance(check, HttpReady):
        url = check.url
        if url.startswith(":"):
            url = f"http://{host}{url}"
        else:
            url = url.format(host=host, run_dir=str(run_dir))
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                return 200 <= int(resp.status) < 300
        except Exception:  # noqa: BLE001
            return False
    raise TypeError(f"Unsupported ready check: {check!r}")


class BatchContext:
    """Runtime handle passed to Hooks and user host ``fn(ctx)`` steps."""

    def __init__(self, job: Job, *, edf_path: Path | None = None) -> None:
        self.job = job
        self.run_dir = (job.run_dir or Path.cwd()).resolve()
        self.steps_dir = self.run_dir / "steps"
        self.edf_path = edf_path
        self.slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")
        self.nodes = _resolve_allocated_nodes()
        self.master_addr = os.environ.get("MASTER_ADDR") or self.nodes[0]
        self.inputs = dict(job.inputs)
        self.artifacts: dict[str, str] = {}
        self.active_procs: dict[str, subprocess.Popen[Any]] = {}
        self._lock = threading.Lock()
        self._signal_received: int | None = None
        self.signaled: bool = False
        self.requeued: bool = False
        self._log_path = self.run_dir / "logs" / f"slurm-{self.slurm_job_id}.out"

    @property
    def log_path(self) -> Path:
        return self._log_path

    def log(self, message: str) -> None:
        print(message, flush=True)

    def record_artifact(self, name: str, path: str | Path) -> None:
        self.artifacts[name] = str(path)

    def resolve_step_nodes(self, step: Step) -> list[str] | None:
        if isinstance(step.nodes, list):
            resolved: list[str] = []
            for idx in step.nodes:
                if idx < 0 or idx >= len(self.nodes):
                    raise IndexError(
                        f"Step {step.name!r} requested node index {idx}, "
                        f"but allocation only has {len(self.nodes)} node(s): {self.nodes}"
                    )
                resolved.append(self.nodes[idx])
            return resolved
        return None

    def base_env(
        self, extra: dict[str, str] | None = None, *, for_host: bool = False
    ) -> dict[str, str]:
        declared = build_cache_env(
            jit_cache=self.job.resources.jit_cache,
            job_tag=self.slurm_job_id if self.slurm_job_id != "local" else str(os.getpid()),
        )
        declared["SB_RUN_DIR"] = str(self.run_dir)
        if self.edf_path is not None:
            declared["SB_EDF"] = str(self.edf_path)
        declared["MASTER_ADDR"] = self.master_addr
        declared["MASTER_PORT"] = str(self.job.master_port)
        for k, v in self.inputs.items():
            declared[f"SB_INPUT_{k.upper().replace('-', '_')}"] = v
        declared.update(self.job.env)
        if extra:
            declared.update(extra)
        return build_clean_host_env(
            allowlist=self.job.resources.env_allowlist,
            pass_env=self.job.resources.pass_env,
            extra=declared,
            keep_slurm=True,
            inherit_env=self.job.resources.inherit_env,
            include_venv_bin=for_host,
        )

    def _build_step_argv(self, step: Step, *, use_container: bool = True) -> list[str]:
        payload = step.materialize_payload(self.steps_dir)
        if payload is None:
            raise ValueError(f"Step {step.name!r} is a Python fn step, not a subprocess payload.")
        if step.rank_shim is not None:
            shim_path = step.rank_shim.write(self.steps_dir / f"{step.name}_shim.py")
            payload = ["python3", str(shim_path), "--", *payload]
        if step.host:
            return payload
        nodelist = self.resolve_step_nodes(step)
        cmd = build_srun_command(
            self.job.resources,
            payload,
            edf_path=self.edf_path,
            step=step,
            nodelist=nodelist,
            use_container=use_container,
        )
        for hook in self.job.hooks:
            cmd = hook.wrap_srun(cmd, step, self)
        return cmd

    def srun(
        self,
        command: list[str] | None = None,
        *,
        bash: str | None = None,
        python: str | None = None,
        name: str = "inline",
        nodes: int | list[int] | None = None,
        gpus_per_node: int | None = None,
        ranks_per_node: int | None = None,
        cpus_per_task: int | None = None,
        share_node: bool = False,
        env: dict[str, str] | None = None,
        use_container: bool = True,
        check: bool = True,
        timeout: float | None = None,
    ) -> int:
        """Run one ``srun`` step synchronously from a Hook or user host ``fn(ctx)``."""
        step = Step(
            name=name,
            command=command,
            bash=bash,
            python=python,
            nodes=nodes,
            gpus_per_node=gpus_per_node,
            ranks_per_node=ranks_per_node,
            cpus_per_task=cpus_per_task,
            share_node=share_node,
            env=env or {},
        )
        cmd = self._build_step_argv(step, use_container=use_container)
        proc = subprocess.Popen(cmd, env=self.base_env(step.env), cwd=step.cwd)
        key = f"inline-{name}-{proc.pid}"
        with self._lock:
            self.active_procs[key] = proc
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            rc = 124
        finally:
            with self._lock:
                self.active_procs.pop(key, None)
        if check and rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
        return rc

    def sh(self, script: str, *, check: bool = True, env: dict[str, str] | None = None) -> int:
        """Run inline bash directly on the compute host node."""
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            env=self.base_env(env, for_host=True),
            check=False,
        )
        if check and res.returncode != 0:
            raise subprocess.CalledProcessError(res.returncode, ["bash", "-c", script])
        return res.returncode

    def terminate_steps(self, grace_sec: float = 30.0) -> None:
        """Send SIGTERM to all active step subprocesses, escalating to SIGKILL after ``grace_sec``."""
        with self._lock:
            procs = list(self.active_procs.values())
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + grace_sec
        for proc in procs:
            remaining = max(0.0, deadline - time.monotonic())
            if proc.poll() is None:
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=5.0)
                    except OSError:
                        pass

    def install_signals(self) -> None:
        """Install async-safe signal handlers (actual teardown runs on the main loop)."""

        def _handler(signum: int, _frame: Any) -> None:
            # Never acquire locks or run subprocesses inside a Python signal handler.
            self._signal_received = signum
            self.signaled = True

        sigs: set[int] = {int(signal.SIGUSR1), int(signal.SIGTERM), int(signal.SIGINT)}
        for hook in self.job.hooks:
            sig_name = getattr(hook, "signal_name", None)
            if isinstance(sig_name, str):
                custom_sig = getattr(signal, f"SIG{sig_name}", None)
                if custom_sig is not None:
                    sigs.add(int(custom_sig))

        for sig in sigs:
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass

    def _handle_pending_signal(self) -> int | None:
        """Dispatch hooks and terminate steps on the main thread when a signal was caught."""
        signum = self._signal_received
        if signum is None:
            return None
        self._signal_received = None
        for hook in self.job.hooks:
            try:
                hook.on_signal(signum, self)
            except Exception as exc:  # noqa: BLE001
                self.log(f"[sb _batch] on_signal hook error: {exc}")
        self.terminate_steps(grace_sec=15.0)
        return 128 + signum

    def _run_fn_step(self, step: Step, done_rcs: dict[str, int]) -> None:
        assert step.fn is not None
        fn = load_symbol(step.fn) if isinstance(step.fn, str) else step.fn
        try:
            result = fn(self)
            done_rcs[step.name] = int(result) if isinstance(result, int) else 0
        except Exception as exc:  # noqa: BLE001
            self.log(f"[sb _batch] host fn step {step.name!r} failed: {exc}")
            done_rcs[step.name] = 1

    def run_steps(self) -> int:
        """Execute all ``job.steps`` respecting ``wait_for``, ``ready``, and ``critical``."""
        pending = {s.name: s for s in self.job.steps}
        running_procs: dict[str, tuple[Step, subprocess.Popen[Any]]] = {}
        running_threads: dict[str, tuple[Step, threading.Thread]] = {}
        fn_rcs: dict[str, int] = {}
        ready_steps: set[str] = set()
        finished_ok: set[str] = set()
        service_started_at: dict[str, float] = {}
        service_next_probe: dict[str, float] = {}
        service_host: dict[str, str] = {}
        final_rc = 0
        aborting = False

        while pending or running_procs or running_threads:
            # 0. Handle any signal received asynchronously on the main thread (no lock deadlock).
            sig_rc = self._handle_pending_signal()
            if sig_rc is not None:
                final_rc = sig_rc
                aborting = True

            # 1. Reap finished subprocesses
            for name in list(running_procs):
                step, proc = running_procs[name]
                rc = proc.poll()
                if rc is None:
                    continue
                running_procs.pop(name)
                with self._lock:
                    self.active_procs.pop(name, None)
                if step.is_service:
                    # A critical service exiting (even with rc=0) tears down the group.
                    if step.critical and not aborting:
                        self.log(
                            f"[sb _batch] critical service {name!r} exited (rc={rc}); stopping group."
                        )
                        final_rc = rc if rc != 0 else 1
                        aborting = True
                else:
                    if rc == 0:
                        finished_ok.add(name)
                        ready_steps.add(name)
                    else:
                        self.log(f"[sb _batch] step {name!r} failed with exit code {rc}.")
                        if step.critical and not aborting:
                            final_rc = rc
                            aborting = True
                        elif not step.critical:
                            ready_steps.add(name)

            # 2. Reap finished host fn threads
            for name in list(running_threads):
                step, thread = running_threads[name]
                if thread.is_alive():
                    continue
                running_threads.pop(name)
                rc = fn_rcs.get(name, 1)
                if rc == 0:
                    finished_ok.add(name)
                    ready_steps.add(name)
                else:
                    if step.critical:
                        final_rc = rc
                        aborting = True
                    else:
                        ready_steps.add(name)

            # 3. Poll readiness probes for running services (respecting ready.interval & step.critical)
            now = time.monotonic()
            for name, (step, proc) in list(running_procs.items()):
                if not step.is_service or name in ready_steps:
                    continue
                assert step.ready is not None
                if now < service_next_probe.get(name, 0.0):
                    continue
                service_next_probe[name] = now + max(0.05, float(step.ready.interval))
                if _probe_once(step.ready, host=service_host[name], run_dir=self.run_dir):
                    self.log(f"[sb _batch] service {name!r} is ready.")
                    ready_steps.add(name)
                elif now - service_started_at[name] > step.ready.timeout:
                    self.log(
                        f"[sb _batch] service {name!r} readiness timed out after {step.ready.timeout}s."
                    )
                    if step.critical:
                        final_rc = 1
                        aborting = True
                    else:
                        try:
                            proc.terminate()
                        except OSError:
                            pass

            # 4. Abort if signaled or a critical failure occurred
            if aborting or self.signaled:
                pending.clear()
                self.terminate_steps(grace_sec=15.0)
                for _name, (_step, thread) in list(running_threads.items()):
                    thread.join(timeout=5.0)
                running_procs.clear()
                running_threads.clear()
                if self.signaled and final_rc == 0:
                    final_rc = 128 + int(signal.SIGTERM)
                break

            # 5. Launch any pending steps whose wait_for dependencies are satisfied
            launched = False
            for name in list(pending):
                step = pending[name]
                if not all(dep in ready_steps for dep in step.wait_for):
                    continue
                pending.pop(name)
                launched = True
                if step.fn is not None:
                    thread = threading.Thread(
                        target=self._run_fn_step,
                        args=(step, fn_rcs),
                        name=f"sb-fn-{name}",
                        daemon=True,
                    )
                    running_threads[name] = (step, thread)
                    thread.start()
                else:
                    cmd = self._build_step_argv(step)
                    proc = subprocess.Popen(
                        cmd, env=self.base_env(step.env, for_host=step.host), cwd=step.cwd
                    )
                    with self._lock:
                        self.active_procs[name] = proc
                    running_procs[name] = (step, proc)
                    if step.is_service:
                        service_started_at[name] = time.monotonic()
                        service_next_probe[name] = 0.0
                        nodelist = self.resolve_step_nodes(step)
                        service_host[name] = nodelist[0] if nodelist else self.master_addr

            # 6. If no pending steps remain and only background services are running,
            #    and there was at least one finite step that succeeded, shut services down cleanly.
            has_finite_steps = any(not s.is_service for s in self.job.steps)
            only_services_left = (
                not pending
                and not running_threads
                and bool(running_procs)
                and all(step.is_service for step, _ in running_procs.values())
            )
            if has_finite_steps and only_services_left:
                self.log("[sb _batch] all finite steps completed; shutting down services.")
                self.terminate_steps(grace_sec=15.0)
                running_procs.clear()
                break

            # 7. Prevent 100% CPU spin if pending steps wait on a dead/unresolvable dependency.
            if not launched and not running_procs and not running_threads and pending:
                blocked = ", ".join(sorted(pending))
                self.log(
                    f"[sb _batch] unresolvable wait_for dependencies for pending steps: {blocked}"
                )
                if any(s.critical for s in pending.values()):
                    final_rc = final_rc or 1
                break

            if not launched and (running_procs or running_threads):
                time.sleep(0.1)

        return final_rc


def run_batch(job_spec_path: Path) -> int:
    """Entrypoint executed on the compute batch host node by ``sb _batch``."""
    data = check_schema_version(
        json.loads(job_spec_path.read_text()),
        kind="job.json",
        current_version=JOB_SCHEMA_VERSION,
    )
    job = Job.from_dict(data)
    edf_str = data.get("resolved_edf")
    edf_path = Path(edf_str) if edf_str else None
    ctx = BatchContext(job, edf_path=edf_path)
    ctx.install_signals()

    rc = 0
    ran_pre: list[Any] = []
    try:
        for hook in job.hooks:
            hook.pre_step(ctx)
            ran_pre.append(hook)
        rc = ctx.run_steps()
    except Exception as exc:  # noqa: BLE001
        ctx.log(f"[sb _batch] error: {exc}")
        rc = 1
    finally:
        for hook in reversed(ran_pre):
            try:
                hook.post_step(rc, ctx)
            except Exception as exc:  # noqa: BLE001
                ctx.log(f"[sb _batch] post_step hook error: {exc}")
    return rc
