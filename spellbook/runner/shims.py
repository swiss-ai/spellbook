"""Opt-in, stdlib-only single-file rank shims executed inside container ranks.

Shims never import ``spellbook`` inside the container. They are written as small
self-contained Python files under ``$RUN_DIR/steps/`` and ``os.execvp`` into the
real workload process.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class NsysProfile:
    """Nsight Systems profiling wrapper applied per selected rank inside the container."""

    output_dir: str | None = None
    ranks: tuple[int, ...] | list[int] | None = None
    trace: str = "cuda,nvtx,osrt"
    capture_range: str | None = "cudaProfilerApi"
    capture_range_end: str = "stop"
    cuda_graph_trace: str = "node"
    pytorch: str = "autograd-nvtx"
    python_sampling: bool = False
    nic_metrics: bool = False
    tmpdir: str | None = None
    extra_args: tuple[str, ...] | list[str] = ()
    raw_args: tuple[str, ...] | list[str] | None = None

    def __post_init__(self) -> None:
        if self.ranks is not None:
            object.__setattr__(self, "ranks", tuple(int(r) for r in self.ranks))
        object.__setattr__(self, "extra_args", tuple(str(a) for a in self.extra_args))
        if self.raw_args is not None:
            object.__setattr__(self, "raw_args", tuple(str(a) for a in self.raw_args))

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "ranks": list(self.ranks) if self.ranks is not None else None,
            "trace": self.trace,
            "capture_range": self.capture_range,
            "capture_range_end": self.capture_range_end,
            "cuda_graph_trace": self.cuda_graph_trace,
            "pytorch": self.pytorch,
            "python_sampling": self.python_sampling,
            "nic_metrics": self.nic_metrics,
            "tmpdir": self.tmpdir,
            "extra_args": list(self.extra_args),
            "raw_args": list(self.raw_args) if self.raw_args is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> NsysProfile | None:
        if data is None:
            return None
        return cls(
            output_dir=data.get("output_dir"),
            ranks=data.get("ranks"),
            trace=str(data.get("trace", "cuda,nvtx,osrt")),
            capture_range=data.get("capture_range", "cudaProfilerApi"),
            capture_range_end=str(data.get("capture_range_end", "stop")),
            cuda_graph_trace=str(data.get("cuda_graph_trace", "node")),
            pytorch=str(data.get("pytorch", "autograd-nvtx")),
            python_sampling=bool(data.get("python_sampling", False)),
            nic_metrics=bool(data.get("nic_metrics", False)),
            tmpdir=data.get("tmpdir"),
            extra_args=list(data.get("extra_args", [])),
            raw_args=data.get("raw_args"),
        )


@dataclasses.dataclass(frozen=True)
class Debugpy:
    """Attach ``python -m debugpy --listen 0.0.0.0:<port+rank>`` on selected rank(s)."""

    port: int = 5678
    ranks: tuple[int, ...] | list[int] | None = (0,)
    wait_for_client: bool = True

    def __post_init__(self) -> None:
        if self.ranks is not None:
            object.__setattr__(self, "ranks", tuple(int(r) for r in self.ranks))

    def to_dict(self) -> dict[str, Any]:
        return {
            "port": self.port,
            "ranks": list(self.ranks) if self.ranks is not None else None,
            "wait_for_client": self.wait_for_client,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Debugpy | None:
        if data is None:
            return None
        return cls(
            port=int(data.get("port", 5678)),
            ranks=data.get("ranks"),
            wait_for_client=bool(data.get("wait_for_client", True)),
        )


@dataclasses.dataclass(frozen=True)
class TorchDistShim:
    """Normalize Slurm rank env vars, optional NUMA bind, per-rank /tmp caches, nsys, and debugpy."""

    numa_bind: bool = False
    numa_membind: str | None = None
    tmp_cache: bool = False
    master_port: int = 29500
    nsys: NsysProfile | None = None
    debugpy: Debugpy | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "torch_dist",
            "numa_bind": self.numa_bind,
            "numa_membind": self.numa_membind,
            "tmp_cache": self.tmp_cache,
            "master_port": self.master_port,
            "nsys": self.nsys.to_dict() if self.nsys is not None else None,
            "debugpy": self.debugpy.to_dict() if self.debugpy is not None else None,
        }

    def render(self) -> str:
        nsys_cfg = self.nsys.to_dict() if self.nsys is not None else None
        debugpy_cfg = self.debugpy.to_dict() if self.debugpy is not None else None
        return f'''#!/usr/bin/env python3
"""Auto-generated stdlib-only rank shim (TorchDistShim)."""
import os
import shlex
import shutil
import sys

rank = os.environ.get("SLURM_PROCID", "0")
rank_int = int(rank)
local_rank = os.environ.get("SLURM_LOCALID", "0")
world_size = os.environ.get("SLURM_NTASKS", "1")
node_rank = os.environ.get("SLURM_NODEID", "0")
job_id = os.environ.get("SLURM_JOB_ID", "local")

os.environ.setdefault("RANK", rank)
os.environ.setdefault("LOCAL_RANK", local_rank)
os.environ.setdefault("WORLD_SIZE", world_size)
os.environ.setdefault("NODE_RANK", node_rank)
os.environ.setdefault("MASTER_PORT", "{self.master_port}")

if {self.tmp_cache!r}:
    rank_tmp = f"/tmp/sb-cache-{{job_id}}-r{{local_rank}}"
    for env_key, subdir in (
        ("TMPDIR", "tmp"),
        ("HF_MODULES_CACHE", "hf_modules"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TRITON_HOME", "triton-home"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TORCH_EXTENSIONS_DIR", "extensions"),
        ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
        ("DG_JIT_CACHE_DIR", "deep-gemm"),
    ):
        target = os.path.join(rank_tmp, subdir)
        os.makedirs(target, exist_ok=True)
        os.environ[env_key] = target

try:
    sep = sys.argv.index("--")
except ValueError:
    raise SystemExit("rank_shim: missing '--' separator before target command")
cmd = list(sys.argv[sep + 1 :])
if not cmd:
    raise SystemExit("rank_shim: empty target command")

debugpy_cfg = {debugpy_cfg!r}
if debugpy_cfg is not None:
    d_ranks = debugpy_cfg["ranks"]
    if d_ranks is None or rank_int in d_ranks:
        listen_port = int(debugpy_cfg["port"]) + rank_int
        debug_args = ["-m", "debugpy", "--listen", f"0.0.0.0:{{listen_port}}"]
        if debugpy_cfg["wait_for_client"]:
            debug_args.append("--wait-for-client")
        os.environ["SB_DEBUGPY_ARGS"] = shlex.join(debug_args)
        if os.path.basename(cmd[0]).startswith("python"):
            cmd = [cmd[0], *debug_args, *cmd[1:]]

nsys_cfg = {nsys_cfg!r}
if nsys_cfg is not None:
    os.environ.setdefault("NVTE_NVTX_ENABLED", "1")
    n_ranks = nsys_cfg["ranks"]
    if n_ranks is None or rank_int in n_ranks:
        run_dir = os.environ.get("SB_RUN_DIR", ".")
        out_dir = nsys_cfg["output_dir"] or os.path.join(run_dir, "outputs", "nsys")
        os.makedirs(out_dir, exist_ok=True)
        nsys_tmp = nsys_cfg["tmpdir"] or f"/tmp/sb-nsys-{{job_id}}-r{{local_rank}}"
        os.makedirs(nsys_tmp, exist_ok=True)
        os.environ["NSYS_TMPDIR"] = nsys_tmp
        out_prefix = os.path.join(out_dir, f"nsys-job{{job_id}}-rank{{rank}}")
        if nsys_cfg["raw_args"] is not None:
            nsys_cmd = ["nsys", "profile", *nsys_cfg["raw_args"], "-o", out_prefix]
        else:
            nsys_cmd = [
                "nsys",
                "profile",
                "--sample=none",
                "--cpuctxsw=none",
                "-t",
                nsys_cfg["trace"],
                f"--cuda-graph-trace={{nsys_cfg['cuda_graph_trace']}}",
                f"--pytorch={{nsys_cfg['pytorch']}}",
                f"--python-sampling={{'true' if nsys_cfg['python_sampling'] else 'false'}}",
                f"--nic-metrics={{'true' if nsys_cfg['nic_metrics'] else 'false'}}",
                "--stats=false",
                "-f",
                "true",
                "-x",
                "true",
            ]
            if nsys_cfg["capture_range"]:
                nsys_cmd += [
                    f"--capture-range={{nsys_cfg['capture_range']}}",
                    f"--capture-range-end={{nsys_cfg['capture_range_end']}}",
                ]
            nsys_cmd += [*nsys_cfg["extra_args"], "-o", out_prefix]
        cmd = [*nsys_cmd, *cmd]

numa_membind = {self.numa_membind!r}
if {self.numa_bind!r} and shutil.which("numactl"):
    membind = numa_membind if numa_membind is not None else local_rank
    cmd = ["numactl", f"--cpunodebind={{local_rank}}", f"--membind={{membind}}", *cmd]

os.execvp(cmd[0], cmd)
'''

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render())
        path.chmod(0o755)
        return path


@dataclasses.dataclass(frozen=True)
class RayShim:
    """Coordinate a single-srun Ray cluster on Alps GH200 (NeMo-RL compatible).

    Encodes the hard-won Alps/GH200 fixes:
    - Keeps all Ray nodes in one ``srun`` step (shared Slingshot VNI, ``--kill-on-bad-exit=1``).
    - Reads Slurm rank vars, then strips ``SLURM_*`` / ``PMI*`` / ``PMIX*`` / ``MPI*`` / ``OMPI*``
      so launcher rank topology never leaks into Ray actors.
    - Generates and validates ``NRL_GPU_CPU_AFFINITY_FILE`` from ``nvidia-smi topo -m``
      and launches ``ray start`` under ``numactl --membind=0-3`` (CPU DRAM nodes).
    - Resets stale Ray sessions before start, publishes ``ray-address.txt`` only after
      head GCS answers ``ray status``, waits for all nodes + GPUs, runs the driver on rank 0,
      propagates ``driver-exit.txt`` atomically, and stops Ray cleanly on exit/signal.
    """

    port: int = 6379
    gpus_per_node: int = 4
    numa_membind: str | None = "0-3"
    gpu_affinity_map: bool = True
    tmp_cache: bool = True
    strip_mpi_slurm_env: bool = True
    min_worker_port: int | None = 2000
    max_worker_port: int | None = 2999
    ready_timeout: int = 900

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "ray",
            "port": self.port,
            "gpus_per_node": self.gpus_per_node,
            "numa_membind": self.numa_membind,
            "gpu_affinity_map": self.gpu_affinity_map,
            "tmp_cache": self.tmp_cache,
            "strip_mpi_slurm_env": self.strip_mpi_slurm_env,
            "min_worker_port": self.min_worker_port,
            "max_worker_port": self.max_worker_port,
            "ready_timeout": self.ready_timeout,
        }

    def render(self) -> str:
        return f'''#!/usr/bin/env python3
"""Auto-generated stdlib-only Ray cluster shim (RayShim)."""
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

# 1. Capture Slurm topology before stripping launcher rank variables.
proc_id = int(os.environ.get("SLURM_PROCID", "0"))
job_id = os.environ.get("SLURM_JOB_ID", "local")
total_nodes = int(os.environ.get("SLURM_NNODES", "1"))
gpus_per_node = {self.gpus_per_node}
total_gpus = total_nodes * gpus_per_node
cpus = os.environ.get("SLURM_CPUS_PER_TASK", str(os.cpu_count() or 1))
run_dir = Path(os.environ.get("SB_RUN_DIR", ".")).resolve()
run_dir.mkdir(parents=True, exist_ok=True)
ray_state_dir = run_dir / f"ray-{{job_id}}"
ray_state_dir.mkdir(parents=True, exist_ok=True)
ray_tmpdir = Path(f"/tmp/sb-ray-{{job_id}}")
cache_root = Path(f"/tmp/sb-ray-cache-{{job_id}}")

# Clean shell/SSH variables that break worker shells.
for noisy in ("BASH_ENV", "SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
    os.environ.pop(noisy, None)

# Per-node RAM-backed compiler/JIT caches & NeMo-RL / Ray defaults.
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NRL_REFIT_BUFFER_MEMORY_RATIO", "0.005")
os.environ.setdefault("NRL_REFIT_NUM_BUFFERS", "1")

if {self.tmp_cache!r}:
    for env_key, subdir in (
        ("CUDA_CACHE_PATH", "cuda"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TRITON_HOME", "triton-home"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TORCH_EXTENSIONS_DIR", "extensions"),
        ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
        ("DG_JIT_CACHE_DIR", "deep-gemm"),
        ("MEGATRON_CONFIG_LOCK_DIR", "megatron-config-locks"),
    ):
        target = cache_root / subdir
        target.mkdir(parents=True, exist_ok=True)
        os.environ[env_key] = str(target)

# Copy image source provenance on rank 0 when present (alps-extended-images convention).
if proc_id == 0:
    for fname in ("source-provenance.txt", "applied-patches.txt"):
        src = Path("/opt/alps") / fname
        dst = run_dir / f"image-{{fname}}"
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)

# 2. Generate and validate GH200 GPU->CPU NUMA affinity map before starting Ray.
if {self.gpu_affinity_map!r} and shutil.which("nvidia-smi"):
    if os.environ.get("NRL_DISABLE_NUMA_BINDING") == "1" or os.environ.get("NRL_DISABLE_NUMA_MEMBIND") == "1":
        raise SystemExit("Strict NUMA binding requires NRL_DISABLE_NUMA_BINDING and NRL_DISABLE_NUMA_MEMBIND unset.")
    topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=True)
    (ray_state_dir / f"topology-{{proc_id}}.txt").write_text(topo.stdout)
    lines = []
    for raw_line in topo.stdout.splitlines():
        parts = raw_line.split()
        if len(parts) < 3 or not re.fullmatch(r"GPU\\d+", parts[0]):
            continue
        gpu = parts[0][3:]
        numa_node = re.split(r"[,-]", parts[-2])[0]
        if not numa_node.isdigit():
            raise SystemExit(f"Cannot parse NUMA node from nvidia-smi topo line: {{raw_line!r}}")
        cpulist_path = Path(f"/sys/devices/system/node/node{{numa_node}}/cpulist")
        cpulist = cpulist_path.read_text().strip() if cpulist_path.is_file() else ""
        if not cpulist:
            raise SystemExit(f"GPU {{gpu}} has no CPU NUMA affinity (node {{numa_node}}).")
        if shutil.which("numactl"):
            subprocess.run(["numactl", f"--cpunodebind={{numa_node}}", f"--membind={{numa_node}}", "true"], check=True)
        lines.append(f"{{gpu}}:{{cpulist}}")
    if len(lines) != gpus_per_node:
        raise SystemExit(f"Expected NUMA mappings for {{gpus_per_node}} GPUs, got {{len(lines)}}.")
    cache_root.mkdir(parents=True, exist_ok=True)
    aff_file = cache_root / "gpu-cpu-affinity"
    aff_tmp = cache_root / "gpu-cpu-affinity.tmp"
    aff_tmp.write_text("\\n".join(lines) + "\\n")
    aff_tmp.replace(aff_file)
    os.environ["NRL_GPU_CPU_AFFINITY_FILE"] = str(aff_file)

# 3. Strip Slurm/PMI/MPI rank topology variables so Ray actors start clean.
if {self.strip_mpi_slurm_env!r}:
    for key in list(os.environ):
        if key.startswith(("PMI", "PMIX", "MPI", "OMPI", "SLURM_")):
            os.environ.pop(key, None)

node_ip = subprocess.run(["hostname", "-I"], capture_output=True, text=True, check=True).stdout.split()[0]
addr_file = ray_state_dir / "ray-address.txt"
exit_file = ray_state_dir / "driver-exit.txt"


def _ray_reset() -> None:
    subprocess.run(["ray", "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if ray_tmpdir.is_dir():
        for entry in ray_tmpdir.glob("session_*"):
            shutil.rmtree(entry, ignore_errors=True)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _on_signal(signum, _frame) -> None:
    if proc_id == 0 and not exit_file.is_file():
        _write_atomic(exit_file, f"{{128 + signum}}\\n")
    _ray_reset()
    raise SystemExit(128 + signum)


for _sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(_sig, _on_signal)

_ray_reset()
ray_tmpdir.mkdir(parents=True, exist_ok=True)

ray_cmd = [
    "ray",
    "start",
    f"--node-ip-address={{node_ip}}",
    f"--num-cpus={{cpus}}",
    f"--num-gpus={{gpus_per_node}}",
    "--disable-usage-stats",
    f"--temp-dir={{ray_tmpdir}}",
]
min_wp = {self.min_worker_port!r}
max_wp = {self.max_worker_port!r}
if min_wp is not None and max_wp is not None:
    ray_cmd += [f"--min-worker-port={{min_wp}}", f"--max-worker-port={{max_wp}}"]

if proc_id == 0:
    if addr_file.exists():
        addr_file.unlink()
    if exit_file.exists():
        exit_file.unlink()
    ray_address = f"{{node_ip}}:{self.port}"
    ray_cmd += ["--head", "--port={self.port}", "--include-dashboard=false"]
else:
    deadline = time.monotonic() + {self.ready_timeout}
    while time.monotonic() < deadline:
        if addr_file.is_file() and addr_file.read_text().strip():
            break
        if exit_file.is_file() and exit_file.read_text().strip():
            raise SystemExit(int(exit_file.read_text().strip()))
        time.sleep(2)
    else:
        raise SystemExit("Timed out waiting for Ray head address.")
    ray_address = addr_file.read_text().strip()
    ray_cmd += [f"--address={{ray_address}}"]

numa_membind = {self.numa_membind!r}
if numa_membind and shutil.which("numactl"):
    ray_cmd = ["numactl", f"--membind={{numa_membind}}", *ray_cmd]

subprocess.run(ray_cmd, check=True)

try:
    if proc_id == 0:
        # Wait for local GCS to answer before advertising ray-address.txt to workers.
        gcs_deadline = time.monotonic() + 120
        while time.monotonic() < gcs_deadline:
            if subprocess.run(["ray", "status", f"--address={{ray_address}}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                break
            time.sleep(1)
        else:
            raise SystemExit(f"Ray head GCS did not become ready at {{ray_address}}.")
        _write_atomic(addr_file, ray_address + "\\n")

        deadline = time.monotonic() + {self.ready_timeout}
        ready = False
        while time.monotonic() < deadline:
            res = subprocess.run(
                ["ray", "status", f"--address={{ray_address}}"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode == 0:
                active_nodes = len(re.findall(r"^\\s*1\\s+node_", res.stdout, flags=re.MULTILINE))
                gpu_match = re.search(r"([0-9.]+)/([0-9.]+)\\s+GPU", res.stdout)
                avail_gpus = int(float(gpu_match.group(2))) if gpu_match else 0
                if active_nodes >= total_nodes and avail_gpus >= total_gpus:
                    ready = True
                    break
                print(f"[RayShim] waiting for Ray: {{active_nodes}}/{{total_nodes}} nodes, {{avail_gpus}}/{{total_gpus}} GPUs", flush=True)
            time.sleep(2)
        if not ready:
            _write_atomic(exit_file, "1\\n")
            raise SystemExit(f"Timed out waiting for {{total_nodes}} Ray nodes / {{total_gpus}} GPUs.")

        sep = sys.argv.index("--")
        driver_cmd = sys.argv[sep + 1 :]
        env = dict(os.environ)
        env["RAY_ADDRESS"] = ray_address
        driver_rc = subprocess.run(driver_cmd, env=env).returncode
        _write_atomic(exit_file, f"{{driver_rc}}\\n")
        raise SystemExit(driver_rc)

    while not (exit_file.is_file() and exit_file.read_text().strip()):
        time.sleep(2)
    raise SystemExit(int(exit_file.read_text().strip()))
finally:
    if proc_id == 0 and not exit_file.is_file():
        _write_atomic(exit_file, "1\\n")
    _ray_reset()
'''

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render())
        path.chmod(0o755)
        return path


RankShim = TorchDistShim | RayShim


def shim_from_dict(data: dict[str, Any] | None) -> RankShim | None:
    if data is None:
        return None
    kind = data["kind"]
    if kind == "torch_dist":
        return TorchDistShim(
            numa_bind=bool(data.get("numa_bind", False)),
            numa_membind=data.get("numa_membind"),
            tmp_cache=bool(data.get("tmp_cache", False)),
            master_port=int(data.get("master_port", 29500)),
            nsys=NsysProfile.from_dict(data.get("nsys")),
            debugpy=Debugpy.from_dict(data.get("debugpy")),
        )
    if kind == "ray":
        return RayShim(
            port=int(data.get("port", 6379)),
            gpus_per_node=int(data.get("gpus_per_node", 4)),
            numa_membind=data.get("numa_membind", "0-3"),
            gpu_affinity_map=bool(data.get("gpu_affinity_map", True)),
            tmp_cache=bool(data.get("tmp_cache", True)),
            strip_mpi_slurm_env=bool(data.get("strip_mpi_slurm_env", True)),
            min_worker_port=data.get("min_worker_port", 2000),
            max_worker_port=data.get("max_worker_port", 2999),
            ready_timeout=int(data.get("ready_timeout", 900)),
        )
    raise ValueError(f"Unknown rank shim kind: {kind!r}")
