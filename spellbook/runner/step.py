"""Unified Step, ReadyCheck, and callable reference primitives for Layer 1."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

from spellbook.runner.shims import RankShim, shim_from_dict


@dataclasses.dataclass(frozen=True)
class HttpReady:
    """Poll an HTTP endpoint until it returns 2xx."""

    url: str
    timeout: float = 300.0
    interval: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "http",
            "url": self.url,
            "timeout": self.timeout,
            "interval": self.interval,
        }


@dataclasses.dataclass(frozen=True)
class TcpReady:
    """Poll a TCP host:port until a connection succeeds."""

    port: int
    host: str | None = None
    timeout: float = 300.0
    interval: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "tcp",
            "port": self.port,
            "host": self.host,
            "timeout": self.timeout,
            "interval": self.interval,
        }


@dataclasses.dataclass(frozen=True)
class FileReady:
    """Poll until a non-empty file exists (supports ``{run_dir}`` placeholder)."""

    path: str
    timeout: float = 300.0
    interval: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "file",
            "path": self.path,
            "timeout": self.timeout,
            "interval": self.interval,
        }


ReadyCheck = HttpReady | TcpReady | FileReady


def ready_from_dict(data: dict[str, Any] | None) -> ReadyCheck | None:
    if data is None:
        return None
    kind = data["kind"]
    if kind == "http":
        return HttpReady(
            url=data["url"],
            timeout=float(data.get("timeout", 300.0)),
            interval=float(data.get("interval", 2.0)),
        )
    if kind == "tcp":
        return TcpReady(
            port=int(data["port"]),
            host=data.get("host"),
            timeout=float(data.get("timeout", 300.0)),
            interval=float(data.get("interval", 1.0)),
        )
    if kind == "file":
        return FileReady(
            path=data["path"],
            timeout=float(data.get("timeout", 300.0)),
            interval=float(data.get("interval", 1.0)),
        )
    raise ValueError(f"Unknown ready check kind: {kind!r}")


def encode_symbol(obj: Any) -> str:
    """Encode a top-level function or class as ``module:qualname`` or ``/abs/file.py:qualname``.

    Prefer module paths for importable packages (such as ``spellbook.*``) and
    absolute file paths for user scripts loaded as ``__main__`` or outside ``sys.path``.
    """
    if isinstance(obj, str):
        return obj
    qualname = getattr(obj, "__qualname__", None)
    module_name = getattr(obj, "__module__", None)
    if not qualname or "<locals>" in qualname:
        raise ValueError(
            f"Cannot reference nested or anonymous callable {obj!r}; define it at module top level."
        )
    if module_name and module_name != "__main__":
        spec = importlib.util.find_spec(module_name)
        if spec is not None:
            return f"{module_name}:{qualname}"
    source_file = inspect.getsourcefile(obj)
    if not source_file:
        raise ValueError(f"Cannot locate source file for {obj!r}")
    return f"{Path(source_file).resolve()}:{qualname}"


def load_symbol(ref: str) -> Any:
    """Resolve a ``module:qualname`` or ``/path/to/file.py:qualname`` reference."""
    if ":" not in ref:
        raise ValueError(f"Invalid symbol reference {ref!r}; expected 'module:name' or 'file:name'")
    target, qualname = ref.rsplit(":", 1)
    if target.endswith(".py") or "/" in target:
        path = Path(target).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"User module not found: {path}")
        mod_name = f"_sb_user_{abs(hash(str(path)))}"
        module = sys.modules.get(mod_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load Python module from {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    obj: Any = module
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    return obj


@dataclasses.dataclass
class Step:
    """One unit of work in a Slurm job.

    A Step combines two orthogonal choices:
    - What runs: ``command`` (argv), inline ``bash``, inline ``python``,
      external ``script`` (``.sh`` or ``.py``), or a host Python callable ``fn``.
    - Where it runs: ``host=False`` (default, inside container via ``srun``)
      or ``host=True`` (directly on the ``sbatch`` compute host node).
    """

    name: str
    command: list[str] | tuple[str, ...] | None = None
    bash: str | None = None
    python: str | None = None
    script: str | Path | None = None
    fn: Callable[[Any], Any] | str | None = None
    host: bool = False
    nodes: int | list[int] | None = None
    gpus_per_node: int | None = None
    ranks_per_node: int | None = None
    cpus_per_task: int | None = None
    share_node: bool = False
    srun_args: list[str] = dataclasses.field(default_factory=list)
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    rank_shim: RankShim | None = None
    wait_for: list[str] = dataclasses.field(default_factory=list)
    ready: ReadyCheck | None = None
    critical: bool = True
    cwd: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("-", "").replace("_", "").isalnum():
            raise ValueError(
                f"Invalid step name {self.name!r}; use alphanumeric, '-' or '_' characters."
            )
        payloads = [
            ("command", self.command is not None),
            ("bash", self.bash is not None),
            ("python", self.python is not None),
            ("script", self.script is not None),
            ("fn", self.fn is not None),
        ]
        chosen = [label for label, present in payloads if present]
        if len(chosen) != 1:
            raise ValueError(
                f"Step {self.name!r} must set exactly one of command/bash/python/script/fn "
                f"(got: {chosen or 'none'})."
            )
        if self.command is not None:
            self.command = [str(arg) for arg in self.command]
            if not self.command:
                raise ValueError(f"Step {self.name!r} command must not be empty.")
        if self.bash is not None:
            self.bash = textwrap.dedent(self.bash).strip() + "\n"
        if self.python is not None:
            self.python = textwrap.dedent(self.python).strip() + "\n"
        if self.script is not None:
            self.script = str(Path(self.script).expanduser().resolve())
        if self.fn is not None:
            self.host = True
            if self.rank_shim is not None:
                raise ValueError(
                    f"Step {self.name!r} with fn= runs on host and cannot set rank_shim."
                )
        if self.host and self.rank_shim is not None:
            raise ValueError(f"Step {self.name!r} with host=True cannot set rank_shim.")
        self.env = {str(k): str(v) for k, v in self.env.items()}
        self.srun_args = [str(arg) for arg in self.srun_args]
        self.wait_for = [str(dep) for dep in self.wait_for]

    @property
    def is_service(self) -> bool:
        return self.ready is not None

    def materialize_payload(self, steps_dir: Path) -> list[str] | None:
        """Write inline scripts (if any) under ``steps_dir`` and return the argv to execute.

        Returns ``None`` for ``fn`` steps (executed in-process by ``sb _batch``).
        """
        if self.fn is not None:
            return None
        if self.command is not None:
            return list(self.command)
        if self.bash is not None:
            steps_dir.mkdir(parents=True, exist_ok=True)
            path = steps_dir / f"{self.name}.sh"
            content = self.bash
            if not content.startswith("#!"):
                content = "#!/usr/bin/env bash\nset -euo pipefail\n\n" + content
            path.write_text(content)
            path.chmod(0o755)
            return ["bash", str(path)]
        if self.python is not None:
            steps_dir.mkdir(parents=True, exist_ok=True)
            path = steps_dir / f"{self.name}.py"
            path.write_text(self.python)
            py = sys.executable if self.host else "python3"
            return [py, str(path)]
        if self.script is not None:
            script_path = Path(str(self.script))
            if script_path.suffix == ".py":
                py = sys.executable if self.host else "python3"
                return [py, str(script_path)]
            return ["bash", str(script_path)]
        raise AssertionError("Unreachable step payload state")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": list(self.command) if self.command is not None else None,
            "bash": self.bash,
            "python": self.python,
            "script": str(self.script) if self.script is not None else None,
            "fn": encode_symbol(self.fn) if self.fn is not None else None,
            "host": self.host,
            "nodes": list(self.nodes) if isinstance(self.nodes, list) else self.nodes,
            "gpus_per_node": self.gpus_per_node,
            "ranks_per_node": self.ranks_per_node,
            "cpus_per_task": self.cpus_per_task,
            "share_node": self.share_node,
            "srun_args": list(self.srun_args),
            "env": dict(self.env),
            "rank_shim": self.rank_shim.to_dict() if self.rank_shim is not None else None,
            "wait_for": list(self.wait_for),
            "ready": self.ready.to_dict() if self.ready is not None else None,
            "critical": self.critical,
            "cwd": self.cwd,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        return cls(
            name=data["name"],
            command=data.get("command"),
            bash=data.get("bash"),
            python=data.get("python"),
            script=data.get("script"),
            fn=data.get("fn"),
            host=bool(data.get("host", False)),
            nodes=data.get("nodes"),
            gpus_per_node=data.get("gpus_per_node"),
            ranks_per_node=data.get("ranks_per_node"),
            cpus_per_task=data.get("cpus_per_task"),
            share_node=bool(data.get("share_node", False)),
            srun_args=list(data.get("srun_args", [])),
            env=dict(data.get("env", {})),
            rank_shim=shim_from_dict(data.get("rank_shim")),
            wait_for=list(data.get("wait_for", [])),
            ready=ready_from_dict(data.get("ready")),
            critical=bool(data.get("critical", True)),
            cwd=data.get("cwd"),
        )
