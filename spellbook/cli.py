"""``sb`` / ``spellbook`` CLI for Layer 1 Alps/Slurm execution."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from spellbook.runner.batch import run_batch
from spellbook.runner.edf import DEFAULT_MEGACHONK_EDF, JitCacheMode
from spellbook.runner.slurm import (
    Resources,
    alloc_list,
    alloc_start,
    alloc_stop,
    build_srun_command,
    run_ephemeral,
)


def _add_resource_flags(parser: argparse.ArgumentParser, *, default_time: str = "01:00:00") -> None:
    parser.add_argument("--account", default="infra01")
    parser.add_argument("--partition", default="preemptable")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus", "--gpus-per-node", dest="gpus", type=int, default=4)
    parser.add_argument("--ranks-per-node", type=int, default=None)
    parser.add_argument("--cpus-per-task", type=int, default=None)
    parser.add_argument("--time", default=default_time)
    parser.add_argument("--qos", default=None)
    parser.add_argument("--reservation", default=None)
    parser.add_argument("--exclude", default=None)
    parser.add_argument("--no-exclusive", action="store_true")
    parser.add_argument(
        "--env", default=DEFAULT_MEGACHONK_EDF, help="EDF .toml, alias, or image URI"
    )
    parser.add_argument(
        "--no-container", action="store_true", help="Run directly on host without EDF"
    )
    parser.add_argument(
        "--mount", action="append", default=[], help="Extra container mount (repeatable)"
    )
    parser.add_argument(
        "--jit-cache",
        choices=("ritom", "tmp"),
        default="ritom",
        help="Where JIT/compiler caches live (ritom for warm reuse, tmp for isolated per-job RAM).",
    )


def _resources_from_args(args: argparse.Namespace) -> Resources:
    jit_cache: JitCacheMode = args.jit_cache
    return Resources(
        account=args.account,
        partition=args.partition,
        nodes=args.nodes,
        gpus_per_node=args.gpus,
        ranks_per_node=args.ranks_per_node,
        cpus_per_task=args.cpus_per_task,
        time=args.time,
        exclusive=not args.no_exclusive,
        qos=args.qos,
        reservation=args.reservation,
        exclude=args.exclude,
        env=None if args.no_container else args.env,
        extra_mounts=list(args.mount),
        jit_cache=jit_cache,
    )


def _strip_leading_dashdash(cmd: list[str]) -> list[str]:
    if cmd and cmd[0] == "--":
        return cmd[1:]
    return cmd


def _emit(payload: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _cmd_run(args: argparse.Namespace) -> int:
    command = _strip_leading_dashdash(list(args.command))
    if not command:
        print("Error: missing command after '--'.", file=sys.stderr)
        return 2
    resources = _resources_from_args(args)
    result = run_ephemeral(
        command,
        resources=resources,
        alloc_job_id=args.alloc,
        dry_run=args.dry_run,
        capture_log=not args.no_log,
    )
    if args.json:
        _emit(result, as_json=True)
    elif args.dry_run:
        print(shlex.join(result["command"]))
    return int(result.get("exit_code", 0))


def _cmd_srun(args: argparse.Namespace) -> int:
    """Thin ``srun`` helper for use inside custom ``host=True`` bash scripts.

    Inherits ``$SB_EDF`` and ``$SLURM_NNODES`` when inside a Slurm allocation.
    """
    command = _strip_leading_dashdash(list(args.command))
    if not command:
        print("Error: missing command after '--'.", file=sys.stderr)
        return 2
    edf_raw = None if args.no_container else (args.env or os.environ.get("SB_EDF"))
    edf_path = Path(edf_raw) if edf_raw else None
    nodes = args.nodes if args.nodes is not None else int(os.environ.get("SLURM_NNODES", "1"))
    resources = Resources(
        nodes=nodes,
        gpus_per_node=args.gpus,
        ranks_per_node=args.ranks_per_node,
        cpus_per_task=args.cpus_per_task,
        env=edf_path,
    )
    srun_cmd = build_srun_command(
        resources,
        command,
        edf_path=edf_path,
        include_allocation_flags=False,
        use_container=not args.no_container,
    )
    if args.dry_run:
        if args.json:
            _emit({"dry_run": True, "command": srun_cmd}, as_json=True)
        else:
            print(shlex.join(srun_cmd))
        return 0
    return subprocess.run(srun_cmd, check=False).returncode


def _cmd_alloc_start(args: argparse.Namespace) -> int:
    resources = _resources_from_args(args)
    rec = alloc_start(
        resources=resources,
        name=args.name,
        wait_ready=not args.no_wait,
        wait_timeout=args.wait_timeout,
        dry_run=args.dry_run,
    )
    if args.json:
        _emit(rec, as_json=True)
    elif args.dry_run:
        print(shlex.join(rec["command"]))
    else:
        print(rec["job_id"])
    return 0


def _cmd_alloc_stop(args: argparse.Namespace) -> int:
    rec = alloc_stop(args.job_id, dry_run=args.dry_run)
    if args.json:
        _emit(rec, as_json=True)
    elif args.dry_run:
        print(shlex.join(rec["command"]))
    else:
        print(f"Stopped allocation {args.job_id}")
    return 0


def _cmd_alloc_ls(args: argparse.Namespace) -> int:
    rows = alloc_list()
    if args.json:
        _emit(rows, as_json=True)
        return 0
    if not rows:
        print("No tracked allocations.")
        return 0
    print(f"{'JOB_ID':<12} {'STATE':<12} {'NAME':<18} {'NODES':<20} {'LEFT'}")
    for row in rows:
        print(
            f"{row.get('job_id', ''):<12} {row.get('state', ''):<12} "
            f"{row.get('name', ''):<18} {row.get('nodelist', ''):<20} {row.get('time_left', '')}"
        )
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    return run_batch(Path(args.job_spec))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sb",
        description="Spellbook CLI — Alps/Slurm execution core for humans and agents.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # sb run
    p_run = sub.add_parser(
        "run", help="Run a throwaway srun command (no experiment-store clutter)."
    )
    _add_resource_flags(p_run)
    p_run.add_argument("--alloc", default=None, help="Existing Slurm allocation job ID to reuse.")
    p_run.add_argument(
        "--no-log", action="store_true", help="Do not tee stdout/stderr to scratch log."
    )
    p_run.add_argument(
        "--dry-run", action="store_true", help="Print the srun command without running it."
    )
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_run.add_argument(
        "command", nargs=argparse.REMAINDER, help="Command to execute (prefix with '--')."
    )
    p_run.set_defaults(func=_cmd_run)

    # sb srun (inside a host bash script)
    p_srun = sub.add_parser("srun", help="Launch an srun step inside an allocation using $SB_EDF.")
    p_srun.add_argument("--nodes", type=int, default=None)
    p_srun.add_argument("--gpus", "--gpus-per-node", dest="gpus", type=int, default=4)
    p_srun.add_argument("--ranks-per-node", type=int, default=None)
    p_srun.add_argument("--cpus-per-task", type=int, default=None)
    p_srun.add_argument("--env", default=None, help="Override $SB_EDF container environment.")
    p_srun.add_argument("--no-container", action="store_true")
    p_srun.add_argument("--dry-run", action="store_true")
    p_srun.add_argument("--json", action="store_true")
    p_srun.add_argument("command", nargs=argparse.REMAINDER)
    p_srun.set_defaults(func=_cmd_srun)

    # sb alloc
    p_alloc = sub.add_parser("alloc", help="Manage long-lived reusable Slurm allocations.")
    alloc_sub = p_alloc.add_subparsers(dest="alloc_cmd", required=True)

    p_alloc_start = alloc_sub.add_parser("start", help="Request a reusable Slurm allocation.")
    _add_resource_flags(p_alloc_start, default_time="05:00:00")
    p_alloc_start.add_argument("--name", default="sb-alloc")
    p_alloc_start.add_argument(
        "--no-wait", action="store_true", help="Return immediately without waiting for RUNNING."
    )
    p_alloc_start.add_argument("--wait-timeout", type=float, default=600.0)
    p_alloc_start.add_argument("--dry-run", action="store_true")
    p_alloc_start.add_argument("--json", action="store_true")
    p_alloc_start.set_defaults(func=_cmd_alloc_start)

    p_alloc_ls = alloc_sub.add_parser("ls", help="List tracked allocations and live Slurm state.")
    p_alloc_ls.add_argument("--json", action="store_true")
    p_alloc_ls.set_defaults(func=_cmd_alloc_ls)

    p_alloc_stop = alloc_sub.add_parser("stop", help="Cancel a tracked Slurm allocation.")
    p_alloc_stop.add_argument("job_id")
    p_alloc_stop.add_argument("--dry-run", action="store_true")
    p_alloc_stop.add_argument("--json", action="store_true")
    p_alloc_stop.set_defaults(func=_cmd_alloc_stop)

    # sb _batch (internal compute-node entrypoint)
    p_batch = sub.add_parser("_batch", help=argparse.SUPPRESS)
    p_batch.add_argument("job_spec")
    p_batch.set_defaults(func=_cmd_batch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
