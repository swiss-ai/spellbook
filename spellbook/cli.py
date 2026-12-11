"""``sb`` / ``spellbook`` CLI for Alps/Slurm execution and hash-linked experiment store."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from spellbook.runner.batch import run_batch
from spellbook.runner.edf import DEFAULT_EDF, JitCacheMode
from spellbook.runner.overlays import parse_overlay_spec
from spellbook.runner.slurm import (
    Resources,
    alloc_list,
    alloc_start,
    alloc_stop,
    build_srun_command,
    run_ephemeral,
)
from spellbook.schema import SchemaVersionError
from spellbook.store.dag import build_dag, format_ascii_tree, format_html, format_mermaid
from spellbook.store.manifest import Run, Store, rerun_run
from spellbook.store.query import diff_runs, format_diff, list_runs, show_run
from spellbook.store.watcher import watch_check, watch_list, watch_start, watch_stop


def _add_env_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--env-allowlist",
        default=None,
        help="Comma-separated host env allowlist replacing DEFAULT_HOST_ENV_ALLOWLIST ('' for none).",
    )
    parser.add_argument(
        "--pass-env",
        action="append",
        default=[],
        help="Forward a host env var name via Slurm RPC (e.g. HF_TOKEN; repeatable).",
    )
    parser.add_argument(
        "--inherit-env",
        action="store_true",
        help="Inherit full login-shell environment instead of isolating with --export=NONE.",
    )


def _add_slurm_flags(parser: argparse.ArgumentParser, *, default_time: str | None = None) -> None:
    parser.add_argument(
        "--account",
        default=os.environ.get("SB_ACCOUNT") or os.environ.get("SBATCH_ACCOUNT")
        if default_time is not None
        else None,
    )
    parser.add_argument(
        "--partition",
        default=os.environ.get("SB_PARTITION") or os.environ.get("SBATCH_PARTITION")
        if default_time is not None
        else None,
    )
    parser.add_argument("--time", default=default_time)
    parser.add_argument("--qos", default=None)
    parser.add_argument("--reservation", default=None)


def _add_resource_flags(parser: argparse.ArgumentParser, *, default_time: str = "01:00:00") -> None:
    _add_slurm_flags(parser, default_time=default_time)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus", "--gpus-per-node", dest="gpus", type=int, default=4)
    parser.add_argument("--ranks-per-node", type=int, default=None)
    parser.add_argument("--cpus-per-task", type=int, default=None)
    parser.add_argument("--exclude", default=None)
    parser.add_argument("--no-exclusive", action="store_true")
    parser.add_argument("--env", default=DEFAULT_EDF, help="EDF .toml, alias, or image URI.")
    parser.add_argument("--no-container", action="store_true")
    parser.add_argument("--mount", action="append", default=[])
    parser.add_argument("--jit-cache", choices=("ritom", "tmp"), default="ritom")
    _add_env_flags(parser)


def _resources_from_args(args: argparse.Namespace, *, mounts: list[str] | None = None) -> Resources:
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
        extra_mounts=list(mounts if mounts is not None else args.mount),
        jit_cache=jit_cache,
        env_allowlist=_parse_allowlist(args.env_allowlist),
        pass_env=list(args.pass_env),
        inherit_env=bool(args.inherit_env),
    )


def _parse_allowlist(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    if not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _emit(payload: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: specify a command after '--', e.g.: sb run -- pytest -q", file=sys.stderr)
        return 2

    mounts = list(args.mount)
    if args.overlay:
        store = Store(args.store) if args.store else Store()
        store.ensure_dirs()
        for raw_ov in args.overlay:
            ov = parse_overlay_spec(raw_ov)
            mat = ov.materialize(store.sources_dir)
            mounts.append(mat.ro_mount)

    res = _resources_from_args(args, mounts=mounts)
    result = run_ephemeral(
        cmd,
        resources=res,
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
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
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
        cmd,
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
    rec = alloc_start(
        resources=_resources_from_args(args),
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


def _load_runs_from_file(path: Path) -> list[Run]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Experiment file not found: {resolved}")
    spec = importlib.util.spec_from_file_location("_sb_experiment", resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load experiment file: {resolved}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_sb_experiment"] = mod
    spec.loader.exec_module(mod)

    if hasattr(mod, "runs"):
        runs = list(mod.runs)
    elif hasattr(mod, "run"):
        runs = [mod.run]
    else:
        raise ValueError(f"{resolved} must define a top-level 'run' or 'runs' variable.")
    if not all(isinstance(r, Run) for r in runs):
        raise TypeError(
            f"{resolved}: 'run' / 'runs' entries must be spellbook.store.Run instances."
        )
    return runs


def _cmd_submit(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    exp_path = Path(args.file).expanduser().resolve()
    runs = _load_runs_from_file(exp_path)
    if args.only:
        runs = [r for r in runs if r.name == args.only]
        if not runs:
            print(f"Error: no Run named {args.only!r} in {args.file}", file=sys.stderr)
            return 2

    results: list[dict[str, Any]] = []
    submitted_by_obj: dict[int, str] = {}
    cli_allowlist = _parse_allowlist(args.env_allowlist)
    for run in runs:
        if run.source_file is None:
            run.source_file = exp_path
        if cli_allowlist is not None:
            run.resources.env_allowlist = list(cli_allowlist)
        if args.pass_env:
            for key in args.pass_env:
                if key not in run.resources.pass_env:
                    run.resources.pass_env.append(key)
        if args.inherit_env:
            run.resources.inherit_env = True

        # Auto-chain Slurm afterok for upstream Run objects submitted earlier in this file.
        after_deps = list(args.after or [])
        for raw_in in run.inputs.values():
            if isinstance(raw_in, Run) and id(raw_in) in submitted_by_obj:
                up_jid = submitted_by_obj[id(raw_in)]
                if up_jid not in after_deps:
                    after_deps.append(up_jid)

        res = run.submit(
            store,
            dry_run=args.dry_run,
            force=args.force,
            after=after_deps or None,
        )
        results.append(res)
        jid = res.get("job_id") or res.get("active_slurm_id")
        if jid:
            submitted_by_obj[id(run)] = str(jid)

    if args.json:
        _emit(results, as_json=True)
    else:
        for res in results:
            if res.get("skipped"):
                tag = "active" if res.get("active") else "cached"
                print(
                    f"[{tag}] #{res['id']} {res['name']} "
                    f"({res.get('reason', 'already completed')}; dir={res.get('run_dir')})"
                )
            else:
                extra = (
                    f" (resuming from step {res['resuming_from_step']})"
                    if res.get("resuming_from_step") is not None
                    else ""
                )
                if res.get("dry_run"):
                    print(f"[dry-run] #{res['id']} {res['name']} -> {res['launch_script']}{extra}")
                else:
                    print(f"[submitted] #{res['id']} {res['name']} slurm={res['job_id']}{extra}")
    return 0


def _cmd_rerun(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    res = rerun_run(
        store,
        args.ref,
        account=args.account,
        partition=args.partition,
        time=args.time,
        qos=args.qos,
        reservation=args.reservation,
        after=args.after or None,
        pass_env=list(args.pass_env),
        env_allowlist=_parse_allowlist(args.env_allowlist),
        inherit_env=bool(args.inherit_env),
        dry_run=args.dry_run,
    )
    if args.json:
        _emit(res, as_json=True)
    elif res.get("dry_run"):
        print(f"[dry-run rerun] #{res['id']} {res['name']} -> {res['launch_script']}")
    else:
        print(f"[rerun] #{res['id']} {res['name']} slurm={res['job_id']}")
    return 0


def _cmd_ls(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    rows = list_runs(store)
    if args.json:
        _emit(rows, as_json=True)
        return 0
    if not rows:
        print(f"No runs found in {store.root}")
        return 0
    print(f"{'ID':<10} {'NAME':<22} {'KIND':<18} {'STATUS':<11} {'PARENT':<10} {'INPUTS'}")
    for row in rows:
        in_str = ",".join(f"{k}={v}" for k, v in row.get("input_refs", {}).items())
        print(
            f"#{row['id']:<9} {row['name']:<22} {row['kind']:<18} "
            f"{row['status']:<11} {row.get('parent') or '-'!s:<10} {in_str}"
        )
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    print(json.dumps(show_run(store, args.ref), indent=2, sort_keys=True))
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    diff = diff_runs(store, args.ref_a, args.ref_b)
    if args.json:
        _emit(diff, as_json=True)
    else:
        print(format_diff(diff))
    return 0


def _cmd_dag(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    dag = build_dag(store, ref=args.ref)
    if args.json or args.format == "json":
        rendered = json.dumps(dag, indent=2, sort_keys=True)
    elif args.format == "html":
        rendered = format_html(dag)
    elif args.format == "ascii":
        rendered = format_ascii_tree(dag)
    else:
        rendered = format_mermaid(dag)

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + ("\n" if not rendered.endswith("\n") else ""))
        print(str(out_path))
    else:
        print(rendered)
    return 0


def _cmd_watch_start(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    res = watch_start(
        args.factory,
        target=args.target,
        store=store,
        watcher_id=args.name,
        interval_minutes=args.interval,
        account=args.account,
        partition=args.partition,
        qos=args.qos,
        reservation=args.reservation,
        singleton=args.singleton,
        stop_on_done=args.stop_on_done,
        pass_env=list(args.pass_env),
        env_allowlist=_parse_allowlist(args.env_allowlist),
        inherit_env=bool(args.inherit_env),
        dry_run=args.dry_run,
    )
    if args.json:
        _emit(res, as_json=True)
    elif res.get("dry_run"):
        print(f"[dry-run] watcher {res['watcher_id']} -> {res['script_path']}")
    else:
        print(
            f"[watching] {res['watcher_id']} slurm={res['job_id']} "
            f"(every {res['interval_minutes']}m; stop with: sb watch stop {res['watcher_id']})"
        )
    return 0


def _cmd_watch_check(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    res = watch_check(
        args.factory,
        target=args.target,
        store=store,
        watcher_id=args.name,
        step=args.step,
        singleton=args.singleton,
        stop_on_done=args.stop_on_done,
        pass_env=list(args.pass_env),
        env_allowlist=_parse_allowlist(args.env_allowlist),
        inherit_env=bool(args.inherit_env),
        dry_run=args.dry_run,
    )
    if args.json:
        _emit(res, as_json=True)
    else:
        action = res["action"]
        if action in ("noop", "stopped"):
            print(f"[watch] {res['watcher_id']}: {action} ({res['reason']})")
        else:
            print(f"[watch] {res['watcher_id']}: {action} step={res['step']} ({res['ckpt_ref']})")
    return 0


def _cmd_watch_stop(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    res = watch_stop(args.watcher_id, store=store, dry_run=args.dry_run)
    if args.json:
        _emit(res, as_json=True)
    else:
        print(f"[watch] stop requested for {res['watcher_id']}")
    return 0


def _cmd_watch_ls(args: argparse.Namespace) -> int:
    store = Store(args.store) if args.store else Store()
    items = watch_list(store)
    if args.json:
        _emit(items, as_json=True)
        return 0
    if not items:
        print(f"No watchers found in {store.root}")
        return 0
    print(f"{'WATCHER':<28} {'TARGET':<14} {'INTERVAL':<10} {'STEPS':<16} {'STOPPED'}")
    for item in items:
        steps_str = ",".join(str(s) for s in item.get("submitted_steps", [])) or "-"
        print(
            f"{item['watcher_id']:<28} {item.get('target', '')!s:<14} "
            f"{str(item.get('interval_minutes', '?')) + 'm':<10} "
            f"{steps_str:<16} {item.get('stop_requested', False)}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sb",
        description="Spellbook CLI — Alps/Slurm execution core and hash-linked experiment store.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # sb run
    p_run = sub.add_parser(
        "run", help="Run a throwaway srun command (no experiment-store clutter)."
    )
    _add_resource_flags(p_run)
    p_run.add_argument("--alloc", default=None, help="Existing Slurm allocation job ID to reuse.")
    p_run.add_argument("--overlay", action="append", default=[])
    p_run.add_argument("--store", default=None)
    p_run.add_argument("--no-log", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--json", action="store_true")
    p_run.add_argument("command", nargs=argparse.REMAINDER)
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

    # sb submit
    p_submit = sub.add_parser(
        "submit", help="Prepare and submit tracked Run(s) from a Python file."
    )
    p_submit.add_argument("file", help="Python file defining top-level 'run' or 'runs'.")
    p_submit.add_argument("--only", default=None)
    p_submit.add_argument("--store", default=None)
    p_submit.add_argument("--dry-run", action="store_true")
    p_submit.add_argument("--force", action="store_true", help="Bypass the hash cache.")
    p_submit.add_argument("--after", action="append", default=[])
    _add_env_flags(p_submit)
    p_submit.add_argument("--json", action="store_true")
    p_submit.set_defaults(func=_cmd_submit)

    # sb rerun
    p_rerun = sub.add_parser(
        "rerun", help="Replay a historical run directly from its versioned IR."
    )
    p_rerun.add_argument("ref", help="Run hash prefix to replay.")
    p_rerun.add_argument("--store", default=None)
    _add_slurm_flags(p_rerun)
    p_rerun.add_argument("--after", action="append", default=[])
    _add_env_flags(p_rerun)
    p_rerun.add_argument("--dry-run", action="store_true")
    p_rerun.add_argument("--json", action="store_true")
    p_rerun.set_defaults(func=_cmd_rerun)

    # sb ls / show / diff / dag
    p_ls = sub.add_parser("ls", help="List tracked runs in the experiment store.")
    p_ls.add_argument("--store", default=None)
    p_ls.add_argument("--json", action="store_true")
    p_ls.set_defaults(func=_cmd_ls)

    p_show = sub.add_parser(
        "show", help="Show the full manifest for a run hash (or hash@selector)."
    )
    p_show.add_argument("ref")
    p_show.add_argument("--store", default=None)
    p_show.set_defaults(func=_cmd_show)

    p_diff = sub.add_parser("diff", help="Diff two runs across semantic, exec, and env tiers.")
    p_diff.add_argument("ref_a")
    p_diff.add_argument("ref_b")
    p_diff.add_argument("--store", default=None)
    p_diff.add_argument("--json", action="store_true")
    p_diff.set_defaults(func=_cmd_diff)

    p_dag = sub.add_parser(
        "dag",
        help="Visualize experiment lineage as Mermaid, ASCII tree, interactive HTML, or JSON.",
    )
    p_dag.add_argument("ref", nargs="?", default=None)
    p_dag.add_argument("--format", choices=("mermaid", "ascii", "html", "json"), default="mermaid")
    p_dag.add_argument("-o", "--out", default=None)
    p_dag.add_argument("--store", default=None)
    p_dag.add_argument("--json", action="store_true")
    p_dag.set_defaults(func=_cmd_dag)

    # sb watch
    p_watch = sub.add_parser("watch", help="Self-scheduling sbatch checkpoint watcher.")
    watch_sub = p_watch.add_subparsers(dest="watch_cmd", required=True)

    p_ws = watch_sub.add_parser("start", help="Start a self-scheduling sbatch watcher chain.")
    p_ws.add_argument("factory")
    p_ws.add_argument("--target", required=True)
    p_ws.add_argument("--name", default=None)
    p_ws.add_argument("--interval", type=int, default=60)
    _add_slurm_flags(p_ws, default_time="00:10:00")
    p_ws.add_argument("--singleton", action="store_true")
    p_ws.add_argument("--stop-on-done", action="store_true")
    _add_env_flags(p_ws)
    p_ws.add_argument("--store", default=None)
    p_ws.add_argument("--dry-run", action="store_true")
    p_ws.add_argument("--json", action="store_true")
    p_ws.set_defaults(func=_cmd_watch_start)

    p_wc = watch_sub.add_parser("check", help="Run a one-shot checkpoint check.")
    p_wc.add_argument("factory")
    p_wc.add_argument("--target", required=True)
    p_wc.add_argument("--name", default=None)
    p_wc.add_argument("--step", type=int, default=None)
    p_wc.add_argument("--singleton", action="store_true")
    p_wc.add_argument("--stop-on-done", action="store_true")
    _add_env_flags(p_wc)
    p_wc.add_argument("--store", default=None)
    p_wc.add_argument("--dry-run", action="store_true")
    p_wc.add_argument("--json", action="store_true")
    p_wc.set_defaults(func=_cmd_watch_check)

    p_wstop = watch_sub.add_parser("stop", help="Stop a self-scheduling watcher chain.")
    p_wstop.add_argument("watcher_id")
    p_wstop.add_argument("--store", default=None)
    p_wstop.add_argument("--dry-run", action="store_true")
    p_wstop.add_argument("--json", action="store_true")
    p_wstop.set_defaults(func=_cmd_watch_stop)

    p_wls = watch_sub.add_parser("ls", help="List tracked watchers.")
    p_wls.add_argument("--store", default=None)
    p_wls.add_argument("--json", action="store_true")
    p_wls.set_defaults(func=_cmd_watch_ls)

    # sb _batch (internal compute-node entrypoint)
    p_batch = sub.add_parser("_batch", help=argparse.SUPPRESS)
    p_batch.add_argument("job_spec")
    p_batch.set_defaults(func=_cmd_batch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, ValueError, FileNotFoundError, SchemaVersionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
