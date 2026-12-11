"""Thin Layer 3 adapter for vLLM serving (single-node, multi-node PP, and PD)."""

from __future__ import annotations

import dataclasses
import shlex
from typing import Any

from spellbook.runner import Hook, HttpReady, Resources, SourceOverlay, Step
from spellbook.store import Run, Strictness


def _vllm_cli_args(args: dict[str, Any]) -> list[str]:
    """Convert ``vllm_args`` dict to CLI argv tokens without Megatron-specific aliases."""
    tokens: list[str] = []
    for key, val in args.items():
        if val is None or val is False or val == "" or val == []:
            continue
        flag = key if key.startswith("--") else f"--{key.replace('_', '-')}"
        if val is True:
            tokens.append(flag)
        elif isinstance(val, (list, tuple)):
            tokens.append(flag)
            tokens.extend(str(item) for item in val)
        else:
            tokens.extend([flag, str(val)])
    return tokens


def serve(
    name: str,
    model: str | Run,
    *,
    served_model_name: str | None = None,
    tp: int = 1,
    pp: int = 1,
    enable_expert_parallel: bool = False,
    port: int = 8000,
    master_port: int = 13345,
    ready_timeout: float = 300.0,
    vllm_args: dict[str, Any] | None = None,
    resources: Resources | None = None,
    parent: str | Run | None = None,
    env: dict[str, str] | None = None,
    hooks: list[Hook] | None = None,
    overlays: list[SourceOverlay] | None = None,
    strictness: Strictness = "exec",
) -> Run:
    """Build a tracked vLLM serving ``Run`` (single-node or multi-node pipeline parallel)."""
    res = (
        dataclasses.replace(resources)
        if resources is not None
        else Resources(gpus_per_node=4, env="vllm")
    )
    if pp > 1 and tp * pp != res.nodes * res.gpus_per_node:
        raise ValueError(
            f"For pp > 1, tp * pp ({tp * pp}) must equal nodes * gpus_per_node ({res.nodes * res.gpus_per_node})."
        )

    extra_flags = _vllm_cli_args(dict(vllm_args or {}))
    base_flags = [
        "vllm",
        "serve",
        "$SB_INPUT_MODEL",
        "--host",
        "0.0.0.0",
        "--tensor-parallel-size",
        str(tp),
    ]
    if served_model_name:
        base_flags += ["--served-model-name", served_model_name]
    if enable_expert_parallel:
        base_flags.append("--enable-expert-parallel")
    if pp > 1:
        base_flags += [
            "--pipeline-parallel-size",
            str(pp),
            "--distributed-executor-backend",
            "mp",
            "--nnodes",
            str(res.nodes),
            "--master-addr",
            "$MASTER_ADDR",
            "--master-port",
            str(master_port),
        ]
    base_flags.extend(extra_flags)

    # Expand $SB_INPUT_MODEL and $MASTER_ADDR at runtime without quoting issues.
    def _shell_join_preserving_vars(tokens: list[str]) -> str:
        return " ".join(f'"{tok}"' if tok.startswith("$") else shlex.quote(tok) for tok in tokens)

    cmd_prefix = _shell_join_preserving_vars(base_flags)
    if pp > 1:
        bash_body = (
            'NODE_RANK="${SLURM_NODEID:-0}"\n'
            'if [[ "$NODE_RANK" == "0" ]]; then\n'
            f"  exec {cmd_prefix} --node-rank 0 --port {port}\n"
            "else\n"
            f'  exec {cmd_prefix} --node-rank "$NODE_RANK" --headless\n'
            "fi\n"
        )
    else:
        bash_body = f"exec {cmd_prefix} --port {port}\n"

    step = Step(
        name="vllm",
        bash=bash_body,
        ranks_per_node=1,
        ready=HttpReady(f":{port}/health", timeout=ready_timeout),
    )
    return Run(
        name=name,
        kind="vllm.serve",
        spec={"served_model_name": served_model_name, "vllm_args": dict(vllm_args or {})},
        exec_spec={
            "tp": tp,
            "pp": pp,
            "enable_expert_parallel": enable_expert_parallel,
            "nodes": res.nodes,
            "gpus_per_node": res.gpus_per_node,
            "port": port,
        },
        steps=[step],
        resources=res,
        env=dict(env or {}),
        hooks=list(hooks or []),
        overlays=list(overlays or []),
        parent=parent,
        inputs={"model": model},
        strictness=strictness,
    )


def serve_pd(
    name: str,
    model: str | Run,
    *,
    prefill_nodes: list[int],
    decode_nodes: list[int],
    prefill_cmd: list[str],
    decode_cmd: list[str],
    router_cmd: list[str],
    prefill_port: int = 8100,
    decode_port: int = 8200,
    resources: Resources | None = None,
    parent: str | Run | None = None,
    env: dict[str, str] | None = None,
    hooks: list[Hook] | None = None,
    overlays: list[SourceOverlay] | None = None,
    strictness: Strictness = "exec",
) -> Run:
    """Build a coordinated multi-Step Prefill / Decode / Router serving ``Run``."""
    total_nodes = max([*prefill_nodes, *decode_nodes]) + 1
    res = (
        dataclasses.replace(resources)
        if resources is not None
        else Resources(nodes=total_nodes, gpus_per_node=4, env="vllm")
    )
    res.nodes = max(res.nodes, total_nodes)

    steps = [
        Step(
            name="prefill",
            command=prefill_cmd,
            nodes=prefill_nodes,
            ranks_per_node=1,
            ready=HttpReady(f":{prefill_port}/health"),
        ),
        Step(
            name="decode",
            command=decode_cmd,
            nodes=decode_nodes,
            ranks_per_node=1,
            ready=HttpReady(f":{decode_port}/health"),
        ),
        Step(
            name="router",
            command=router_cmd,
            nodes=[prefill_nodes[0]],
            gpus_per_node=0,
            ranks_per_node=1,
            cpus_per_task=4,
            share_node=True,
            wait_for=["prefill", "decode"],
        ),
    ]
    return Run(
        name=name,
        kind="vllm.serve_pd",
        spec={"prefill_port": prefill_port, "decode_port": decode_port},
        exec_spec={
            "prefill_nodes": prefill_nodes,
            "decode_nodes": decode_nodes,
            "nodes": res.nodes,
            "gpus_per_node": res.gpus_per_node,
        },
        steps=steps,
        resources=res,
        env=dict(env or {}),
        hooks=list(hooks or []),
        overlays=list(overlays or []),
        parent=parent,
        inputs={"model": model},
        strictness=strictness,
    )
