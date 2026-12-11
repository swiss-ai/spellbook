"""Thin Layer 3 adapter for lm-eval (offline HF/vLLM or live endpoint)."""

from __future__ import annotations

import dataclasses
import shlex
from pathlib import Path
from typing import Any

from evals.flags import to_args as lm_eval_to_args
from spellbook.runner import Hook, Resources, SourceOverlay, Step
from spellbook.store import Run, Strictness

SWISSAI_LM_EVAL = "lm-eval[api] @ git+https://github.com/swiss-ai/lm-evaluation-harness.git@main"


def _format_model_args(args: dict[str, Any]) -> str:
    """Format ``--model_args`` preserving False booleans and escaping shell quotes."""
    parts: list[str] = []
    for key, val in args.items():
        if val is None or val == "":
            continue
        if isinstance(val, bool):
            formatted = "true" if val else "false"
        else:
            formatted = str(val)
        parts.append(f"{key}={formatted}")
    raw = ",".join(parts)
    return raw.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`").replace("$(", "\\$(")


def evaluate(
    name: str,
    *,
    tasks: list[str],
    model: str | Run | None = None,
    endpoint: str | None = None,
    model_type: str = "vllm",
    model_args: dict[str, Any] | None = None,
    eval_args: dict[str, Any] | None = None,
    install: str | Path | list[str] | None = SWISSAI_LM_EVAL,
    parent: str | Run | None = None,
    resources: Resources | None = None,
    env: dict[str, str] | None = None,
    hooks: list[Hook] | None = None,
    overlays: list[SourceOverlay] | None = None,
    strictness: Strictness = "exec",
) -> Run:
    """Build a tracked ``lm-eval`` Run linked to an upstream model hash or live endpoint."""
    if not tasks:
        raise ValueError("lm_eval.evaluate requires at least one task.")
    if model is None and endpoint is None:
        raise ValueError("lm_eval.evaluate requires either model=... or endpoint=...")

    inputs: dict[str, str | Run] = {}
    margs = dict(model_args or {})
    if endpoint is not None:
        margs.setdefault("base_url", endpoint)
        if model_type == "vllm":
            model_type = "local-completions"
        if model is not None:
            inputs["model"] = model
            margs.setdefault("model", "$SB_INPUT_MODEL")
    elif model is not None:
        inputs["model"] = model
        margs.setdefault("pretrained", "$SB_INPUT_MODEL")

    margs_str = _format_model_args(margs)
    extra_eval_tokens = lm_eval_to_args(dict(eval_args or {}))

    base_cmd = [
        "python3",
        "-m",
        "lm_eval",
        "run",
        "--model",
        model_type,
        "--tasks",
        ",".join(tasks),
        *extra_eval_tokens,
    ]
    quoted_base = shlex.join(base_cmd)
    install_block = ""
    if install is not None:
        if isinstance(install, list):
            install_tokens = [str(tok) for tok in install]
        elif isinstance(install, Path):
            install_tokens = [str(install)]
        elif install.lstrip().startswith("-"):
            install_tokens = shlex.split(install)
        else:
            install_tokens = [install]
        install_cmd = shlex.join(
            [
                "pip",
                "install",
                "--no-build-isolation",
                "--break-system-packages",
                *install_tokens,
            ]
        )
        install_block = f"{install_cmd}\n"

    # Keep $SB_INPUT_MODEL and $SB_RUN_DIR expandable inside the step shell script.
    bash_body = (
        f"{install_block}"
        'mkdir -p "$SB_RUN_DIR/outputs/eval_results"\n'
        f'exec {quoted_base} --model_args "{margs_str}" '
        '--output_path "$SB_RUN_DIR/outputs/eval_results"\n'
    )

    res = (
        dataclasses.replace(resources)
        if resources is not None
        else Resources(
            nodes=1,
            gpus_per_node=0 if endpoint is not None else 4,
            ranks_per_node=1,
            env="vllm",
        )
    )
    step = Step(name="eval", bash=bash_body, ranks_per_node=1)
    return Run(
        name=name,
        kind="lm_eval",
        spec={
            "tasks": list(tasks),
            "model_type": model_type,
            "model_args": dict(model_args or {}),
            "eval_args": dict(eval_args or {}),
            "endpoint": endpoint,
            "install": str(install) if isinstance(install, Path) else install,
        },
        exec_spec={"nodes": res.nodes, "gpus_per_node": res.gpus_per_node},
        steps=[step],
        resources=res,
        env=dict(env or {}),
        hooks=list(hooks or []),
        overlays=list(overlays or []),
        parent=parent,
        inputs=inputs,
        strictness=strictness,
        artifacts={"eval_results": "eval_results"},
        cache_paths=["outputs/eval_results"],
    )
