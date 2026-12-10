"""Thin Layer 3 adapter for lm-eval (offline HF/vLLM or live endpoint)."""

from __future__ import annotations

import dataclasses
import shlex
from typing import Any

from evals.flags import model_args as format_model_args
from evals.flags import to_args as lm_eval_to_args
from spellbook.runner import Hook, Resources, SourceOverlay, Step
from spellbook.store import Run, Strictness


def evaluate(
    name: str,
    *,
    tasks: list[str],
    model: str | Run | None = None,
    endpoint: str | None = None,
    model_type: str = "vllm",
    model_args: dict[str, Any] | None = None,
    eval_args: dict[str, Any] | None = None,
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
    if model is not None:
        inputs["model"] = model
        margs.setdefault("pretrained", "$SB_INPUT_MODEL")
    if endpoint is not None:
        margs.setdefault("base_url", endpoint)
        if model_type == "vllm":
            model_type = "local-completions"

    margs_str = format_model_args(margs)
    extra_eval_tokens = lm_eval_to_args(dict(eval_args or {}))

    base_cmd = [
        "lm_eval",
        "--model",
        model_type,
        "--tasks",
        ",".join(tasks),
        *extra_eval_tokens,
    ]
    quoted_base = shlex.join(base_cmd)
    # Keep $SB_INPUT_MODEL and $SB_RUN_DIR expandable inside the step shell script.
    bash_body = (
        'mkdir -p "$SB_RUN_DIR/outputs/eval_results"\n'
        f'exec {quoted_base} --model_args "{margs_str}" '
        '--output_path "$SB_RUN_DIR/outputs/eval_results"\n'
    )

    res = (
        dataclasses.replace(resources)
        if resources is not None
        else Resources(
            nodes=1,
            gpus_per_node=0 if endpoint is not None and model is None else 4,
            ranks_per_node=1,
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
        },
        exec_spec={"nodes": res.nodes, "gpus_per_node": res.gpus_per_node},
        steps=[step],
        resources=res,
        env=dict(env or {}),
        hooks=list(hooks or []),
        overlays=list(overlays or []),
        inputs=inputs,
        strictness=strictness,
        artifacts={"eval_results": "eval_results"},
    )
