"""Thin Layer 3 adapter for Megatron-Bridge checkpoint export to Hugging Face."""

from __future__ import annotations

import dataclasses
import shlex

from spellbook.runner import Hook, Resources, SourceOverlay, Step, TorchDistShim
from spellbook.store import Run, Strictness


def export_hf(
    name: str,
    *,
    source: str | Run,
    hf_model: str,
    bridge_script: str = "/opt/megatron-bridge/scripts/conversion/export_hf.py",
    tp: int = 1,
    pp: int = 1,
    ep: int = 4,
    etp: int = 1,
    torch_dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    extra_args: list[str] | None = None,
    resources: Resources | None = None,
    env: dict[str, str] | None = None,
    hooks: list[Hook] | None = None,
    overlays: list[SourceOverlay] | None = None,
    strictness: Strictness = "exec",
) -> Run:
    """Build a tracked Megatron-Bridge HF export ``Run`` linked to an upstream checkpoint hash."""
    res = (
        dataclasses.replace(resources)
        if resources is not None
        else Resources(nodes=1, gpus_per_node=4)
    )
    world_size = res.nodes * res.gpus_per_node
    if world_size != tp * pp * ep:
        raise ValueError(
            f"nodes * gpus_per_node ({world_size}) must equal tp * pp * ep ({tp * pp * ep})."
        )

    cli_args = [
        "python3",
        bridge_script,
        "--hf-model",
        hf_model,
        "--torch-dtype",
        torch_dtype,
        "--tensor-model-parallel-size",
        str(tp),
        "--pipeline-model-parallel-size",
        str(pp),
        "--expert-model-parallel-size",
        str(ep),
        "--expert-tensor-parallel-size",
        str(etp),
    ]
    if trust_remote_code:
        cli_args.append("--trust-remote-code")
    if extra_args:
        cli_args.extend(str(a) for a in extra_args)

    bash_body = (
        'mkdir -p "$SB_RUN_DIR/outputs/hf"\n'
        f"exec {shlex.join(cli_args)} "
        '--megatron-path "$SB_INPUT_CHECKPOINT" '
        '--hf-path "$SB_RUN_DIR/outputs/hf"\n'
    )

    step = Step(
        name="export",
        bash=bash_body,
        rank_shim=TorchDistShim(numa_bind=True, tmp_cache=False),
    )

    return Run(
        name=name,
        kind="bridge.export_hf",
        spec={
            "hf_model": hf_model,
            "torch_dtype": torch_dtype,
            "trust_remote_code": trust_remote_code,
            "extra_args": list(extra_args or []),
        },
        exec_spec={
            "tp": tp,
            "pp": pp,
            "ep": ep,
            "etp": etp,
            "nodes": res.nodes,
            "gpus_per_node": res.gpus_per_node,
        },
        steps=[step],
        resources=res,
        env=dict(env or {}),
        hooks=list(hooks or []),
        overlays=list(overlays or []),
        inputs={"checkpoint": source},
        strictness=strictness,
        mount_inputs_ro=True,
        artifacts={"hf": "hf"},
    )
