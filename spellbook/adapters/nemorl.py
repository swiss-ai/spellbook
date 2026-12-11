"""Thin Layer 3 adapter for NeMo-RL on Alps GH200 (single-srun RayShim)."""

from __future__ import annotations

import dataclasses
import shlex
from pathlib import Path
from typing import Any

from spellbook.runner import Hook, RayShim, Resources, SourceOverlay, Step
from spellbook.store import Run, Strictness


def train(
    name: str,
    *,
    config: str | Path | dict[str, Any],
    entrypoint: str = "/opt/nemo-rl/examples/run_grpo.py",
    overrides: list[str] | None = None,
    parent: str | Run | None = None,
    init_from: str | Run | None = None,
    train_nodes: int | None = None,
    gen_nodes: int | None = None,
    generation_backend: str = "vllm",
    resources: Resources | None = None,
    ray_port: int = 6379,
    numa_membind: str | None = "0-3",
    gpu_affinity_map: bool = True,
    env: dict[str, str] | None = None,
    hooks: list[Hook] | None = None,
    overlays: list[SourceOverlay] | None = None,
    strictness: Strictness = "exec",
) -> Run:
    """Build a tracked NeMo-RL ``Run`` using the Alps GH200 ``RayShim``."""
    res = (
        dataclasses.replace(resources)
        if resources is not None
        else Resources(gpus_per_node=4, env="nemo-rl")
    )
    if train_nodes is not None or gen_nodes is not None:
        t_nodes = train_nodes or 0
        g_nodes = gen_nodes or 0
        if t_nodes + g_nodes <= 0:
            raise ValueError("train_nodes + gen_nodes must be positive.")
        res.nodes = t_nodes + g_nodes

    override_list = list(overrides or [])
    inputs: dict[str, str | Run] = {}
    if init_from is not None:
        inputs["model"] = init_from

    run_env = {
        "UCCL_EP_TRANSPORT": "cxi",
    }
    if generation_backend == "vllm":
        run_env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if env:
        run_env.update(env)

    spec: dict[str, Any] = {
        "entrypoint": entrypoint,
        "config": str(config) if isinstance(config, (str, Path)) else config,
        "overrides": override_list,
    }
    exec_spec: dict[str, Any] = {
        "nodes": res.nodes,
        "gpus_per_node": res.gpus_per_node,
        "train_nodes": train_nodes,
        "gen_nodes": gen_nodes,
        "generation_backend": generation_backend,
        "numa_membind": numa_membind,
    }

    if isinstance(config, dict):
        import yaml

        yaml_text = yaml.safe_dump(config, sort_keys=True)
        setup_cfg = (
            "cat > \"$SB_RUN_DIR/nemorl_config.yaml\" <<'SB_NEMORL_YAML'\n"
            f"{yaml_text}SB_NEMORL_YAML\n"
        )
        config_flag = '--config "$SB_RUN_DIR/nemorl_config.yaml"'
    else:
        setup_cfg = ""
        config_flag = f"--config {shlex.quote(str(config))}"

    overrides_shell = f" {shlex.join(override_list)}" if override_list else ""
    model_override = ' "policy.model_name=$SB_INPUT_MODEL"' if init_from is not None else ""
    ckpt_override = ' "checkpointing.checkpoint_dir=$SB_RUN_DIR/outputs/checkpoints"'
    log_override = ' "logger.log_dir=$SB_RUN_DIR/outputs/nemorl_logs"'
    # NeMo-RL recipes resolve relative assets (e.g. examples/prompts/cot.txt) from the repo root.
    ep_path = Path(entrypoint)
    nemo_root = str(ep_path.parents[1]) if len(ep_path.parts) >= 3 else str(ep_path.parent)
    driver_bash = (
        f"{setup_cfg}"
        'export NRL_JOB_START_EPOCH="${NRL_JOB_START_EPOCH:-$(date +%s)}"\n'
        f"cd {shlex.quote(nemo_root)}\n"
        f"exec python3 {shlex.quote(entrypoint)} {config_flag}{overrides_shell}"
        f"{model_override}{ckpt_override}{log_override}\n"
    )

    ray_shim = RayShim(
        port=ray_port,
        gpus_per_node=res.gpus_per_node,
        numa_membind=numa_membind,
        gpu_affinity_map=gpu_affinity_map,
    )
    step = Step(
        name="nemorl",
        bash=driver_bash,
        ranks_per_node=1,
        rank_shim=ray_shim,
    )
    return Run(
        name=name,
        kind="nemorl.train",
        spec=spec,
        exec_spec=exec_spec,
        steps=[step],
        resources=res,
        env=run_env,
        hooks=list(hooks or []),
        overlays=list(overlays or []),
        parent=parent,
        inputs=inputs,
        strictness=strictness,
        mount_inputs_ro=init_from is not None,
    )
