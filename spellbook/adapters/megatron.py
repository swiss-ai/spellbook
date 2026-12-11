"""Thin Layer 3 adapter for Megatron-LM training on Alps."""

from __future__ import annotations

import dataclasses
import shlex
from pathlib import Path
from typing import Any

from spellbook.megatron.flags import to_args as megatron_to_args
from spellbook.runner import (
    Debugpy,
    Hook,
    NsysProfile,
    Resources,
    SourceOverlay,
    Step,
    TorchDistShim,
)
from spellbook.store import Run, Strictness

SWISSAI_MEGATRON_REPO = "https://github.com/swiss-ai/Megatron-LM-MoE.git"


# Keys that affect execution/numerics path rather than model/algorithm semantics.
_EXEC_KEYS = frozenset(
    {
        "tp",
        "pp",
        "ep",
        "etp",
        "cp",
        "vpp",
        "mbs",
        "gbs",
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
        "context_parallel_size",
        "num_layers_per_virtual_pipeline_stage",
        "micro_batch_size",
        "global_batch_size",
        "pipeline_model_parallel_layout",
        "sequence_parallel",
        "bf16",
        "fp16",
        "fp8_format",
        "fp8_recipe",
        "fp8_amax_history_len",
        "fp8_amax_compute_algo",
        "recompute_granularity",
        "recompute_method",
        "recompute_num_layers",
        "recompute_modules",
        "use_distributed_optimizer",
        "overlap_param_gather",
        "overlap_grad_reduce",
        "overlap_moe_expert_parallel_comm",
        "delay_wgrad_compute",
        "moe_token_dispatcher_type",
        "moe_grouped_gemm",
        "num_gpus",
        "profile",
        "profile_ranks",
        "profile_step_start",
        "profile_step_end",
    }
)

# Logging/observability metadata excluded from semantic and exec hashes.
_LOGGING_KEYS = frozenset(
    {
        "wandb_project",
        "wandb_entity",
        "wandb_exp_name",
        "wandb_id",
        "wandb_save_dir",
        "tensorboard_dir",
    }
)


def _split_spec_and_exec(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    spec: dict[str, Any] = {}
    exec_spec: dict[str, Any] = {}
    for k, v in config.items():
        if k in _LOGGING_KEYS:
            continue
        if k in _EXEC_KEYS:
            exec_spec[k] = v
        else:
            spec[k] = v
    return spec, exec_spec


def train(
    name: str,
    config: dict[str, Any],
    *,
    resources: Resources | None = None,
    entrypoint: str = "/opt/megatron-lm/pretrain_gpt.py",
    parent: str | Run | None = None,
    init_from: str | Run | None = None,
    data_path: str | None = None,
    extra_args: list[str] | None = None,
    env: dict[str, str] | None = None,
    hooks: list[Hook] | None = None,
    overlays: list[SourceOverlay] | None = None,
    numa_bind: bool = True,
    tmp_cache: bool = False,
    nsys: NsysProfile | None = None,
    debugpy: Debugpy | None = None,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_id: str | None = None,
    wandb_resume: str | None = None,
    auto_resume: bool = True,
    strictness: Strictness = "exec",
) -> Run:
    """Compile a Megatron-LM config dict into a tracked, hash-connected Layer 2 ``Run``."""
    cfg = dict(config)
    effective_data_path = data_path if data_path is not None else cfg.get("data_path")
    if effective_data_path is not None:
        cfg["data_path"] = str(effective_data_path)
    resolved_wandb_project = wandb_project or cfg.get("wandb_project")
    resolved_wandb_entity = wandb_entity or cfg.get("wandb_entity")
    resolved_wandb_id = wandb_id or cfg.get("wandb_id")
    if resolved_wandb_project:
        cfg.setdefault("wandb_project", resolved_wandb_project)
        cfg.setdefault("wandb_exp_name", name)
    if nsys is not None:
        cfg.setdefault("profile", True)
        if nsys.ranks is not None:
            cfg.setdefault("profile_ranks", list(nsys.ranks))

    spec, exec_spec = _split_spec_and_exec(cfg)
    if extra_args:
        spec["extra_args"] = [str(a) for a in extra_args]
    if entrypoint != "/opt/megatron-lm/pretrain_gpt.py":
        exec_spec["entrypoint"] = entrypoint
    cli_args = megatron_to_args(cfg, split_lists=True)
    if effective_data_path is not None:
        cli_args += ["--data-path", str(effective_data_path)]
    if extra_args:
        cli_args.extend(str(a) for a in extra_args)

    inputs: dict[str, str | Run] = {}
    if init_from is not None:
        inputs["model"] = init_from

    # Use inline rank script so $SB_RUN_DIR, $SB_INPUT_MODEL, and optional $SB_DEBUGPY_ARGS expand cleanly.
    megatron_root = str(Path(entrypoint).parent)
    quoted_rest = shlex.join([entrypoint, *cli_args])
    if auto_resume:
        load_block = (
            "LOAD_ARGS=()\n"
            'if [[ -f "$SB_RUN_DIR/outputs/checkpoints/latest_checkpointed_iteration.txt" ]]; then\n'
            '    LOAD_ARGS=(--load "$SB_RUN_DIR/outputs/checkpoints")\n'
            'elif [[ -n "${SB_INPUT_MODEL:-}" ]]; then\n'
            '    LOAD_ARGS=(--load "$SB_INPUT_MODEL")\n'
            "fi\n"
        )
        load_suffix = ' "${LOAD_ARGS[@]}"'
    else:
        load_block = ""
        load_suffix = ' --load "$SB_INPUT_MODEL"' if init_from is not None else ""

    bash_body = (
        f'export PYTHONPATH={shlex.quote(megatron_root)}"${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        f"{load_block}"
        f"exec python3 ${{SB_DEBUGPY_ARGS:-}} {quoted_rest} "
        f'--save "$SB_RUN_DIR/outputs/checkpoints"{load_suffix}\n'
    )

    raw_train_iters = cfg.get("train_iters")
    cache_target_step = (
        int(raw_train_iters)
        if isinstance(raw_train_iters, int)
        and not isinstance(raw_train_iters, bool)
        and raw_train_iters > 0
        else None
    )

    run_env = {"CUDA_DEVICE_MAX_CONNECTIONS": "1"}
    if env:
        run_env.update(env)

    res = dataclasses.replace(resources) if resources is not None else Resources()
    step = Step(
        name="train",
        bash=bash_body,
        rank_shim=TorchDistShim(
            numa_bind=numa_bind,
            tmp_cache=tmp_cache,
            nsys=nsys,
            debugpy=debugpy,
        ),
    )
    artifacts: dict[str, str] = {}
    if nsys is not None:
        artifacts["nsys"] = nsys.output_dir or "nsys"
    return Run(
        name=name,
        kind="megatron.train",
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
        artifacts=artifacts,
        wandb_project=str(resolved_wandb_project) if resolved_wandb_project else None,
        wandb_entity=str(resolved_wandb_entity) if resolved_wandb_entity else None,
        wandb_id=str(resolved_wandb_id) if resolved_wandb_id else None,
        wandb_resume=wandb_resume,
        cache_target_step=cache_target_step,
    )
