"""Spellbook v2 NeMo-RL quickstart — 1-node (4-GPU) GRPO smoke on GSM8K.

Uses the consolidated Alps NeMo-RL image (containers/nemo-rl/nemo-rl-alps7.toml),
RayShim (GH200 GPU->CPU NUMA affinity + numactl --membind=0-3 + SLURM/PMIX env
stripping), and NeMo-RL's baked grpo_smoke.yaml (Qwen3-0.6B on GSM8K).

Dry-run:
    uv run sb submit examples/v2_nemorl_quickstart.py --dry-run

Submit live on 1 Alps GH200 node:
    SB_ACCOUNT=csstaff SB_PARTITION=normal uv run sb submit examples/v2_nemorl_quickstart.py --only nemorl-smoke
"""

from __future__ import annotations

from spellbook import Resources, Vetnode
from spellbook.adapters import nemorl

SINGLE_NODE = Resources(nodes=1, gpus_per_node=4, time="00:20:00", env="nemo-rl")

# 1. Fast 1-node, 3-step GRPO smoke (colocated vLLM + Megatron-Core on 4 GH200 GPUs).
smoke = nemorl.train(
    "nemorl-smoke",
    config="/opt/nemo-rl/examples/configs/grpo_smoke.yaml",
    overrides=[
        "cluster.num_nodes=1",
        "cluster.gpus_per_node=4",
        "grpo.max_num_steps=3",
        "policy.dtensor_cfg.enabled=false",
        "policy.megatron_cfg.enabled=true",
        "policy.optimizer=null",
        "policy.scheduler=null",
        "policy.train_micro_batch_size=2",
        "policy.generation.vllm_cfg.tensor_parallel_size=1",
        "checkpointing.enabled=false",
        "logger.wandb_enabled=false",
        "logger.tensorboard_enabled=false",
    ],
    resources=SINGLE_NODE,
    hooks=[Vetnode()],
    strictness="exec",
)

# 2. Longer 10-step variation linked to smoke by parent hash.
smoke_10 = nemorl.train(
    "nemorl-smoke-10steps",
    config="/opt/nemo-rl/examples/configs/grpo_smoke.yaml",
    parent=smoke,
    overrides=[
        "cluster.num_nodes=1",
        "cluster.gpus_per_node=4",
        "grpo.max_num_steps=10",
        "policy.dtensor_cfg.enabled=false",
        "policy.megatron_cfg.enabled=true",
        "policy.optimizer=null",
        "policy.scheduler=null",
        "policy.train_micro_batch_size=2",
        "policy.generation.vllm_cfg.tensor_parallel_size=1",
        "checkpointing.enabled=true",
        "checkpointing.save_period=10",
        "logger.wandb_enabled=false",
        "logger.tensorboard_enabled=false",
    ],
    resources=SINGLE_NODE,
    hooks=[Vetnode()],
    strictness="exec",
)

runs = [smoke, smoke_10]
