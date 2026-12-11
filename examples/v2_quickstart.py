"""Spellbook v2 quickstart — tiny 1-node (4-GPU) runnable Megatron example.

Uses Megatron's ``--mock-data`` and ``NullTokenizer`` so every run fits on a single
Alps GH200 node in a couple of minutes without external datasets or checkpoints.

Dry-run from the repo root:
    uv run sb submit examples/v2_quickstart.py --dry-run
    uv run sb ls
    uv run sb tree
    uv run sb diff <base_hash> <tp2_hash>

Submit a single run live (with your Slurm defaults or SB_ACCOUNT/SB_PARTITION):
    uv run sb submit examples/v2_quickstart.py --only tiny-base
"""

from __future__ import annotations

import os
from pathlib import Path

from spellbook import AutoRequeue, Resources, Run, SourceOverlay, Step, Vetnode
from spellbook.adapters import megatron

# Single-node (4-GPU) Alps resources; account/partition inherit Slurm or $SB_ACCOUNT/$SB_PARTITION.
# Uses the default Apertus2 Megatron EDF (containers/megatron/apertus2-megatron.toml).
SINGLE_NODE = Resources(nodes=1, gpus_per_node=4, time="00:15:00")
MEGATRON_SCRIPT = os.environ.get("MEGATRON_ENTRYPOINT", "/opt/megatron-lm/pretrain_gpt.py")

# Mount swiss-ai/Megatron-LM-MoE@main read-only into /opt/megatron-lm by default;
# set MEGATRON_PATH=/path/to/checkout to test a local working tree instead.
_LOCAL_MEGATRON = os.environ.get("MEGATRON_PATH")
OVERLAYS = (
    [SourceOverlay(mount="/opt/megatron-lm", checkout=Path(_LOCAL_MEGATRON))]
    if _LOCAL_MEGATRON
    else [
        SourceOverlay(
            mount="/opt/megatron-lm",
            repo=megatron.SWISSAI_MEGATRON_REPO,
            ref=os.environ.get("MEGATRON_REF", "main"),
        )
    ]
)

# Tiny ~45M dense GPT model with mock data — fast enough to test end-to-end on 1 node.
TINY_CFG = {
    "num_layers": 6,
    "hidden_size": 512,
    "ffn_hidden_size": 1376,
    "num_attention_heads": 8,
    "num_query_groups": 4,
    "group_query_attention": True,
    "seq_length": 1024,
    "max_position_embeddings": 1024,
    "vocab_size": 32000,
    "tokenizer_type": "NullTokenizer",
    "position_embedding_type": "rope",
    "normalization": "RMSNorm",
    "swiglu": True,
    "untie_embeddings_and_output_weights": True,
    "disable_bias_linear": True,
    "mock_data": True,
    "lr": 3e-4,
    "min_lr": 3e-5,
    "lr_decay_style": "cosine",
    "lr_warmup_iters": 2,
    "train_iters": 20,
    "eval_iters": 0,
    "eval_interval": 100,
    "save_interval": 10,
    "log_interval": 1,
    "tp": 1,
    "pp": 1,
    "mbs": 2,
    "gbs": 16,
    "bf16": True,
    "use_distributed_optimizer": True,
}

# 1. Base run (DP=4 across the 4 GPUs).
base = megatron.train(
    "tiny-base",
    TINY_CFG,
    entrypoint=MEGATRON_SCRIPT,
    resources=SINGLE_NODE,
    overlays=OVERLAYS,
    hooks=[Vetnode(), AutoRequeue()],
    strictness="exec",
)

# 2. Parallelism variation (TP=2, DP=2): same semantic_hash as base, distinct exec_hash!
tp2 = megatron.train(
    "tiny-tp2",
    {**TINY_CFG, "tp": 2},
    parent=base,
    entrypoint=MEGATRON_SCRIPT,
    resources=SINGLE_NODE,
    overlays=OVERLAYS,
    hooks=[Vetnode(), AutoRequeue()],
    strictness="exec",
)

# 3. Hyperparameter ablation (higher LR): distinct semantic_hash and exec_hash.
lr_high = megatron.train(
    "tiny-lr1e3",
    {**TINY_CFG, "lr": 1e-3, "min_lr": 1e-4},
    parent=base,
    entrypoint=MEGATRON_SCRIPT,
    resources=SINGLE_NODE,
    overlays=OVERLAYS,
    hooks=[Vetnode(), AutoRequeue()],
    strictness="exec",
)

# 4. Downstream inspection step linked to base by hash (runs host bash + container Python).
inspect_ckpt = Run(
    name="tiny-inspect",
    kind="diagnostic",
    inputs={"model": base},
    steps=[
        Step(
            "list-ckpts",
            host=True,
            bash='echo "Inspecting checkpoints from $SB_INPUT_MODEL" && ls -la "$SB_INPUT_MODEL"',
        ),
        Step(
            "gpu-probe",
            wait_for=["list-ckpts"],
            python=(
                "import os, torch; "
                'print("rank", os.environ.get("SLURM_PROCID"), torch.cuda.get_device_name(0))'
            ),
        ),
    ],
    resources=Resources(nodes=1, gpus_per_node=4, time="00:05:00"),
)

runs = [base, tp2, lr_high, inspect_ckpt]
