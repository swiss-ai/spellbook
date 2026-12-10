"""Spellbook v2 quickstart — hash-connected training, ablations, and custom steps.

Dry-run from the repo root:
    uv run sb submit examples/v2_quickstart.py --dry-run
    uv run sb ls
    uv run sb tree
    uv run sb diff <base_hash> <fp8_hash>
"""

from __future__ import annotations

from spellbook import AutoRequeue, Resources, Run, SlackNotify, Step, Vetnode
from spellbook.adapters import bridge, lm_eval, megatron

# Default Alps resources (account/partition default to Slurm or $SB_ACCOUNT / $SB_PARTITION).
ALPS = Resources(nodes=2, gpus_per_node=4, time="02:00:00", env="megachonk")

# 1. Base Megatron training run (parallelism/precision auto-classified into exec_spec).
BASE_CFG = {
    "num_layers": 32,
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "seq_length": 4096,
    "lr": 3e-4,
    "tp": 2,
    "pp": 2,
    "ep": 2,
    "mbs": 1,
    "gbs": 256,
    "bf16": True,
}

base = megatron.train(
    "apertus-8b-base",
    BASE_CFG,
    resources=ALPS,
    hooks=[Vetnode(), AutoRequeue(), SlackNotify()],
    strictness="exec",
)

# 2. Ablation linked by parent hash — re-renders Megatron flags cleanly with FP8 enabled.
fp8 = megatron.train(
    "apertus-8b-fp8",
    {**BASE_CFG, "bf16": False, "fp8_format": "hybrid"},
    parent=base,
    resources=ALPS,
    hooks=[Vetnode(), AutoRequeue(), SlackNotify()],
    strictness="exec",
)

# 3. Downstream stages (can also live in separate files referencing the hash string directly).
export = bridge.export_hf(
    "apertus-8b-fp8-export",
    source=fp8,
    hf_model="/capstor/store/cscs/swissai/infra01/apertus_checkpoints/ref",
    tp=1,
    pp=1,
    ep=4,
    resources=Resources(nodes=1, gpus_per_node=4, time="01:00:00", env="megachonk"),
)

eval_mmlu = lm_eval.evaluate(
    "apertus-8b-fp8-mmlu",
    tasks=["mmlu", "gsm8k"],
    model=export,
    resources=Resources(nodes=1, gpus_per_node=4, time="01:00:00", env="megachonk"),
)

# 4. Custom host bash + container srun step without editing Spellbook core.
custom_probe = Run(
    name="custom-probe",
    kind="diagnostic",
    inputs={"model": export},
    steps=[
        Step("host-info", host=True, bash='echo "Nodes: $SLURM_NODELIST | Model: $SB_INPUT_MODEL"'),
        Step(
            "gpu-check",
            wait_for=["host-info"],
            python='import os, torch; print(os.environ.get("SLURM_PROCID"), torch.cuda.device_count())',
        ),
    ],
    resources=Resources(nodes=1, gpus_per_node=4, time="00:10:00", env="megachonk"),
)

runs = [base, fp8, export, eval_mmlu, custom_probe]
