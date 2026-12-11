"""Example checkpoint watcher factory for ``sb watch``.

Each time the watched training Run saves a new checkpoint step, Spellbook calls
``on_checkpoint(ckpt_ref, step)`` with ``ckpt_ref == "<run_id>@<step>"`` and
chains the returned Runs via Slurm ``afterok`` dependencies.

Start a self-scheduling watcher (checks every 30 minutes, stops when training completes):
    SB_ACCOUNT=csstaff SB_PARTITION=normal \\
      uv run sb watch start examples/v2_eval_watcher.py \\
      --target <train_run_hash> --interval 30 --stop-on-done --singleton

One-shot dry-run check:
    uv run sb watch check examples/v2_eval_watcher.py --target <train_run_hash> --dry-run

Stop the watcher:
    uv run sb watch stop v2_eval_watcher-<train_run_hash>
"""

from __future__ import annotations

import os

from spellbook import Resources, Run, Vetnode
from spellbook.adapters import hfconverter, lm_eval

HF_REFERENCE = os.environ.get("HF_REFERENCE_MODEL", "Qwen/Qwen3-0.6B")


def on_checkpoint(ckpt_ref: str, step: int) -> list[Run]:
    """Export each Megatron checkpoint via swiss-ai/hfconverter, then evaluate with vLLM + lm-eval."""
    export = hfconverter.export_hf(
        f"export-step-{step}",
        source=ckpt_ref,
        hf_reference=HF_REFERENCE,
        tp=1,
        pp=1,
        ep=1,
        resources=Resources(nodes=1, gpus_per_node=1, time="00:20:00", env="nemo-rl"),
        hooks=[Vetnode()],
    )
    ev = lm_eval.evaluate(
        f"gsm8k-step-{step}",
        tasks=["gsm8k"],
        model=export,
        model_type="vllm",
        model_args={
            "tensor_parallel_size": 1,
            "dtype": "bfloat16",
            "gpu_memory_utilization": 0.6,
            "max_model_len": 2048,
        },
        eval_args={"batch_size": "auto", "limit": 64},
        resources=Resources(nodes=1, gpus_per_node=1, time="00:20:00", env="vllm", jit_cache="tmp"),
        hooks=[Vetnode()],
    )
    return [export, ev]
