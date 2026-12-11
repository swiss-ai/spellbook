"""Spellbook v2 vLLM + lm-eval quickstart — in-process and server-backed eval on Alps GH200.

Uses the consolidated Alps vLLM image (containers/vllm/vllm-alps7.toml, vLLM 0.31.0 + Torch 2.13)
and runs fast GSM8K smoke evaluations on Qwen/Qwen3-0.6B in two modes:

1. ``vllm-eval-inproc``: single-step in-process ``lm_eval --model vllm``.
2. ``vllm-eval-served``: coordinated 2-step ``Run`` — Step 1 starts ``vllm serve`` with
   ``HttpReady(":8000/health")`` and Step 2 waits for it, runs ``lm_eval --model local-completions``
   against ``http://127.0.0.1:8000/v1/completions``, and tears the server down automatically.

Dry-run:
    uv run sb submit examples/v2_vllm_eval_quickstart.py --dry-run

Submit live on 1 Alps GH200 GPU:
    SB_ACCOUNT=csstaff SB_PARTITION=normal uv run sb submit examples/v2_vllm_eval_quickstart.py
"""

from __future__ import annotations

import os
import shlex

from spellbook import HttpReady, Resources, Run, Step, Vetnode
from spellbook.adapters import lm_eval

MODEL = os.environ.get("VLLM_EVAL_MODEL", "Qwen/Qwen3-0.6B")
LM_EVAL_INSTALL = os.environ.get("LM_EVAL_INSTALL", lm_eval.SWISSAI_LM_EVAL)

ONE_GPU = Resources(nodes=1, gpus_per_node=1, time="00:15:00", env="vllm", jit_cache="tmp")

# 1. In-process vLLM evaluation via lm_eval.evaluate()
eval_inproc = lm_eval.evaluate(
    "vllm-eval-inproc",
    tasks=["gsm8k"],
    model=MODEL,
    model_type="vllm",
    model_args={
        "tensor_parallel_size": 1,
        "dtype": "bfloat16",
        "gpu_memory_utilization": 0.6,
        "max_model_len": 2048,
    },
    eval_args={
        "batch_size": "auto",
        "limit": 16,
    },
    install=LM_EVAL_INSTALL,
    resources=ONE_GPU,
    hooks=[Vetnode()],
    strictness="exec",
)

# 2. Coordinated 2-step server-backed evaluation (vllm serve + HttpReady -> lm_eval local-completions)
eval_served = Run(
    name="vllm-eval-served",
    kind="vllm.eval_served",
    spec={
        "tasks": ["gsm8k"],
        "limit": 16,
        "model_type": "local-completions",
        "max_model_len": 2048,
    },
    exec_spec={"nodes": 1, "gpus_per_node": 1, "tp": 1, "port": 8000},
    inputs={"model": MODEL},
    parent=eval_inproc,
    resources=ONE_GPU,
    hooks=[Vetnode()],
    artifacts={"eval_results": "eval_results"},
    steps=[
        Step(
            name="vllm",
            ranks_per_node=1,
            gpus_per_node=1,
            cpus_per_task=64,
            ready=HttpReady(":8000/health", timeout=300),
            bash=(
                'exec vllm serve "$SB_INPUT_MODEL" '
                "--host 0.0.0.0 --port 8000 "
                "--tensor-parallel-size 1 --dtype bfloat16 "
                "--gpu-memory-utilization 0.6 --max-model-len 2048\n"
            ),
        ),
        Step(
            name="eval",
            wait_for=["vllm"],
            share_node=True,
            ranks_per_node=1,
            gpus_per_node=0,
            cpus_per_task=16,
            bash=(
                "pip install --no-build-isolation --break-system-packages "
                f"{shlex.quote(LM_EVAL_INSTALL)}\n"
                'mkdir -p "$SB_RUN_DIR/outputs/eval_results"\n'
                "exec python3 -m lm_eval run "
                "--model local-completions "
                "--tasks gsm8k --limit 16 --batch_size 1 "
                '--model_args "model=$SB_INPUT_MODEL,base_url=http://127.0.0.1:8000/v1/completions,'
                "tokenizer=$SB_INPUT_MODEL,tokenizer_backend=huggingface,"
                'tokenized_requests=false,num_concurrent=8" '
                '--output_path "$SB_RUN_DIR/outputs/eval_results"\n'
            ),
        ),
    ],
    strictness="exec",
)

runs = [eval_inproc, eval_served]
