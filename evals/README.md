# Evaluations

Spellbook v2 runs evaluations through [`spellbook.adapters.lm_eval`](../spellbook/adapters/lm_eval.py), [`spellbook.adapters.vllm`](../spellbook/adapters/vllm.py), and [`spellbook.store.watcher`](../spellbook/store/watcher.py) (`sb watch`). Legacy v1 launchers remain in this directory for existing configs.

## Spellbook v2: vLLM + `lm-eval`

`lm_eval.evaluate()` defaults to:
- Container: `env="vllm"` ([`containers/vllm/vllm-alps7.toml`](../containers/vllm/vllm-alps7.toml), vLLM `0.31.0` + Torch `2.13`)
- Harness: `SWISSAI_LM_EVAL` (`lm-eval[api] @ git+https://github.com/swiss-ai/lm-evaluation-harness.git@main`). Pass `install=None` if `lm_eval` is already baked into your container, or pass a local checkout path.
- Results: saved to `$SB_RUN_DIR/outputs/eval_results` and recorded in `manifest.json`.

### Mode 1: In-process vLLM

```python
from spellbook import Resources, Vetnode
from spellbook.adapters import lm_eval

ev = lm_eval.evaluate(
    "qwen3-gsm8k",
    tasks=["gsm8k"],
    model="Qwen/Qwen3-0.6B",  # or an upstream Bridge export Run / "<hash>"
    model_type="vllm",
    model_args={
        "tensor_parallel_size": 1,
        "dtype": "bfloat16",
        "gpu_memory_utilization": 0.6,
        "max_model_len": 2048,
    },
    eval_args={"batch_size": "auto", "limit": 16},
    resources=Resources(nodes=1, gpus_per_node=1, time="00:15:00", env="vllm", jit_cache="tmp"),
    hooks=[Vetnode()],
)
```

### Mode 2: Server-backed (`vllm serve` + `local-completions`)

Either launch `vllm.serve(...)` separately and pass `endpoint="http://<host>:8000/v1/completions"` to `lm_eval.evaluate(model=..., endpoint=...)` (which automatically switches to `local-completions` and uses `model=` instead of `pretrained=`), or combine both steps in one coordinated 2-step `Run` with `HttpReady(":8000/health")` + `wait_for=["vllm"]` + `share_node=True` so Spellbook automatically tears down the vLLM server once evaluation finishes.

See [`examples/v2_vllm_eval_quickstart.py`](../examples/v2_vllm_eval_quickstart.py) for working examples of both modes:

```bash
SB_ACCOUNT=csstaff SB_PARTITION=normal uv run sb submit examples/v2_vllm_eval_quickstart.py
```

## Automatic Checkpoint Evaluation (`sb watch`)

`sb watch` replaces ad-hoc cron loops with a self-scheduling Slurm job (`sbatch --begin=now+<N>minute` in an `EXIT` trap). It watches a training Run's checkpoints by hash (or a raw directory), calls `on_checkpoint(ckpt_ref, step)` whenever a new step appears, and chains returned `Run`s (such as `hfconverter.export_hf` → `lm_eval.evaluate`) via Slurm `afterok` dependencies:

```bash
# Start a watcher (checks every 30 min, serializes evals, stops once training completes)
uv run sb watch start examples/v2_eval_watcher.py \
  --target <train_run_hash> \
  --interval 30 \
  --singleton \
  --stop-on-done

# One-shot check or dry-run
uv run sb watch check examples/v2_eval_watcher.py --target <train_run_hash> --dry-run

# Inspect or stop
uv run sb watch ls
uv run sb watch stop <watcher_id>
```

Watcher state, logs, `submitted_steps.txt`, and `stop` markers live under `<store>/watchers/<watcher_id>/` (never `$HOME`).

## Legacy v1 Launchers (`evals/`)

The pre-v2 Jinja/dataclass launchers remain intact for existing scripts:
- `evals/megatron_eval.py` — direct Megatron-LM evaluation jobs
- `evals/vllm_eval.py` — standalone `VLLMEvalConfig` launcher
- `evals/pipeline.py` — `CheckpointPipelineConfig` (Megatron-Bridge export → eval)
- `evals/watcher.py` — legacy self-scheduling watcher (`python -m evals.watcher start --config ...`)
- `evals/flags.py` — shared `--model_args` and CLI flag formatting (also reused by `spellbook.adapters.lm_eval`)
