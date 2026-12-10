# Spellbook v2 Examples

Runnable, single-node Alps GH200 quickstarts demonstrating Layers 1–3.

## Quickstarts

| File | Stack | What it tests |
|---|---|---|
| [`v2_quickstart.py`](v2_quickstart.py) | Megatron-LM (`swiss-ai/Megatron-LM-MoE@main`) | `megatron.train`, `SourceOverlay`, `TorchDistShim`, `Vetnode`, `AutoRequeue`, semantic vs exec hash split (`tiny-base` vs `tiny-tp2` vs `tiny-lr1e3`), and a hash-linked downstream diagnostic `Run`. |
| [`v2_nemorl_quickstart.py`](v2_nemorl_quickstart.py) | NeMo-RL + Megatron-Core + vLLM (`env="nemo-rl"`) | `nemorl.train`, `RayShim` (single-`srun` Ray, GH200 NUMA affinity map, `numactl --membind=0-3`), 3-step GSM8K GRPO smoke on `Qwen/Qwen3-0.6B`. |
| [`v2_vllm_eval_quickstart.py`](v2_vllm_eval_quickstart.py) | vLLM `0.31.0` + `swiss-ai/lm-evaluation-harness@main` (`env="vllm"`) | Both in-process `lm_eval.evaluate(..., model_type="vllm")` and 2-step coordinated serving (`vllm serve` + `HttpReady(":8000/health")` → `lm_eval --model local-completions` → automatic server teardown). |
| [`v2_eval_watcher.py`](v2_eval_watcher.py) | `swiss-ai/hfconverter` export + vLLM `lm-eval` via `sb watch` | Self-scheduling `sbatch` watcher factory (`on_checkpoint(ckpt_ref, step)`) chaining `hfconverter.export_hf` → `lm_eval.evaluate` on each new checkpoint step. |

## Running

```bash
export SB_ACCOUNT=csstaff
export SB_PARTITION=normal

# Dry-run first (no sbatch)
uv run sb submit examples/v2_quickstart.py --dry-run

# Submit a single run live
uv run sb submit examples/v2_quickstart.py --only tiny-base
uv run sb submit examples/v2_nemorl_quickstart.py --only nemorl-smoke
uv run sb submit examples/v2_vllm_eval_quickstart.py

# Start an automatic checkpoint watcher against a training run hash
uv run sb watch start examples/v2_eval_watcher.py \
  --target <train_run_hash> --interval 30 --singleton --stop-on-done
```

Override defaults with environment variables where supported:
- `MEGATRON_PATH` / `MEGATRON_REF` for [`v2_quickstart.py`](v2_quickstart.py)
- `VLLM_EVAL_MODEL` / `LM_EVAL_INSTALL` for [`v2_vllm_eval_quickstart.py`](v2_vllm_eval_quickstart.py)
- `HF_REFERENCE_MODEL` for [`v2_eval_watcher.py`](v2_eval_watcher.py)
- `--store /path/to/store` to isolate test runs from `$SCRATCH/spellbook`
- `--pass-env HF_TOKEN --pass-env WANDB_API_KEY` to forward secrets cleanly
