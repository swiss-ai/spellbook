# NeMo-RL GRPO through NeMo Gym (Legacy v1 Example)

> **Spellbook v2:** For new NeMo-RL runs on Alps GH200, use [`spellbook.adapters.nemorl.train()`](../../spellbook/adapters/nemorl.py) with `env="nemo-rl"` ([`containers/nemo-rl/nemo-rl-alps7.toml`](../../containers/nemo-rl/nemo-rl-alps7.toml)) and `RayShim` (single-`srun` Ray cluster with GH200 NUMA affinity). See [`examples/v2_nemorl_quickstart.py`](../../examples/v2_nemorl_quickstart.py).

This directory holds the worked v1 example for Apertus2 KDA 5B against NeMo Gym's `instruction_following` environment on two nodes:

```bash
# 1. One-time Gym venv and dataset prep (CPU-only; see tools/gym_data/README.md)
uv run python experiments/nemorl_gym_example/prepare_data.py

# 2. Render and submit via legacy main.py
uv run python main.py render experiments/nemorl_gym_example/experiment.py
uv run python main.py submit experiments/nemorl_gym_example/experiment.py
```

## Important Gotchas (Still Relevant to NeMo Gym Recipes)

- **Eval batch divisibility:** `eval_global_batch_size` defaults to `global_batch_size` and must be divisible by `world_size / (TP × PP × CP)` (expert parallelism does not reduce DP).
- **`top_p`:** Keep `top_p < 1.0` when `top_k = 0` so the full vocabulary tail is not sampled.
- **Base checkpoints without chat markers:** Use a passthrough chat template that concatenates message contents directly.
- **Squashfs mount target:** Mount the Gym venv squashfs at the exact `gym_venv_dir` path where it was built (editable `.pth` files hold absolute paths).
