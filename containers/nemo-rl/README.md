# `nemo-rl` Container & EDFs

## Recommended Runtime EDF (Spellbook v2)

Use [`nemo-rl-alps7.toml`](nemo-rl-alps7.toml) (`env="nemo-rl"`), which is the default for [`spellbook.adapters.nemorl.train()`](../../spellbook/adapters/nemorl.py):

- **Image:** `jfrog.svc.cscs.ch/docker-group-csstaff/alps-images/nemo-rl-cuda:alps7-dev-62e3c495bd4200880fc6c652bf9fc68c`
- **Included stack:** NeMo-RL, Megatron-Core, Megatron-Bridge, vLLM (`0.28.0+apertus2`), and NeMo Gym client baked in with release patches under `/opt/alps/`.
- **Runtime launch:** `nemorl.train()` uses `RayShim` (single-`srun` Ray cluster, GH200 `nvidia-smi topo -m` GPU→CPU NUMA affinity map, `numactl --membind=0-3`, and clean `SLURM_*`/`PMIX*` env stripping).
- **Example:** [`examples/v2_nemorl_quickstart.py`](../../examples/v2_nemorl_quickstart.py)

```bash
SB_ACCOUNT=csstaff SB_PARTITION=normal \
  uv run sb submit examples/v2_nemorl_quickstart.py --only nemorl-smoke
```

To test local source edits on top of the baked image, pass `overlays=[SourceOverlay(mount="/opt/nemo-rl", checkout=...)]` (or `mount="/opt/megatron-lm"` / `"/opt/megatron-bridge"`).

## Legacy Custom Image Recipe (`Containerfile`, `nemo-rl.toml`)

The `Containerfile` and `nemo-rl.toml` in this directory predate the consolidated `alps-extended-images` NeMo-RL image and target a Megatron-only NeMo-RL stack (no vLLM) matching `pytorch2512` ("megachonk") pins:

| Component | Pin | Purpose |
|---|---|---|
| UCCL-EP | `swiss-ai/uccl@fa4c325c` | `uccl.ep` + `deep_ep` wrapper for Megatron flex dispatcher |
| TransformerEngine | `v2.17` | CUDA graph support |
| DeepGEMM / grouped_gemm | `559d79fb` / `45118e54` | FP8 / MoE grouped GEMM |
| nvidia-resiliency-ext | `0.6.0` | Async checkpoint save support |
| Emerging-Optimizers / FLA | `cc1385ee` / `v0.5.2` | Decoupled Muon and KDA kernels |
| ray / flashinfer / openai / uv | `2.56.1` / `0.6.18.post1` / `2.7.2` / `0.11.23` | Ray runtime, FlashInfer sampling, Gym client compatibility |

### Notes for Custom Builds
- `PATH` in EDF `[env]` is required so host `~/.local/bin/python` never shadows `/usr/bin/python` inside the container.
- Installs use `uv pip install --system` constrained against `/opt/alps/base-pins.txt` so base `torch`/`triton`/`numpy` are never replaced.
- To contribute updates upstream to `eth-cscs/alps-extended-images`, sync this directory (excluding `README.md`) into `Alps-Images/apps/nemo-rl/` and build from the repo root.
