# Containers & Alps EDFs

Spellbook bundles ready-to-use Alps GH200 Environment Definition Files (EDFs) aligned with [`eth-cscs/alps-extended-images`](https://github.com/eth-cscs/alps-extended-images), plus custom app build definitions.

## Bundled EDFs and Aliases

Pass any alias or `.toml` path to `Resources(env=...)` or `sb run --env ...`:

| Alias | Path | Image | Use |
|---|---|---|---|
| `megatron` (default) | [`megatron/apertus2-megatron.toml`](megatron/apertus2-megatron.toml) | `jfrog.svc.cscs.ch/docker-group-csstaff/alps-images/apertus-2-megatron:alps7-dev-2ad6438...` | Megatron-LM training & tests (PyTorch 2.13, TE 2.17, UCCL-EP) |
| `nemo-rl`, `nemorl` | [`nemo-rl/nemo-rl-alps7.toml`](nemo-rl/nemo-rl-alps7.toml) | `jfrog.svc.cscs.ch/docker-group-csstaff/alps-images/nemo-rl-cuda:alps7-dev-62e3c495...` | NeMo-RL GRPO with Megatron-Core, Megatron-Bridge, vLLM, and Gym client |
| `vllm` | [`vllm/vllm-alps7.toml`](vllm/vllm-alps7.toml) | `jfrog.svc.cscs.ch/docker-group-csstaff/alps-images/vllm-cuda:alps7-dev` | vLLM `0.31.0` serving and `lm-eval` (Torch 2.13, UCCL-EP, Mooncake CXI) |
| `megachonk` | `/capstor/store/cscs/swissai/infra01/users/gfu/img/alps-pytorch2512-megachonk.toml` | Local PyTorch 25.12 + TE 2.17 sqsh | Optional local fallback |

## EDF Merging & Cache Hygiene

At job preparation time, `spellbook.runner.edf.prepare_edf()` writes a job-local `$SB_RUN_DIR/environment.toml`:
- Preserves `[annotations]` verbatim (including `com.hooks.cxi.enabled` and `com.hooks.netstack.source`).
- Merges extra `:ro` mounts from `SourceOverlay` and `mount_inputs_ro=True`.
- Injects persistent caches (`XDG_CACHE_HOME`, `HF_HOME`, `TORCH_HOME`, `VLLM_CACHE_ROOT`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `WANDB_CACHE_DIR`) on Ritom (or scratch fallback), never `$HOME`.
- Places JIT/compiler caches (`CUDA_CACHE_PATH`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, `DG_JIT_CACHE_DIR`) on Ritom (`jit_cache="ritom"`, default) or node-local RAM `/tmp/sb-jit-${SLURM_JOB_ID}/...` (`jit_cache="tmp"`).

## Custom Image Definitions

- [`nemo-rl/README.md`](nemo-rl/README.md) — NeMo-RL image build layout and pin notes
- [`vllm-apertus2/README.md`](vllm-apertus2/README.md) — Custom Apertus2 vLLM 0.28 + UCCL + NIXL image build
