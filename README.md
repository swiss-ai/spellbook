# Spellbook

Library-agnostic Slurm execution runner, hash-connected experiment store, and thin framework adapters for CSCS Alps (GH200).

## Architecture

Spellbook is split into three optional layers:

| Layer | Module / CLI | Role |
|---|---|---|
| **Layer 1 — Runner** | `spellbook.runner`, `sb run`, `sb alloc`, `sb srun` | Alps/Slurm execution primitive for both throwaway runs and multi-step `sbatch` jobs. No experiment-store clutter. |
| **Layer 2 — Store** | `spellbook.store`, `sb submit`, `sb ls`, `sb show`, `sb diff`, `sb dag`, `sb rerun`, `sb watch` | Filesystem-first experiment store (`$SCRATCH/spellbook`), 3-level hashing (`semantic`, `exec`, `full`), hash caching, durable IR, `SourceOverlay` checkouts + `.patch` files, and self-scheduling `sbatch` checkpoint watchers. |
| **Layer 3 — Adapters** | `spellbook.adapters` (`megatron`, `nemorl`, `vllm`, `lm_eval`, `hfconverter`) | Thin, optional helpers that compile each framework's native config into standard Layer 2 `Run`s linked by hash. |

## Install

```bash
uv sync
source .venv/bin/activate
```

Quality checks (set `RAYON_NUM_THREADS=4` on high-core Alps login nodes):

```bash
RAYON_NUM_THREADS=4 uv run ruff format --check .
RAYON_NUM_THREADS=4 uv run ruff check .
RAYON_NUM_THREADS=4 uv run ty check
uv run pytest -q
```

## Quickstart

Set your Slurm account and partition via environment variables (or Slurm defaults):

```bash
export SB_ACCOUNT=csstaff
export SB_PARTITION=normal
```

### 1. Throwaway GPU runs and reusable allocations (Layer 1)

```bash
# One-off GPU run using the default Megatron EDF and Ritom caches
uv run sb run --gpus 4 --json -- python3 -c "import torch; print(torch.cuda.device_count())"

# Run with the vLLM image and forward a secret from your shell without writing it to disk
uv run sb run --env vllm --gpus 1 --pass-env HF_TOKEN -- python3 -c "import vllm; print(vllm.__version__)"

# Reuse one interactive allocation across repeated commands
ALLOC=$(uv run sb alloc start --nodes 1 --time 05:00:00)
uv run sb run --alloc "$ALLOC" -- pytest -q
uv run sb alloc ls
uv run sb alloc stop "$ALLOC"
```

### 2. Tracked, hash-connected runs (Layer 2 + Layer 3)

Runnable examples live in [`examples/`](examples/README.md):

```bash
# Dry-run any experiment file (materializes launch.sh, environment.toml, manifest.json)
uv run sb submit examples/v2_quickstart.py --dry-run

# Submit Megatron-LM (uses swiss-ai/Megatron-LM-MoE@main via SourceOverlay)
# Completed/active hashes are cached automatically; pass --force to bypass cache
uv run sb submit examples/v2_quickstart.py --only tiny-base
uv run sb submit examples/v2_quickstart.py --only tiny-base --force

# Submit NeMo-RL GRPO (uses Alps7 NeMo-RL image + RayShim GH200 NUMA affinity)
uv run sb submit examples/v2_nemorl_quickstart.py --only nemorl-smoke

# Submit vLLM + lm-eval (in-process and 2-step served HttpReady modes, swiss-ai/lm-evaluation-harness@main)
uv run sb submit examples/v2_vllm_eval_quickstart.py
```

Inspect runs, lineage, diffs, and replay directly from the versioned IR:

```bash
uv run sb ls
uv run sb show <hash>
uv run sb show <hash>@latest
uv run sb diff <hash_a> <hash_b>
uv run sb dag [hash]                                   # Mermaid flowchart LR
uv run sb dag [hash] --format ascii                    # Terminal ASCII tree
uv run sb dag [hash] --format html --out dag.html      # Interactive offline HTML viewer
uv run sb rerun <hash> --partition normal --time 02:00:00
```

### 3. Automatic checkpoint evaluation with self-scheduling `sbatch` (`sb watch`)

`sb watch` runs a lightweight self-scheduling Slurm job (`sbatch --begin=now+<N>minute` in an `EXIT` trap) that watches a training run's checkpoints and submits downstream `Run`s (such as Bridge HF export → vLLM `lm-eval`) for every new step:

```bash
# Start watching a training run every 30 minutes; stop automatically once training completes
uv run sb watch start examples/v2_eval_watcher.py \
  --target <train_run_hash> \
  --interval 30 \
  --singleton \
  --stop-on-done

# Run a one-shot check (or --dry-run)
uv run sb watch check examples/v2_eval_watcher.py --target <train_run_hash> --dry-run

# List or stop watchers
uv run sb watch ls
uv run sb watch stop <watcher_id>
```

See [`examples/v2_eval_watcher.py`](examples/v2_eval_watcher.py) and [`evals/README.md`](evals/README.md) for details.

## Bundled Alps Container EDFs

Pass any alias or `.toml` path to `Resources(env=...)` or `--env`:

| Alias | EDF | Image | Default for |
|---|---|---|---|
| `megatron` (default) | [`containers/megatron/apertus2-megatron.toml`](containers/megatron/apertus2-megatron.toml) | `apertus-2-megatron:alps7-dev-2ad6438...` | `Resources()`, `megatron.train`, `sb run` |
| `nemo-rl`, `nemorl` | [`containers/nemo-rl/nemo-rl-alps7.toml`](containers/nemo-rl/nemo-rl-alps7.toml) | `nemo-rl-cuda:alps7-dev-62e3c495...` | `nemorl.train`, `hfconverter.export_hf`, `hfconverter.import_hf` |
| `vllm` | [`containers/vllm/vllm-alps7.toml`](containers/vllm/vllm-alps7.toml) | `vllm-cuda:alps7-dev` (vLLM `0.31.0`, Torch `2.13`) | `vllm.serve`, `vllm.serve_pd`, `lm_eval.evaluate` |
| `megachonk` | `/capstor/.../alps-pytorch2512-megachonk.toml` | Local PyTorch 25.12 + TE 2.17 sqsh | Optional |

See [`containers/README.md`](containers/README.md) for EDF merging, cache hygiene (`jit_cache="ritom" | "tmp"`), and custom image builds.

## Key Runner & Store Features

- **Unified `Step`:** One dataclass handles container `srun` commands, inline `bash`/`python`, external scripts, and `host=True` compute-node bash or Python callables (`fn=my_fn`). Multi-step jobs support `wait_for`, readiness probes (`HttpReady`, `TcpReady`, `FileReady`), `share_node=True` (`--overlap --exact`), and automatic service teardown when finite steps finish.
- **Flat vs orchestrated launch:** Single-step jobs with no hooks render a plain `launch.sh` (`exec srun ...` or `exec bash ...`). Hooked or multi-step jobs run through `sb _batch` on the compute host node.
- **Composable `Hook`s:** `ManifestTracker` (atomic `manifest.json` updates), `AutoRequeue` (`--signal=B:USR1` + `--requeue`), and `Vetnode` (GPU health pre-check). Write custom hooks by subclassing `Hook`.
- **Opt-in stdlib rank shims:**
  - `TorchDistShim`: pure Slurm one-task-per-GPU (no `torchrun`), `numactl --cpunodebind/--membind`, per-rank `/tmp` JIT caches, plus opt-in `NsysProfile` and `Debugpy`.
  - `RayShim`: single-`srun` Alps GH200 Ray cluster, `nvidia-smi topo -m` GPU→CPU NUMA affinity map (`NRL_GPU_CPU_AFFINITY_FILE`), `numactl --membind=0-3`, clean `SLURM_*`/`PMIX*` env stripping, and clean Ray teardown.
- **3-level hashing, lineage & DAG visualization (`sb dag`):** Every `Run` computes `semantic`, `exec`, and `full` hashes (`strictness="semantic" | "exec" | "full"`). Downstream runs link upstream outputs via `inputs={"model": "<hash>@5000"}` or `inputs={"model": upstream_run}`. Visualize converging multi-input DAGs as Mermaid (`sb dag`) or a self-contained interactive HTML viewer (`sb dag --format html --out dag.html`) with pan/zoom, search/status filtering, node inspector, and two-node semantic/exec/env diff.
- **Hash caching & checkpoint auto-resume:** `sb submit` / `Run.submit()` checks the store by hash (across renamed runs) before submitting, verifies real outputs on disk (`outputs/hf/config.json`, `outputs/eval_results/`, or checkpoint step `>= train_iters`), and skips hashes that are already completed or actively queued/running in Slurm (pass `--force` / `force=True` to bypass). `megatron.train(..., auto_resume=True)` automatically resumes from `$SB_RUN_DIR/outputs/checkpoints` when `latest_checkpointed_iteration.txt` exists (falling back to `init_from`).
- **Content-addressed `SourceOverlay`:** Mount local checkouts or remote `repo`+`ref` snapshots read-only with ordered `.patch` files (`fail-fast` on the login node before `sbatch`).
- **Hash-keyed W&B resume & DAG links:** Set `wandb_project=...`, optional `wandb_entity=...` (or `WANDB_ENTITY` / `~/.config/wandb/settings`), and `wandb_id="auto"` to derive deterministic `sb-<run_id>` with `WANDB_RESUME=allow` (or an explicit ID with `WANDB_RESUME=must`). The DAG shows W&B run IDs in Mermaid/ASCII and renders a `W&B` badge, searchable metadata, and a clickable **Open in W&B** link in the HTML inspector.
- **Versioned durable IR & replay (`sb rerun <hash>`):** `manifest.json`, `job.json`, and watcher `state.json` stamp `schema_version`, `spellbook_version`, and git provenance, with forward-version guards (`SchemaVersionError`). Built-in hooks serialize by stable logical `kind` (`manifest_tracker`, `auto_requeue`, `vetnode`) instead of internal class paths, `sb submit` snapshots the originating `.py` script into `$SB_RUN_DIR/source/`, and `sb rerun <hash>` replays any historical run directly from its versioned IR (preserving the frozen `environment.toml` while allowing `--account`/`--partition`/`--time`/`--pass-env` overrides).
- **Cache hygiene:** Persistent caches (`HF_HOME`, `TORCH_HOME`, `VLLM_CACHE_ROOT`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `WANDB_CACHE_DIR`) go to Ritom (or scratch fallback), never `$HOME`. JIT caches follow `jit_cache="ritom" | "tmp"`.

## Environment Isolation & Secrets

Login-shell environments are **isolated by default** so stray `VIRTUAL_ENV`, `PYTHONPATH`, `LD_PRELOAD`, `NCCL_*`/`FI_*`, or IDE/agent variables never leak into jobs:

- `sbatch` runs with `--export=NONE,<present allowlist + pass_env>` and `launch.sh` unsets `SLURM_EXPORT_ENV` before calling `srun --export=ALL`.
- `sb run` and `sb _batch` scrub the host environment with `build_clean_host_env()`.
- **Add host vars / secrets** (forwarded via Slurm RPC, never written to `launch.sh`, `job.json`, or `manifest.json`):
  ```python
  Resources(nodes=1, gpus_per_node=4, pass_env=["HF_TOKEN", "WANDB_API_KEY"])
  ```
  or CLI `--pass-env HF_TOKEN --pass-env WANDB_API_KEY`.
- **Customize or shrink the base allowlist** (replaces `DEFAULT_HOST_ENV_ALLOWLIST`):
  ```python
  Resources(env_allowlist=["HOME", "USER", "SCRATCH", "PWD"], pass_env=["HF_TOKEN"])
  ```
  or CLI `--env-allowlist HOME,USER,SCRATCH,PWD` (use `--env-allowlist ""` for empty).
- **Opt out completely:** `Resources(inherit_env=True)` or CLI `--inherit-env`.

## Declarative Reporting

`spellbook.reporting` generates scaling-law fits, learning-rate bowls, loss alignments, and evaluation heatmaps from W&B histories without rendering at import time:

```bash
uv run python main.py report experiments/path/experiment.py
uv run python main.py report evals/path/evaluate.py --variable eval_report --output-dir reports
```

Use `--plan` to validate without contacting W&B and `--refresh` to bypass cached histories.

## Subdirectory Docs

- [`examples/README.md`](examples/README.md) — Runnable v2 quickstarts (Megatron, NeMo-RL, vLLM + lm-eval, checkpoint watcher)
- [`containers/README.md`](containers/README.md) — Bundled Alps EDFs, cache layout, and custom image builds
- [`evals/README.md`](evals/README.md) — vLLM / lm-eval workflows, `sb watch`, and legacy eval launchers
- [`tools/README.md`](tools/README.md) — Inference servers/client, `swiss-ai/hfconverter` checkpoint conversion, checkpoint merging, NeMo Gym prep
- [`AGENTS.md`](AGENTS.md) — Coding agent conventions for this repository

## Legacy v1 CLI (`main.py`)

Existing dataclass sweeps in `experiments/` still work unchanged through `main.py`:

```bash
uv run python main.py list   experiments/<name>/experiment.py
uv run python main.py render experiments/<name>/experiment.py
uv run python main.py submit experiments/<name>/experiment.py
uv run python main.py csv    experiments/<name>/experiment.py
```
