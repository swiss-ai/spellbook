# Changelog

Notable changes to Spellbook are documented here.

## Unreleased

### Added

- **Layer 1 Slurm runner (`spellbook.runner`) and `sb` CLI:** library-agnostic
  Alps/Slurm execution core with `Resources`, `Job`, unified `Step` (container
  `srun`, inline `bash`/`python`, external scripts, and `host=True` compute-node
  bash or Python callables), `wait_for`, readiness probes (`HttpReady`,
  `TcpReady`, `FileReady`), `share_node=True` (`--overlap --exact`), composable
  host `Hook`s (`ManifestTracker`, `AutoRequeue`, `Vetnode`), throwaway `sb run`,
  in-allocation `sb srun`, and reusable allocation commands (`sb alloc
  start|ls|stop`).
- **Opt-in stdlib rank shims:** `TorchDistShim` (pure Slurm one-task-per-GPU
  launch, `numactl` NUMA binding, per-rank `/tmp` JIT caches, and opt-in
  `NsysProfile` / `Debugpy` wrappers) and `RayShim` (single-`srun` GH200 Ray
  cluster, `nvidia-smi topo -m` GPU-to-CPU NUMA affinity map,
  `SLURM_RESTART_COUNT` isolation, and clean driver shutdown).
- **Bundled Alps7 container EDFs and cache hygiene:** non-destructive per-run
  `environment.toml` generation with bundled `megatron`, `nemo-rl`, and `vllm`
  EDF aliases, Ritom-backed persistent caches (`HF_HOME`, `TORCH_HOME`,
  `VLLM_CACHE_ROOT`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `WANDB_CACHE_DIR`), and
  configurable `jit_cache="ritom" | "tmp"`.
- **Layer 2 filesystem-first experiment store (`spellbook.store`):**
  `$SCRATCH/spellbook` store with deterministic 3-level hashing (`semantic`,
  `exec`, `full`), hash-ref inputs (`<hash>@step`, `<hash>@latest`),
  content-addressed `SourceOverlay` checkouts with ordered `.patch` files,
  `Run.vary()` lineage, and CLI commands (`sb submit`, `sb ls`, `sb show`,
  `sb diff`).
- **Hash-based caching and checkpoint auto-resume:** `sb submit` and
  `Run.submit()` look up existing runs across names by target hash, verify real
  artifacts and checkpoint completion on disk, skip active Slurm jobs (`--force`
  to bypass), and auto-chain `afterok` dependencies between interdependent runs
  in one file. `megatron.train(..., auto_resume=True)` resumes from
  `$SB_RUN_DIR/outputs/checkpoints` before falling back to `init_from`.
- **Durable versioned IR and replay (`sb rerun`):** stamps `schema_version`,
  `spellbook_version`, and git provenance into `manifest.json`, `job.json`, and
  watcher `state.json` with forward-version guards (`SchemaVersionError`),
  serializes built-in hooks by stable logical `kind`, snapshots originating
  experiment scripts into `$SB_RUN_DIR/source/`, and replays historical runs
  directly via `sb rerun <hash>` with operational Slurm overrides.
- **Experiment DAG visualization (`sb dag`):** builds deduplicated multi-input
  lineage graphs and renders Mermaid (`flowchart LR`), terminal ASCII trees
  (`--format ascii`), JSON (`--json`), and an offline interactive HTML viewer
  (`--format html --out`) with pan/zoom, search and status filtering, light/dark
  mode toggle, node inspector, and Shift+click semantic/exec/env diff.
- **Hash-keyed W&B resume and DAG links:** `wandb_project`, `wandb_entity`
  (falling back to `WANDB_ENTITY` and `~/.config/wandb/settings`, honoring
  `WANDB_BASE_URL`), and `wandb_id="auto"` (`sb-<run_id>` with
  `WANDB_RESUME=allow`). Displays W&B run IDs in Mermaid and ASCII outputs, and
  adds a `W&B` badge, searchable metadata, and a clickable **Open in W&B** link
  in the HTML DAG viewer.
- **Self-scheduling checkpoint watcher (`sb watch`):** `sb watch
  start|check|ls|stop` submits lightweight self-scheduling `sbatch` jobs
  (`--begin=now+<N>minute`) that watch a training run's checkpoints and launch
  downstream `Run`s with optional `--singleton` serialization and
  `--stop-on-done` completion.
- **Layer 3 thin framework adapters (`spellbook.adapters`) and examples:**
  optional adapters for `megatron`, `nemorl`, `vllm` (single-node and PD
  serving), `lm_eval` (defaulting to `swiss-ai/lm-evaluation-harness@main`), and
  `hfconverter` (backed by `swiss-ai/hfconverter`), plus runnable quickstart
  examples in `examples/`.

### Changed

- **Default Slurm environment isolation:** `sbatch` jobs and `sb run` now
  isolate from login-shell variables by default (`--export=NONE` plus a
  customizable `DEFAULT_HOST_ENV_ALLOWLIST`), with explicit secret/variable
  forwarding via `Resources.pass_env` / `--pass-env`, custom `env_allowlist` /
  `--env-allowlist`, and opt-out via `inherit_env=True` / `--inherit-env`.
- **Documentation and packaging:** updated `README.md`, `examples/README.md`,
  `containers/README.md`, `evals/README.md`, and `tools/README.md` for the v2
  architecture, exposed the `sb` and `spellbook` console scripts, and packaged
  bundled `containers/*/*.toml` EDFs in `pyproject.toml`.

## 0.3.1 - 2026-10-11

### Added

- Parallel API-based lm-eval clients on one Slurm node, with separate CPU sets,
  logs and results. The eval job waits for all clients and reports failures.
- `CheckpointPipelineConfig` lets the existing watcher submit a model-owned
  pipeline script. The script controls conversion, serving, evaluations and
  cleanup. The watcher keeps its existing submitted-step tracking.
- An hfconverter export adapter with Git commit pins for hfconverter, Megatron
  and Bridge. It uses detached worktrees and preserves the original checkouts.

## 0.3.0 - 2026-09-22

### Added

- A declarative experiment-reporting API for selecting WandB runs, caching and
  stitching continuation histories, and rendering consistent training curves,
  evaluation macros and trajectories, grouped task heatmaps, learning-rate
  bowls, and endpoint or Chinchilla-style scaling-law fits.
- Megatron parameter counting for standard attention, MLA, and KDA
  architectures, including mixed KDA layer patterns and latent-MoE projections.
- Task-mode Megatron launches can disable Spellbook's explicit `numactl` wrapper
  with `SlurmBackend(numa_bind=False)`, leaving CPU affinity to Slurm.
- Slurm launches can use a non-login command shell with
  `SlurmBackend(login_shell=False)` when all environment setup is explicit.
- A theoretical-memory launch mode that runs the selected Megatron checkout's
  `tools/report_theoretical_memory.py`, mutually exclusive with the bundled
  memory estimator.
- A shared CSCS vetnode preflight for Megatron training, Megatron evaluation,
  and NeMo-RL. It runs one Slurm task per GPU with local-rank NUMA binding,
  validates the environment, GPUs, CUDA, and NCCL bandwidth, and can maintain a
  persistent failed-node exclusion list before resubmitting training jobs.
- Declarative `NemoRLExperiment` and `SlurmNemoRLBackend` APIs for rendering and
  submitting NeMo-RL recipes. They support algorithm-specific entrypoints,
  Hydra overrides, native Megatron checkpoints, topology validation, multi-node
  Ray head/worker lifecycle, NeMo Gym services, and checkpoint-aware
  auto-requeue completion.
- A CPU Slurm preparation tool for NeMo Gym. It builds and verifies the actor
  and server uv environments, collates and optionally post-processes datasets,
  creates deterministic train/validation splits, and atomically packs reusable
  squashfs environments on the Slurm host.
- An Alps extended-image definition for NeMo-RL with pinned kernels and runtime
  dependencies plus import and Ray smoke tests.
- A pinned Apertus2 vLLM 0.28 GH200 image with UCCL expert-parallel and P2P
  transport, a NIXL UCCL plugin for disaggregated KV transfer, Run:ai model
  streaming, cache-safe EDF settings, and import and linkage smoke tests.
- Native multi-node vLLM launchers for ordinary serving and explicit disaggregated
  high-throughput-prefill/low-latency-decode serving, shared client support, and
  server-backed lm-eval evaluation.
- A model-agnostic Megatron-Bridge `AutoBridge` export launcher for distributed
  Megatron-to-Hugging-Face checkpoint conversion.
- A worked two-node Apertus KDA 5B GRPO example using NeMo Gym, including data
  preparation, squashfs-mounted Gym environments, and a clean run-local
  checkpoint directory.
- NeMo Gym runs can use the vLLM generation backend as well as the Megatron
  generation backend.
- A `tools` package for standalone Megatron inference and checkpoint-merge
  launchers, with local or Git-backed Megatron sources, commit pinning,
  container copies, NUMA-bound workers, and a dependency-free inference client.
- Configurable checkpoint/evaluation grouping for Megatron jobs, allowing each
  axis to use shared or separate allocations while retaining per-run outputs,
  environments, and WandB names and IDs.
- Generic lm-eval model-argument overrides through
  `MegatronEvalConfig(model_args_extra)`, so adapter-specific options do not
  require one-off Spellbook fields.
- Self-scheduling evaluation watchers can build model- and group-specific
  configs, isolate grouped state, logs, and scripts, serialize group chains when
  requested, use caller-owned runtime and state directories, and run from the
  caller's project directory.
- An lm-evaluation-harness vLLM launcher supporting both a single-node local
  engine and GPU-free evaluation against separately managed distributed vLLM
  servers, with common lm-eval settings, caching, and WandB integration.
- Persistent, configuration-keyed Triton and TorchInductor caches with
  node-local staging, distributed cache merging, and warmup-only runs.
- `qos` on the Megatron and NeMo-RL Slurm backends, the evaluation configs, and the
  `tools/` submitters. It renders `--qos` into the `#SBATCH` header and the submission
  command, and carries into auto-requeue resubmissions and memory-estimator `srun` calls.
- Per-server NeMo Gym virtualenv dependency overrides (`venv_overrides`, given as
  `<server dir>:<requirement>`) installed after prefetch, so one server can pin a
  release that Gym's shared pins would otherwise forbid.
- A committed NeMo-RL container definition at `containers/nemo-rl/nemo-rl.toml`, with the
  image's own `PATH` pinned, so the worked example resolves its EDF from the repository
  instead of a machine-local path regenerated by the build script.

### Changed

- Megatron auto-requeue uses shared backend templates for regex-based
  completion and NeMo-RL checkpoint-step completion, and cancels the queued
  successor when the training completion marker is reached.
- Scheduler and Ray launcher logs for NeMo-RL, plus NeMo Gym preparation logs,
  default below `$SCRATCH/tmp/spellbook/nemorl` instead of the source checkout.
- NeMo Gym environments are prepared outside training and mounted directly at
  their expected paths, so training jobs only consume immutable prepared
  artifacts.
- Megatron training, task-mode, existing-allocation, and evaluation launches
  share an IOPStor readiness barrier after container copy and package
  installation; all ranks wait before Python starts, with a ten-minute default
  timeout.
- Megatron evaluation prefetch now builds lm-eval task-derived dataset caches on
  rank zero before releasing distributed ranks, including custom task paths.
- Megatron evaluation and checkpoint watchers can record consumed-token WandB
  metadata and cumulative checkpoint FLOPs while retaining checkpoint and
  optimizer-step reporting.
- NeMo-RL launches the Ray head and its workers as tasks of a single `srun` step, so
  distributed actors share one Slingshot VNI. Workers wait on a shared completion marker
  and shut down after the head driver exits.
- NeMo-RL container jobs use the image's PATH-selected Python directly for Ray
  readiness and the driver, and forward `WANDB_ENTITY` across the
  Slurm/container boundary.
- NeMo-RL `srun` steps export an explicit variable list instead of `--export=ALL`,
  mirroring the Megatron backend, so the submitting shell's environment no longer shadows
  the image's packages.
- NeMo-RL recipes render DTensor disabled, because the backend always configures Megatron
  and NeMo-RL rejects enabling both policy implementations.
- The persistent NeMo Gym actor environment records the workspace it was built from and is
  rebuilt when that source changes, so repository-local shadow workspaces do not reuse a
  stale editable install.
- The NeMo-RL image pins every previously floating package to a validated GH200 build,
  corrects the `nvidia-resiliency-ext` and CUDA 13 cutlass pins, widens build verification
  to twelve literal versions, fetches UCCL, DeepGEMM, grouped_gemm, and FlashKDA by commit
  sha at depth one, lowers `UCCL_MAX_JOBS` to 16, and makes the shipped smoke tests
  executable.
- The NeMo-RL EDF uses the host netstack, since the node-default artifact is unavailable,
  and routes persistent caches through Ritom rather than `$HOME` or Lustre.
- Backend documentation is a compact launch-mode overview plus short operational guidance
  instead of a field-by-field dump.

### Fixed

- Prevented dynamic lm-eval installation races by inspecting the selected pip
  environment at runtime: installs into shared-storage Python environments use a
  shared `flock`, while node-local installs bypass the shared pip cache.
- Exported the resolved Ray head address and shared lifecycle markers into
  NeMo-RL containers so multi-node workers and the driver join the same cluster.
- Applied `SlurmNemoRLBackend.srun_extra_args` to batch launches as well as
  existing-allocation launches, and removed unused launch configuration fields.
- Corrected NeMo-RL data-parallel validation to divide by tensor, pipeline, and
  context parallelism rather than expert parallelism.
- Made NeMo Gym preparation rebuild incomplete actor environments and create
  squashfs images on the Slurm host through a temporary file and atomic rename.
  This avoids relying on `mksquashfs` or mount privileges inside the container.
- Packaged the shared vetnode assets, NeMo-RL templates, and NeMo Gym templates
  in built distributions.
- Kept the worked NeMo-RL example from auto-resuming an unrelated checkpoint by
  assigning it a run-local checkpoint directory.
- Megatron evaluation metadata lookup follows the effective model load path and
  checkpoint step, including `release` or numeric
  `latest_checkpointed_iteration.txt` trackers; it defaults to
  `checkpoint_dir/model_name`.
- lm-eval dataset prefetch now passes the configured metadata to task loading.
  This fixes RULER tasks that need the tokenizer and context-length metadata to
  generate their synthetic datasets.
- Megatron evaluations now configure `cpus_per_task` for both the batch
  allocation and its `srun` step. This prevents evaluations submitted by a
  one-CPU checkpoint watcher from binding every GPU rank to a single CPU.
- Batch-launched Megatron training, evaluation, inference, and checkpoint-merge
  steps now inherit their task layout from the matching `#SBATCH` allocation
  instead of redundantly overriding `--nodes`, `--ntasks`, or
  `--ntasks-per-node` in `srun`. This avoids incorrect worker creation on Slurm
  configurations where job-step task overrides conflict with the allocation.
- Existing-allocation Megatron launches propagate `torchrun` failures through
  the rank-zero `tee` pipeline instead of masking them.
- Evaluation submissions no longer inherit the caller's Python environment;
  dataset prefetch uses the container interpreter and strips `VIRTUAL_ENV`,
  `PYTHONPATH`, and `PYTHONHOME` at the `sbatch` boundary.
- Cache-hit warmups no longer enter distributed cache-save cleanup.
- Megatron inference servers bind to each node's routable IP instead of assuming
  its hostname names a local network interface.
- The vetnode gate now distinguishes a node that fails diagnostics from a vetnode that
  cannot start. An environment failure fails every node identically, which previously
  walked the allocation excluding healthy hardware; such nodes are now reported as
  unvalidated, left in, and the workload runs.
- NeMo-RL recipes emit `pretrained_checkpoint` only when a checkpoint is configured.
  NeMo-RL branches on the key's presence, so an empty value sent runs to the Megatron
  checkpoint loader instead of importing the HF model named by `model_name`.
- Gym runs enable the mcore async engine, which NeMo-RL requires for Gym rollouts. It is
  derived from the same condition that already decides `expose_http_server`.
- Turning off inference CUDA graphs also turns off `inference_cuda_graph_scope`, which
  NeMo-RL asserts must agree with the implementation. Reachable with non-colocated
  inference, where it aborted the generation worker.
- NeMo Gym prefetch forwards the requested uv cache and virtualenv directories, so nested
  server setup no longer falls back to Iopstor defaults.
- The persistent Gym actor virtualenv is given the parent container's site-packages path,
  making Torch available after uv resolves the base interpreter.
- Gym preparation works against container images that do not install OpenAI, falling back
  to OpenAI 2.7.2 while keeping child server environments pinned.

### Known limitations

- Vetnode's upstream GPU evaluator may skip its GPU-health subcheck on GH200
  systems when DCGM reports an empty module ID; the CUDA and NCCL checks still
  run and remain enforced.
- Server-backed vLLM evaluation supports `/v1/completions`, not chat endpoints.
  Prompt log-likelihood through a disaggregated proxy remains unvalidated; use
  generation tasks there until its `echo` and prompt-logprobs behavior is checked.

## 0.2.0 - 2026-08-06

### Added

- A packaged Megatron-LM evaluation runner built around lm-evaluation-harness,
  including single-checkpoint and range submission, a self-scheduling checkpoint
  watcher, result upload support, and deployment documentation.
- Evaluation options for task-based Slurm launches, tensor and expert
  parallelism, sequence and micro-batch sizes, metadata, output directories,
  sample logging, request caching, excluded nodes, custom `srun` flags,
  environment variables, and per-node install hooks.
- A one-process-per-Slurm-task backend launch mode with local NUMA binding.
- Training pre-launch and install command hooks, backend environment defaults,
  `srun` network propagation, and configurable CUDA graph scopes.
- Local or Git URL Megatron sources for training and evaluation. URL caches are
  refreshed under a lock, branch refs resolve against the remote, and
  source-specific worktrees prevent cross-repository collisions.
- Configurable container-local Megatron copies, defaulting to `/opt/megatron`,
  with non-container launches retaining the original source checkout.
- Manifest-backed dataset discovery with deterministic shard ordering, optional
  symlink traversal, existing manifest support, and explicit data-path
  precedence.
- Unit coverage for data discovery, manifests, launch rendering, Git cache and
  worktree behavior, container safety, watcher lifecycle, and distributed setup.

### Changed

- Evaluation and backend Jinja templates are included in built distributions.
- Triton and TorchInductor caches remain process-specific on container-local
  `/tmp` storage.
- Package installation is serialized once per node where tasks share a
  container filesystem.
- Dataset prefetch now publishes a bounded shared completion status before ranks
  enter Hugging Face offline mode.
- Deployment-specific eval configurations and generated runtime artifacts now
  live in the experiments repository rather than the Spellbook package.
- Local Ruff and ty checks exclude the optional Megatron-dependent memory
  estimator subtree, whose dependencies are supplied by its runtime environment.

### Fixed

- Prevented concurrent WandB initialization from multiple eval nodes.
- Made evaluation setup, installation, prefetch, and execution failures stop
  jobs instead of silently continuing or leaving peers waiting indefinitely.
- Fixed lm-eval metadata and install-status shell quoting.
- Created Slurm log directories before submission.
- Made `.env` optional for evaluation jobs.
- Corrected watcher checkpoint overrides, shared state placement, and reliable
  stopping of self-rescheduling watcher chains.
- Avoided destructive `/opt/megatron` copies during non-container launches and
  rejected unsafe or nested copy destinations.
- Refreshed cached Git sources so unpinned GitHub URLs do not remain stale as new
  commits are added.

### Operational notes

- Git URL sources perform a remote fetch before launch. An unpinned URL follows
  the remote default branch; set `megatron_commit` for reproducible pinned runs.
- Multi-node `dataset_prefetch` requires `output_dir` on storage shared by every
  node. `prefetch_timeout_seconds` bounds both download and peer-wait time.
- Per-model eval configs should be kept in the deployment/experiments repository
  and passed to Spellbook by path.
