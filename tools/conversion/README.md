# Checkpoint Conversion

Convert checkpoints between Megatron-Core and Hugging Face format using [`swiss-ai/hfconverter`](https://github.com/swiss-ai/hfconverter) (`convert_checkpoint.py`).

## Spellbook v2: `hfconverter.export_hf` & `hfconverter.import_hf`

For hash-connected workflows, [`spellbook.adapters.hfconverter`](../../spellbook/adapters/hfconverter.py) wraps **`swiss-ai/hfconverter`** directly. By default it:

- Mounts `https://github.com/swiss-ai/hfconverter.git` (`main`) read-only via `SourceOverlay` at `/opt/hfconverter` (override with a local path or custom `SourceOverlay`).
- Uses the Alps7 `nemo-rl` container (`env="nemo-rl"`), which bundles Megatron-Core at `/opt/megatron-lm` and Megatron-Bridge at `/opt/megatron-bridge` (override either via `megatron_root=` / `bridge_root=` with a path or `SourceOverlay`).
- Validates `nodes * gpus_per_node == pp * lcm(tp, etp * ep)` and mounts checkpoint and HF reference inputs read-only.

```python
from spellbook import Resources, SourceOverlay, Vetnode
from spellbook.adapters import hfconverter, lm_eval

export = hfconverter.export_hf(
    "export-5k",
    source="<train_hash>@5000",
    hf_reference="/capstor/hf/reference-model",
    reference_mode="config-only",
    tp=1,
    pp=1,
    ep=4,
    etp=1,
    dtype="bf16",
    # Optional: pin custom Megatron / Bridge checkouts or patches:
    # megatron_root=SourceOverlay("megatron", repo=hfconverter.SWISSAI_MEGATRON_REPO, ref="main", mount="/opt/megatron-lm"),
    # bridge_root=SourceOverlay("bridge", repo=hfconverter.SWISSAI_BRIDGE_REPO, ref="apertus2/support", mount="/opt/megatron-bridge"),
    resources=Resources(nodes=1, gpus_per_node=4, env="nemo-rl"),
    hooks=[Vetnode()],
)
ev = lm_eval.evaluate("gsm8k-5k", tasks=["gsm8k"], model=export)
```

- **`hfconverter.export_hf`**: runs `convert_checkpoint.py export` (or e.g. `converter_script="check_apertus2_export_keys.py"`), writes the HF checkpoint to `$SB_RUN_DIR/outputs/hf`, and registers the `hf` artifact in `manifest.json`.
- **`hfconverter.import_hf`**: runs `convert_checkpoint.py import` from a local HF directory or Hub model ID (with optional `hf_revision=...`), writes the Megatron checkpoint to `$SB_RUN_DIR/outputs/megatron`, and registers the `megatron` artifact in `manifest.json`.
- For automatic export + evaluation on every new checkpoint step, see [`examples/v2_eval_watcher.py`](../../examples/v2_eval_watcher.py) (`sb watch`).

## Standalone Launchers (`tools.conversion.*`)

- **`tools.conversion.hfconverter` (`HFConverterConfig`):** Creates detached worktrees for pinned `hfconverter`, `Megatron-LM`, and `Megatron-Bridge` commits in a source cache (rejecting modified worktrees) and invokes `convert_checkpoint.py export ...`.
- **`tools.conversion.megatron_bridge` (`BridgeExportConfig`):** Legacy standalone NeMo Run launcher (`scripts/conversion/convert.sh export --executor slurm --device gpu`). Prefer `hfconverter.export_hf` / `tools.conversion.hfconverter` for new workflows.
