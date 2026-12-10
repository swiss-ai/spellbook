# Checkpoint Conversion

Export Megatron-Core distributed checkpoints to Hugging Face format via Megatron-Bridge (`AutoBridge`) or `hfconverter`.

## Spellbook v2: `bridge.export_hf`

For hash-connected workflows, use [`spellbook.adapters.bridge.export_hf()`](../../spellbook/adapters/bridge.py) to link directly to an upstream training run hash (`<run_id>@5000` or `<run_id>@latest`):

```python
from spellbook import Resources, Vetnode
from spellbook.adapters import bridge, lm_eval

export = bridge.export_hf(
    "export-5k",
    source="<train_hash>@5000",
    hf_model="/capstor/hf/reference-model",
    tp=1,
    pp=1,
    ep=4,
    resources=Resources(nodes=1, gpus_per_node=4),
    hooks=[Vetnode()],
)
ev = lm_eval.evaluate("gsm8k-5k", tasks=["gsm8k"], model=export)
```

`export_hf` writes the exported HF checkpoint to `$SB_RUN_DIR/outputs/hf`, registers the `hf` artifact in `manifest.json`, and validates `tp * pp * ep <= nodes * gpus_per_node`. For automatic export + evaluation on every new checkpoint step, see [`examples/v2_eval_watcher.py`](../../examples/v2_eval_watcher.py) (`sb watch`).

## Standalone Launchers (`tools.conversion.*`)

- **`tools.conversion.hfconverter` (`HFConverterConfig`):** Creates detached worktrees for pinned `hfconverter`, `Megatron-LM`, and `Megatron-Bridge` commits in a source cache (rejecting modified worktrees) and invokes `convert_checkpoint.py export ...`.
- **`tools.conversion.megatron_bridge` (`BridgeExportConfig`):** Launches Megatron-Bridge's native NeMo Run pipeline (`scripts/conversion/convert.sh export --executor slurm --device gpu`) with pinned local `bridge_root` / `megatron_root` mounts. Inspect or submit with `uv run python -m tools.conversion.examples.megatron_bridge render|dry-run|submit`.

The source checkpoint must contain a valid `run_config.yaml` and a model registered with `AutoBridge`.
