# Megatron Checkpoint Merge

Slurm launcher for Megatron-LM's distributed `tools/checkpoint/merge.py`. Starts one checkpoint worker per Slurm task with NUMA CPU/memory binding and defaults to the CPU-compatible `gloo` process group.

```python
from tools.merge import MegatronCheckpointMergeConfig, submit

submit(
    MegatronCheckpointMergeConfig(
        name="model-steps-1000-2000",
        checkpoints=["/path/to/checkpoints/model"],
        checkpoint_steps=[1000, 2000],
        output="/path/to/checkpoints/model-merged",
        megatron_path="https://github.com/swiss-ai/Megatron-LM-MoE.git",
        megatron_commit="main",
        nodes=1,
        workers_per_node=4,
        account="csstaff",
        partition="normal",
        container_edf="containers/megatron/apertus2-megatron.toml",
        srun_extra_args="--network=disable_rdzv_get",
    )
)
```

- Call `render(config)` to inspect the generated `sbatch` script without submitting.
- `checkpoints` accepts one root with `checkpoint_steps`, multiple roots resolved via tracker files, or direct iteration directories.
- Set `merge_method="linear-decay"` for linear-decay weight-space merging.
- In Spellbook v2, checkpoint merging can also run as a tracked `Run` step using `TorchDistShim(numa_bind=True)` and `inputs={"ckpt_a": "<hash_a>@latest", "ckpt_b": "<hash_b>@latest"}`.
