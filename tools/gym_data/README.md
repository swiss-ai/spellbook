# NeMo Gym Environment Preparation

One-time, CPU-only Slurm preparation for NeMo Gym RL environments:

- Builds one `uv` venv per Gym server plus the `NemoGym` Ray actor venv via NeMo-RL's `examples/nemo_gym/prefetch_venvs.py`.
- Collates the dataset (`row["agent_ref"]["name"]` routing metadata required by `NemoGym.run_rollouts`).
- Optionally packs the venv tree (~148k small files) into a single squashfs image (`:sqsh` mount) to avoid Lustre metadata bottlenecks.

Every step is skipped automatically when its output already exists.

```python
from tools.gym_data import GymDataConfig, submit

NEMO_RL = "/users/<you>/open_source/Nemo-RL"
submit(
    GymDataConfig(
        name="gym-prep-instruction-following",
        nemo_rl_path=NEMO_RL,
        gym_home=f"{NEMO_RL}/3rdparty/Gym-workspace/Gym",
        config_paths=[
            "responses_api_models/vllm_model/configs/vllm_model_for_training.yaml",
            "resources_servers/instruction_following/configs/instruction_following.yaml",
        ],
        venv_dir="$SCRATCH/tmp/nemo-gym-venvs",
        nemo_rl_venv_dir="$SCRATCH/tmp/nemo-rl-venvs",
        uv_cache_dir="$SCRATCH/tmp/uv-cache-nemo-gym",
        scratch_root="$SCRATCH/tmp/nemo-gym-root",
        output_dir="$SCRATCH/tmp/nemo-gym-data-collated",
        dataset_name="instruction_following",
        account="csstaff",
        partition="normal",
        container="containers/nemo-rl/nemo-rl-alps7.toml",
    )
)
```

## Key Operational Notes

- **Squashfs mount path:** Mount `gym-venvs.sqsh` back at the **exact** path it was built at (`<sqsh>:<venv_dir>:sqsh`) because editable `.pth` files store absolute paths.
- **`grading_mode` & `validation_rows`:** Off by default. Both read from an immutable copy `collated.jsonl` so re-runs never re-split an already-split dataset.
- **`venv_overrides`:** Re-pin conflicting packages inside one specific server venv after prefetch (for example `["responses_api_models/local_vllm_model:openai==2.25.0"]`) without altering the other Gym server venvs.
- **Using with Spellbook v2 (`nemorl.train`):** Pass the squashfs/venv mount via `Resources(extra_mounts=[...], env="nemo-rl")` and point NeMo-RL Hydra overrides at the prepared `train.jsonl` / `validation.jsonl`.
