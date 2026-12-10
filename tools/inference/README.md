# Inference

Spellbook provides vLLM serving via Layer 3 ([`spellbook.adapters.vllm`](../../spellbook/adapters/vllm.py)), plus standalone launchers for Megatron dynamic inference, specialized multi-node vLLM topologies, and a zero-dependency HTTP client (`tools.inference.client`).

## Spellbook v2: `vllm.serve` & `vllm.serve_pd`

Use `spellbook.adapters.vllm` for hash-connected single-node, multi-node pipeline-parallel (`pp > 1`), or 3-step disaggregated prefill/decode serving (`env="vllm"` by default, using [`containers/vllm/vllm-alps7.toml`](../../containers/vllm/vllm-alps7.toml)):

```python
from spellbook import Resources, Vetnode
from spellbook.adapters import vllm

srv = vllm.serve(
    "qwen3-serve",
    model="Qwen/Qwen3-0.6B",  # or an upstream Bridge export hash
    tp=1,
    port=8000,
    vllm_args={"dtype": "bfloat16", "max_model_len": 2048},
    resources=Resources(nodes=1, gpus_per_node=1, env="vllm"),
    hooks=[Vetnode()],
)
```

For coordinated serve + evaluate in one job (with automatic server teardown after evaluation), see [`examples/v2_vllm_eval_quickstart.py`](../../examples/v2_vllm_eval_quickstart.py).

## Standalone HTTP Client (`tools.inference.client`)

The stdlib client works against any running vLLM or Megatron server with no extra dependencies:

```bash
export INFERENCE_SERVER_URL="http://${COMPUTE_HOST}:8000"
export INFERENCE_MODEL="Qwen/Qwen3-0.6B"

uv run python -m tools.inference.client health
uv run python -m tools.inference.client completion "The capital of Switzerland is" --max-tokens 32
uv run python -m tools.inference.client interactive --chat --max-tokens 128
```

For local laptop access, tunnel through a login node: `ssh -L 8000:${COMPUTE_HOST}:8000 USER@LOGIN_HOST`.

## Standalone Launchers (`tools.inference.*`)

These launchers remain available for advanced topologies not yet wrapped by `spellbook.adapters.vllm`:

- **Megatron dynamic inference (`tools.inference.megatron_server`):** One Slurm task per GPU (no `torchrun`) with NUMA binding. See `python -m tools.inference.examples.megatron_server render|submit`.
- **vLLM DP / EP / PP (`tools.inference.vllm_server`):** Native per-node vLLM parent for dense/TP>1/PP>1, and external per-GPU DP for TP=1 MoE (`enable_expert_parallel=True`). See `python -m tools.inference.examples.vllm_server render|submit`.
- **Disaggregated Prefill/Decode (`tools.inference.vllm_pd_server`):** Allocates separate prefill and decode node groups in one shared `srun` step (DeepEP HT prefill, DeepEP LL decode, NIXL/UCCL CXI KV transfer) plus a PD proxy. See `python -m tools.inference.examples.vllm_pd_server render|submit`.
