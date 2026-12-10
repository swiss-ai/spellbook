"""Optional thin Layer 3 library adapters (Megatron, NeMo-RL, vLLM, lm-eval, Bridge)."""

from spellbook.adapters import bridge, lm_eval, megatron, nemorl, vllm

__all__ = [
    "bridge",
    "lm_eval",
    "megatron",
    "nemorl",
    "vllm",
]
