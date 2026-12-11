"""Optional thin Layer 3 library adapters (Megatron, NeMo-RL, vLLM, lm-eval, hfconverter)."""

from spellbook.adapters import hfconverter, lm_eval, megatron, nemorl, vllm

__all__ = [
    "hfconverter",
    "lm_eval",
    "megatron",
    "nemorl",
    "vllm",
]
