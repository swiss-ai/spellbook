# Tools

Supporting inference, conversion, checkpoint merging, and NeMo Gym preparation utilities.

In Spellbook v2, prefer the thin Layer 3 adapters (`spellbook.adapters.{vllm,hfconverter,lm_eval,nemorl}`) for new hash-connected workflows. The standalone launchers under `tools/` remain available for specialized topologies and legacy scripts:

- [`inference/`](inference/README.md) — vLLM and Megatron Slurm servers, disaggregated prefill/decode (`VLLMPDServerConfig`), and the stdlib HTTP client (`tools.inference.client`).
- [`conversion/`](conversion/README.md) — `swiss-ai/hfconverter` checkpoint export/import (`hfconverter.export_hf`, `hfconverter.import_hf`, and standalone `tools.conversion.*` launchers).
- [`merge/`](merge/README.md) — Distributed Megatron checkpoint merging (`tools/checkpoint/merge.py`).
- [`gym_data/`](gym_data/README.md) — One-time NeMo Gym server venv, actor venv, squashfs, and dataset preparation.
