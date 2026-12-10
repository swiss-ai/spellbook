# `vllm-apertus2` Custom Container Image

> **Default in Spellbook v2:** Standard vLLM serving and `lm-eval` use [`containers/vllm/vllm-alps7.toml`](../vllm/vllm-alps7.toml) (`env="vllm"`, `vllm-cuda:alps7-dev`, vLLM `0.31.0` + Torch `2.13` + UCCL-EP + Mooncake CXI). Use this directory only when you specifically need the custom Apertus2 vLLM `0.28` + NIXL `1.3.2` UCCL build.

## Stack & Communication Paths

- **vLLM:** `swiss-ai/vllm@d4d41485` (`apertus2/main`, vendored KDA `vllm.third_party.flash_linear_attention`)
- **MoE Expert Parallelism:** `deep_ep` wrapper over `uccl.ep` (`UCCL_EP_TRANSPORT=cxi`)
- **Disaggregated Prefill/Decode:** `NixlConnector` + NIXL `1.3.2` UCCL plugin (`libuccl_p2p.so`, `UCCL_P2P_TRANSPORT=cxi`)
- **NCCL:** Alps AWS Libfabric plugin (unchanged)

| Component | Pin |
|---|---|
| Apertus2 vLLM fork | `swiss-ai/vllm@d4d41485a1cc1aee0d906d19f41523d2fdc67463` |
| UCCL fork | `andresnowak/uccl@0c166355310a04b2344ca0c5c0df818b04d26af0` |
| NIXL source / plugin / Python | `v1.3.2` / `de8115ca` / `1.3.2` (`nixl-cu13`) |
| Run:ai Model Streamer / Transformers | `0.15.7` / `5.17.0` |
| CUDA arch / base | `sm_90` / `pytorch-cuda:26.07-py3` |

## Building on Alps

Build from a repo root checkout using [`eth-cscs/local-registry`](https://github.com/eth-cscs/local-registry):

```bash
. ~/.local/share/local-registry/env-registry
registry up "$SCRATCH/tmp/local-registry/registry"
podman-cached --network=host \
  --build-arg "BASE_IMAGE=<base-image>" \
  -f Alps-Images/apps/vllm-apertus2/Containerfile \
  -t vllm-apertus2:0.28 .
```

Validate with `tests/import-smoke.sh` on one GPU node before exporting to `${SCRATCH}/img/vllm028_apertus2_uccl.sqsh` and referencing [`vllm-apertus2.toml`](vllm-apertus2.toml).
