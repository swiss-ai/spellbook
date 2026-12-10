"""Thin Layer 3 adapter for checkpoint conversion via ``swiss-ai/hfconverter``.

Wraps ``convert_checkpoint.py`` (or a custom entry script such as
``check_apertus2_export_keys.py``) from ``https://github.com/swiss-ai/hfconverter``
for both Megatron → Hugging Face (``export_hf``) and Hugging Face → Megatron
(``import_hf``) conversion inside Spellbook's hash-connected ``Run`` store.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shlex
from pathlib import Path
from typing import Any, Literal

from spellbook.runner import Hook, Resources, SourceOverlay, Step, TorchDistShim
from spellbook.store import Run, Strictness

SWISSAI_HFCONVERTER_REPO = "https://github.com/swiss-ai/hfconverter.git"
SWISSAI_MEGATRON_REPO = "https://github.com/swiss-ai/Megatron-LM-MoE.git"
SWISSAI_BRIDGE_REPO = "https://github.com/swiss-ai/Megatron-Bridge.git"

DEFAULT_HFCONVERTER_MOUNT = "/opt/hfconverter"
DEFAULT_MEGATRON_ROOT = "/opt/megatron-lm"
DEFAULT_BRIDGE_ROOT = "/opt/megatron-bridge"

ReferenceMode = Literal["config-only", "weighted"]

_DTYPE_ALIASES: dict[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
}


def _normalize_dtype(dtype: str) -> str:
    normalized = _DTYPE_ALIASES.get(dtype.lower())
    if normalized is None:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; expected one of 'bf16', 'fp16', 'fp32' "
            "(or 'bfloat16', 'float16', 'float32')."
        )
    return normalized


def _validate_topology(
    *,
    res: Resources,
    tp: int,
    pp: int,
    ep: int,
    etp: int,
    vpp: int | None = None,
) -> int:
    if any(size < 1 for size in (tp, pp, ep, etp)) or (vpp is not None and vpp < 1):
        raise ValueError("tp, pp, ep, etp, and optional vpp must all be positive integers.")
    required_world = pp * math.lcm(tp, etp * ep)
    world_size = res.nodes * res.gpus_per_node
    if world_size != required_world:
        raise ValueError(
            f"nodes * gpus_per_node ({world_size}) must equal "
            f"pp * lcm(tp, etp * ep) ({required_world})."
        )
    return required_world


def _format_model_overrides(
    model_overrides: dict[str, Any] | list[str] | None,
) -> list[str]:
    if not model_overrides:
        return []
    if isinstance(model_overrides, dict):
        return [f"{k}={json.dumps(v)}" for k, v in model_overrides.items()]
    return [str(item) for item in model_overrides]


def _resolve_source(
    value: SourceOverlay | str | Path | None,
    *,
    default_overlay: SourceOverlay | None,
    overlay_name: str,
    existing_overlays: list[SourceOverlay],
) -> tuple[str, list[SourceOverlay]]:
    """Resolve a source input to its in-container root path and updated overlay list."""
    overlays = list(existing_overlays)
    if isinstance(value, SourceOverlay):
        if not any(ov.name == value.name for ov in overlays):
            overlays.append(value)
        return value.mount, overlays
    if value is not None:
        return str(value), overlays
    for ov in overlays:
        if ov.name == overlay_name:
            return ov.mount, overlays
    if default_overlay is not None:
        overlays.append(default_overlay)
        return default_overlay.mount, overlays
    raise ValueError(f"Missing source for {overlay_name!r}.")


def _build_conversion_run(
    *,
    direction: Literal["export", "import"],
    name: str,
    kind: str,
    positionals_shell: str,
    extra_flags: list[str],
    extra_spec: dict[str, Any],
    inputs: dict[str, str | Run],
    artifacts: dict[str, str],
    cache_paths: list[str],
    offline: bool,
    mount_inputs_ro: bool,
    tp: int,
    pp: int,
    ep: int,
    etp: int,
    vpp: int | None,
    dtype: str,
    torch_dtype: str | None,
    pipeline_layout: str | None,
    model_overrides: dict[str, Any] | list[str] | None,
    trust_remote_code: bool,
    hfconverter: SourceOverlay | str | Path | None,
    converter_script: str,
    megatron_root: SourceOverlay | str | Path,
    bridge_root: SourceOverlay | str | Path,
    cpu_memory_nodes: str | None,
    extra_args: list[str] | None,
    resources: Resources | None,
    env: dict[str, str] | None,
    hooks: list[Hook] | None,
    overlays: list[SourceOverlay] | None,
    strictness: Strictness,
) -> Run:
    resolved_dtype = _normalize_dtype(torch_dtype if torch_dtype is not None else dtype)
    res = (
        dataclasses.replace(resources)
        if resources is not None
        else Resources(nodes=1, gpus_per_node=4, env="nemo-rl")
    )
    _validate_topology(res=res, tp=tp, pp=pp, ep=ep, etp=etp, vpp=vpp)

    all_overlays = list(overlays or [])
    hfconv_root, all_overlays = _resolve_source(
        hfconverter,
        default_overlay=SourceOverlay(
            name="hfconverter",
            repo=SWISSAI_HFCONVERTER_REPO,
            ref="main",
            mount=DEFAULT_HFCONVERTER_MOUNT,
        ),
        overlay_name="hfconverter",
        existing_overlays=all_overlays,
    )
    meg_root, all_overlays = _resolve_source(
        megatron_root,
        default_overlay=None,
        overlay_name="megatron",
        existing_overlays=all_overlays,
    )
    br_root, all_overlays = _resolve_source(
        bridge_root,
        default_overlay=None,
        overlay_name="bridge",
        existing_overlays=all_overlays,
    )

    script = Path(converter_script)
    script_path = str(script if script.is_absolute() else (Path(hfconv_root) / converter_script))
    override_items = _format_model_overrides(model_overrides)

    flags: list[str] = [
        "--tp",
        str(tp),
        "--pp",
        str(pp),
        "--ep",
        str(ep),
        "--etp",
        str(etp),
        "--dtype",
        resolved_dtype,
        *extra_flags,
        "--megatron-root",
        meg_root,
        "--bridge-root",
        br_root,
    ]
    if pipeline_layout:
        flags += ["--pipeline-layout", pipeline_layout]
    for item in override_items:
        flags += ["--model-override", item]
    if trust_remote_code:
        flags.append("--trust-remote-code")
    if extra_args:
        flags.extend(str(a) for a in extra_args)

    py_prefix = f"{meg_root}:{br_root}/src:{br_root}/scripts/conversion"
    offline_val = "1" if offline else "0"
    bash_body = (
        f'export PYTHONPATH={shlex.quote(py_prefix)}"${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        "export PYTHONNOUSERSITE=1\n"
        "export PYTHONDONTWRITEBYTECODE=1\n"
        "export CUDA_DEVICE_MAX_CONNECTIONS=1\n"
        f"export HF_HUB_OFFLINE={offline_val}\n"
        f"export TRANSFORMERS_OFFLINE={offline_val}\n"
        'mkdir -p "$SB_RUN_DIR/outputs"\n'
        f"exec python3 {shlex.quote(script_path)} {direction} "
        f"{positionals_shell} {shlex.join(flags)}\n"
    )

    step = Step(
        name=direction,
        bash=bash_body,
        rank_shim=TorchDistShim(
            numa_bind=cpu_memory_nodes is not None,
            numa_membind=cpu_memory_nodes,
            tmp_cache=True,
        ),
    )

    exec_spec: dict[str, Any] = {
        "tp": tp,
        "pp": pp,
        "ep": ep,
        "etp": etp,
        "nodes": res.nodes,
        "gpus_per_node": res.gpus_per_node,
        "cpu_memory_nodes": cpu_memory_nodes,
        "megatron_root": meg_root,
        "bridge_root": br_root,
    }
    if vpp is not None:
        exec_spec["vpp"] = vpp

    return Run(
        name=name,
        kind=kind,
        spec={
            "converter": "swiss-ai/hfconverter",
            "converter_script": converter_script,
            "dtype": resolved_dtype,
            "pipeline_layout": pipeline_layout,
            "model_overrides": override_items,
            "trust_remote_code": trust_remote_code,
            "extra_args": list(extra_args or []),
            **extra_spec,
        },
        exec_spec=exec_spec,
        steps=[step],
        resources=res,
        env=dict(env or {}),
        hooks=list(hooks or []),
        overlays=all_overlays,
        inputs=inputs,
        strictness=strictness,
        mount_inputs_ro=mount_inputs_ro,
        artifacts=artifacts,
        cache_paths=cache_paths,
    )


def export_hf(
    name: str,
    *,
    source: str | Run,
    hf_reference: str | Path | Run | None = None,
    hf_model: str | Path | Run | None = None,
    reference_mode: ReferenceMode = "config-only",
    tp: int = 1,
    pp: int = 1,
    ep: int = 4,
    etp: int = 1,
    vpp: int | None = None,
    dtype: str = "bf16",
    torch_dtype: str | None = None,
    max_shard_size_gib: int = 4,
    pipeline_layout: str | None = None,
    expected_hf_index: str | Path | None = None,
    expected_hf_keys: str | Path | None = None,
    model_overrides: dict[str, Any] | list[str] | None = None,
    trust_remote_code: bool = False,
    hfconverter: SourceOverlay | str | Path | None = None,
    converter_script: str = "convert_checkpoint.py",
    megatron_root: SourceOverlay | str | Path = DEFAULT_MEGATRON_ROOT,
    bridge_root: SourceOverlay | str | Path = DEFAULT_BRIDGE_ROOT,
    cpu_memory_nodes: str | None = None,
    extra_args: list[str] | None = None,
    resources: Resources | None = None,
    env: dict[str, str] | None = None,
    hooks: list[Hook] | None = None,
    overlays: list[SourceOverlay] | None = None,
    strictness: Strictness = "exec",
) -> Run:
    """Build a tracked Megatron → HF export ``Run`` via ``swiss-ai/hfconverter``."""
    ref = hf_reference if hf_reference is not None else hf_model
    if ref is None:
        raise ValueError(
            "hfconverter.export_hf requires hf_reference=... (local HF reference dir)."
        )
    if reference_mode not in ("config-only", "weighted"):
        raise ValueError(
            f"Unsupported reference_mode {reference_mode!r}; expected 'config-only' or 'weighted'."
        )
    if max_shard_size_gib <= 0:
        raise ValueError("max_shard_size_gib must be a positive integer.")
    if expected_hf_index and expected_hf_keys:
        raise ValueError("Specify at most one of expected_hf_index or expected_hf_keys.")

    extra_flags: list[str] = [
        "--reference-mode",
        reference_mode,
        "--max-shard-size-gib",
        str(max_shard_size_gib),
    ]
    if vpp is not None:
        extra_flags += ["--vpp", str(vpp)]
    if expected_hf_index:
        extra_flags += ["--expected-hf-index", str(expected_hf_index)]
    if expected_hf_keys:
        extra_flags += ["--expected-hf-keys", str(expected_hf_keys)]

    ref_input: str | Run = ref if isinstance(ref, Run) else str(ref)
    return _build_conversion_run(
        direction="export",
        name=name,
        kind="hfconverter.export_hf",
        positionals_shell='"$SB_INPUT_CHECKPOINT" "$SB_INPUT_REFERENCE" "$SB_RUN_DIR/outputs/hf"',
        extra_flags=extra_flags,
        extra_spec={
            "reference_mode": reference_mode,
            "max_shard_size_gib": max_shard_size_gib,
            "expected_hf_index": str(expected_hf_index) if expected_hf_index else None,
            "expected_hf_keys": str(expected_hf_keys) if expected_hf_keys else None,
        },
        inputs={"checkpoint": source, "reference": ref_input},
        artifacts={"hf": "hf"},
        cache_paths=["outputs/hf/config.json"],
        offline=True,
        mount_inputs_ro=True,
        tp=tp,
        pp=pp,
        ep=ep,
        etp=etp,
        vpp=vpp,
        dtype=dtype,
        torch_dtype=torch_dtype,
        pipeline_layout=pipeline_layout,
        model_overrides=model_overrides,
        trust_remote_code=trust_remote_code,
        hfconverter=hfconverter,
        converter_script=converter_script,
        megatron_root=megatron_root,
        bridge_root=bridge_root,
        cpu_memory_nodes=cpu_memory_nodes,
        extra_args=extra_args,
        resources=resources,
        env=env,
        hooks=hooks,
        overlays=overlays,
        strictness=strictness,
    )


def import_hf(
    name: str,
    *,
    hf_model: str | Path | Run,
    hf_revision: str | None = None,
    tp: int = 1,
    pp: int = 1,
    ep: int = 4,
    etp: int = 1,
    dtype: str = "bf16",
    torch_dtype: str | None = None,
    pipeline_layout: str | None = None,
    model_overrides: dict[str, Any] | list[str] | None = None,
    trust_remote_code: bool = False,
    hfconverter: SourceOverlay | str | Path | None = None,
    converter_script: str = "convert_checkpoint.py",
    megatron_root: SourceOverlay | str | Path = DEFAULT_MEGATRON_ROOT,
    bridge_root: SourceOverlay | str | Path = DEFAULT_BRIDGE_ROOT,
    cpu_memory_nodes: str | None = None,
    extra_args: list[str] | None = None,
    resources: Resources | None = None,
    env: dict[str, str] | None = None,
    hooks: list[Hook] | None = None,
    overlays: list[SourceOverlay] | None = None,
    strictness: Strictness = "exec",
) -> Run:
    """Build a tracked HF → Megatron import ``Run`` via ``swiss-ai/hfconverter``."""
    is_local_ref = isinstance(hf_model, (Path, Run)) or str(hf_model).startswith(("/", "."))
    model_input: str | Run = hf_model if isinstance(hf_model, Run) else str(hf_model)
    return _build_conversion_run(
        direction="import",
        name=name,
        kind="hfconverter.import_hf",
        positionals_shell='"$SB_INPUT_MODEL" "$SB_RUN_DIR/outputs/megatron"',
        extra_flags=["--hf-revision", hf_revision] if hf_revision else [],
        extra_spec={"hf_revision": hf_revision},
        inputs={"model": model_input},
        artifacts={"megatron": "megatron"},
        cache_paths=["outputs/megatron"],
        offline=is_local_ref,
        mount_inputs_ro=is_local_ref,
        tp=tp,
        pp=pp,
        ep=ep,
        etp=etp,
        vpp=None,
        dtype=dtype,
        torch_dtype=torch_dtype,
        pipeline_layout=pipeline_layout,
        model_overrides=model_overrides,
        trust_remote_code=trust_remote_code,
        hfconverter=hfconverter,
        converter_script=converter_script,
        megatron_root=megatron_root,
        bridge_root=bridge_root,
        cpu_memory_nodes=cpu_memory_nodes,
        extra_args=extra_args,
        resources=resources,
        env=env,
        hooks=hooks,
        overlays=overlays,
        strictness=strictness,
    )
