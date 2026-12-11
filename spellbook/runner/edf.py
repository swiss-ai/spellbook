"""EDF (.toml) loading, non-destructive merging, and Alps cache hygiene."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any, Literal

JitCacheMode = Literal["ritom", "tmp"]

DEFAULT_EDF = str(
    Path(__file__).resolve().parents[2] / "containers" / "megatron" / "apertus2-megatron.toml"
)

DEFAULT_NEMORL_EDF = str(
    Path(__file__).resolve().parents[2] / "containers" / "nemo-rl" / "nemo-rl-alps7.toml"
)

DEFAULT_VLLM_EDF = str(
    Path(__file__).resolve().parents[2] / "containers" / "vllm" / "vllm-alps7.toml"
)

DEFAULT_MEGACHONK_EDF = (
    "/capstor/store/cscs/swissai/infra01/users/gfu/img/alps-pytorch2512-megachonk.toml"
)

EDF_ALIASES: dict[str, str] = {
    "megatron": DEFAULT_EDF,
    "apertus2-megatron": DEFAULT_EDF,
    "nemo-rl": DEFAULT_NEMORL_EDF,
    "nemorl": DEFAULT_NEMORL_EDF,
    "vllm": DEFAULT_VLLM_EDF,
    "megachonk": DEFAULT_MEGACHONK_EDF,
}

DEFAULT_ALPS_MOUNTS: tuple[str, ...] = (
    "/capstor/",
    "/iopsstor/",
    "/ritom/",
    "${HOME}:${HOME}",
)

DEFAULT_ALPS_EDF_ENV: dict[str, str] = {
    "PMIX_MCA_psec": "native",
    "NCCL_PXN_DISABLE": "1",
    "NCCL_CROSS_NIC": "0",
}


def resolve_edf_input(env: str | Path) -> tuple[Path | None, str | None]:
    """Classify ``env`` as either an existing EDF ``.toml`` path or a raw image URI/sqsh.

    Returns ``(edf_path, raw_image)`` with exactly one non-None value.
    """
    raw = str(env)
    if raw in EDF_ALIASES:
        raw = EDF_ALIASES[raw]

    candidate = Path(raw).expanduser()
    if candidate.suffix == ".toml":
        if candidate.is_file():
            return candidate.resolve(), None
        home_edf = Path.home() / ".edf" / candidate.name
        if home_edf.is_file():
            return home_edf.resolve(), None
        raise FileNotFoundError(f"EDF file not found: {candidate}")

    # Short name lookup under ~/.edf/<name>.toml when not a registry URI or .sqsh path
    if "/" not in raw and not raw.endswith(".sqsh"):
        home_edf = Path.home() / ".edf" / f"{raw}.toml"
        if home_edf.is_file():
            return home_edf.resolve(), None

    return None, raw


def default_cache_root(user: str | None = None, scratch: str | None = None) -> str:
    """Return the preferred shared cache root (Ritom first, scratch fallback, never $HOME)."""
    if user is None and scratch is None and os.environ.get("RITOM"):
        return f"{os.environ['RITOM'].rstrip('/')}/cache"
    resolved_user = user or os.environ.get("USER") or "user"
    ritom_root = Path(f"/ritom/scratch/cscs/{resolved_user}")
    if scratch is None and ritom_root.exists():
        return f"{ritom_root}/cache"
    resolved_scratch = scratch or os.environ.get("SCRATCH")
    if resolved_scratch:
        return f"{resolved_scratch.rstrip('/')}/tmp/sb-cache"
    return f"/tmp/sb-cache-{resolved_user}"


def build_cache_env(
    jit_cache: JitCacheMode = "ritom",
    *,
    cache_root: str | None = None,
    job_tag: str = "${SLURM_JOB_ID}",
) -> dict[str, str]:
    """Build Alps-safe cache env vars keeping all caches off ``$HOME``.

    Persistent caches always live under ``cache_root`` (Ritom / scratch).
    JIT/compiler caches follow ``jit_cache``:
    - ``"ritom"``: shared warm caches under ``cache_root`` (fast dev/test reuse).
    - ``"tmp"``: RAM-backed per-job ``/tmp`` caches (avoids multi-node lock contention).
    """
    root = (cache_root or default_cache_root()).rstrip("/")
    env: dict[str, str] = {
        "XDG_CACHE_HOME": root,
        "HF_HOME": f"{root}/huggingface",
        "HF_HUB_CACHE": f"{root}/huggingface/hub",
        "TORCH_HOME": f"{root}/torch",
        "VLLM_CACHE_ROOT": f"{root}/vllm",
        "PIP_CACHE_DIR": f"{root}/pip",
        "UV_CACHE_DIR": f"{root}/uv",
        "WANDB_CACHE_DIR": f"{root}/wandb",
    }
    if jit_cache == "ritom":
        jit_base = root
    elif jit_cache == "tmp":
        jit_base = f"/tmp/sb-jit-{job_tag}"
    else:
        raise ValueError(f"Unsupported jit_cache mode: {jit_cache!r} (expected 'ritom' or 'tmp')")

    env.update(
        {
            "CUDA_CACHE_PATH": f"{jit_base}/cuda",
            "TRITON_CACHE_DIR": f"{jit_base}/triton",
            "TRITON_HOME": f"{jit_base}/triton-home",
            "TORCHINDUCTOR_CACHE_DIR": f"{jit_base}/inductor",
            "TORCH_EXTENSIONS_DIR": f"{jit_base}/extensions",
            "FLASHINFER_WORKSPACE_BASE": f"{jit_base}/flashinfer",
            "DG_JIT_CACHE_DIR": f"{jit_base}/deep-gemm",
        }
    )
    return env


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        if not value:
            return "[]"
        items = ",\n".join(f"    {_toml_value(item)}" for item in value)
        return f"[\n{items},\n]"
    raise TypeError(f"Unsupported TOML value: {value!r}")


def _toml_key_part(part: str) -> str:
    if part and all(ch.isalnum() or ch in ("_", "-") for ch in part):
        return part
    return json.dumps(part)


def _iter_dotted_entries(table: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    entries: list[tuple[str, Any]] = []
    for key, val in table.items():
        dotted = f"{prefix}.{_toml_key_part(key)}" if prefix else _toml_key_part(key)
        if isinstance(val, dict):
            entries.extend(_iter_dotted_entries(val, dotted))
        else:
            entries.append((dotted, val))
    return entries


def dump_edf_toml(data: dict[str, Any]) -> str:
    """Serialize an EDF dict back to clean, valid TOML preserving arbitrarily nested tables."""
    lines: list[str] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    for key, value in data.items():
        if isinstance(value, dict):
            tables.append((key, value))
        else:
            lines.append(f"{_toml_key_part(key)} = {_toml_value(value)}")
    for table_name, table in tables:
        if lines:
            lines.append("")
        lines.append(f"[{_toml_key_part(table_name)}]")
        for dotted_key, leaf_val in _iter_dotted_entries(table):
            lines.append(f"{dotted_key} = {_toml_value(leaf_val)}")
    return "\n".join(lines) + "\n"


def prepare_edf(
    env: str | Path,
    *,
    output_path: Path | None = None,
    extra_mounts: list[str] | tuple[str, ...] = (),
    extra_env: dict[str, str] | None = None,
    workdir: str | None = None,
    writable: bool | None = None,
    jit_cache: JitCacheMode = "ritom",
    inject_cache_env: bool = True,
) -> Path:
    """Resolve an EDF or raw image, merging additions without clobbering base annotations.

    If ``env`` is an existing ``.toml`` and no derived edits are needed, returns the
    base ``.toml`` path directly. Otherwise writes a merged TOML to ``output_path``.
    """
    edf_path, raw_image = resolve_edf_input(env)
    extra_mount_list = [str(m) for m in extra_mounts if m]
    extra_env_dict = {str(k): str(v) for k, v in (extra_env or {}).items()}

    if edf_path is not None:
        base_data: dict[str, Any] = tomllib.loads(edf_path.read_text())
        needs_merge = bool(
            extra_mount_list
            or extra_env_dict
            or workdir is not None
            or writable is not None
            or inject_cache_env
        )
        if not needs_merge:
            return edf_path
        merged: dict[str, Any] = {
            k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
            for k, v in base_data.items()
        }
    else:
        assert raw_image is not None
        merged = {
            "image": raw_image,
            "mounts": list(DEFAULT_ALPS_MOUNTS),
            "workdir": workdir or "${PWD}",
            "writable": True if writable is None else writable,
            "env": dict(DEFAULT_ALPS_EDF_ENV),
        }

    # Merge mounts without duplicates (preserving order).
    raw_mounts = merged.get("mounts")
    mounts: list[str] = list(raw_mounts) if isinstance(raw_mounts, list) else []
    for mount in extra_mount_list:
        if mount not in mounts:
            mounts.append(mount)
    if mounts:
        merged["mounts"] = mounts

    if workdir is not None:
        merged["workdir"] = workdir
    if writable is not None:
        merged["writable"] = writable

    # Merge env: base EDF values stay unless explicitly overridden in extra_env;
    # cache defaults only fill keys absent from the base EDF.
    raw_env = merged.get("env")
    edf_env: dict[str, Any] = dict(raw_env) if isinstance(raw_env, dict) else {}
    if inject_cache_env:
        for k, v in build_cache_env(jit_cache=jit_cache).items():
            edf_env.setdefault(k, v)
    edf_env.update(extra_env_dict)
    if edf_env:
        merged["env"] = edf_env

    if output_path is None:
        raise ValueError("output_path is required when generating a merged EDF.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(dump_edf_toml(merged))
    return output_path
