"""Hash-based experiment cache lookup, artifact verification, and live Slurm active checks."""

from __future__ import annotations

import dataclasses
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from spellbook.store.hashing import HashSet, Strictness

if TYPE_CHECKING:
    from spellbook.store.manifest import Store

CacheStatus = Literal["completed", "active", "partial", "miss"]

_STEP_DIR_RE = re.compile(r"^(?:iter|step)_0*(\d+)$")
_ACTIVE_SLURM_STATES = frozenset(
    {"PENDING", "PD", "RUNNING", "R", "CONFIGURING", "CF", "COMPLETING", "CG", "RESIZING"}
)


@dataclasses.dataclass(frozen=True)
class CacheState:
    """Result of checking whether a run hash is already completed, active, or resumable."""

    state: CacheStatus
    reason: str
    run_id: str
    name: str | None = None
    run_dir: Path | None = None
    latest_step: int | None = None
    active_slurm_id: str | None = None

    @property
    def is_hit(self) -> bool:
        return self.state in ("completed", "active")


def detect_checkpoint_step(checkpoints_dir: Path, *, require_marker: bool = False) -> int | None:
    """Return the latest saved checkpoint step under ``checkpoints_dir``, or ``None``.

    When ``require_marker=True``, only trusts ``latest_checkpointed_iteration.txt``
    (avoiding false hits on partially written ``iter_*`` directories after a crash).
    """
    marker = checkpoints_dir / "latest_checkpointed_iteration.txt"
    if marker.is_file():
        text = marker.read_text().strip()
        if text.isdigit():
            return int(text)
    if require_marker or not checkpoints_dir.is_dir():
        return None
    steps: list[int] = []
    for entry in checkpoints_dir.iterdir():
        if not entry.is_dir():
            continue
        match = _STEP_DIR_RE.match(entry.name)
        if match:
            steps.append(int(match.group(1)))
    return max(steps) if steps else None


def _path_nonempty(path: Path) -> bool:
    if path.is_file():
        return path.stat().st_size > 0
    if path.is_dir():
        return any(path.iterdir())
    return False


def _verify_expected_paths(run_dir: Path, expected_paths: list[str]) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for raw in expected_paths:
        p = Path(raw)
        target = p if p.is_absolute() else (run_dir / p)
        if not _path_nonempty(target):
            missing.append(raw)
    return (not missing), missing


def _slurm_job_is_active(slurm_id: str) -> bool | None:
    """Check ``squeue`` for ``slurm_id``; returns ``None`` if ``squeue`` is unavailable."""
    if not slurm_id or not slurm_id.isdigit():
        return False
    try:
        res = subprocess.run(
            ["squeue", "-j", slurm_id, "-h", "-o", "%T"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        # squeue exits non-zero when a job ID is no longer in the active queue.
        return False
    states = {line.strip().upper() for line in res.stdout.splitlines() if line.strip()}
    if not states:
        return False
    return bool(states & _ACTIVE_SLURM_STATES)


def _latest_slurm_id(manifest: dict[str, Any]) -> str | None:
    for entry in reversed(manifest.get("jobs", [])):
        jid = entry.get("slurm_id")
        if jid and str(jid).isdigit():
            return str(jid)
    return None


def evaluate_manifest_cache(
    manifest: dict[str, Any],
    *,
    expected_paths: list[str] | None = None,
    target_step: int | None = None,
    check_slurm: bool = True,
) -> CacheState:
    """Inspect a candidate manifest and its on-disk artifacts to classify cache status."""
    run_id = str(manifest.get("id", ""))
    name = str(manifest.get("name", ""))
    run_dir = Path(str(manifest.get("run_dir", "")))
    status = str(manifest.get("status", "PREPARED")).upper()

    cache_meta = manifest.get("cache") or {}
    req_paths = list(expected_paths if expected_paths is not None else cache_meta.get("paths", []))
    req_step = target_step if target_step is not None else cache_meta.get("target_step")

    artifacts = manifest.get("artifacts", {})
    ckpt_dir = Path(artifacts.get("checkpoints", str(run_dir / "outputs" / "checkpoints")))
    verified_step = detect_checkpoint_step(ckpt_dir, require_marker=True)
    latest_step = verified_step if verified_step is not None else detect_checkpoint_step(ckpt_dir)

    # 1. Strong completion requires verified latest_checkpointed_iteration.txt >= target_step.
    if req_step is not None and verified_step is not None and verified_step >= int(req_step):
        ok_paths, _ = _verify_expected_paths(run_dir, req_paths)
        if ok_paths:
            return CacheState(
                state="completed",
                reason=f"checkpoint step {verified_step} >= target {req_step}",
                run_id=run_id,
                name=name,
                run_dir=run_dir,
                latest_step=verified_step,
            )

    # 2. Manifest marked COMPLETED + verify any expected artifacts and checkpoint progress.
    if status == "COMPLETED":
        if req_step is not None and verified_step is not None and verified_step < int(req_step):
            return CacheState(
                state="partial",
                reason=f"checkpoint step {verified_step} < target {req_step}",
                run_id=run_id,
                name=name,
                run_dir=run_dir,
                latest_step=verified_step,
            )
        if req_step is not None and verified_step is None and latest_step is not None:
            return CacheState(
                state="partial",
                reason=f"unverified checkpoint dir at step {latest_step} (missing marker)",
                run_id=run_id,
                name=name,
                run_dir=run_dir,
                latest_step=latest_step,
            )
        ok_paths, missing = _verify_expected_paths(run_dir, req_paths)
        if ok_paths:
            detail = "completed (verified artifacts)" if req_paths else "already COMPLETED"
            return CacheState(
                state="completed",
                reason=detail,
                run_id=run_id,
                name=name,
                run_dir=run_dir,
                latest_step=verified_step,
            )
        return CacheState(
            state="miss",
            reason=f"manifest COMPLETED but missing artifacts: {', '.join(missing)}",
            run_id=run_id,
            name=name,
            run_dir=run_dir,
            latest_step=verified_step,
        )

    # 3. Active job guard (RUNNING / SUBMITTED), verified against squeue when available.
    if status in ("RUNNING", "SUBMITTED"):
        slurm_id = _latest_slurm_id(manifest)
        live = _slurm_job_is_active(slurm_id) if (check_slurm and slurm_id) else None
        if live is True or (live is None and status in ("RUNNING", "SUBMITTED")):
            suffix = f" (slurm={slurm_id})" if slurm_id else ""
            return CacheState(
                state="active",
                reason=f"already {status}{suffix}",
                run_id=run_id,
                name=name,
                run_dir=run_dir,
                latest_step=latest_step,
                active_slurm_id=slurm_id,
            )

    # 4. Partial progress (resumable checkpoints exist on disk).
    if latest_step is not None:
        return CacheState(
            state="partial",
            reason=f"resumable checkpoint at step {latest_step}",
            run_id=run_id,
            name=name,
            run_dir=run_dir,
            latest_step=latest_step,
        )

    return CacheState(
        state="miss",
        reason=f"status={status}",
        run_id=run_id,
        name=name,
        run_dir=run_dir,
        latest_step=None,
    )


def find_cached_state(
    store: Store,
    *,
    run_id: str,
    hashes: HashSet,
    strictness: Strictness,
    expected_paths: list[str] | None = None,
    target_step: int | None = None,
    check_slurm: bool = True,
) -> CacheState:
    """Search ``store`` for any run matching ``hashes`` at ``strictness`` and return best state.

    Matches across run names (so renaming a run with an identical hash still hits cache).
    Priority: ``completed`` > ``active`` > ``partial`` (highest step) > ``miss``.
    """
    target_hash = hashes.for_strictness(strictness)
    candidates: list[dict[str, Any]] = []
    for m in store.iter_manifests():
        m_hashes = m.get("hashes", {})
        if m_hashes.get(strictness) == target_hash or str(m.get("id", "")) == run_id:
            candidates.append(m)

    if not candidates:
        return CacheState(state="miss", reason="no matching run in store", run_id=run_id)

    states = [
        evaluate_manifest_cache(
            m,
            expected_paths=expected_paths,
            target_step=target_step,
            check_slurm=check_slurm,
        )
        for m in candidates
    ]

    for desired in ("completed", "active"):
        for st in states:
            if st.state == desired:
                return st

    partials = [st for st in states if st.state == "partial"]
    if partials:
        partials.sort(key=lambda s: s.latest_step or -1, reverse=True)
        return partials[0]

    return states[-1]
