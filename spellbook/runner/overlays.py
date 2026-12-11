"""Content-addressed source overlays (local checkouts / git refs + .patch files).

Materializes immutable, deduplicated source trees on the login node before
``sbatch`` so patch conflicts fail fast and ``git write-tree`` feeds directly
into ``full_hash``. Mounted read-only (``:ro``) over ``/opt/<pkg>`` in the EDF.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spellbook.runner.slurm import default_scratch_tmp
from spellbook.schema import sha256_file

_GIT_ENV_DEFAULTS = {
    "GIT_AUTHOR_NAME": "Spellbook Overlay",
    "GIT_COMMITTER_NAME": "Spellbook Overlay",
    "GIT_AUTHOR_EMAIL": "spellbook@local.invalid",
    "GIT_COMMITTER_EMAIL": "spellbook@local.invalid",
    # Bound git worker threads so 288-core Alps login nodes never hit user thread limits.
    "GIT_CONFIG_COUNT": "3",
    "GIT_CONFIG_KEY_0": "commit.gpgsign",
    "GIT_CONFIG_VALUE_0": "false",
    "GIT_CONFIG_KEY_1": "pack.threads",
    "GIT_CONFIG_VALUE_1": "1",
    "GIT_CONFIG_KEY_2": "index.threads",
    "GIT_CONFIG_VALUE_2": "1",
}


def _run_git(args: list[str], *, cwd: Path | None = None) -> str:
    env = dict(os.environ)
    env.update(_GIT_ENV_DEFAULTS)
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise RuntimeError(f"git {' '.join(args)} failed (rc={res.returncode}): {detail}")
    return res.stdout.strip()


def _copy_git_working_tree(src: Path, dst: Path) -> None:
    """Copy tracked and untracked non-ignored files safely (respects .gitignore, skips symlinks loops & .env*)."""
    stage_res = subprocess.run(
        ["git", "-c", f"safe.directory={src}", "-C", str(src), "ls-files", "--stage", "-z"],
        capture_output=True,
        check=False,
    )
    submodules: set[str] = set()
    if stage_res.returncode == 0:
        for raw in stage_res.stdout.split(b"\x00"):
            if raw.startswith(b"160000 "):
                parts = raw.split(b"\t", 1)
                if len(parts) == 2:
                    submodules.add(parts[1].decode("utf-8", errors="surrogateescape").rstrip("/"))

    ls_res = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={src}",
            "-C",
            str(src),
            "ls-files",
            "-co",
            "--exclude-standard",
            "-z",
        ],
        capture_output=True,
        check=True,
    )
    for raw in ls_res.stdout.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="surrogateescape")
        if rel in submodules or any(
            part.startswith(".env") or part in (".git", ".venv", "__pycache__")
            for part in Path(rel).parts
        ):
            continue
        src_file = src / rel
        if not src_file.exists() and not src_file.is_symlink():
            continue
        dst_file = dst / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if src_file.is_symlink():
            os.symlink(os.readlink(src_file), dst_file)
        elif src_file.is_file():
            shutil.copy2(src_file, dst_file)


@dataclasses.dataclass(frozen=True)
class MaterializedOverlay:
    """Immutable materialized source overlay ready for read-only EDF bind-mounting."""

    name: str
    mount: str
    host_path: Path
    base_kind: str
    base_sha: str
    tree_sha: str
    patch_sha256s: dict[str, str]

    @property
    def ro_mount(self) -> str:
        return f"{self.host_path}:{self.mount}:ro"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mount": self.mount,
            "host_path": str(self.host_path),
            "ro_mount": self.ro_mount,
            "base_kind": self.base_kind,
            "base_sha": self.base_sha,
            "tree_sha": self.tree_sha,
            "patch_sha256s": dict(self.patch_sha256s),
        }


@dataclasses.dataclass
class SourceOverlay:
    """Library-agnostic source overlay (local checkout or repo+ref, plus ordered .patch files)."""

    mount: str
    checkout: str | Path | None = None
    repo: str | None = None
    ref: str | None = None
    patches: Sequence[str | Path] = dataclasses.field(default_factory=list)
    name: str | None = None

    def __post_init__(self) -> None:
        if not self.mount or not self.mount.startswith("/"):
            raise ValueError(
                f"SourceOverlay mount must be an absolute container path: {self.mount!r}"
            )
        has_checkout = self.checkout is not None
        has_repo_ref = self.repo is not None or self.ref is not None
        if has_checkout and has_repo_ref:
            raise ValueError("SourceOverlay: specify either checkout OR repo+ref, not both.")
        if not has_checkout and not (self.repo and self.ref):
            raise ValueError(
                "SourceOverlay requires either checkout=... or both repo=... and ref=..."
            )
        if self.checkout is not None:
            self.checkout = str(Path(self.checkout).expanduser().resolve())
        self.patches = [str(Path(p).expanduser().resolve()) for p in self.patches]
        if not self.name:
            self.name = Path(self.mount).name or "overlay"

    def materialize(self, sources_root: Path | None = None) -> MaterializedOverlay:
        """Snapshot checkout/ref, apply patches, compute ``git write-tree``, and cache immutably."""
        root = (sources_root or default_scratch_tmp("sb-sources")).resolve()
        root.mkdir(parents=True, exist_ok=True)

        patch_paths: list[Path] = []
        patch_hashes: dict[str, str] = {}
        for idx, raw_patch in enumerate(self.patches):
            p = Path(str(raw_patch))
            if not p.is_file():
                raise FileNotFoundError(f"Overlay patch file not found: {p}")
            patch_paths.append(p)
            key = p.name if p.name not in patch_hashes else f"{idx}:{p.name}"
            patch_hashes[key] = sha256_file(p)

        staging_parent = Path(tempfile.mkdtemp(prefix=f".staging-{self.name}-", dir=str(root)))
        stage = staging_parent / "tree"
        try:
            if self.checkout is not None:
                base_kind = "checkout"
                src_path = Path(str(self.checkout))
                if not src_path.is_dir():
                    raise FileNotFoundError(f"Overlay checkout not found: {src_path}")
                top = Path(
                    _run_git(
                        [
                            "-c",
                            f"safe.directory={src_path}",
                            "-C",
                            str(src_path),
                            "rev-parse",
                            "--show-toplevel",
                        ]
                    )
                ).resolve()
                if top != src_path.resolve():
                    raise ValueError(f"Overlay checkout must be a Git repository root: {src_path}")

                base_sha = _run_git(
                    ["-c", f"safe.directory={src_path}", "-C", str(src_path), "rev-parse", "HEAD"]
                )
                stage.mkdir(parents=True, exist_ok=True)
                _run_git(["init", "-q", str(stage)])
                _copy_git_working_tree(src_path, stage)
                _run_git(["-C", str(stage), "add", "-A", "--", "."])
                _run_git(
                    [
                        "-C",
                        str(stage),
                        "commit",
                        "-q",
                        "--allow-empty",
                        "-m",
                        "Snapshot overlay working tree",
                    ]
                )
            else:
                assert self.repo is not None and self.ref is not None
                base_kind = "ref"
                _run_git(["init", "-q", str(stage)])
                _run_git(["-C", str(stage), "remote", "add", "origin", self.repo])
                try:
                    _run_git(["-C", str(stage), "fetch", "--depth=1", "origin", self.ref])
                except RuntimeError:
                    _run_git(["-C", str(stage), "fetch", "origin", self.ref])
                _run_git(["-C", str(stage), "checkout", "-q", "--detach", "FETCH_HEAD"])
                base_sha = _run_git(["-C", str(stage), "rev-parse", "HEAD"])

            for p in patch_paths:
                _run_git(["-C", str(stage), "apply", "--index", str(p)])

            tree_sha = _run_git(["-C", str(stage), "write-tree"])
            # Strip synthetic .git metadata before publishing immutable read-only source tree.
            shutil.rmtree(stage / ".git", ignore_errors=True)
            final_dir = root / f"{self.name}-{tree_sha[:12]}"

            if not final_dir.exists():
                try:
                    stage.rename(final_dir)
                except OSError:
                    if not final_dir.exists():
                        raise

            assert self.name is not None
            return MaterializedOverlay(
                name=self.name,
                mount=self.mount,
                host_path=final_dir,
                base_kind=base_kind,
                base_sha=base_sha,
                tree_sha=tree_sha,
                patch_sha256s=patch_hashes,
            )
        finally:
            shutil.rmtree(staging_parent, ignore_errors=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mount": self.mount,
            "checkout": str(self.checkout) if self.checkout is not None else None,
            "repo": self.repo,
            "ref": self.ref,
            "patches": [str(p) for p in self.patches],
        }


def parse_overlay_spec(raw: str) -> SourceOverlay:
    """Parse CLI overlay syntax: ``/opt/pkg=PATH_OR_REPO@REF[+patch:FILE...]``."""
    if "=" not in raw:
        raise ValueError(
            f"Invalid --overlay {raw!r}; expected '/container/path=checkout_or_repo@ref[+patch:file]'."
        )
    mount, rhs = raw.split("=", 1)
    segments = rhs.split("+patch:")
    base = segments[0]
    patches = segments[1:]
    if any(not p for p in patches):
        raise ValueError(f"Empty +patch: path in --overlay {raw!r}.")

    base_path = Path(base).expanduser()
    if base_path.exists():
        return SourceOverlay(mount=mount, checkout=base_path, patches=patches)
    if "@" in base:
        repo, ref = base.rsplit("@", 1)
        return SourceOverlay(mount=mount, repo=repo, ref=ref, patches=patches)
    return SourceOverlay(mount=mount, checkout=base_path, patches=patches)
