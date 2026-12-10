"""Unit tests for content-addressed SourceOverlay (checkouts + .patch files)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from spellbook.runner.overlays import SourceOverlay, parse_overlay_spec


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "commit.gpgsign",
        "GIT_CONFIG_VALUE_0": "false",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init"], cwd=repo_dir, env=env, check=True, capture_output=True)
    (repo_dir / "model.py").write_text("LR = 1e-4\nSCALE = 1.0\n")
    subprocess.run(["git", "add", "."], cwd=repo_dir, env=env, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"], cwd=repo_dir, env=env, check=True, capture_output=True
    )


def test_source_overlay_snapshots_dirty_checkout_applies_patch_and_deduplicates(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "megatron"
    _init_git_repo(repo)
    # Dirty working tree change + untracked helper file (checkout itself must never be mutated).
    (repo / "model.py").write_text("LR = 3e-4\nSCALE = 1.0\n")
    (repo / "extra.py").write_text("VALUE = 7\n")

    patch = tmp_path / "scale.patch"
    patch.write_text(
        "diff --git a/model.py b/model.py\n"
        "--- a/model.py\n"
        "+++ b/model.py\n"
        "@@ -1,2 +1,2 @@\n"
        " LR = 3e-4\n"
        "-SCALE = 1.0\n"
        "+SCALE = 2.5\n"
    )

    sources_root = tmp_path / "sources"
    ov = SourceOverlay(mount="/opt/megatron-lm", checkout=repo, patches=[patch])
    mat1 = ov.materialize(sources_root)
    mat2 = ov.materialize(sources_root)

    assert mat1.tree_sha == mat2.tree_sha
    assert mat1.host_path == mat2.host_path
    assert mat1.ro_mount == f"{mat1.host_path}:/opt/megatron-lm:ro"
    assert (mat1.host_path / "model.py").read_text() == "LR = 3e-4\nSCALE = 2.5\n"
    assert (mat1.host_path / "extra.py").read_text() == "VALUE = 7\n"
    assert "scale.patch" in mat1.patch_sha256s
    # Original checkout remains completely untouched.
    assert (repo / "model.py").read_text() == "LR = 3e-4\nSCALE = 1.0\n"


def test_source_overlay_fails_fast_on_conflicting_patch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    bad_patch = tmp_path / "bad.patch"
    bad_patch.write_text(
        "diff --git a/model.py b/model.py\n"
        "--- a/model.py\n"
        "+++ b/model.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-DOES_NOT_EXIST = 1\n"
        "+REPLACED = 2\n"
    )

    ov = SourceOverlay(mount="/opt/pkg", checkout=repo, patches=[bad_patch])
    with pytest.raises(RuntimeError, match="git -C .* apply"):
        ov.materialize(tmp_path / "sources")


def test_parse_overlay_spec_checkout_and_patches(tmp_path: Path) -> None:
    repo = tmp_path / "checkout"
    repo.mkdir()
    p1 = tmp_path / "a.patch"
    p2 = tmp_path / "b.patch"
    p1.write_text("")
    p2.write_text("")

    ov = parse_overlay_spec(f"/opt/nemo-rl={repo}+patch:{p1}+patch:{p2}")
    assert ov.mount == "/opt/nemo-rl"
    assert ov.checkout == str(repo.resolve())
    assert ov.patches == [str(p1.resolve()), str(p2.resolve())]
