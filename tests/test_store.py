"""Unit tests for Layer 2 3-level hashing, Store, hash-ref resolution, lineage, and CLI."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from spellbook import Resources, Run, SourceOverlay, Store, diff_runs, lineage_tree
from spellbook.cli import main as cli_main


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
    (repo_dir / "train.py").write_text("print('v1')\n")
    subprocess.run(["git", "add", "."], cwd=repo_dir, env=env, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo_dir, env=env, check=True, capture_output=True
    )


def test_three_level_hashing_and_strictness(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf1 = tmp_path / "edf1.toml"
    edf1.write_text(
        'image = "/capstor/img-v1.sqsh"\n[annotations]\ncom.hooks.netstack.source = "artifact"\n'
    )
    edf2 = tmp_path / "edf2.toml"
    edf2.write_text('image = "/capstor/img-v2.sqsh"\n')

    base = Run(
        name="apertus-8b",
        kind="megatron.train",
        spec={"model": "8b", "lr": 3e-4},
        exec_spec={"tp": 2, "pp": 4},
        command=["python", "pretrain.py"],
        resources=Resources(partition="preemptable", time="02:00:00", env=edf1),
        env={"WANDB_PROJECT": "proj-a"},
        strictness="exec",
    )
    # Changing runtime-only fields (partition, time, WANDB_PROJECT) must keep all 3 hashes identical.
    same_runtime = Run(
        name="apertus-8b",
        kind="megatron.train",
        spec={"model": "8b", "lr": 3e-4},
        exec_spec={"tp": 2, "pp": 4},
        command=["python", "pretrain.py"],
        resources=Resources(partition="debug", time="00:30:00", env=edf1),
        env={"WANDB_PROJECT": "proj-b"},
        strictness="exec",
    )
    p1 = base.prepare(store)
    p_same = same_runtime.prepare(store)
    assert p1.hashes == p_same.hashes

    # Changing parallelism keeps semantic_hash identical, changes exec_hash & full_hash.
    re_sharded = Run(
        name="apertus-8b-tp4",
        kind="megatron.train",
        spec={"model": "8b", "lr": 3e-4},
        exec_spec={"tp": 4, "pp": 2},
        command=["python", "pretrain.py"],
        resources=Resources(env=edf1),
        strictness="exec",
    )
    p_tp4 = re_sharded.prepare(store)
    assert p_tp4.hashes.semantic == p1.hashes.semantic
    assert p_tp4.hashes.exec != p1.hashes.exec
    assert p_tp4.hashes.full != p1.hashes.full

    # Changing EDF image keeps semantic & exec identical, changes full_hash.
    new_image = Run(
        name="apertus-8b-v2img",
        kind="megatron.train",
        spec={"model": "8b", "lr": 3e-4},
        exec_spec={"tp": 2, "pp": 4},
        command=["python", "pretrain.py"],
        resources=Resources(env=edf2),
        strictness="full",
    )
    p_img = new_image.prepare(store)
    assert p_img.hashes.semantic == p1.hashes.semantic
    assert p_img.hashes.exec == p1.hashes.exec
    assert p_img.hashes.full != p1.hashes.full
    assert p_img.run_id == p_img.hashes.full


def test_separate_submission_hash_ref_resolution_and_lineage(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "edf.toml"
    edf.write_text('image = "/capstor/img.sqsh"\n')

    base = Run(
        name="base",
        kind="megatron.train",
        spec={"lr": 3e-4, "layers": 32},
        exec_spec={"tp": 2},
        command=["python", "train.py"],
        resources=Resources(env=edf),
    )
    ablation = base.vary("fp8", spec={"precision": "fp8_hybrid"})
    p_base = base.prepare(store)
    p_abl = ablation.prepare(store)

    assert p_abl.manifest["parent"] == p_base.run_id
    # Simulate checkpoints written by ablation run.
    ckpt_5000 = p_abl.run_dir / "outputs" / "checkpoints" / "iter_0005000"
    ckpt_5000.mkdir(parents=True)
    (p_abl.run_dir / "outputs" / "checkpoints" / "latest_checkpointed_iteration.txt").write_text(
        "5000\n"
    )

    # Separate downstream eval run references upstream by short hash prefix + @step and @latest.
    eval_run = Run(
        name="lm-eval",
        kind="lm_eval",
        spec={"tasks": ["mmlu"]},
        inputs={"model": f"{p_abl.run_id[:6]}@5000"},
        command=["lm_eval", "--model-path", "$SB_INPUT_MODEL"],
        resources=Resources(env=edf),
    )
    p_eval = eval_run.prepare(store)
    assert p_eval.manifest["input_refs"]["model"] == f"{p_abl.run_id}@5000"
    assert p_eval.manifest["inputs"]["model"] == str(ckpt_5000)

    resolved_latest = store.resolve_ref(f"{p_abl.run_id}@latest")
    assert resolved_latest.path == ckpt_5000

    # Diff and lineage tree traverse parent + input edges cleanly.
    diff = diff_runs(store, p_base.run_id, p_abl.run_id)
    assert diff["semantic"]["spec.precision"] == [None, "fp8_hybrid"]

    tree = lineage_tree(store, ref=p_abl.run_id)
    assert tree["focus"] == p_abl.run_id
    root = tree["roots"][0]
    assert root["id"] == p_base.run_id
    child_abl = root["children"][0]
    assert child_abl["id"] == p_abl.run_id
    assert child_abl["children"][0]["id"] == p_eval.run_id
    assert child_abl["children"][0]["edge"] == "in:model"


def test_run_with_source_overlay_merges_edf_and_adds_build_step(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    repo = tmp_path / "megatron"
    _init_git_repo(repo)
    edf = tmp_path / "megachonk.toml"
    edf.write_text(
        'image = "/capstor/megachonk.sqsh"\n[annotations]\ncom.hooks.netstack.source = "artifact"\n'
    )

    ov = SourceOverlay(
        mount="/opt/megatron-lm",
        checkout=repo,
        build_cmd=["make", "-B", "-C", "megatron/core/datasets"],
    )
    run = Run(
        name="overlay-train",
        command=["python", "pretrain.py"],
        overlays=[ov],
        resources=Resources(env=edf),
        strictness="full",
    )
    prep = run.prepare(store)

    # Merged EDF preserves annotations and adds :ro overlay mount.
    merged_edf = tomllib.loads((prep.run_dir / "environment.toml").read_text())
    assert merged_edf["annotations"]["com"]["hooks"]["netstack"]["source"] == "artifact"
    assert prep.overlays[0].ro_mount in merged_edf["mounts"]

    # Build step prepended and main step waits for it.
    step_names = [s.name for s in prep.job.steps]
    assert step_names == ["build-megatron-lm", "main"]
    assert prep.job.steps[1].wait_for == ["build-megatron-lm"]


def test_skip_if_completed_and_cli_store_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root = tmp_path / "store"
    edf = tmp_path / "edf.toml"
    edf.write_text('image = "/capstor/img.sqsh"\n')
    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))

    exp_file = tmp_path / "experiment.py"
    exp_file.write_text(
        "from spellbook import Resources, Run\n"
        f"edf = {str(edf)!r}\n"
        "base = Run('base', kind='train', spec={'lr': 1e-4}, command=['python', 'train.py'], resources=Resources(env=edf))\n"
        "var = base.vary('lr3e4', spec={'lr': 3e-4})\n"
        "runs = [base, var]\n"
    )

    # sb submit --dry-run --json
    rc = cli_main(["submit", str(exp_file), "--store", str(store_root), "--dry-run", "--json"])
    assert rc == 0
    submitted: list[dict[str, Any]] = json.loads(capsys.readouterr().out)
    assert len(submitted) == 2
    base_id, var_id = submitted[0]["id"], submitted[1]["id"]

    # Mark base as COMPLETED and verify default hash caching skips it (unless --force).
    base_manifest_path = Path(submitted[0]["run_dir"]) / "manifest.json"
    m = json.loads(base_manifest_path.read_text())
    m["status"] = "COMPLETED"
    base_manifest_path.write_text(json.dumps(m))

    rc_skip = cli_main(
        [
            "submit",
            str(exp_file),
            "--only",
            "base",
            "--store",
            str(store_root),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_skip == 0
    skipped = json.loads(capsys.readouterr().out)
    assert skipped[0]["skipped"] is True
    assert skipped[0]["cached"] is True

    # sb ls / show / diff / tree
    assert cli_main(["ls", "--store", str(store_root), "--json"]) == 0
    ls_rows = json.loads(capsys.readouterr().out)
    assert {r["id"] for r in ls_rows} == {base_id, var_id}

    assert cli_main(["show", var_id[:6], "--store", str(store_root)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["parent"] == base_id

    assert cli_main(["diff", base_id[:6], var_id[:6], "--store", str(store_root), "--json"]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["semantic"]["spec.lr"] == [1e-4, 3e-4]

    assert cli_main(["tree", "--store", str(store_root)]) == 0
    tree_text = capsys.readouterr().out
    assert f"#{base_id} base" in tree_text
    assert f"#{var_id} lr3e4" in tree_text


def test_wandb_resume_modes_and_hash_invariance(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "edf.toml"
    edf.write_text('image = "/capstor/img.sqsh"\n')

    plain = Run(
        name="train",
        spec={"lr": 3e-4},
        command=["python", "train.py"],
        resources=Resources(env=edf),
    ).prepare(store)

    # Auto mode derives deterministic WANDB_RUN_ID from run hash with WANDB_RESUME=allow.
    auto_run = Run(
        name="train",
        spec={"lr": 3e-4},
        command=["python", "train.py"],
        resources=Resources(env=edf),
        wandb_project="apertus",
        wandb_id="auto",
    ).prepare(store)
    assert auto_run.hashes == plain.hashes
    assert auto_run.job.env["WANDB_PROJECT"] == "apertus"
    assert auto_run.job.env["WANDB_RUN_ID"] == f"sb-{auto_run.run_id}"
    assert auto_run.job.env["WANDB_RESUME"] == "allow"
    assert auto_run.manifest["wandb"]["run_id"] == f"sb-{auto_run.run_id}"

    # Explicit wandb_id sets WANDB_RESUME=must without altering hashes.
    explicit_run = Run(
        name="train",
        spec={"lr": 3e-4},
        command=["python", "train.py"],
        resources=Resources(env=edf),
        wandb_project="apertus",
        wandb_id="existing-xyz",
    ).prepare(store)
    assert explicit_run.hashes == plain.hashes
    assert explicit_run.job.env["WANDB_RUN_ID"] == "existing-xyz"
    assert explicit_run.job.env["WANDB_RESUME"] == "must"
    launch = explicit_run.launch_path.read_text()
    assert "export WANDB_RUN_ID=existing-xyz" in launch
    assert "export WANDB_RESUME=must" in launch
