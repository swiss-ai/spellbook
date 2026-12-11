"""Unit tests for hash caching, artifact/checkpoint verification, active-job guard, and Megatron auto-resume."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from spellbook import Resources, Run, Store
from spellbook.adapters import hfconverter, lm_eval, megatron
from spellbook.cli import main as cli_main


def test_megatron_auto_resume_script_and_checkpoint_completion_cache(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/meg.sqsh"\n')
    res = Resources(nodes=1, gpus_per_node=4, env=edf)

    run = megatron.train(
        "tiny-train",
        {"num_layers": 4, "hidden_size": 256, "train_iters": 5000, "lr": 3e-4, "tp": 1},
        init_from="/capstor/init/ckpt",
        resources=res,
    )
    assert run.cache_target_step == 5000
    prep = run.prepare(store)
    script = (prep.run_dir / "steps" / "train.sh").read_text()
    assert (
        'if [[ -f "$SB_RUN_DIR/outputs/checkpoints/latest_checkpointed_iteration.txt" ]]' in script
    )
    assert 'LOAD_ARGS=(--load "$SB_RUN_DIR/outputs/checkpoints")' in script
    assert 'LOAD_ARGS=(--load "$SB_INPUT_MODEL")' in script

    # Partial checkpoint (2000 < 5000): does NOT skip; reports resuming_from_step=2000.
    ckpt_dir = prep.run_dir / "outputs" / "checkpoints"
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("2000\n")
    partial_res = run.submit(store, dry_run=True)
    assert not partial_res.get("skipped")
    assert partial_res["resuming_from_step"] == 2000

    # Checkpoint reaches target (5000 >= 5000): cache HIT even if manifest status wasn't COMPLETED!
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("5000\n")
    hit = run.submit(store, dry_run=True)
    assert hit["skipped"] is True
    assert hit["cached"] is True
    assert hit["latest_step"] == 5000
    assert "5000 >= target 5000" in hit["reason"]

    # force=True bypasses the cache.
    forced = run.submit(store, dry_run=True, force=True)
    assert not forced.get("skipped")
    assert forced["dry_run"] is True

    # auto_resume=False omits the checkpoint check.
    no_resume = megatron.train(
        "tiny-no-resume",
        {"num_layers": 4, "hidden_size": 256, "train_iters": 5000, "lr": 3e-4, "tp": 1},
        resources=res,
        auto_resume=False,
    ).prepare(store)
    assert (
        "latest_checkpointed_iteration.txt"
        not in (no_resume.run_dir / "steps" / "train.sh").read_text()
    )


def test_cross_name_cache_hit_does_not_create_duplicate_dir(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    res = Resources(env=None)

    first = Run(
        name="exp-v1",
        kind="custom",
        spec={"lr": 3e-4},
        command=["echo", "hi"],
        host=True,
        resources=res,
    )
    p1 = first.prepare(store)
    m = json.loads(p1.manifest_path.read_text())
    m["status"] = "COMPLETED"
    p1.manifest_path.write_text(json.dumps(m))

    # Same config/hash under a different name -> cache hit pointing at exp-v1, no exp-v2 dir created.
    renamed = Run(
        name="exp-v2-renamed",
        kind="custom",
        spec={"lr": 3e-4},
        command=["echo", "hi"],
        host=True,
        resources=res,
    )
    hit = renamed.submit(store, dry_run=True)
    assert hit["skipped"] is True
    assert hit["cached"] is True
    assert hit["id"] == p1.run_id
    assert hit["cached_name"] == "exp-v1"
    assert Path(hit["run_dir"]) == p1.run_dir
    assert not (store.runs_dir / f"{p1.run_id}-exp-v2-renamed").exists()


def test_artifact_verification_invalidates_stale_completed_cache(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/nemo.sqsh"\n')

    exp = hfconverter.export_hf(
        "export-check",
        source="/capstor/ckpt/iter_0001000",
        hf_reference="/capstor/hf/ref",
        hfconverter="/opt/hfconverter",
        tp=1,
        pp=1,
        ep=4,
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    )
    prep = exp.prepare(store)
    # Mark manifest COMPLETED without creating outputs/hf/config.json -> cache MISS!
    m = json.loads(prep.manifest_path.read_text())
    m["status"] = "COMPLETED"
    prep.manifest_path.write_text(json.dumps(m))

    miss = exp.submit(store, dry_run=True)
    assert not miss.get("skipped")

    # Once outputs/hf/config.json exists and is non-empty -> cache HIT!
    hf_dir = prep.run_dir / "outputs" / "hf"
    hf_dir.mkdir(parents=True, exist_ok=True)
    (hf_dir / "config.json").write_text('{"model_type": "apertus"}\n')
    hit = exp.submit(store, dry_run=True)
    assert hit["skipped"] is True
    assert hit["cached"] is True

    # lm_eval checks non-empty outputs/eval_results directory too.
    ev = lm_eval.evaluate(
        "gsm8k-check",
        tasks=["gsm8k"],
        model="/capstor/hf/ref",
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    )
    p_ev = ev.prepare(store)
    em = json.loads(p_ev.manifest_path.read_text())
    em["status"] = "COMPLETED"
    p_ev.manifest_path.write_text(json.dumps(em))
    assert not ev.submit(store, dry_run=True).get("skipped")

    res_dir = p_ev.run_dir / "outputs" / "eval_results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "results.json").write_text('{"results": {}}\n')
    assert ev.submit(store, dry_run=True)["cached"] is True


def test_active_job_guard_checks_squeue_and_cli_force_bypasses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = Store(tmp_path / "store")
    exp_file = tmp_path / "active_exp.py"
    exp_file.write_text(
        "from spellbook import Resources, Run\n"
        "run = Run('active-demo', kind='custom', spec={'x': 1}, command=['echo', 'ok'], host=True, resources=Resources(env=None))\n"
    )
    assert (
        cli_main(["submit", str(exp_file), "--store", str(store.root), "--dry-run", "--json"]) == 0
    )
    first = json.loads(capsys.readouterr().out)[0]
    mpath = Path(first["run_dir"]) / "manifest.json"
    m = json.loads(mpath.read_text())
    m["status"] = "RUNNING"
    m["jobs"] = [{"slurm_id": "999111", "status": "RUNNING"}]
    mpath.write_text(json.dumps(m))

    # Live squeue says RUNNING -> skipped as active.
    def fake_squeue_running(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="RUNNING\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_squeue_running)
    assert (
        cli_main(["submit", str(exp_file), "--store", str(store.root), "--dry-run", "--json"]) == 0
    )
    res_active = json.loads(capsys.readouterr().out)[0]
    assert res_active["skipped"] is True
    assert res_active["active"] is True
    assert res_active["active_slurm_id"] == "999111"

    # --force bypasses active guard.
    assert (
        cli_main(
            ["submit", str(exp_file), "--store", str(store.root), "--force", "--dry-run", "--json"]
        )
        == 0
    )
    res_forced = json.loads(capsys.readouterr().out)[0]
    assert not res_forced.get("skipped")

    # Live squeue says job is gone (e.g. scancelled) -> stale RUNNING manifest does NOT block!
    def fake_squeue_gone(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Invalid job id")

    monkeypatch.setattr(subprocess, "run", fake_squeue_gone)
    assert (
        cli_main(["submit", str(exp_file), "--store", str(store.root), "--dry-run", "--json"]) == 0
    )
    res_stale = json.loads(capsys.readouterr().out)[0]
    assert not res_stale.get("skipped")
