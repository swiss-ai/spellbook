"""Regression tests for PR #3 review findings (High and Medium fixes)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest

from spellbook import (
    AutoRequeue,
    HttpReady,
    Job,
    ManifestTracker,
    NsysProfile,
    Resources,
    Run,
    SourceOverlay,
    Step,
    Store,
    Vetnode,
)
from spellbook.adapters import hfconverter, lm_eval, megatron, nemorl, vllm
from spellbook.runner.batch import BatchContext, run_batch
from spellbook.store.watcher import watch_check


def test_signal_handling_preserves_signaled_status_and_avoids_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "424242")
    run_dir = tmp_path / "sig-run"
    requeue_calls: list[list[str]] = []

    orig_run = subprocess.run

    def fake_run(cmd: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and cmd[:2] == ["scontrol", "requeue"]:
            requeue_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return orig_run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Step sends SIGUSR2 to its parent (sb _batch) and exits 0 (graceful checkpoint save).
    job = Job(
        name="sig-job",
        steps=[
            Step(
                "worker",
                host=True,
                python=(
                    "import os, signal, time\n"
                    "os.kill(os.getppid(), signal.SIGUSR2)\n"
                    "time.sleep(0.3)\n"
                ),
            )
        ],
        resources=Resources(env=None),
        hooks=[ManifestTracker(), AutoRequeue(lead_sec=60, grace_sec=5, signal_name="USR2")],
    )
    job.render(run_dir=run_dir)
    rc = run_batch(run_dir / "job.json")

    assert rc == 128 + int(signal.SIGUSR2)
    assert requeue_calls == [["scontrol", "requeue", "424242"]]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    # Must NEVER overwrite signaled/requeued status with COMPLETED.
    assert manifest["status"] == "REQUEUED"


def test_non_critical_service_exit_does_not_spin_forever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    job = Job(
        name="dead-svc",
        steps=[
            Step(
                "svc",
                host=True,
                python="import sys; sys.exit(1)",
                ready=HttpReady("http://127.0.0.1:1/health", timeout=5.0, interval=0.05),
                critical=False,
            ),
            Step(
                "consumer",
                host=True,
                wait_for=["svc"],
                python="print('never')",
                critical=True,
            ),
        ],
        resources=Resources(env=None),
    )
    run_dir = tmp_path / "dead-svc"
    job.render(run_dir=run_dir)
    rc = run_batch(run_dir / "job.json")
    assert rc != 0


def test_vetnode_requests_allocated_gpus_for_cgroup_visibility(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    job = Job(
        name="vet-gpu",
        steps=[Step("main", command=["true"], host=True)],
        resources=Resources(nodes=2, gpus_per_node=4, env=None),
        hooks=[Vetnode()],
        run_dir=tmp_path,
    )
    ctx = BatchContext(job)

    def fake_srun(command: list[str], **kwargs: Any) -> int:
        captured.append({"command": command, **kwargs})
        return 0

    ctx.srun = fake_srun  # type: ignore[method-assign]
    Vetnode().pre_step(ctx)
    assert captured[0]["gpus_per_node"] == 4
    assert captured[0]["ranks_per_node"] == 1


def test_cross_name_partial_resume_reuses_dir_and_exact_id_disambiguates(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf_a = tmp_path / "a.toml"
    edf_b = tmp_path / "b.toml"
    edf_a.write_text('image = "/capstor/a.sqsh"\n')
    edf_b.write_text('image = "/capstor/b.sqsh"\n')

    # 1. Two runs sharing identical exec_hash (one exec-strict, one full-strict with different EDF).
    r1 = Run(
        name="exec-run",
        kind="train",
        spec={"lr": 1e-4},
        command=["echo", "train"],
        resources=Resources(env=edf_a),
        strictness="exec",
    ).prepare(store)
    r2 = Run(
        name="full-run",
        kind="train",
        spec={"lr": 1e-4},
        command=["echo", "train"],
        resources=Resources(env=edf_b),
        strictness="full",
    ).prepare(store)
    assert r1.hashes.exec == r2.hashes.exec
    assert store.find_manifest(r1.run_id)["name"] == "exec-run"
    assert store.find_manifest(r2.run_id)["name"] == "full-run"

    # 2. Cross-name partial resume reuses existing partial run_dir instead of creating duplicate ID.
    train_v1 = megatron.train(
        "train-v1",
        {"num_layers": 4, "hidden_size": 256, "train_iters": 5000, "lr": 3e-4, "tp": 1},
        resources=Resources(nodes=1, gpus_per_node=4, env=edf_a),
    )
    p1 = train_v1.prepare(store)
    ckpt_dir = p1.run_dir / "outputs" / "checkpoints"
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("2000\n")

    train_v2 = megatron.train(
        "train-v2-renamed",
        {"num_layers": 4, "hidden_size": 256, "train_iters": 5000, "lr": 3e-4, "tp": 1},
        resources=Resources(nodes=1, gpus_per_node=4, env=edf_a),
    )
    res = train_v2.submit(store, dry_run=True)
    assert res["resuming_from_step"] == 2000
    assert Path(res["run_dir"]) == p1.run_dir
    assert not (store.runs_dir / f"{p1.run_id}-train-v2-renamed").exists()

    # 3. Incomplete iter_0005000 dir without marker must NOT falsely hit completed cache.
    (ckpt_dir / "latest_checkpointed_iteration.txt").unlink()
    (ckpt_dir / "iter_0005000").mkdir()
    res_unverified = train_v1.submit(store, dry_run=True)
    assert not res_unverified.get("skipped")


def test_adapter_fixes_nemorl_megatron_lmeval_vllm_hfconverter(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/test.sqsh"\n')

    # NeMo-RL dict config keeps $SB_RUN_DIR double-quoted (expandable in bash).
    rl = nemorl.train(
        "rl-dict",
        config={"grpo": {"num_prompts": 64}},
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    ).prepare(store)
    rl_script = (rl.run_dir / "steps" / "nemorl.sh").read_text()
    assert '--config "$SB_RUN_DIR/nemorl_config.yaml"' in rl_script
    assert "'$SB_RUN_DIR/nemorl_config.yaml'" not in rl_script

    # Megatron multi-element list flags split into separate argv tokens + data_path in config + no trailing ':'
    meg = megatron.train(
        "meg-lists",
        {"num_layers": 4, "hidden_size": 256, "data_path": "/capstor/data/x", "tp": 1},
        nsys=NsysProfile(ranks=[0, 1]),
        extra_args=["--clip-grad", "1.0"],
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    ).prepare(store)
    meg_script = (meg.run_dir / "steps" / "train.sh").read_text()
    assert "--profile-ranks 0 1" in meg_script
    assert "--profile-ranks '0 1'" not in meg_script
    assert "--data-path /capstor/data/x" in meg_script
    assert "${PYTHONPATH:+:$PYTHONPATH}" in meg_script

    # Exec hash differentiates node counts and extra_args.
    meg_2n = megatron.train(
        "meg-lists-2n",
        {"num_layers": 4, "hidden_size": 256, "data_path": "/capstor/data/x", "tp": 1},
        nsys=NsysProfile(ranks=[0, 1]),
        extra_args=["--clip-grad", "1.0"],
        resources=Resources(nodes=2, gpus_per_node=4, env=edf),
    ).prepare(store)
    assert meg_2n.hashes.exec != meg.hashes.exec

    # lm_eval preserves False booleans, escapes quotes, and uses 0 GPUs for endpoint evals.
    ev = lm_eval.evaluate(
        "eval-endpoint",
        tasks=["gsm8k"],
        model="Qwen/Qwen3-0.6B",
        endpoint="http://127.0.0.1:8000/v1/completions",
        model_args={"tokenized_requests": False, "trust_remote_code": False},
    ).prepare(store)
    assert ev.job.resources.gpus_per_node == 0
    ev_script = (ev.run_dir / "steps" / "eval.sh").read_text()
    assert "tokenized_requests=false" in ev_script
    assert "trust_remote_code=false" in ev_script

    # vLLM preserves dp/ep/list args without Megatron mangling.
    srv = vllm.serve(
        "vllm-args",
        model="/capstor/hf/m",
        tp=1,
        ready_timeout=600.0,
        vllm_args={"dp": 2, "ep": 1, "stop": ["END", "STOP"]},
        resources=Resources(nodes=1, gpus_per_node=1, env=edf),
    ).prepare(store)
    srv_script = (srv.run_dir / "steps" / "vllm.sh").read_text()
    assert "--dp 2" in srv_script
    assert "--ep 1" in srv_script
    assert "--stop END STOP" in srv_script
    assert srv.job.steps[0].ready is not None and srv.job.steps[0].ready.timeout == 600.0

    # hfconverter import_hf treats store hash ref as local/offline (not Hub ID).
    imp = hfconverter.import_hf(
        "imp-hash",
        hf_model="a1b2c3d4",
        hfconverter="/opt/hfconverter",
        tp=1,
        pp=1,
        ep=4,
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    ).prepare(store)
    assert "HF_HUB_OFFLINE=1" in (imp.run_dir / "steps" / "import.sh").read_text()


def test_overlay_respects_gitignore_and_symlink_cycles(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    (repo / ".gitignore").write_text("ignored_dir/\n*.bin\n")
    (repo / "keep.py").write_text("x = 1\n")
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir" / "huge.pt").write_text("skip")
    (repo / "weights.bin").write_text("skip")
    os.symlink(str(repo), str(repo / "loop_link"))
    subprocess.run(["git", "-C", str(repo), "add", ".gitignore", "keep.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    mat = SourceOverlay(mount="/opt/repo", checkout=repo).materialize(tmp_path / "sources")
    assert (mat.host_path / "keep.py").is_file()
    assert not (mat.host_path / "ignored_dir").exists()
    assert not (mat.host_path / "weights.bin").exists()
    assert not (mat.host_path / ".git").exists()


def test_watcher_singleton_merges_afterok_and_stops_on_zero_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "store")
    upstream = Run(
        name="train-empty",
        command=["echo", "ok"],
        host=True,
        resources=Resources(env=None),
    ).prepare(store)
    m = json.loads(upstream.manifest_path.read_text())
    m["status"] = "COMPLETED"
    upstream.manifest_path.write_text(json.dumps(m))

    factory = tmp_path / "factory.py"
    factory.write_text(
        "from spellbook import Resources, Run\n"
        "def on_checkpoint(ckpt_ref, step):\n"
        "    a = Run(f'exp-{step}', command=['echo', 'export', ckpt_ref], host=True, resources=Resources(env=None))\n"
        "    b = Run(f'ev-{step}', command=['echo', 'eval', ckpt_ref], host=True, resources=Resources(env=None))\n"
        "    return [a, b]\n"
    )

    # stop_on_done stops cleanly even if COMPLETED upstream saved 0 checkpoints.
    res_stop = watch_check(factory, target=upstream.run_id, store=store, stop_on_done=True)
    assert res_stop["action"] == "stopped"
    assert res_stop["reason"] == "upstream_completed_no_checkpoints"

    # Singleton merges with afterok:<prev_id>,singleton and sets stable job name.
    ckpt_dir = upstream.run_dir / "outputs" / "checkpoints"
    (ckpt_dir / "step_100").mkdir(parents=True)
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("100\n")

    sbatch_cmds: list[list[str]] = []
    counter = iter(["10001", "10002"])

    def fake_sbatch(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd and cmd[0] == "sbatch":
            sbatch_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{next(counter)}\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_sbatch)
    res_sub = watch_check(
        factory, target=upstream.run_id, store=store, singleton=True, dry_run=False
    )
    assert res_sub["action"] == "submitted"
    assert len(sbatch_cmds) == 2
    assert "--dependency=afterok:10001,singleton" in sbatch_cmds[1]


def test_run_vary_preserves_host_and_does_not_inherit_explicit_wandb_id() -> None:
    base = Run(
        name="base",
        bash="echo base\n",
        host=True,
        wandb_project="proj",
        wandb_id="explicit-parent-id",
        resources=Resources(env=None),
    )
    child = base.vary("child", bash="echo child\n")
    assert child.steps is not None and child.steps[0].host is True
    assert child.wandb_id is None

    auto_base = Run(
        name="auto-base",
        bash="echo base\n",
        wandb_project="proj",
        wandb_id="auto",
        resources=Resources(env=None),
    )
    assert auto_base.vary("auto-child").wandb_id == "auto"
