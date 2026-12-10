"""Unit tests for Layer 1 EDF merge, Step materialization, shims, and flat launch.sh."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from spellbook.runner import (
    AutoRequeue,
    Debugpy,
    Job,
    ManifestTracker,
    NsysProfile,
    RayShim,
    Resources,
    Step,
    TorchDistShim,
    build_cache_env,
    prepare_edf,
)


def test_prepare_edf_preserves_base_annotations_and_merges_mounts(tmp_path: Path) -> None:
    base_edf = tmp_path / "base.toml"
    base_edf.write_text(
        'image = "/capstor/img/megachonk.sqsh"\n'
        'mounts = ["/capstor/", "/iopsstor/"]\n'
        'workdir = "${PWD}"\n'
        "writable = true\n\n"
        "[env]\n"
        'PMIX_MCA_psec = "native"\n'
        'CUSTOM_KEEP = "yes"\n\n'
        "[annotations]\n"
        'com.hooks.cxi.enabled = "false"\n'
        'com.hooks.netstack.source = "artifact"\n'
    )

    out_edf = tmp_path / "merged.toml"
    result = prepare_edf(
        base_edf,
        output_path=out_edf,
        extra_mounts=["/iopsstor/dev/core:/opt/megatron-lm:ro", "/capstor/"],
        jit_cache="tmp",
    )
    assert result == out_edf

    parsed = tomllib.loads(out_edf.read_text())
    assert parsed["image"] == "/capstor/img/megachonk.sqsh"
    assert parsed["mounts"] == [
        "/capstor/",
        "/iopsstor/",
        "/iopsstor/dev/core:/opt/megatron-lm:ro",
    ]
    # Base annotations must never be clobbered.
    raw_out = out_edf.read_text()
    assert 'com.hooks.cxi.enabled = "false"' in raw_out
    assert 'com.hooks.netstack.source = "artifact"' in raw_out
    assert parsed["annotations"]["com"]["hooks"]["cxi"]["enabled"] == "false"
    assert parsed["annotations"]["com"]["hooks"]["netstack"]["source"] == "artifact"
    # Base env preserved; cache env merged without touching $HOME.
    assert parsed["env"]["CUSTOM_KEEP"] == "yes"
    assert parsed["env"]["TRITON_CACHE_DIR"] == "/tmp/sb-jit-${SLURM_JOB_ID}/triton"
    assert ":-" not in parsed["env"]["TRITON_CACHE_DIR"]


def test_prepare_edf_returns_base_unchanged_when_no_edits(tmp_path: Path) -> None:
    base_edf = tmp_path / "base.toml"
    base_edf.write_text('image = "/capstor/img/test.sqsh"\n')
    result = prepare_edf(base_edf, inject_cache_env=False)
    assert result == base_edf.resolve()


def test_prepare_edf_from_raw_image_uri(tmp_path: Path) -> None:
    out_edf = tmp_path / "raw.toml"
    prepare_edf(
        "jfrog.svc.cscs.ch/docker-group-csstaff/alps-images/pytorch-cuda:26.07",
        output_path=out_edf,
        extra_mounts=["/capstor/ckpt:/ckpt:ro"],
        jit_cache="ritom",
    )
    parsed = tomllib.loads(out_edf.read_text())
    assert parsed["image"].startswith("jfrog.svc.cscs.ch/")
    assert "/capstor/ckpt:/ckpt:ro" in parsed["mounts"]
    assert parsed["writable"] is True
    assert parsed["env"]["PMIX_MCA_psec"] == "native"
    assert str(Path.home()) not in parsed["env"]["XDG_CACHE_HOME"]


def test_build_cache_env_jit_modes() -> None:
    ritom_env = build_cache_env("ritom", cache_root="/ritom/scratch/cscs/alice/cache")
    assert ritom_env["XDG_CACHE_HOME"] == "/ritom/scratch/cscs/alice/cache"
    assert ritom_env["TRITON_CACHE_DIR"] == "/ritom/scratch/cscs/alice/cache/triton"

    tmp_env = build_cache_env("tmp", cache_root="/ritom/scratch/cscs/alice/cache", job_tag="42")
    assert tmp_env["HF_HOME"] == "/ritom/scratch/cscs/alice/cache/huggingface"
    assert tmp_env["TRITON_CACHE_DIR"] == "/tmp/sb-jit-42/triton"
    assert tmp_env["FLASHINFER_WORKSPACE_BASE"] == "/tmp/sb-jit-42/flashinfer"


def test_step_validation_and_dag_checks() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Step("bad")
    with pytest.raises(ValueError, match="exactly one"):
        Step("bad", command=["echo", "hi"], bash="echo hi")
    with pytest.raises(ValueError, match="cannot set rank_shim"):
        Step("bad", bash="echo hi", host=True, rank_shim=TorchDistShim())
    with pytest.raises(ValueError, match="unknown step"):
        Job("j", steps=[Step("a", command=["true"], wait_for=["missing"])])
    with pytest.raises(ValueError, match="cycle"):
        Job(
            "j",
            steps=[
                Step("a", command=["true"], wait_for=["b"]),
                Step("b", command=["true"], wait_for=["a"]),
            ],
        )


def test_flat_launch_sh_for_simple_container_and_host_bash_jobs(tmp_path: Path) -> None:
    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/test.sqsh"\n')

    # 1) Single container step + 0 hooks -> flat exec srun (no sb _batch)
    job = Job(
        name="simple-train",
        steps=[Step("train", command=["python", "pretrain.py", "--lr", "3e-4"])],
        resources=Resources(nodes=2, gpus_per_node=4, env=edf),
    )
    assert not job.needs_batch_runner()
    launch = job.render(run_dir=tmp_path / "run1")
    text = launch.read_text()
    assert "exec srun " in text
    assert "_batch" not in text
    assert "--mpi=pmix" in text
    assert "--network=disable_rdzv_get" in text
    assert "--ntasks=8" in text
    assert "python pretrain.py --lr 3e-4" in text

    # 2) Single host inline bash step + 0 hooks -> flat exec bash steps/main.sh
    bash_job = Job(
        name="custom-host",
        inputs={"model": "/capstor/ckpts/a3f19c"},
        steps=[
            Step(
                "main",
                host=True,
                bash="""
                    echo "Using $SB_INPUT_MODEL"
                    echo 'single quotes preserved'
                """,
            )
        ],
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    )
    assert not bash_job.needs_batch_runner()
    bash_launch = bash_job.render(run_dir=tmp_path / "run2")
    bash_text = bash_launch.read_text()
    assert "_batch" not in bash_text
    assert "export SB_INPUT_MODEL=/capstor/ckpts/a3f19c" in bash_text
    assert "exec bash " in bash_text
    step_script = (tmp_path / "run2" / "steps" / "main.sh").read_text()
    assert "echo 'single quotes preserved'" in step_script


def test_hooked_job_uses_batch_runner_and_emits_hook_sbatch_flags(tmp_path: Path) -> None:
    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/test.sqsh"\n')

    job = Job(
        name="prod-train",
        steps=[Step("train", command=["python", "train.py"])],
        resources=Resources(nodes=4, gpus_per_node=4, env=edf),
        hooks=[ManifestTracker(), AutoRequeue(lead_sec=180)],
    )
    assert job.needs_batch_runner()
    launch = job.render(run_dir=tmp_path / "prod")
    text = launch.read_text()
    assert "#SBATCH --signal=B:USR1@180" in text
    assert "#SBATCH --requeue" in text
    assert "-m spellbook.cli _batch" in text

    job_json = json.loads((tmp_path / "prod" / "job.json").read_text())
    requeue_entry = next(h for h in job_json["hooks"] if h["symbol"].endswith("AutoRequeue"))
    assert requeue_entry["params"]["lead_sec"] == 180


def test_torch_dist_shim_executes_and_sets_rank_env(tmp_path: Path) -> None:
    shim_path = TorchDistShim(numa_bind=False, tmp_cache=True, master_port=29600).write(
        tmp_path / "rank_shim.py"
    )
    env = dict(os.environ)
    env.update(
        {
            "SLURM_PROCID": "3",
            "SLURM_LOCALID": "1",
            "SLURM_NTASKS": "8",
            "SLURM_NODEID": "0",
            "SLURM_JOB_ID": "99999",
        }
    )
    for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NODE_RANK", "MASTER_PORT"):
        env.pop(k, None)

    probe = (
        "import json, os; print(json.dumps({"
        "'RANK': os.environ['RANK'], "
        "'LOCAL_RANK': os.environ['LOCAL_RANK'], "
        "'WORLD_SIZE': os.environ['WORLD_SIZE'], "
        "'MASTER_PORT': os.environ['MASTER_PORT'], "
        "'TRITON_CACHE_DIR': os.environ['TRITON_CACHE_DIR']"
        "}))"
    )
    res = subprocess.run(
        [sys.executable, str(shim_path), "--", sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout.strip())
    assert out["RANK"] == "3"
    assert out["LOCAL_RANK"] == "1"
    assert out["WORLD_SIZE"] == "8"
    assert out["MASTER_PORT"] == "29600"
    assert out["TRITON_CACHE_DIR"] == "/tmp/sb-cache-99999-r1/triton"


def test_torch_dist_shim_nsys_and_debugpy_rank_filtering(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nsys_log = tmp_path / "nsys_argv.json"
    fake_nsys = fake_bin / "nsys"
    fake_nsys.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"with open({str(nsys_log)!r}, 'w') as fh:\n"
        "    json.dump({'argv': sys.argv[1:], 'nvtx': os.environ.get('NVTE_NVTX_ENABLED'), 'tmpdir': os.environ.get('NSYS_TMPDIR'), 'debugpy': os.environ.get('SB_DEBUGPY_ARGS')}, fh)\n"
    )
    fake_nsys.chmod(0o755)

    shim = TorchDistShim(
        nsys=NsysProfile(ranks=[1], nic_metrics=True, python_sampling=True),
        debugpy=Debugpy(port=5700, ranks=[1], wait_for_client=True),
    )
    # Round-trip serialization check
    from spellbook.runner.shims import shim_from_dict

    assert shim_from_dict(shim.to_dict()) == shim
    shim_path = shim.write(tmp_path / "rank_shim.py")

    # Rank 1 is selected for both nsys and debugpy.
    env_r1 = dict(os.environ)
    env_r1.update(
        {
            "PATH": f"{fake_bin}:{env_r1.get('PATH', '')}",
            "SB_RUN_DIR": str(tmp_path / "run"),
            "SLURM_PROCID": "1",
            "SLURM_LOCALID": "1",
            "SLURM_NTASKS": "4",
            "SLURM_JOB_ID": "555",
        }
    )
    subprocess.run(
        [sys.executable, str(shim_path), "--", "python3", "train.py", "--lr", "1e-4"],
        env=env_r1,
        check=True,
    )
    recorded = json.loads(nsys_log.read_text())
    assert recorded["nvtx"] == "1"
    assert recorded["tmpdir"] == "/tmp/sb-nsys-555-r1"
    assert recorded["debugpy"] == "-m debugpy --listen 0.0.0.0:5701 --wait-for-client"
    assert "--nic-metrics=true" in recorded["argv"]
    assert "--python-sampling=true" in recorded["argv"]
    assert "--capture-range=cudaProfilerApi" in recorded["argv"]
    assert recorded["argv"][-9:] == [
        "python3",
        "-m",
        "debugpy",
        "--listen",
        "0.0.0.0:5701",
        "--wait-for-client",
        "train.py",
        "--lr",
        "1e-4",
    ]

    # Rank 0 is NOT selected: skips nsys and debugpy, executes target directly.
    nsys_log.unlink()
    env_r0 = dict(env_r1)
    env_r0["SLURM_PROCID"] = "0"
    env_r0["SLURM_LOCALID"] = "0"
    res_r0 = subprocess.run(
        [
            sys.executable,
            str(shim_path),
            "--",
            sys.executable,
            "-c",
            "import os; print(os.environ.get('SB_DEBUGPY_ARGS', 'NONE'))",
        ],
        env=env_r0,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_r0.stdout.strip() == "NONE"
    assert not nsys_log.exists()


def test_ray_shim_defaults_to_one_rank_per_node_and_strips_slurm_env(tmp_path: Path) -> None:
    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/nemo-rl.sqsh"\n')

    job = Job(
        name="nemorl-grpo",
        steps=[
            Step("train", command=["python", "run_grpo.py"], rank_shim=RayShim(gpus_per_node=4))
        ],
        resources=Resources(nodes=4, gpus_per_node=4, env=edf),
    )
    launch = job.render(run_dir=tmp_path / "run-ray")
    text = launch.read_text()
    # Ray runs one Slurm task per node across all nodes in a single srun step.
    assert "--ntasks=4" in text
    assert "--ntasks-per-node=1" in text
    assert "--cpus-per-task=288" in text
    assert "--kill-on-bad-exit=1" in text

    # Execute the generated RayShim head path with fake ray + hostname binaries.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    ray_log = tmp_path / "ray_calls.log"
    fake_ray = fake_bin / "ray"
    fake_ray.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$@" >> {ray_log}\n'
        'if [[ "$1" == "status" ]]; then\n'
        '  printf "Active:\\n 1 node_aaa\\n\\nResources\\n 0.0/4.0 GPU\\n"\n'
        "fi\n"
        "exit 0\n"
    )
    fake_ray.chmod(0o755)
    fake_hostname = fake_bin / "hostname"
    fake_hostname.write_text("#!/usr/bin/env bash\necho 10.0.0.1\n")
    fake_hostname.chmod(0o755)

    shim_path = RayShim(
        port=6389,
        gpus_per_node=4,
        numa_membind=None,
        gpu_affinity_map=False,
        ready_timeout=10,
    ).write(tmp_path / "ray_shim.py")

    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["SB_RUN_DIR"] = str(tmp_path / "ray-run")
    env["SLURM_PROCID"] = "0"
    env["SLURM_NNODES"] = "1"
    env["SLURM_JOB_ID"] = "88888"
    env["PMIX_RANK"] = "0"

    driver_probe = (
        "import json, os; print(json.dumps({"
        "'RAY_ADDRESS': os.environ['RAY_ADDRESS'], "
        "'HAS_SLURM': any(k.startswith('SLURM_') for k in os.environ), "
        "'HAS_PMIX': any(k.startswith('PMIX') for k in os.environ), "
        "'NOSET_CVD': os.environ.get('RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES')"
        "}))"
    )
    res = subprocess.run(
        [sys.executable, str(shim_path), "--", sys.executable, "-c", driver_probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout.strip())
    assert out["RAY_ADDRESS"] == "10.0.0.1:6389"
    assert out["HAS_SLURM"] is False
    assert out["HAS_PMIX"] is False
    assert out["NOSET_CVD"] is None
    assert (tmp_path / "ray-run" / "ray-88888" / "driver-exit.txt").read_text().strip() == "0"
    assert "start --node-ip-address=10.0.0.1" in ray_log.read_text()


def test_clean_env_isolation_blocks_leaks_and_keeps_secrets_off_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spellbook.runner import build_clean_host_env, build_sbatch_export_arg

    monkeypatch.setenv("LEAKED_SHELL_VAR", "should-not-leak")
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/dirty-venv")
    monkeypatch.setenv("SLURM_EXPORT_ENV", "NONE")
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token")

    cleaned = build_clean_host_env(pass_env=["HF_TOKEN"], extra={"DECLARED": "1"})
    assert "LEAKED_SHELL_VAR" not in cleaned
    assert "VIRTUAL_ENV" not in cleaned
    assert "SLURM_EXPORT_ENV" not in cleaned
    assert cleaned["SLURM_JOB_ID"] == "4242"
    assert cleaned["HF_TOKEN"] == "hf_super_secret_token"
    assert cleaned["DECLARED"] == "1"
    assert cleaned["PATH"] == "/usr/local/bin:/usr/bin:/bin"

    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/test.sqsh"\n')
    job = Job(
        name="clean-env-job",
        steps=[Step("train", command=["python3", "train.py"])],
        resources=Resources(nodes=1, gpus_per_node=4, env=edf, pass_env=["HF_TOKEN"]),
    )
    res = job.submit(run_dir=tmp_path / "run-clean", dry_run=True)
    launch_text = Path(res["launch_script"]).read_text()
    job_json_text = (tmp_path / "run-clean" / "job.json").read_text()

    assert "#SBATCH --export=NONE" in launch_text
    assert "unset SLURM_EXPORT_ENV" in launch_text
    assert "--export=ALL" in launch_text
    # Secret value must never be written to launch.sh or job.json!
    assert "hf_super_secret_token" not in launch_text
    assert "hf_super_secret_token" not in job_json_text
    # sbatch CLI passes --export=NONE,...,HF_TOKEN
    export_flags = [a for a in res["sbatch_command"] if a.startswith("--export=")]
    assert len(export_flags) == 1
    assert export_flags[0].startswith("--export=NONE,")
    assert "HF_TOKEN" in export_flags[0]
    assert "LEAKED_SHELL_VAR" not in export_flags[0]

    # inherit_env=True disables --export=NONE isolation
    assert build_sbatch_export_arg(Resources(inherit_env=True)) is None

    # Custom env_allowlist replaces DEFAULT_HOST_ENV_ALLOWLIST (including shrinking or emptying it).
    monkeypatch.setenv("SCRATCH", "/ritom/scratch/cscs/alice")
    monkeypatch.setenv("TERM", "xterm-256color")
    strict_res = Resources(env_allowlist=["HOME", "USER"], pass_env=["HF_TOKEN"])
    assert Resources.from_dict(strict_res.to_dict()).env_allowlist == ["HOME", "USER"]
    strict_env = build_clean_host_env(
        allowlist=strict_res.env_allowlist, pass_env=strict_res.pass_env
    )
    assert "TERM" not in strict_env
    assert "SCRATCH" not in strict_env
    assert "PWD" not in strict_env
    assert strict_env["HF_TOKEN"] == "hf_super_secret_token"
    strict_export = build_sbatch_export_arg(strict_res)
    assert strict_export is not None
    assert "TERM" not in strict_export
    assert "SCRATCH" not in strict_export
    assert "HF_TOKEN" in strict_export
    assert build_sbatch_export_arg(Resources(env_allowlist=[])) == "NONE"
