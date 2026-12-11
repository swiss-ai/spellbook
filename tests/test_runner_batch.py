"""Unit tests for host-side sb _batch orchestration, user hooks/fns, services, and CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from spellbook.cli import main as cli_main
from spellbook.runner import (
    FileReady,
    HttpReady,
    Job,
    ManifestTracker,
    Resources,
    Step,
    TcpReady,
    run_batch,
)


def test_run_batch_sequential_host_bash_steps_and_manifest_tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "77701")
    monkeypatch.delenv("SLURM_NODELIST", raising=False)

    order_file = tmp_path / "order.txt"
    job = Job(
        name="seq-host",
        inputs={"model": "/capstor/models/base"},
        steps=[
            Step(
                "prep",
                host=True,
                bash=f"""
                    echo "prep:$SB_INPUT_MODEL" >> {order_file}
                """,
            ),
            Step(
                "eval",
                host=True,
                wait_for=["prep"],
                bash=f"""
                    echo "eval:$SB_RUN_DIR" >> {order_file}
                """,
            ),
        ],
        resources=Resources(env=None),
        hooks=[ManifestTracker()],
    )
    run_dir = tmp_path / "run-seq"
    job.render(run_dir=run_dir)
    rc = run_batch(run_dir / "job.json")

    assert rc == 0
    lines = order_file.read_text().splitlines()
    assert lines[0] == "prep:/capstor/models/base"
    assert lines[1] == f"eval:{run_dir.resolve()}"

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "COMPLETED"
    assert manifest["jobs"][0]["slurm_id"] == "77701"
    assert manifest["jobs"][0]["exit_code"] == 0


def test_run_batch_scrubs_leaked_shell_vars_and_forwards_pass_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEAKED_LOGIN_VAR", "dirty")
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/login-venv")
    monkeypatch.setenv("SLURM_EXPORT_ENV", "NONE")
    monkeypatch.setenv("ALLOWED_SECRET", "kept-secret")
    monkeypatch.delenv("SLURM_NODELIST", raising=False)

    out_json = tmp_path / "env_probe.json"
    job = Job(
        name="scrub-check",
        steps=[
            Step(
                "probe",
                host=True,
                python=f"""
                    import json, os
                    from pathlib import Path
                    Path({str(out_json)!r}).write_text(json.dumps({{
                        "leaked": os.environ.get("LEAKED_LOGIN_VAR"),
                        "venv": os.environ.get("VIRTUAL_ENV"),
                        "slurm_export": os.environ.get("SLURM_EXPORT_ENV"),
                        "allowed": os.environ.get("ALLOWED_SECRET"),
                        "declared": os.environ.get("DECLARED_VAR"),
                    }}))
                """,
            )
        ],
        resources=Resources(env=None, pass_env=["ALLOWED_SECRET"]),
        env={"DECLARED_VAR": "yes"},
    )
    run_dir = tmp_path / "run-scrub"
    job.render(run_dir=run_dir)
    rc = run_batch(run_dir / "job.json")
    assert rc == 0
    seen = json.loads(out_json.read_text())
    assert seen == {
        "leaked": None,
        "venv": None,
        "slurm_export": None,
        "allowed": "kept-secret",
        "declared": "yes",
    }


def test_run_batch_loads_user_defined_hook_and_fn_from_external_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "77702")
    monkeypatch.delenv("SLURM_NODELIST", raising=False)

    user_file = tmp_path / "user_workflow.py"
    events_file = tmp_path / "events.txt"
    user_file.write_text(
        "from pathlib import Path\n"
        "from spellbook.runner import Hook\n\n"
        "class RecordHook(Hook):\n"
        "    def __init__(self, log_file: str):\n"
        "        self.log_file = log_file\n"
        "    def pre_step(self, ctx):\n"
        "        with open(self.log_file, 'a') as f:\n"
        "            f.write('pre\\n')\n"
        "    def post_step(self, exit_code, ctx):\n"
        "        with open(self.log_file, 'a') as f:\n"
        "            f.write(f'post:{exit_code}\\n')\n\n"
        "def custom_body(ctx):\n"
        f"    ctx.sh('echo body >> {events_file}')\n"
        "    out = ctx.run_dir / 'summary.json'\n"
        "    out.write_text('{\"ok\": true}')\n"
        "    ctx.record_artifact('summary', out)\n"
    )

    from spellbook.runner.step import load_symbol

    hook_cls = load_symbol(f"{user_file}:RecordHook")
    custom_fn = load_symbol(f"{user_file}:custom_body")

    job = Job(
        name="user-ext",
        steps=[Step("main", fn=custom_fn)],
        resources=Resources(env=None),
        hooks=[ManifestTracker(), hook_cls(log_file=str(events_file))],
    )
    run_dir = tmp_path / "run-user"
    job.render(run_dir=run_dir)
    rc = run_batch(run_dir / "job.json")

    assert rc == 0
    assert events_file.read_text().splitlines() == ["pre", "body", "post:0"]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "COMPLETED"
    assert manifest["artifacts"]["summary"] == str((run_dir / "summary.json").resolve())


def test_run_batch_service_readiness_and_clean_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    client_saw_ready = tmp_path / "client_ok.txt"
    job = Job(
        name="svc-test",
        steps=[
            Step(
                "server",
                host=True,
                python=f"""
                    import http.server, time
                    time.sleep(0.1)
                    class H(http.server.BaseHTTPRequestHandler):
                        def do_GET(self):
                            self.send_response(200)
                            self.end_headers()
                            self.wfile.write(b"ok")
                        def log_message(self, *args):
                            pass
                    http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
                """,
                ready=HttpReady(f"http://127.0.0.1:{port}/health", timeout=10.0, interval=0.05),
            ),
            Step(
                "client",
                host=True,
                wait_for=["server"],
                python=f"""
                    import urllib.request
                    from pathlib import Path
                    body = urllib.request.urlopen("http://127.0.0.1:{port}/health").read().decode()
                    assert body == "ok"
                    Path({str(client_saw_ready)!r}).write_text("done")
                """,
            ),
        ],
        resources=Resources(env=None),
    )
    run_dir = tmp_path / "run-svc"
    job.render(run_dir=run_dir)
    rc = run_batch(run_dir / "job.json")

    assert rc == 0
    assert client_saw_ready.read_text() == "done"


def test_run_batch_critical_service_crash_aborts_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SLURM_NODELIST", raising=False)

    job = Job(
        name="svc-crash",
        steps=[
            Step(
                "server",
                host=True,
                python="import sys; sys.exit(42)",
                ready=HttpReady("http://127.0.0.1:1/health", timeout=10.0, interval=0.05),
                critical=True,
            ),
            Step(
                "client",
                host=True,
                wait_for=["server"],
                command=[sys.executable, "-c", "print('should not run')"],
            ),
        ],
        resources=Resources(env=None),
    )
    run_dir = tmp_path / "run-crash"
    job.render(run_dir=run_dir)
    rc = run_batch(run_dir / "job.json")
    assert rc == 42


def test_cli_run_srun_and_alloc_dry_run_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/test.sqsh"\n')
    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))

    rc = cli_main(
        [
            "run",
            "--gpus",
            "4",
            "--env",
            str(edf),
            "--jit-cache",
            "tmp",
            "--dry-run",
            "--json",
            "--",
            "pytest",
            "-q",
        ]
    )
    assert rc == 0
    out: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["command"][0] == "srun"
    assert "--mpi=pmix" in out["command"]
    assert "--network=disable_rdzv_get" in out["command"]
    assert out["command"][-2:] == ["pytest", "-q"]

    # sb srun inside a host bash script picks up $SB_EDF and $SLURM_NNODES
    monkeypatch.setenv("SB_EDF", str(edf))
    monkeypatch.setenv("SLURM_NNODES", "2")
    rc2 = cli_main(["srun", "--dry-run", "--json", "--", "python", "eval.py"])
    assert rc2 == 0
    out2: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert "--nodes=2" in out2["command"]
    assert f"--environment={edf}" in out2["command"]

    # sb alloc start / stop dry-run (non-mutating)
    rc3 = cli_main(["alloc", "start", "--nodes", "1", "--time", "04:00:00", "--dry-run", "--json"])
    assert rc3 == 0
    out3: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert out3["command"][0] == "sbatch"
    assert "--export=NONE" in out3["command"]
    assert "sleep infinity" in out3["command"]
    assert not (tmp_path / "scratch" / "tmp" / "sb-allocs").exists()

    rc4 = cli_main(["alloc", "stop", "123456", "--dry-run", "--json"])
    assert rc4 == 0
    out4: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert out4["command"] == ["scancel", "123456"]


def test_alloc_lifecycle_start_list_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from spellbook.runner import alloc_list, alloc_start, alloc_stop

    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "sbatch":
            return subprocess.CompletedProcess(cmd, 0, stdout="987654;alps\n", stderr="")
        if cmd[0] == "squeue" and "%T" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="RUNNING\n", stderr="")
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="987654 RUNNING nid001234 4:59:00\n", stderr=""
            )
        if cmd[0] == "scancel":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    rec = alloc_start(resources=Resources(nodes=1, time="05:00:00"), name="dev-box")
    assert rec["job_id"] == "987654"
    assert rec["state"] == "RUNNING"

    rows = alloc_list()
    assert len(rows) == 1
    assert rows[0]["job_id"] == "987654"
    assert rows[0]["nodelist"] == "nid001234"
    assert rows[0]["time_left"] == "4:59:00"

    stopped = alloc_stop("987654")
    assert stopped["stopped"] is True
    assert alloc_list() == []


def test_file_ready_and_tcp_ready_probes_and_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    from spellbook.runner.step import ready_from_dict

    for check in (
        FileReady("{run_dir}/ready.txt", timeout=30.0, interval=0.1),
        TcpReady(port=9090, host="127.0.0.1", timeout=30.0, interval=0.1),
    ):
        assert ready_from_dict(check.to_dict()) == check

    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    done_marker = tmp_path / "both_ok.txt"
    job = Job(
        name="file-tcp-ready",
        steps=[
            Step(
                "file-svc",
                host=True,
                python=(
                    "import os, time\n"
                    "from pathlib import Path\n"
                    "time.sleep(0.05)\n"
                    "(Path(os.environ['SB_RUN_DIR']) / 'ready.txt').write_text('ok')\n"
                    "time.sleep(30)\n"
                ),
                ready=FileReady("{run_dir}/ready.txt", timeout=10.0, interval=0.05),
            ),
            Step(
                "tcp-svc",
                host=True,
                python=(
                    "import socket, time\n"
                    "s = socket.socket()\n"
                    "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
                    f"s.bind(('127.0.0.1', {port}))\n"
                    "s.listen(4)\n"
                    "time.sleep(30)\n"
                ),
                ready=TcpReady(port=port, host="127.0.0.1", timeout=10.0, interval=0.05),
            ),
            Step(
                "client",
                host=True,
                wait_for=["file-svc", "tcp-svc"],
                python=f"from pathlib import Path; Path({str(done_marker)!r}).write_text('ok')",
            ),
        ],
        resources=Resources(env=None),
    )
    run_dir = tmp_path / "run-file-tcp"
    job.render(run_dir=run_dir)
    assert run_batch(run_dir / "job.json") == 0
    assert done_marker.read_text() == "ok"
