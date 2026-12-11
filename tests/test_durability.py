"""Unit tests for durable versioned IR, stable hook kinds, source snapshots, and sb rerun."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from spellbook import (
    JOB_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    WATCHER_SCHEMA_VERSION,
    AutoRequeue,
    Hook,
    Job,
    ManifestTracker,
    Resources,
    Run,
    SchemaVersionError,
    Step,
    Store,
    Vetnode,
    check_schema_version,
    rerun_run,
)
from spellbook.cli import main as cli_main
from spellbook.runner.batch import run_batch
from spellbook.store.watcher import watch_list, watch_start


class _CustomUserHook(Hook):
    def __init__(self, tag: str = "x") -> None:
        self.tag = tag


def test_builtin_hooks_serialize_by_stable_kind_and_accept_legacy_symbols() -> None:
    for hook, expected_kind in (
        (ManifestTracker(), "manifest_tracker"),
        (AutoRequeue(lead_sec=90, grace_sec=45), "auto_requeue"),
        (Vetnode(command=["true"], fail_open=True), "vetnode"),
    ):
        encoded = hook.to_dict()
        assert encoded["kind"] == expected_kind
        assert "symbol" not in encoded
        restored = Hook.from_dict(encoded)
        assert type(restored) is type(hook)

    # Legacy symbol payloads still deserialize into built-in hooks.
    legacy = Hook.from_dict(
        {
            "symbol": "spellbook.runner.hooks:AutoRequeue",
            "params": {"lead_sec": 60, "grace_sec": 30, "signal_name": "USR1"},
        }
    )
    assert isinstance(legacy, AutoRequeue)
    assert legacy.lead_sec == 60

    # Custom user hooks still serialize by importable symbol.
    custom_encoded = _CustomUserHook(tag="demo").to_dict()
    assert "symbol" in custom_encoded and "kind" not in custom_encoded


def test_schema_version_check_and_forward_version_guard() -> None:
    m_v0 = {"id": "abc12345", "name": "old-run", "custom_future_note": "keep-me"}
    m_v1 = check_schema_version(m_v0, kind="manifest.json", current_version=MANIFEST_SCHEMA_VERSION)
    assert m_v1["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert m_v1["custom_future_note"] == "keep-me"

    j_v0 = {
        "name": "legacy-job",
        "steps": [{"name": "main", "command": ["echo", "ok"], "host": True}],
        "hooks": [
            {
                "symbol": "spellbook.runner.hooks:ManifestTracker",
                "params": {"manifest_name": "manifest.json"},
            },
            {
                "symbol": "spellbook.runner.hooks:Vetnode",
                "params": {"command": ["true"]},
            },
        ],
    }
    restored_job = Job.from_dict(j_v0)
    assert isinstance(restored_job.hooks[0], ManifestTracker)
    assert isinstance(restored_job.hooks[1], Vetnode)

    w_v1 = check_schema_version(
        {"watcher_id": "w1"}, kind="watcher state.json", current_version=WATCHER_SCHEMA_VERSION
    )
    assert w_v1["schema_version"] == WATCHER_SCHEMA_VERSION

    # Forward schema versions fail with a clear upgrade error.
    with pytest.raises(SchemaVersionError, match="newer than this Spellbook install"):
        check_schema_version(
            {"schema_version": 99}, kind="manifest.json", current_version=MANIFEST_SCHEMA_VERSION
        )
    with pytest.raises(SchemaVersionError, match="newer than this Spellbook install"):
        Job.from_dict({"schema_version": 99, "name": "future", "steps": []})


def test_persisted_ir_stamps_version_and_preserves_unknown_fields(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    run = Run(
        name="durable-run",
        steps=[Step(name="main", bash="echo hello\n", host=True)],
        resources=Resources(env=None),
        hooks=[AutoRequeue(lead_sec=90)],
    )
    prep = run.prepare(store)

    manifest = json.loads(prep.manifest_path.read_text())
    job_data = json.loads((prep.run_dir / "job.json").read_text())
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["spellbook_version"]
    assert job_data["schema_version"] == JOB_SCHEMA_VERSION
    assert job_data["spellbook_version"]
    assert [h["kind"] for h in job_data["hooks"]] == ["manifest_tracker", "auto_requeue"]

    # Unknown keys added externally or by newer versions survive ManifestTracker & re-prepare.
    manifest["future_extension_field"] = {"kept": True}
    prep.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    rc = run_batch(prep.run_dir / "job.json")
    assert rc == 0
    after_batch = json.loads(prep.manifest_path.read_text())
    assert after_batch["status"] == "COMPLETED"
    assert after_batch["future_extension_field"] == {"kept": True}

    re_prep = run.prepare(store)
    assert re_prep.manifest["future_extension_field"] == {"kept": True}
    assert len(re_prep.manifest["jobs"]) == 1


def test_watcher_state_is_versioned(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    factory = tmp_path / "watch_factory.py"
    factory.write_text(
        "from spellbook import Resources, Run\n"
        "def on_checkpoint(ref, step):\n"
        "    return Run(name=f'e-{step}', command=['echo', ref], host=True, resources=Resources(env=None))\n"
    )
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    res = watch_start(factory, target=str(ckpt_dir), store=store, dry_run=True)
    state_path = Path(res["script_path"]).parent / "state.json"
    state = json.loads(state_path.read_text())
    assert state["schema_version"] == WATCHER_SCHEMA_VERSION
    assert state["spellbook_version"]
    listed = watch_list(store)
    assert len(listed) == 1
    assert listed[0]["schema_version"] == WATCHER_SCHEMA_VERSION


def test_submit_snapshots_source_and_sb_rerun_replays_without_original_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "custom.toml"
    edf.write_text('image = "/capstor/test.sqsh"\n')

    exp_file = tmp_path / "my_experiment.py"
    exp_file.write_text(
        "from spellbook import Resources, Run, Step\n"
        f"run = Run(\n"
        f"    name='replay-demo',\n"
        f"    steps=[Step(name='train', bash='echo running\\n')],\n"
        f"    resources=Resources(nodes=1, gpus_per_node=4, account='acct-old', partition='part-old', time='01:00:00', env={str(edf)!r}),\n"
        f")\n"
    )

    rc = cli_main(["submit", str(exp_file), "--store", str(store.root), "--dry-run", "--json"])
    assert rc == 0
    submit_out = json.loads(capsys.readouterr().out)
    run_id = submit_out[0]["id"]
    run_dir = Path(submit_out[0]["run_dir"])

    # Source file snapshot exists inside $SB_RUN_DIR/source/ and is recorded in manifest.json.
    manifest = store.find_manifest(run_id)
    assert "source" in manifest
    snap = Path(manifest["source"]["snapshot_path"])
    assert snap.is_file()
    assert snap.parent == run_dir / "source"
    assert snap.read_text() == exp_file.read_text()

    # Delete BOTH the original Python file and the original external EDF .toml!
    exp_file.unlink()
    edf.unlink()
    frozen_edf_before = (run_dir / "environment.toml").read_text()
    launch_before = (run_dir / "launch.sh").read_text()
    job_before = (run_dir / "job.json").read_text()

    # Replay via CLI dry-run with operational overrides does NOT mutate historical IR files.
    rc = cli_main(
        [
            "rerun",
            run_id,
            "--store",
            str(store.root),
            "--account",
            "acct-new",
            "--partition",
            "part-new",
            "--time",
            "02:30:00",
            "--pass-env",
            "HF_TOKEN",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    rerun_out = json.loads(capsys.readouterr().out)
    assert rerun_out["id"] == run_id
    assert rerun_out["replayed"] is True
    assert rerun_out["source_schema_version"] == JOB_SCHEMA_VERSION
    assert "--account=acct-new" in rerun_out["sbatch_directives"]
    assert "--partition=part-new" in rerun_out["sbatch_directives"]
    assert "--time=02:30:00" in rerun_out["sbatch_directives"]

    # Historical files stayed completely untouched on dry-run.
    assert (run_dir / "environment.toml").read_text() == frozen_edf_before
    assert (run_dir / "launch.sh").read_text() == launch_before
    assert (run_dir / "job.json").read_text() == job_before

    # Mock sbatch to verify real replay applies overrides and records replayed=True.
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="777888\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    live = rerun_run(store, run_id, partition="part-live", dry_run=False)
    assert live["job_id"] == "777888"
    assert "#SBATCH --partition=part-live" in (run_dir / "launch.sh").read_text()
    assert (run_dir / "environment.toml").read_text() == frozen_edf_before
    updated = store.find_manifest(run_id)
    assert updated["status"] == "SUBMITTED"
    assert updated["jobs"][-1]["slurm_id"] == "777888"
    assert updated["jobs"][-1]["replayed"] is True
