"""Unit tests for the Layer 2 self-scheduling Slurm checkpoint watcher (sb watch)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spellbook import Resources, Run, Store
from spellbook.cli import main as cli_main
from spellbook.store.watcher import (
    detect_latest_step,
    watch_check,
    watch_list,
    watch_start,
    watch_stop,
)


def test_detect_latest_step_marker_and_dir_fallback(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    assert detect_latest_step(ckpt_dir) is None

    (ckpt_dir / "iter_0000100").mkdir()
    (ckpt_dir / "iter_0000250").mkdir()
    assert detect_latest_step(ckpt_dir) == 250

    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("500\n")
    assert detect_latest_step(ckpt_dir) == 500


def test_watch_start_check_stop_and_reschedule_script(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "env.toml"
    edf.write_text('image = "/capstor/test.sqsh"\n')

    # Prepare an upstream training Run in the store and fake a checkpoint at step 100.
    train_run = Run(
        name="tiny-train",
        kind="megatron.train",
        spec={"layers": 6},
        command=["python3", "train.py"],
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    )
    prep = train_run.prepare(store)
    ckpt_dir = prep.run_dir / "outputs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "iter_0000100").mkdir()
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("100\n")

    factory = tmp_path / "eval_factory.py"
    factory.write_text(
        "from spellbook import Resources, Run\n"
        f"EDF = {str(edf)!r}\n"
        "def on_checkpoint(ckpt_ref: str, step: int):\n"
        "    export = Run(\n"
        "        name=f'export-{step}',\n"
        "        kind='hfconverter.export_hf',\n"
        "        spec={'step': step},\n"
        "        inputs={'checkpoint': ckpt_ref},\n"
        "        command=['python3', 'export.py'],\n"
        "        resources=Resources(nodes=1, gpus_per_node=1, env=EDF),\n"
        "    )\n"
        "    ev = Run(\n"
        "        name=f'eval-{step}',\n"
        "        kind='lm_eval',\n"
        "        spec={'step': step},\n"
        "        inputs={'model': export},\n"
        "        command=['python3', 'eval.py'],\n"
        "        resources=Resources(nodes=1, gpus_per_node=1, env=EDF),\n"
        "    )\n"
        "    return [export, ev]\n"
    )

    # 1. Start dry-run renders self-scheduling watcher.sh with EXIT trap and --export=NONE.
    started = watch_start(
        factory,
        target=prep.run_id,
        store=store,
        interval_minutes=30,
        singleton=True,
        stop_on_done=True,
        pass_env=["HF_TOKEN"],
        dry_run=True,
    )
    assert started["dry_run"] is True
    script_text = Path(started["script_path"]).read_text()
    assert "#SBATCH --export=NONE" in script_text
    assert "unset SLURM_EXPORT_ENV" in script_text
    assert "sbatch --begin=now+30minute --export=NONE" in script_text
    assert "trap reschedule EXIT" in script_text
    assert "--singleton" in script_text
    assert "--stop-on-done" in script_text

    # 2. One-shot dry-run check resolves <run_id>@100 and prepares both chained runs.
    checked = watch_check(
        factory,
        target=prep.run_id,
        store=store,
        watcher_id=started["watcher_id"],
        singleton=True,
        dry_run=True,
    )
    assert checked["action"] == "dry_run"
    assert checked["step"] == 100
    assert checked["ckpt_ref"] == f"{prep.run_id}@100"
    assert len(checked["runs"]) == 2
    assert checked["runs"][0]["input_refs"]["checkpoint"] == f"{prep.run_id}@100"
    assert checked["runs"][1]["input_refs"]["model"] == checked["runs"][0]["id"]
    # Final run received stable singleton job name and CLI --dependency=singleton.
    ev_launch = Path(checked["runs"][1]["launch_script"]).read_text()
    assert f"#SBATCH --job-name=sb_watch_eval_{started['watcher_id']}" in ev_launch
    assert "--dependency=singleton" in checked["runs"][1]["sbatch_command"]

    # 3. Stop creates stop marker and watch_list reports it.
    stopped = watch_stop(started["watcher_id"], store=store)
    assert stopped["stopped"] is True
    listed = watch_list(store)
    assert len(listed) == 1
    assert listed[0]["watcher_id"] == started["watcher_id"]
    assert listed[0]["stop_requested"] is True


def test_cli_watch_subcommands_dry_run_json(tmp_path: Path, capsys: Any) -> None:
    store_root = tmp_path / "store"
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    factory = tmp_path / "fac.py"
    factory.write_text(
        "from spellbook import Resources, Run\n"
        "def on_checkpoint(ckpt_ref, step):\n"
        "    return Run(name=f'ev-{step}', command=['echo', ckpt_ref], resources=Resources(env=None))\n"
    )

    rc = cli_main(
        [
            "watch",
            "start",
            str(factory),
            "--target",
            str(ckpt_dir),
            "--interval",
            "15",
            "--store",
            str(store_root),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["interval_minutes"] == 15

    rc2 = cli_main(["watch", "ls", "--store", str(store_root), "--json"])
    assert rc2 == 0
    items = json.loads(capsys.readouterr().out)
    assert len(items) == 1
