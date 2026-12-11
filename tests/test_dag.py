"""Unit tests for true DAG lineage builder, Mermaid exporter, HTML viewer, and sb dag CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spellbook import Resources, Run, Store, build_dag, format_html, format_mermaid
from spellbook.cli import main as cli_main


def _make_sample_dag(store: Store) -> dict[str, str]:
    res = Resources(env=None)
    base_a = Run(
        name="pretrain-a",
        kind="megatron.train",
        spec={"lr": 3e-4, "layers": 8},
        command=["echo", "a"],
        host=True,
        resources=res,
    ).prepare(store)
    base_b = Run(
        name="pretrain-b",
        kind="megatron.train",
        spec={"lr": 1e-4, "layers": 8},
        command=["echo", "b"],
        host=True,
        resources=res,
    ).prepare(store)
    # Variation edge (parent)
    tuned = Run(
        name="pretrain-a-lowlr",
        kind="megatron.train",
        spec={"lr": 1.5e-4, "layers": 8},
        parent=base_a.run_id,
        command=["echo", "tuned"],
        host=True,
        resources=res,
    ).prepare(store)
    # Converging multi-input DAG node (merge of base_a@5000 and base_b@5000)
    merged = Run(
        name="merge-ab",
        kind="merge",
        inputs={"left": f"{base_a.run_id}@5000", "right": f"{base_b.run_id}@5000"},
        command=["echo", "merge"],
        host=True,
        resources=res,
    ).prepare(store)
    # Downstream eval from merged
    ev = Run(
        name="eval-gsm8k",
        kind="lm_eval.evaluate",
        inputs={"model": merged.run_id},
        command=["echo", "eval"],
        host=True,
        resources=res,
    ).prepare(store)
    # Disconnected standalone run
    isolated = Run(
        name="isolated-smoke",
        kind="custom",
        command=["echo", "solo"],
        host=True,
        resources=res,
    ).prepare(store)
    return {
        "base_a": base_a.run_id,
        "base_b": base_b.run_id,
        "tuned": tuned.run_id,
        "merged": merged.run_id,
        "ev": ev.run_id,
        "isolated": isolated.run_id,
    }


def test_build_dag_deduplicates_converging_nodes_and_computes_depths(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    ids = _make_sample_dag(store)

    dag = build_dag(store)
    node_map = {n["id"]: n for n in dag["nodes"]}
    assert set(node_map) == set(ids.values())
    assert len(dag["nodes"]) == 6  # merged is NOT duplicated under base_a and base_b

    assert node_map[ids["base_a"]]["depth"] == 0
    assert node_map[ids["base_b"]]["depth"] == 0
    assert node_map[ids["tuned"]]["depth"] == 1
    assert node_map[ids["merged"]]["depth"] == 1
    assert node_map[ids["ev"]]["depth"] == 2

    edge_triples = {(e["source"], e["target"], e["label"]) for e in dag["edges"]}
    assert (ids["base_a"], ids["tuned"], "parent") in edge_triples
    assert (ids["base_a"], ids["merged"], "left@5000") in edge_triples
    assert (ids["base_b"], ids["merged"], "right@5000") in edge_triples
    assert (ids["merged"], ids["ev"], "model") in edge_triples

    # Focused subgraph around ev excludes isolated run and tuned sibling, includes both ancestors.
    focused = build_dag(store, ref=ids["ev"])
    focused_ids = {n["id"] for n in focused["nodes"]}
    assert focused["focus"] == ids["ev"]
    assert ids["base_a"] in focused_ids
    assert ids["base_b"] in focused_ids
    assert ids["merged"] in focused_ids
    assert ids["ev"] in focused_ids
    assert ids["isolated"] not in focused_ids


def test_mermaid_and_html_renderers_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = Store(tmp_path / "store")
    assert 'empty["No runs in store"]' in format_mermaid(build_dag(store))

    ids = _make_sample_dag(store)
    dag = build_dag(store)

    mmd = format_mermaid(dag)
    assert mmd.startswith("flowchart LR\n")
    assert f"n_{ids['base_a']} -.->|parent| n_{ids['tuned']}" in mmd
    assert f"n_{ids['base_a']} -->|left@5000| n_{ids['merged']}" in mmd
    assert f"n_{ids['merged']} -->|model| n_{ids['ev']}" in mmd
    assert "classDef completed" in mmd

    html_doc = format_html(dag)
    assert html_doc.startswith("<!DOCTYPE html>")
    assert "Spellbook Experiment DAG" in html_doc
    assert "Copy Mermaid" in html_doc
    assert 'data-theme="dark"' in html_doc
    assert 'id="theme-toggle"' in html_doc
    assert "https://" not in html_doc  # zero external CDNs
    assert "<script src=" not in html_doc and "<link " not in html_doc
    assert ids["merged"] in html_doc

    # CLI: mermaid stdout, html to --out file, and --json
    assert cli_main(["dag", "--store", str(store.root)]) == 0
    assert "flowchart LR" in capsys.readouterr().out

    out_html = tmp_path / "artifacts" / "dag.html"
    assert (
        cli_main(
            [
                "dag",
                ids["ev"],
                "--format",
                "html",
                "--out",
                str(out_html),
                "--store",
                str(store.root),
            ]
        )
        == 0
    )
    assert str(out_html.resolve()) in capsys.readouterr().out
    assert out_html.is_file()
    assert "<!DOCTYPE html>" in out_html.read_text()

    assert cli_main(["dag", "--store", str(store.root), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert len(parsed["nodes"]) == 6
    assert len(parsed["edges"]) == 4


def test_wandb_entity_resolution_and_dag_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spellbook.adapters import megatron, nemorl
    from spellbook.store.dag import format_ascii_tree

    store = Store(tmp_path / "store")
    res = Resources(env=None)

    # 1. Explicit wandb_entity on megatron.train + auto wandb_id
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.setenv("WANDB_CONFIG_DIR", str(tmp_path / "empty-wandb-cfg"))

    m_prep = megatron.train(
        "m-explicit",
        {"num_layers": 2},
        resources=res,
        wandb_project="apertus-pretrain",
        wandb_entity="swiss-ai",
        wandb_id="auto",
    ).prepare(store)
    wb1 = m_prep.manifest["wandb"]
    assert wb1["entity"] == "swiss-ai"
    assert wb1["project"] == "apertus-pretrain"
    assert wb1["run_id"] == f"sb-{m_prep.run_id}"
    assert wb1["url"] == f"https://wandb.ai/swiss-ai/apertus-pretrain/runs/sb-{m_prep.run_id}"
    assert m_prep.job.env["WANDB_ENTITY"] == "swiss-ai"

    # 2. Fallback to ~/.config/wandb/settings (via WANDB_CONFIG_DIR) + custom base_url
    cfg_dir = tmp_path / "wandb-cfg"
    cfg_dir.mkdir()
    (cfg_dir / "settings").write_text(
        "[default]\nentity = cscs-team\nbase_url = https://wandb.internal.local/\n"
    )
    monkeypatch.setenv("WANDB_CONFIG_DIR", str(cfg_dir))

    n_prep = nemorl.train(
        "rl-settings",
        config="/opt/nemo-rl/examples/configs/grpo_math_1B.yaml",
        overrides=["logger.wandb.project=apertus-rl", "logger.wandb.id=rl-run-42"],
        resources=res,
        parent=m_prep.run_id,
    ).prepare(store)
    wb2 = n_prep.manifest["wandb"]
    assert wb2["entity"] == "cscs-team"
    assert wb2["project"] == "apertus-rl"
    assert wb2["run_id"] == "rl-run-42"
    assert wb2["url"] == "https://wandb.internal.local/cscs-team/apertus-rl/runs/rl-run-42"

    # 3. Shell WANDB_ENTITY overrides ~/.config/wandb/settings
    monkeypatch.setenv("WANDB_ENTITY", "env-team")
    env_prep = Run(
        name="env-entity",
        kind="custom",
        command=["echo", "env"],
        host=True,
        resources=res,
        wandb_project="my-proj",
        wandb_id="auto",
    ).prepare(store)
    assert env_prep.manifest["wandb"]["entity"] == "env-team"
    assert env_prep.manifest["wandb"]["url"] == (
        f"https://wandb.internal.local/env-team/my-proj/runs/sb-{env_prep.run_id}"
    )

    # 4. Non-W&B runs do NOT pick up ~/.config/wandb/settings or WANDB_ENTITY
    plain = Run(
        name="plain-eval",
        kind="custom",
        command=["echo", "ok"],
        host=True,
        resources=res,
    ).prepare(store)
    assert "wandb" not in plain.manifest

    # 5. Render across Mermaid, ASCII, and HTML
    dag = build_dag(store)
    mmd = format_mermaid(dag)
    assert f"wandb: sb-{m_prep.run_id}" in mmd
    assert "wandb: rl-run-42" in mmd
    assert "click " not in mmd

    ascii_tree = format_ascii_tree(dag)
    assert f"[wandb:sb-{m_prep.run_id}]" in ascii_tree
    assert "[wandb:rl-run-42]" in ascii_tree

    html_doc = format_html(dag)
    assert "Open in W&amp;B" in html_doc
    assert "Weights &amp; Biases" in html_doc
    assert f"https://wandb.ai/swiss-ai/apertus-pretrain/runs/sb-{m_prep.run_id}" in html_doc
    assert "https://wandb.internal.local/cscs-team/apertus-rl/runs/rl-run-42" in html_doc
