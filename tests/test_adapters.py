"""Unit tests for Layer 3 thin library adapters (Megatron, NeMo-RL, vLLM, lm-eval, Bridge)."""

from __future__ import annotations

from pathlib import Path

import pytest

from spellbook import Debugpy, NsysProfile, Resources, Store, build_dag
from spellbook.adapters import hfconverter, lm_eval, megatron, nemorl, vllm
from spellbook.runner import HttpReady, RayShim, TorchDistShim


def test_end_to_end_hash_connected_lifecycle_across_all_adapters(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "megachonk.toml"
    edf.write_text('image = "/capstor/megachonk.sqsh"\n')
    res = Resources(nodes=2, gpus_per_node=4, env=edf)

    # 1. Megatron pretrain -> auto-splits semantic vs exec_spec
    base = megatron.train(
        "apertus-8b",
        {
            "num_layers": 32,
            "hidden_size": 4096,
            "lr": 3e-4,
            "moe_layer_freq": [0, 1, 1],
            "tp": 2,
            "pp": 2,
            "ep": 2,
            "bf16": True,
        },
        resources=res,
        data_path="/capstor/data/finemath",
    )
    p_base = base.prepare(store)
    assert p_base.manifest["spec"]["num_layers"] == 32
    assert p_base.manifest["exec_spec"]["tp"] == 2
    step_script = (p_base.run_dir / "steps" / "train.sh").read_text()
    assert "--moe-layer-freq '[0,1,1]'" in step_script
    assert "--tensor-model-parallel-size 2" in step_script
    assert '--save "$SB_RUN_DIR/outputs/checkpoints"' in step_script
    assert isinstance(p_base.job.steps[0].rank_shim, TorchDistShim)

    # Re-sharding parallelism changes exec_hash while keeping semantic_hash identical.
    re_sharded = megatron.train(
        "apertus-8b-tp4",
        {
            "num_layers": 32,
            "hidden_size": 4096,
            "lr": 3e-4,
            "moe_layer_freq": [0, 1, 1],
            "tp": 4,
            "pp": 1,
            "ep": 2,
            "bf16": True,
        },
        resources=res,
        data_path="/capstor/data/finemath",
    )
    p_tp4 = re_sharded.prepare(store)
    assert p_tp4.hashes.semantic == p_base.hashes.semantic
    assert p_tp4.hashes.exec != p_base.hashes.exec

    # 2. Bridge HF export (via swiss-ai/hfconverter) linked to upstream Megatron checkpoint
    export = hfconverter.export_hf(
        "export-5k",
        source=f"{p_base.run_id}@5000",
        hf_reference="/capstor/hf/apertus-8b-ref",
        hfconverter="/opt/hfconverter",
        tp=1,
        pp=1,
        ep=4,
        model_overrides={"linear_attn_a_log_per_channel": True},
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    )
    p_exp = export.prepare(store)
    assert p_exp.manifest["input_refs"]["checkpoint"] == f"{p_base.run_id}@5000"
    assert p_exp.manifest["inputs"]["checkpoint"].endswith("iter_0005000")
    assert p_exp.manifest["inputs"]["reference"] == "/capstor/hf/apertus-8b-ref"
    assert p_exp.manifest["artifacts"]["hf"] == str(p_exp.run_dir / "outputs" / "hf")
    exp_script = (p_exp.run_dir / "steps" / "export.sh").read_text()
    assert "/opt/hfconverter/convert_checkpoint.py export" in exp_script
    assert '"$SB_INPUT_CHECKPOINT" "$SB_INPUT_REFERENCE" "$SB_RUN_DIR/outputs/hf"' in exp_script
    assert "--megatron-root /opt/megatron-lm --bridge-root /opt/megatron-bridge" in exp_script
    assert "--model-override linear_attn_a_log_per_channel=true" in exp_script
    assert "HF_HUB_OFFLINE=1" in exp_script

    # 3. lm-eval linked to Bridge export by hash (resolves outputs/hf automatically!)
    ev = lm_eval.evaluate(
        "mmlu-eval",
        tasks=["mmlu", "gsm8k"],
        model=p_exp.run_id,
        model_args={"tensor_parallel_size": 4},
        eval_args={"batch_size": "auto", "write_out": True},
        resources=Resources(nodes=1, gpus_per_node=4, env=edf),
    )
    p_ev = ev.prepare(store)
    assert p_ev.manifest["input_refs"]["model"] == p_exp.run_id
    assert p_ev.manifest["inputs"]["model"] == str(p_exp.run_dir / "outputs" / "hf")
    ev_script = (p_ev.run_dir / "steps" / "eval.sh").read_text()
    assert "--tasks mmlu,gsm8k" in ev_script
    assert "pretrained=$SB_INPUT_MODEL" in ev_script

    # 4. vLLM serving linked to Bridge export by hash (multi-node PP)
    srv = vllm.serve(
        "vllm-pp2",
        model=p_exp.run_id,
        tp=4,
        pp=2,
        port=8080,
        resources=Resources(nodes=2, gpus_per_node=4, env=edf),
    )
    p_srv = srv.prepare(store)
    assert p_srv.manifest["inputs"]["model"] == str(p_exp.run_dir / "outputs" / "hf")
    srv_script = (p_srv.run_dir / "steps" / "vllm.sh").read_text()
    assert "--pipeline-parallel-size 2" in srv_script
    assert "--headless" in srv_script
    assert isinstance(p_srv.job.steps[0].ready, HttpReady)

    # 5. NeMo-RL GRPO linked to Bridge export by hash (uses RayShim + train+gen nodes)
    rl = nemorl.train(
        "grpo-math",
        config={"grpo": {"num_prompts": 128}},
        overrides=["grpo.val_period=5"],
        init_from=p_exp.run_id,
        train_nodes=8,
        gen_nodes=4,
        resources=Resources(gpus_per_node=4, env=edf),
    )
    p_rl = rl.prepare(store)
    assert p_rl.job.resources.nodes == 12
    assert isinstance(p_rl.job.steps[0].rank_shim, RayShim)
    assert p_rl.manifest["input_refs"]["model"] == p_exp.run_id
    assert p_rl.manifest["inputs"]["model"] == str(p_exp.run_dir / "outputs" / "hf")
    assert (
        f"{p_exp.run_dir / 'outputs' / 'hf'}:{p_exp.run_dir / 'outputs' / 'hf'}:ro"
        in p_rl.job.resources.extra_mounts
    )
    rl_script = (p_rl.run_dir / "steps" / "nemorl.sh").read_text()
    assert "cd /opt/nemo-rl" in rl_script
    assert "NRL_JOB_START_EPOCH" in rl_script
    assert "logger.log_dir=$SB_RUN_DIR/outputs/nemorl_logs" in rl_script

    # Default NeMo-RL resources resolve the bundled Alps7 NeMo-RL EDF.
    rl_default = nemorl.train(
        "grpo-default", config="/opt/nemo-rl/examples/configs/grpo_smoke.yaml"
    )
    p_rl_default = rl_default.prepare(store)
    assert p_rl_default.manifest["env"]["path"].endswith("containers/nemo-rl/nemo-rl-alps7.toml")

    # Verify the full connected lineage DAG from pretrain -> hfconverter -> {lm_eval, vllm, nemorl}
    dag = build_dag(store, ref=p_exp.run_id)
    assert dag["focus"] == p_exp.run_id
    node_ids = {n["id"] for n in dag["nodes"]}
    assert node_ids == {p_base.run_id, p_exp.run_id, p_ev.run_id, p_srv.run_id, p_rl.run_id}
    edges = {(e["source"], e["target"]) for e in dag["edges"]}
    assert (p_base.run_id, p_exp.run_id) in edges
    assert {dst for src, dst in edges if src == p_exp.run_id} == {
        p_ev.run_id,
        p_srv.run_id,
        p_rl.run_id,
    }


def test_vllm_serve_pd_builds_coordinated_three_step_group(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "vllm.toml"
    edf.write_text('image = "/capstor/vllm.sqsh"\n')

    pd = vllm.serve_pd(
        "apertus-pd",
        model="/capstor/hf/apertus",
        prefill_nodes=[0, 1],
        decode_nodes=[2, 3],
        prefill_cmd=["vllm", "serve", "--role", "prefill"],
        decode_cmd=["vllm", "serve", "--role", "decode"],
        router_cmd=["python3", "router.py"],
        resources=Resources(env=edf),
    )
    prep = pd.prepare(store)
    assert prep.job.resources.nodes == 4
    by_name = {s.name: s for s in prep.job.steps}
    assert by_name["prefill"].nodes == [0, 1]
    assert by_name["decode"].nodes == [2, 3]
    assert by_name["router"].nodes == [0]
    assert by_name["router"].gpus_per_node == 0
    assert by_name["router"].share_node is True
    assert by_name["router"].wait_for == ["prefill", "decode"]


def test_adapter_validation_errors() -> None:
    with pytest.raises(ValueError, match="tp \\* pp"):
        vllm.serve("bad-pp", model="/m", tp=2, pp=2, resources=Resources(nodes=2, gpus_per_node=4))
    with pytest.raises(ValueError, match="pp \\* lcm"):
        hfconverter.export_hf(
            "bad-ep",
            source="/ckpt",
            hf_reference="/hf",
            hfconverter="/opt/hfconverter",
            tp=2,
            pp=2,
            ep=4,
        )
    with pytest.raises(ValueError, match="at least one task"):
        lm_eval.evaluate("bad-eval", tasks=[], model="/m")


def test_megatron_adapter_nsys_and_debugpy_preserve_semantic_hash(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    edf = tmp_path / "megachonk.toml"
    edf.write_text('image = "/capstor/megachonk.sqsh"\n')
    cfg = {"num_layers": 6, "hidden_size": 512, "lr": 3e-4, "tp": 1, "bf16": True}
    res = Resources(nodes=1, gpus_per_node=4, env=edf)

    plain = megatron.train("tiny", cfg, resources=res).prepare(store)
    profiled = megatron.train(
        "tiny-prof",
        cfg,
        resources=res,
        nsys=NsysProfile(ranks=[0], nic_metrics=True),
        debugpy=Debugpy(port=5678, ranks=[0]),
    ).prepare(store)

    assert profiled.hashes.semantic == plain.hashes.semantic
    assert profiled.hashes.exec != plain.hashes.exec
    assert profiled.manifest["artifacts"]["nsys"] == str(profiled.run_dir / "outputs" / "nsys")
    script = (profiled.run_dir / "steps" / "train.sh").read_text()
    assert "${SB_DEBUGPY_ARGS:-}" in script
    assert "--profile" in script
    assert "--profile-ranks 0" in script
    shim = profiled.job.steps[0].rank_shim
    assert isinstance(shim, TorchDistShim)
    assert shim.nsys is not None and shim.nsys.nic_metrics is True
    assert shim.debugpy is not None and shim.debugpy.port == 5678

    # W&B resume keeps semantic and exec hashes identical to plain.
    with_wandb = megatron.train(
        "tiny",
        cfg,
        resources=res,
        wandb_project="apertus-smoke",
        wandb_id="auto",
    ).prepare(store)
    assert with_wandb.hashes.semantic == plain.hashes.semantic
    assert with_wandb.hashes.exec == plain.hashes.exec
    assert with_wandb.job.env["WANDB_RUN_ID"] == f"sb-{with_wandb.run_id}"
    assert with_wandb.job.env["WANDB_RESUME"] == "allow"
    wb_script = (with_wandb.run_dir / "steps" / "train.sh").read_text()
    assert "--wandb-project apertus-smoke" in wb_script
    assert "--wandb-exp-name tiny" in wb_script


def test_vllm_and_lm_eval_defaults_and_endpoint_mode(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")

    srv_default = vllm.serve("srv-default", model="Qwen/Qwen3-0.6B", tp=1)
    p_srv = srv_default.prepare(store)
    assert p_srv.manifest["env"]["path"].endswith("containers/vllm/vllm-alps7.toml")

    ev_endpoint = lm_eval.evaluate(
        "gsm8k-api",
        tasks=["gsm8k"],
        model="Qwen/Qwen3-0.6B",
        endpoint="http://127.0.0.1:8000/v1/completions",
    )
    p_ev = ev_endpoint.prepare(store)
    assert p_ev.manifest["env"]["path"].endswith("containers/vllm/vllm-alps7.toml")
    assert p_ev.manifest["spec"]["model_type"] == "local-completions"
    script = (p_ev.run_dir / "steps" / "eval.sh").read_text()
    assert (
        "pip install --no-build-isolation --break-system-packages "
        "'lm-eval[api] @ git+https://github.com/swiss-ai/lm-evaluation-harness.git@main'"
    ) in script
    assert "model=$SB_INPUT_MODEL" in script
    assert "pretrained=" not in script
    assert "base_url=http://127.0.0.1:8000/v1/completions" in script

    ev_no_install = lm_eval.evaluate(
        "gsm8k-preinstalled",
        tasks=["gsm8k"],
        model="Qwen/Qwen3-0.6B",
        install=None,
    ).prepare(store)
    assert "pip install" not in (ev_no_install.run_dir / "steps" / "eval.sh").read_text()


def test_bridge_hfconverter_export_and_import_defaults(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")

    # Default export_hf attaches swiss-ai/hfconverter@main overlay and nemo-rl EDF.
    default_export = hfconverter.export_hf(
        "default-exp",
        source="/capstor/ckpt/iter_0001000",
        hf_reference="/capstor/hf/ref",
        tp=2,
        pp=1,
        ep=2,
        etp=1,
        dtype="bfloat16",
        converter_script="check_apertus2_export_keys.py",
        cpu_memory_nodes="0,1,2,3",
        resources=Resources(nodes=1, gpus_per_node=2, env="nemo-rl"),
    )
    assert len(default_export.overlays) == 1
    assert default_export.overlays[0].name == "hfconverter"
    assert default_export.overlays[0].repo == hfconverter.SWISSAI_HFCONVERTER_REPO
    assert default_export.overlays[0].ref == "main"
    assert default_export.spec["dtype"] == "bf16"
    assert default_export.steps is not None
    shim = default_export.steps[0].rank_shim
    assert isinstance(shim, TorchDistShim)
    assert shim.numa_bind is True
    assert shim.numa_membind == "0,1,2,3"
    assert "/opt/hfconverter/check_apertus2_export_keys.py export" in (
        default_export.steps[0].bash or ""
    )

    # import_hf supports both Hub model IDs (online, no :ro mount) and local dirs (offline, :ro).
    hub_import = hfconverter.import_hf(
        "import-glm",
        hf_model="zai-org/GLM-4.5",
        hf_revision="cbb2c7cfb52fa128a9660cb1a7a78e017899e115",
        hfconverter="/opt/hfconverter",
        tp=2,
        pp=1,
        ep=4,
        etp=1,
        resources=Resources(nodes=1, gpus_per_node=4, env="nemo-rl"),
    ).prepare(store)
    assert hub_import.manifest["env"]["path"].endswith("containers/nemo-rl/nemo-rl-alps7.toml")
    assert hub_import.manifest["artifacts"]["megatron"] == str(
        hub_import.run_dir / "outputs" / "megatron"
    )
    assert not any("zai-org/GLM-4.5" in m for m in hub_import.job.resources.extra_mounts)
    hub_script = (hub_import.run_dir / "steps" / "import.sh").read_text()
    assert "/opt/hfconverter/convert_checkpoint.py import" in hub_script
    assert "HF_HUB_OFFLINE=0" in hub_script
    assert "--hf-revision cbb2c7cfb52fa128a9660cb1a7a78e017899e115" in hub_script

    local_import = hfconverter.import_hf(
        "import-local",
        hf_model="/capstor/hf/local-model",
        hfconverter="/opt/hfconverter",
        tp=1,
        pp=1,
        ep=4,
        resources=Resources(nodes=1, gpus_per_node=4, env="nemo-rl"),
    ).prepare(store)
    assert (
        "/capstor/hf/local-model:/capstor/hf/local-model:ro"
        in local_import.job.resources.extra_mounts
    )
    local_script = (local_import.run_dir / "steps" / "import.sh").read_text()
    assert "HF_HUB_OFFLINE=1" in local_script
