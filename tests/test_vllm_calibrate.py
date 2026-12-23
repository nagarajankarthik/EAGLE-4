# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Config-derived calibration geometry and real CPU fitting."""

import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from eagle_harness.core.calibration import AttentionShape
from eagle_harness.vllm.calibrate import attention_shape, fit, main, merge, sweep, validate_tables


def test_sweep_and_fit_cover_the_requested_context(tmp_path):
    from eagle_harness.core.cost_table import load_cost_tables

    lengths = sweep(context_stop=8192)
    assert max(lengths) > 4096
    assert max(lengths) + 64 <= 8192

    def rows(widths):
        return [{"query_length": q, "cache_length": n, "time_us": 100 + q + n / 100} for q in widths for n in lengths]

    fit(
        str(tmp_path),
        rows([1, 8, 16, 32, 64]),
        rows([1, 2, 4, 8]),
        AttentionShape(4),
        AttentionShape(1),
        1,
        context_stop=8192,
    )
    table = load_cost_tables(str(tmp_path / "cost"))[1]
    assert len(table.intervals) == 31
    validate_tables(str(tmp_path), context_stop=8192)


def test_hybrid_target_counts_only_attention_layers():
    config = SimpleNamespace(
        text_config=SimpleNamespace(num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"])
    )
    assert attention_shape(config) == AttentionShape(1)


def test_sliding_draft_reads_its_own_window():
    assert attention_shape(
        SimpleNamespace(num_hidden_layers=1, layer_types=["sliding_attention"], sliding_window=2048)
    ) == AttentionShape(1, 1, 2048)


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(num_hidden_layers=1, layer_types=["unknown"]),
        SimpleNamespace(num_hidden_layers=2, layer_types=["full_attention"]),
        SimpleNamespace(num_hidden_layers=4, full_attention_interval=4),
        SimpleNamespace(num_hidden_layers=1, layer_types=["sliding_attention"]),
        SimpleNamespace(num_hidden_layers=1, layer_types=["mamba"]),
    ],
)
def test_ambiguous_attention_layout_is_not_a_guessed_qwen_shape(config):
    with pytest.raises(ValueError):
        attention_shape(config)


def test_fitter_consumes_all_tree_widths(tmp_path):
    # Synthetic timings test the file format, not hardware performance.
    def rows(widths):
        return [
            {"batch_size": 1, "query_length": q, "cache_length": length, "time_us": 100 + 5 * q + length / 100}
            for q in widths
            for length in sweep(context_stop=4096)
        ]

    assert fit(
        str(tmp_path),
        rows([1, 8, 16, 32, 64]),
        rows([1, 2, 4, 8]),
        AttentionShape(4),
        AttentionShape(1),
        1,
        context_stop=4096,
    ) == [1]
    validate_tables(str(tmp_path))
    for model in ("model_llm", "model_slm"):
        files = list((tmp_path / "cost" / "bs_1" / model).glob("*.json"))
        assert files
        for file in files:
            assert json.loads(file.read_text())


def test_fit_uses_recorded_geometry_without_reloading_models(tmp_path):
    def rows(widths):
        return [
            {"query_length": q, "cache_length": n, "time_us": 100 + q + n / 100}
            for q in widths
            for n in sweep(context_stop=4096)
        ]

    raw = tmp_path / "raw.json"
    raw.write_text(
        json.dumps(
            {
                "tp": 2,
                "context_stop": 4096,
                "target_shape": asdict(AttentionShape(4)),
                "draft_shape": asdict(AttentionShape(1)),
                "target": rows([1, 8, 16, 32, 64]),
                "draft": rows([1, 2, 4, 8]),
            }
        )
    )
    main(["--model", "not-a-real-model", "--draft", "not-a-real-draft", "fit", str(tmp_path), str(raw)])
    validate_tables(str(tmp_path))
    (tmp_path / "cost/bs_1/model_slm/model_interval_0.json").write_text("{}")
    with pytest.raises(RuntimeError, match="incomplete vLLM"):
        validate_tables(str(tmp_path))


def test_measure_records_resolved_model_limit(monkeypatch, tmp_path):
    from eagle_harness.vllm import calibrate

    geometry = SimpleNamespace(num_hidden_layers=2)
    config = SimpleNamespace(
        model_config=SimpleNamespace(model="target", hf_config=geometry, max_model_len=8192, dtype="bfloat16"),
        speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(model="draft", hf_config=geometry)),
    )
    measured = []

    def rpc(name, args):
        measured.extend(args[1])
        return [[]]

    llm = SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=config), collective_rpc=rpc)
    monkeypatch.setattr(calibrate, "engine", lambda *args, **kwargs: llm)
    key = calibrate.CostKey(
        gpu="fixture", gpu_count=1, model="target", draft="draft", engine="vllm fixture", dtype="bfloat16"
    )
    monkeypatch.setattr(calibrate, "cost_key", lambda *args: key)
    output = tmp_path / "raw.json"
    calibrate.measure(str(output), 64, False, [1], 256, 1, model="target", draft="draft")
    raw = json.loads(output.read_text())
    assert raw["context_stop"] == 8192
    assert raw["key"] == key.to_dict()
    assert max(measured) > 4096 and max(measured) + 64 <= 8192


def test_measure_keys_tables_like_the_server(monkeypatch, tmp_path):
    # The server keys the tables it loads by the engine's resolved models (speculator.load_model). vLLM can resolve
    # a Hub id to a local snapshot directory, so keying by the command-line id makes serve.sh refuse its own tables.
    from eagle_harness.vllm import calibrate

    snapshots = {}
    for name in ("target", "draft"):
        snapshots[name] = tmp_path / "hub" / name / "snapshots" / "0123abcd"
        snapshots[name].mkdir(parents=True)
        (snapshots[name] / "config.json").write_text(json.dumps({"name": name}))
    geometry = SimpleNamespace(num_hidden_layers=2)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(snapshots["target"]), hf_config=geometry, max_model_len=4608, dtype="torch.bfloat16"
        ),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(model=str(snapshots["draft"]), hf_config=geometry)
        ),
    )
    llm = SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=config), collective_rpc=lambda name, args: [[]])
    monkeypatch.setattr(calibrate, "engine", lambda *args, **kwargs: llm)
    monkeypatch.setattr(calibrate.torch.cuda, "get_device_name", lambda *args: "fixture GPU")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.36.0rc1.dev496+gad4f898e4"))
    output = tmp_path / "raw.json"
    calibrate.measure(str(output), 8, False, [1], 256, 1, model="Org/target", draft="Org/draft", tp=4)
    served = calibrate.cost_key(str(snapshots["target"]), str(snapshots["draft"]), 4, "torch.bfloat16")
    assert json.loads(output.read_text())["key"] == served.to_dict()
    assert served.engine == "vllm 0.36.0rc1"  # another build of the release serves the same tables


@pytest.mark.parametrize(
    "version,release",
    [
        ("0.36.0rc1.dev496+gad4f898e4", "0.36.0rc1"),
        ("0.36.0rc1.dev12+g29b3a11e1.precompiled", "0.36.0rc1"),
        ("0.36.0rc1", "0.36.0rc1"),
        ("0.36.0", "0.36.0"),
        ("dev", "dev"),  # vllm/version.py without _version.py
    ],
)
def test_cost_tables_are_keyed_on_the_vllm_release(version, release):
    from eagle_harness.vllm import calibrate

    assert calibrate.release(version) == release


@pytest.mark.parametrize(
    "chain,width,max_num_seqs,overrides",
    [(False, 8, 1, {}), (False, 64, 1, {}), (True, 16, 64, {}), (False, 8, 1, {"max_model_len": 2048})],
)
def test_engine_token_budget_fits_one_batch(monkeypatch, chain, width, max_num_seqs, overrides):
    # vLLM's warmup splits its token budget over max_num_seqs requests; a request longer than max_model_len indexes
    # past the block table (device-side assert in the GDN checkpoint gather, issue #128).
    from eagle_harness.vllm import calibrate

    captured = {}
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **kwargs: captured.update(kwargs)))
    monkeypatch.setitem(sys.modules, "vllm.plugins", SimpleNamespace(load_general_plugins=lambda: None))
    calibrate.engine("target", "draft", 4, width, chain, max_num_seqs, **overrides)
    budget = captured.get("max_num_batched_tokens")
    assert budget is None or budget <= captured["max_num_seqs"] * captured["max_model_len"]


def test_merge_rejects_different_tp(tmp_path):
    paths = []
    for tp in (1, 2):
        path = tmp_path / f"{tp}.json"
        path.write_text(json.dumps({"tp": tp, "target": [], "draft": []}))
        paths.append(str(path))
    with pytest.raises(ValueError, match="differ in tp"):
        merge(paths)


@pytest.mark.parametrize("committed", [None, 3])
def test_draft_calibration_addresses_only_backed_blocks_in_the_draft_context(monkeypatch, committed):
    """The dummy block table of the draft timing names blocks the KV cache backs (an extensible cache commits a prefix
    of its capacity), the drafter reads the draft group's block size, and the steps run in vLLM's draft context."""
    import contextlib

    import torch

    pytest.importorskip("vllm")
    from vllm.v1.worker.utils import AttentionGroup

    from eagle_harness.vllm import calibrate, tree_drafter
    from eagle_harness.vllm.calibrate import CalibrationProbe

    events = []

    class Drafter:
        def __init__(self, model, layer, *, top_k, **kwargs):
            self.tree = SimpleNamespace(root_hidden=torch.zeros(1, 4))

        def bind_cache(self, kv_cache, table_block_size):
            events.append(("bind", table_block_size))

        def seed(self, *args):
            pass

        def grow(self, num_reqs, committed, table):
            events.append(("grow", int(committed[0]), in_draft))

    in_draft = False

    @contextlib.contextmanager
    def draft_context():
        nonlocal in_draft
        in_draft = True
        yield
        in_draft = False

    monkeypatch.setattr(tree_drafter, "TreeDrafter", Drafter)
    monkeypatch.setattr(calibrate, "time_graph", lambda run: run() or 1.0)
    draft = "model.layers.1.self_attn.attn"
    groups = [SimpleNamespace(layer_names=["model.layers.0.attn"], block_size=64)]
    groups.append(SimpleNamespace(layer_names=[draft], block_size=32))
    tables = [torch.zeros(2, 5, dtype=torch.int32), torch.zeros(2, 5, dtype=torch.int32)]
    speculator = SimpleNamespace(
        attn_groups=[[AttentionGroup(None, [draft], None, 1, kernel_block_size=16, kernel_block_stride=0)]],
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={draft: SimpleNamespace(kv_cache=None)})
        ),
        draft_layer_name=draft,
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups, num_blocks=4),
        block_tables=SimpleNamespace(input_block_tables=tables),
        model=SimpleNamespace(config=SimpleNamespace(hidden_size=4)),
        device=torch.device("cpu"),
    )
    probe = CalibrationProbe()
    probe.model_runner = SimpleNamespace(
        speculator=speculator,
        extensible_kv_cache=None if committed is None else SimpleNamespace(num_committed_blocks=committed),
        draft_context=draft_context,
    )
    rows = probe.calibrate_draft([2], [100, 200])
    assert [row["cache_length"] for row in rows] == [100, 200]
    assert events == [("bind", 32), ("grow", 100, True), ("grow", 200, True)]
    assert tables[1][0].tolist() == [i % (committed or 4) for i in range(5)] and not tables[0].any()

    speculator.attn_groups[0][0].kernel_block_stride = 64  # packed sliding-window pages
    with pytest.raises(NotImplementedError, match="kernel_block_stride 64"):
        probe.calibrate_draft([2], [100])
