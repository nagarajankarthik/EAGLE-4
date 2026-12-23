# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The vLLM plugin: registration, speculator_options parsing, the verify schedule, refusals, hook map.

CPU only. Needs a vLLM with the custom speculator registry importable; without it the module is skipped (the plugin
itself then switches itself off, which ``test_register_is_off_without_the_vllm_hooks`` covers).
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import logging
import sys
from importlib.metadata import PackageNotFoundError, distribution, entry_points
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm.v1.worker.gpu.spec_decode.speculator_config")

import torch
import vllm
from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig, VllmConfig
from vllm.config.speculative import validate_and_normalize_dynamic_sd_schedule
from vllm.model_executor.models.registry import ModelRegistry
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.gpu.spec_decode import speculator_config as vllm_registry
from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator, DraftModelSpeculator

from eagle_harness.core.limits import ComputeIntensity
from eagle_harness.vllm import plugin
from eagle_harness.vllm.adapter import HOOK_MAP
from eagle_harness.vllm.config import (
    METHOD_NAME,
    parse_speculator_options,
    refused_settings,
    verify_width_schedule,
)
from eagle_harness.vllm.speculator_config import HarnessSpeculatorConfig, check_tree_engine


def _parallel_config(**parallel):
    """A ``ParallelConfig`` of these sizes on any host: an explicit backend skips vLLM's check of the local GPU count."""
    return ParallelConfig(distributed_executor_backend="mp", **parallel)


COST = {"data_path": "/nonexistent/cost-data"}
STATIC = {"mode": "static"}
CHAIN = {"mode": "static", "node_top_k": 1, "tree_depth": 5, "max_verify_width": 6}
TINY_LLAMA = {
    "model_type": "llama",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_hidden_layers": 2,
    "vocab_size": 1000,
    "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16",
}
AUX_LAYERS = [0, 1]  # the target layers whose output the draft reads
BF16 = torch.bfloat16


@pytest.fixture
def registered():
    snapshot = dict(vllm_registry._CUSTOM_CONFIGS)
    vllm_registry._CUSTOM_CONFIGS.pop(METHOD_NAME, None)
    assert plugin.register() is True
    yield vllm_registry.get_custom_speculator_config_class(METHOD_NAME)
    vllm_registry._CUSTOM_CONFIGS.clear()
    vllm_registry._CUSTOM_CONFIGS.update(snapshot)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """A tiny Llama target (its ``ModelConfig``) and the directory of a tiny EAGLE-4 draft for it."""
    root = tmp_path_factory.mktemp("checkpoints")

    def write(name: str, **config) -> str:
        (root / name).mkdir()
        (root / name / "config.json").write_text(json.dumps({**TINY_LLAMA, **config}))
        return str(root / name)

    target = write("target", architectures=["LlamaForCausalLM"])
    draft = write(
        "draft",
        architectures=["LlamaForCausalLMEagle4"],
        num_hidden_layers=1,
        eagle_config={"eagle_aux_hidden_state_layer_ids": AUX_LAYERS},
    )
    return SimpleNamespace(target=ModelConfig(model=target, skip_tokenizer_init=True), draft=draft)


@pytest.fixture
def make_spec(registered, checkpoints):
    """``SpeculativeConfig(method="eagle_harness", ...)`` on the tiny checkpoints."""

    def make(options, *, parallel=None, target=None, **fields):
        return SpeculativeConfig(
            method=METHOD_NAME,
            model=checkpoints.draft,
            target_model_config=target or checkpoints.target,
            target_parallel_config=parallel or _parallel_config(),
            speculator_options=options,
            **fields,
        )

    return make


# ------------------------------------------------------------------ registration
def test_register_adds_the_method(registered):
    assert registered is HarnessSpeculatorConfig and issubclass(registered, Eagle3SpeculatorConfig)
    assert registered.base_method == "eagle3"
    assert registered.speculator_class == "eagle_harness.vllm.speculator.HarnessSpeculator"
    assert registered.supported_options == {"speculator_options"}
    assert registered.uses_target_hidden_states and not registered.supports_watermarking


def test_register_is_idempotent(registered):
    assert plugin.register() is True
    assert vllm_registry.get_custom_speculator_config_class(METHOD_NAME) is registered


def test_register_adds_the_draft_architecture(registered):
    assert plugin.DRAFT_ARCHITECTURE in ModelRegistry.get_supported_archs()


def test_register_is_off_without_the_vllm_hooks(monkeypatch):
    # An import of the registry module fails, as on a vLLM without the hooks.
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.speculator_config", None)
    assert plugin.register() is False


def test_speculator_class_resolves(registered):
    from eagle_harness.vllm.speculator import HarnessSpeculator

    assert resolve_obj_by_qualname(registered.speculator_class) is HarnessSpeculator
    assert issubclass(HarnessSpeculator, DraftModelSpeculator)


def test_overrides_name_vllm_attributes():
    """Every attribute the config sets overrides one of vLLM's: a renamed vLLM seam would otherwise go unused."""
    ours = [name for name in vars(HarnessSpeculatorConfig) if not name.startswith("__")]
    assert ours
    for name in ours:
        assert any(name in vars(base) for base in HarnessSpeculatorConfig.__mro__[1:]), name


def test_entry_point_is_declared():
    tomllib = pytest.importorskip("tomllib")
    root = Path(__file__).resolve().parents[1]
    declared = tomllib.loads((root / "pyproject.toml").read_text())["project"]["entry-points"]
    assert declared["vllm.general_plugins"] == {"eagle_harness": "eagle_harness.vllm.plugin:register"}
    assert declared["sglang.srt.plugins"] == {"eagle_harness": "eagle_harness.sglang.plugin:register"}


def test_installed_entry_point_is_found_by_vllm():
    try:
        distribution("eagle-harness")
    except PackageNotFoundError:
        pytest.skip("eagle-harness is not installed (pip install -e .)")
    from vllm.plugins import load_plugins_by_group

    found = [ep for ep in entry_points(group="vllm.general_plugins") if ep.name == "eagle_harness"]
    assert len(found) == 1 and found[0].value == "eagle_harness.vllm.plugin:register"
    assert load_plugins_by_group("vllm.general_plugins")["eagle_harness"] is plugin.register


# ------------------------------------------------------------------ speculator_options
def test_parse_defaults():
    parsed = parse_speculator_options(COST)
    assert parsed.harness.data_path == COST["data_path"]
    assert parsed.max_verify_width == 32 and parsed.num_speculative_tokens == 31
    assert (parsed.node_top_k, parsed.tree_depth) == (8, 12)
    # The draft tree writes node_top_k * tree_depth KV slots, more than the verify does.
    assert parsed.draft_kv_lookahead == 96


def test_parse_chain_defaults():
    parsed = parse_speculator_options({**COST, "intensity": "chain_intensity"})
    assert (parsed.max_verify_width, parsed.node_top_k, parsed.tree_depth) == (16, 1, 15)
    assert parsed.draft_kv_lookahead == 16  # a chain verifies its 15 drafts plus the root


def test_parse_overrides():
    parsed = parse_speculator_options({**COST, "max_verify_width": 64, "node_top_k": 4, "tree_depth": 10})
    assert parsed.num_speculative_tokens == 63
    assert parsed.draft_kv_lookahead == 64  # the 64 verify rows beat the 40 draft slots


def test_parse_depth_stop_gain():
    assert parse_speculator_options(COST).depth_stop_gain == "derived"  # default: the measured cost of a step
    assert parse_speculator_options({**COST, "depth_stop_gain": "derived"}).depth_stop_gain == "derived"
    assert parse_speculator_options({**COST, "depth_stop_gain": 0}).depth_stop_gain == 0.0  # override: lossless
    assert parse_speculator_options({**COST, "depth_stop_gain": 0.05}).depth_stop_gain == 0.05
    assert parse_speculator_options({**COST, "depth_stop_gain": 1}).depth_stop_gain == 1.0
    assert parse_speculator_options({**COST, "depth_stop_gain": None}).depth_stop_gain is None  # always tree_depth


@pytest.mark.parametrize(
    "bad, error",
    [
        ({**COST, "no_such_key": 1}, ValueError),
        ({**COST, "max_verify_width": 65}, NotImplementedError),
        ({**COST, "max_verify_width": 1}, ValueError),
        ({**COST, "max_verify_width": "32"}, ValueError),
        ({**COST, "node_top_k": 9}, NotImplementedError),
        ({**COST, "depth_stop_gain": -0.1}, ValueError),
        ({**COST, "depth_stop_gain": True}, ValueError),
        ({**COST, "depth_stop_gain": "0"}, ValueError),
        ({**COST, "intensity": "chain_intensity", "node_top_k": 2}, NotImplementedError),
    ],
)
def test_parse_rejects(bad, error):
    with pytest.raises(error):
        parse_speculator_options(bad)


def test_record_rounds_needs_a_data_path():
    assert parse_speculator_options({"mode": "static", "record_rounds": True, "data_path": "/x"}).record_rounds is True
    assert parse_speculator_options({"mode": "static"}).record_rounds is False
    with pytest.raises(ValueError, match="record_rounds"):
        parse_speculator_options({"mode": "static", "record_rounds": True})
    with pytest.raises(ValueError, match="record_rounds"):
        parse_speculator_options({"mode": "static", "record_rounds": "yes", "data_path": "/x"})


# ------------------------------------------------------------------ schedule
def test_schedule_is_valid_for_vllm_and_capped():
    for intensity in ComputeIntensity:
        for width in (4, 16, 32, 64):
            if intensity is ComputeIntensity.CHAIN and width > 16:
                continue
            schedule = verify_width_schedule(intensity, width, allow_unpriced=True)
            assert validate_and_normalize_dynamic_sd_schedule(schedule) == schedule
            assert max(k for _, _, k in schedule) <= width - 1


def test_schedule_follows_the_verify_buckets():
    # high_intensity: 64 wide up to batch 8, 32 wide up to the shared batch limit.
    schedule = verify_width_schedule(ComputeIntensity.HIGH, 64)
    assert schedule[0] == (1, 8, 63)
    assert schedule[1] == (9, 512, 31)
    assert schedule[-1][2] == 0 and schedule[-1][0] == 513
    assert verify_width_schedule(ComputeIntensity.LOW, 64)[:2] == [(1, 2, 63), (3, 8, 31)]
    # Chains reach batch 512; without measured costs they verify the widest chain at every batch size.
    chain = verify_width_schedule(ComputeIntensity.CHAIN, 16, allow_unpriced=True)
    assert chain == [(1, 512, 15), (513, 1 << 16, 0)]


def test_chain_schedule_is_derived_from_the_tables_and_the_profile(tmp_path):
    from eagle_harness.core.chain_width import save_accept_profile
    from tests.test_chain_width import _table, write_tables

    write_tables(
        str(tmp_path), {1: _table(1, lambda w: 5000.0 + w, 20.0), 512: _table(512, lambda w: 3000.0 * w, 300.0)}
    )
    # Tables alone do not price a chain: automatic serving refuses missing acceptance.
    with pytest.raises(ValueError, match="acceptance profile"):
        verify_width_schedule(ComputeIntensity.CHAIN, 16, str(tmp_path))
    save_accept_profile(str(tmp_path), 1000, [900 - 50 * d for d in range(15)])
    schedule = verify_width_schedule(ComputeIntensity.CHAIN, 16, str(tmp_path))
    assert schedule == [(1, 256, 15), (257, 512, 0), (513, 1 << 16, 0)]
    assert validate_and_normalize_dynamic_sd_schedule(schedule) is not None
    # Trees keep the bucket ceilings whatever the data path holds.
    assert verify_width_schedule(ComputeIntensity.HIGH, 64, str(tmp_path)) == verify_width_schedule(
        ComputeIntensity.HIGH, 64
    )


# ------------------------------------------------------------------ SpeculativeConfig
def test_speculative_config_is_configured_by_the_method(make_spec):
    config = make_spec({**COST, "max_verify_width": 64})
    assert (config.method, config.custom_method) == ("eagle3", METHOD_NAME)
    assert type(config.speculator_config) is HarnessSpeculatorConfig
    assert config.num_speculative_tokens == 63
    assert config.num_speculative_tokens_per_batch_size[0] == (1, 8, 63)
    assert config.speculator_options["max_verify_width"] == 64
    assert config.uses_target_hidden_states and config.uses_aux_hidden_states


def test_adapt_keeps_eagle4_arch(make_spec):
    """vLLM's EAGLE-3 setup would wrap the draft config and rename the architecture; the harness keeps it and names
    the layers vLLM captures (the input of the layer after each one the checkpoint names)."""
    draft = make_spec(STATIC).draft_model_config
    assert draft.architectures == ["LlamaForCausalLMEagle4"]
    assert draft.hf_config.eagle_aux_hidden_state_layer_ids == tuple(layer + 1 for layer in AUX_LAYERS)


def test_a_draft_model_is_required(registered, checkpoints):
    with pytest.raises(ValueError, match="needs the draft checkpoint"):
        SpeculativeConfig(
            method=METHOD_NAME,
            target_model_config=checkpoints.target,
            target_parallel_config=_parallel_config(),
            speculator_options=STATIC,
        )


def test_num_speculative_tokens_is_the_widest_scheduled_verify(make_spec, tmp_path):
    # vLLM reserves 1 + K state slots per request: K is the widest chain the measured costs ever pick, not 15.
    from eagle_harness.core.chain_width import save_accept_profile
    from tests.test_chain_width import _table, write_tables

    write_tables(str(tmp_path), {1: _table(1, lambda w: 5000.0 + w, 20.0)})
    save_accept_profile(str(tmp_path), 1000, [900 - 50 * d for d in range(7)])  # measured up to width 8
    chain = {"mode": "serve", "intensity": "chain_intensity", "data_path": str(tmp_path)}
    config = make_spec(chain)
    assert config.num_speculative_tokens_per_batch_size[0] == (1, 512, 7)
    assert config.num_speculative_tokens == 7
    # A config re-created with the derived K (e.g. copied to another process) still validates.
    again = make_spec(
        chain,
        num_speculative_tokens=7,
        num_speculative_tokens_per_batch_size=config.num_speculative_tokens_per_batch_size,
    )
    assert again.num_speculative_tokens == 7


def test_served_costs_choose_no_drafts_without_overreserving(make_spec, tmp_path):
    from eagle_harness.core.chain_width import save_accept_profile, save_round_times

    save_accept_profile(str(tmp_path), 100, [90, 80, 70])
    save_round_times(
        str(tmp_path),
        [
            {"batch_size": 1, "width": 1, "round_us": 1000, "count": 10},
            {"batch_size": 1, "width": 4, "round_us": 1200, "count": 10},
            {"batch_size": 512, "width": 1, "round_us": 1000, "count": 10},
            {"batch_size": 512, "width": 4, "round_us": 4000, "count": 10},
        ],
    )
    config = make_spec({"mode": "serve", "intensity": "chain_intensity", "data_path": str(tmp_path)})
    assert config.num_speculative_tokens == 3
    schedule = config.num_speculative_tokens_per_batch_size
    assert next(k for first, last, k in schedule if first <= 1 <= last) == 3
    assert next(k for first, last, k in schedule if first <= 512 <= last) == 0


def test_static_mode_has_no_batch_schedule(make_spec):
    config = make_spec(STATIC)
    assert config.num_speculative_tokens == 31
    assert config.num_speculative_tokens_per_batch_size is None


def _tree_round(bs, width, round_us, accept):
    return {"batch_size": bs, "width": width, "round_us": round_us, "accept": accept, "count": 50}


TREE_ROUNDS = [
    _tree_round(8, 16, 12_500, 4.43),
    _tree_round(8, 4, 9_000, 2.9),
    _tree_round(64, 16, 47_900, 3.96),
    _tree_round(64, 4, 20_000, 2.9),
]


def test_measured_tree_rounds_narrow_only_the_losing_batch_sizes(make_spec, tmp_path):
    from eagle_harness.core.chain_width import merge_tree_rounds

    merge_tree_rounds(str(tmp_path), TREE_ROUNDS)
    tree = {"mode": "static", "node_top_k": 4, "tree_depth": 14, "max_verify_width": 16, "data_path": str(tmp_path)}
    config = make_spec(tree)
    schedule = config.num_speculative_tokens_per_batch_size
    assert schedule is not None, "measured rounds must give the tree a batch-size schedule"
    assert validate_and_normalize_dynamic_sd_schedule(schedule) == schedule
    k_at = lambda bs: next(k for first, last, k in schedule if first <= bs <= last)  # noqa: E731
    assert (k_at(1), k_at(8), k_at(64), k_at(512)) == (15, 15, 3, 3)
    assert config.num_speculative_tokens == 15
    # The same tree without measured rounds keeps one width (the release default).
    plain = make_spec({**tree, "data_path": str(tmp_path / "none")})
    assert plain.num_speculative_tokens_per_batch_size is None


def test_measured_tree_rounds_cap_the_serve_mode_buckets(make_spec, tmp_path):
    from eagle_harness.core.chain_width import merge_tree_rounds

    tree = {"mode": "serve", "node_top_k": 4, "tree_depth": 14, "max_verify_width": 16, "data_path": str(tmp_path)}
    unmeasured = make_spec(tree).num_speculative_tokens_per_batch_size
    merge_tree_rounds(str(tmp_path), TREE_ROUNDS)
    config = make_spec(tree)
    schedule = config.num_speculative_tokens_per_batch_size
    assert validate_and_normalize_dynamic_sd_schedule(schedule) == schedule

    def k_at(entries, bs):
        return next(k for first, last, k in entries if first <= bs <= last)

    # Below the first measured loss (batch 64) the buckets stand; from there width 4 caps them.
    for bs in (1, 2, 8, 16, 63):
        assert k_at(schedule, bs) == k_at(unmeasured, bs)
    assert {k_at(schedule, bs) for bs in (64, 128, 512)} == {3}
    assert {k_at(unmeasured, bs) for bs in (64, 128, 512)} != {3}
    assert config.num_speculative_tokens == max(k for _, _, k in schedule)


def test_user_schedule_wins(make_spec):
    mine = [(1, 4, 7)]
    assert make_spec(COST, num_speculative_tokens_per_batch_size=mine).num_speculative_tokens_per_batch_size == mine


def test_explicit_num_speculative_tokens_must_agree(make_spec):
    assert make_spec(COST, num_speculative_tokens=31).num_speculative_tokens == 31
    with pytest.raises(ValueError, match="disagrees"):
        make_spec(COST, num_speculative_tokens=8)


def test_typo_in_speculator_options_fails_at_config_time(make_spec):
    with pytest.raises(ValueError, match="tre_depth"):
        make_spec({**COST, "tre_depth": 3})


def test_lookahead_reaches_the_vllm_config(make_spec):
    config = make_spec(COST)
    assert VllmConfig.num_lookahead_tokens.fget(SimpleNamespace(speculative_config=config)) == 96


def test_the_method_name_is_unknown_before_the_plugin_runs(checkpoints, monkeypatch):
    monkeypatch.delitem(vllm_registry._CUSTOM_CONFIGS, METHOD_NAME, raising=False)
    with pytest.raises(ValueError, match=METHOD_NAME):
        SpeculativeConfig(
            method=METHOD_NAME,
            model=checkpoints.draft,
            target_model_config=checkpoints.target,
            target_parallel_config=_parallel_config(),
            speculator_options=STATIC,
        )


# ------------------------------------------------------------------ refusals
def test_vllm_refuses_options_the_method_does_not_list(make_spec):
    with pytest.raises(ValueError, match="draft_early_exit is not supported"):
        make_spec(STATIC, draft_early_exit=True)


@pytest.mark.parametrize(
    "options, fields, refused",
    [
        (CHAIN, {"enable_adaptive_verification": True}, "enable_adaptive_verification"),
        (STATIC, {"enable_adaptive_verification": True}, "enable_adaptive_verification"),
        (CHAIN, {"rejection_sample_method": "block"}, "rejection_sample_method='block'"),
        (STATIC, {"parallel": _parallel_config(pipeline_parallel_size=2)}, "pipeline_parallel_size > 1 in tree mode"),
        (
            STATIC,
            {"parallel": _parallel_config(tensor_parallel_size=2, decode_context_parallel_size=2)},
            "decode_context_parallel_size > 1 in tree mode",
        ),
        (STATIC, {"parallel": _parallel_config(enable_dbo=True)}, "microbatching"),
        (
            STATIC,
            {"parallel": _parallel_config(tensor_parallel_size=2, enable_batch_sharded_sampling=True)},
            "enable_batch_sharded_sampling in tree mode",
        ),
        (STATIC, {"draft_sample_method": "probabilistic"}, "draft_sample_method='probabilistic' in tree mode"),
        (STATIC, {"prefill_skip_draft_verification": True}, "prefill_skip_draft_verification in tree mode"),
    ],
)
def test_apply_options_refuses(make_spec, options, fields, refused):
    with pytest.raises(ValueError, match=f"{METHOD_NAME} does not support .*{refused}"):
        make_spec(options, **fields)


def test_trace_replay_is_refused(make_spec, checkpoints):
    target = copy.copy(checkpoints.target)
    target.enable_trace_replay = True
    with pytest.raises(ValueError, match="enable_trace_replay"):
        make_spec(CHAIN, target=target)


@pytest.mark.parametrize(
    "fields",
    [
        {"parallel": _parallel_config(pipeline_parallel_size=2)},
        {"draft_sample_method": "probabilistic"},
        {"prefill_skip_draft_verification": True},
    ],
)
def test_chains_serve_what_only_trees_refuse(make_spec, fields):
    make_spec(CHAIN, **fields)


def _resolved(spec, *, model_type="llama", is_moe=False, draft=None, **parallel):
    """``spec`` with another target text model type, MoE flag, draft config or target parallel config."""
    spec = copy.copy(spec)
    spec.target_model_config = SimpleNamespace(
        enable_trace_replay=False, is_moe=is_moe, hf_text_config=SimpleNamespace(model_type=model_type)
    )
    spec.target_parallel_config = _parallel_config(**parallel)
    if draft is not None:
        spec.draft_model_config = SimpleNamespace(hf_config=draft)
    return spec


@pytest.mark.parametrize("options", [CHAIN, STATIC], ids=["chain", "tree"])
def test_qwen4exp_targets_are_refused_by_model_type(make_spec, options, tmp_path):
    """Keyed on the resolved model type, so the ``Qwen4MoeForConditionalGeneration`` alias is refused too."""
    from vllm.transformers_utils.config import get_config

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]})
    )
    model_type = get_config(str(tmp_path), trust_remote_code=False).get_text_config().model_type
    assert model_type == "qwen4_exp_text"
    spec = make_spec(options)
    assert refused_settings(_resolved(spec)) == []
    refused = f"a Qwen4Exp target (model_type {model_type!r})"
    assert refused_settings(_resolved(spec, model_type=model_type)) == [refused]


def test_moe_targets_with_data_parallelism_refuse_a_schedule(make_spec):
    """vLLM drops a batch-size schedule there, which the speculator's cost tables and policy were sized from."""
    scheduled = make_spec(COST)
    assert scheduled.num_speculative_tokens_per_batch_size is not None
    assert refused_settings(_resolved(scheduled, is_moe=True, data_parallel_size=2))
    assert not refused_settings(_resolved(scheduled, is_moe=False, data_parallel_size=2))
    assert not refused_settings(_resolved(scheduled, is_moe=True))
    assert not refused_settings(_resolved(make_spec(STATIC), is_moe=True, data_parallel_size=2))


def test_prefill_skip_draft_verification_refuses_a_schedule(make_spec):
    """vLLM drops a batch-size schedule with ``prefill_skip_draft_verification``; a static chain has none to drop."""
    with pytest.raises(ValueError, match="prefill_skip_draft_verification with a batch-size schedule"):
        make_spec(COST | {"node_top_k": 1}, prefill_skip_draft_verification=True)
    assert make_spec(CHAIN, prefill_skip_draft_verification=True).prefill_skip_draft_verification


@pytest.mark.parametrize(
    "parallel",
    [
        {"tensor_parallel_size": 4},
        {"tensor_parallel_size": 4, "enable_expert_parallel": True},
        {"data_parallel_size": 2},
        {"data_parallel_size": 2, "enable_expert_parallel": True},
        {"tensor_parallel_size": 2, "data_parallel_size": 2, "enable_expert_parallel": True},
        {"prefill_context_parallel_size": 2, "enable_expert_parallel": True},
    ],
    ids=["tp", "tp-ep", "dp", "dp-ep", "tp-dp-ep", "pcp-ep"],
)
def test_latent_moe_drafts_are_refused_exactly_on_all2all_kernels(make_spec, parallel):
    """Matches vLLM's own rule (``FusedMoEParallelConfig.use_all2all_kernels``) for the MoE built on these sizes; tree
    mode also refuses data parallelism."""
    import transformers
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    config = _parallel_config(**parallel)
    tp, dp, pcp = config.tensor_parallel_size, config.data_parallel_size, config.prefill_context_parallel_size
    use_ep = dp * pcp * tp > 1 and config.enable_expert_parallel
    moe = FusedMoEParallelConfig(
        tp_size=1 if use_ep else tp,
        pcp_size=pcp,
        dp_size=dp,
        ep_size=tp if use_ep else 1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=tp if config.use_sequence_parallel_moe else 1,
        use_ep=use_ep,
        all2all_backend=config.all2all_backend,
        enable_eplb=False,
    )
    spec, draft = make_spec(CHAIN), transformers.LlamaConfig(**NEMOTRON35_DRAFT)
    assert bool(refused_settings(_resolved(spec, draft=draft, **parallel))) == moe.use_all2all_kernels
    assert not refused_settings(_resolved(spec, **parallel))  # a dense draft runs no MoE collectives
    # Tree drafters of data-parallel ranks do not run in step, so tree mode refuses the MoE's gathers across them too.
    tree = refused_settings(_resolved(make_spec(STATIC), draft=draft, **parallel))
    in_tree = "a latent-MoE draft with data_parallel_size > 1 in tree mode" in tree
    assert in_tree == (config.data_parallel_size > 1)
    assert bool(tree) == (in_tree or moe.use_all2all_kernels)
    # A chain still serves data parallelism, but not with prefill_skip_draft_verification.
    skip = make_spec(CHAIN, prefill_skip_draft_verification=True)
    in_chain = "a latent-MoE draft with data_parallel_size > 1 and prefill_skip_draft_verification"
    assert (in_chain in refused_settings(_resolved(skip, draft=draft, **parallel))) == (config.data_parallel_size > 1)
    assert in_chain not in refused_settings(_resolved(skip, **parallel))


@pytest.mark.parametrize(
    "change, refused",
    [
        ({}, None),
        ({"kv_transfer_config": object()}, "a KV connector or KV offloading"),
        ({"aux_output_config": SimpleNamespace(enabled=True)}, "auxiliary outputs"),
        ({"use_replayssm": True}, "ReplaySSM"),
        ({"cache_dtype": "fp8"}, "a quantized KV cache"),
        ({"cuda": False}, "a platform other than CUDA"),
    ],
)
def test_tree_engine_refusals(monkeypatch, change, refused):
    from vllm.platforms import current_platform

    monkeypatch.setattr(type(current_platform), "is_cuda", lambda self: change.get("cuda", True))
    config = SimpleNamespace(
        kv_transfer_config=change.get("kv_transfer_config"),
        aux_output_config=change.get("aux_output_config", SimpleNamespace(enabled=False)),
        cache_config=SimpleNamespace(
            use_replayssm=change.get("use_replayssm", False), cache_dtype=change.get("cache_dtype", "auto")
        ),
    )
    if refused is None:
        check_tree_engine(config)
    else:
        with pytest.raises(ValueError, match=f"does not support {refused}.* in tree mode"):
            check_tree_engine(config)


# ------------------------------------------------------------------ hook map
def test_every_mapped_hook_exists_in_vllm():
    from eagle_harness.vllm.adapter import missing_hooks

    assert missing_hooks() == []


def test_register_refuses_a_vllm_without_a_mapped_hook(monkeypatch):
    from eagle_harness.vllm import adapter

    monkeypatch.setattr(
        adapter, "HOOK_MAP", adapter.HOOK_MAP + (adapter.HookUse("x", "vllm.config:NoSuchHook", "gpu"),)
    )
    assert adapter.missing_hooks() == ["vllm.config:NoSuchHook"]
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger("eagle_harness.compat").addHandler(handler)  # the plugin's loggers may not propagate to root
    try:
        assert plugin.register() is False
    finally:
        logging.getLogger("eagle_harness.compat").removeHandler(handler)
    (message,) = [r.getMessage() for r in records if r.levelno == logging.ERROR]
    assert f"vllm {vllm.__version__} lacks 1 of the hooks it needs (vllm.config:NoSuchHook)" in message
    assert "Fix: install vllm with the eagle-harness hooks" in message


def test_hook_map_statuses_are_known():
    assert {use.status for use in HOOK_MAP} == {"cpu", "gpu", "none"}
    assert all(not use.hook for use in HOOK_MAP if use.status == "none")


# ------------------------------------------------------------------ skeleton honesty
SPECULATOR_HOOKS = ("custom_sampler", "prepare_verify_inputs")


@pytest.mark.parametrize("name", SPECULATOR_HOOKS)
def test_speculator_hooks_match_the_vllm_signatures(name):
    from eagle_harness.vllm.speculator import HarnessSpeculator

    ours = inspect.signature(getattr(HarnessSpeculator, name)).parameters
    theirs = inspect.signature(getattr(BaseSpeculator, name)).parameters
    assert list(ours) == list(theirs)
    # vLLM's own speculators between ours and the base must not depend on these hooks (ours does not call super)
    between = HarnessSpeculator.__mro__[1 : HarnessSpeculator.__mro__.index(BaseSpeculator)]
    assert not [cls.__name__ for cls in between if name in vars(cls)]


def test_no_hook_of_an_older_vllm_is_left():
    from eagle_harness.vllm.speculator import HarnessSpeculator

    assert not {"make_rejection_sampler", "post_accept"} & set(vars(HarnessSpeculator))


def _runner_calls(method: str) -> list[tuple[int, str]]:
    """``(line, callee)`` of every call in ``GPUModelRunner.<method>``, in source order (the module is parsed, not
    imported: it needs a GPU)."""
    from importlib.util import find_spec

    tree = ast.parse(Path(find_spec("vllm.v1.worker.gpu.model_runner").origin).read_text())
    (runner,) = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GPUModelRunner"]
    (function,) = [node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name == method]
    return sorted((node.lineno, ast.unparse(node.func)) for node in ast.walk(function) if isinstance(node, ast.Call))


def _first(calls: list[tuple[int, str]], callee: str) -> int:
    lines = [line for line, name in calls if name == callee]
    assert lines, f"vLLM's runner no longer calls {callee}"
    return lines[0]


def test_vllm_runner_calls_the_verify_hooks_at_their_seams():
    """The tree verify relies on where vLLM's runner calls the speculator: the speculator's sampler only when no
    model state supplies one, in place of the default rejection sampler; the staging after the forward's inputs
    (M-RoPE positions included) exist and before it runs; one rejection sampler call per step (the accepted-path
    commit runs inside it), before the sampled tokens are post-processed."""
    calls = _runner_calls("_init_runtime_state")
    assert (
        _first(calls, "self.model_state.custom_sampler")
        < _first(calls, "self.speculator.custom_sampler")
        < _first(calls, "RejectionSampler")
    )
    calls = _runner_calls("execute_model")
    assert (
        _first(calls, "self.model_state.prepare_inputs")
        < _first(calls, "self.pp_handler.prepare_intermediate_tensors")
        < _first(calls, "self.speculator.prepare_verify_inputs")
        < _first(calls, "self.step_timing.forward_start")
    )
    assert [name for _, name in _runner_calls("sample")].count("self.rejection_sampler") == 1
    calls = _runner_calls("sample_tokens")
    assert _first(calls, "self.sample") < _first(calls, "self.postprocess_sampled")


def _layer(cls: type | str, **attrs):
    """A ``cls`` module with the attributes the tree verify checks read (vLLM's layers need a GPU and a model to
    build)."""
    cls = resolve_obj_by_qualname(cls) if isinstance(cls, str) else cls
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.__dict__.update(attrs)
    return layer


GDN = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn.QwenGatedDeltaNetAttention"
MAMBA2 = "vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2"
MAMBA_LIKE = {"conv_kernel_size": 4, "get_state_dtype": lambda: (BF16, torch.float32)}  # a supported GDN / Mamba2


def _gdn(**attrs):
    return _layer(GDN, **{"head_k_dim": 128, "beta_scale": 1.0} | MAMBA_LIKE | attrs)


def _mamba2(**attrs):
    return _layer(MAMBA2, **MAMBA_LIKE | attrs)


def _attention(impl_cls: str = "eagle_harness.vllm.tree_attention.TreeFlashAttentionImpl", sliding_window=None, **impl):
    attn_impl = object.__new__(resolve_obj_by_qualname(impl_cls))
    attn_impl.__dict__.update(
        {"logits_soft_cap": 0, "sinks": None, "alibi_slopes": None, "kv_cache_dtype": "auto"} | impl
    )
    return _layer("vllm.model_executor.layers.attention.Attention", impl=attn_impl, sliding_window=sliding_window)


def _target(*layers) -> torch.nn.Module:
    return torch.nn.Sequential(torch.nn.Linear(2, 2), *layers)


def test_tree_verify_is_attached_to_every_gdn_and_mamba2_layer():
    from vllm.model_executor.layers.mamba.verify_extension import LinearAttnVerifyExtension

    from eagle_harness.vllm.gdn_tree_verify import TreeVerify, attach_tree_verify

    gdn, mamba2, attn = _gdn(), _mamba2(), _attention()
    attach_tree_verify(_target(gdn, attn, mamba2, _gdn()))
    assert isinstance(gdn.verify_extension, TreeVerify) and isinstance(gdn.verify_extension, LinearAttnVerifyExtension)
    assert mamba2.verify_extension is gdn.verify_extension  # stateless: one instance serves every layer
    assert "verify_extension" not in vars(attn)
    assert type(gdn).verify_extension is None  # vLLM's default for any other model is untouched


@pytest.mark.parametrize(
    "layer, message",
    [
        (
            lambda: _layer(
                "vllm.model_executor.layers.mamba.gdn.olmo_gdn_linear_attn.OlmoHybridGatedDeltaNetAttention"
            ),
            "OlmoHybridGatedDeltaNetAttention (no tree verify)",
        ),
        (lambda: _layer("vllm.model_executor.layers.mamba.short_conv.ShortConv"), "ShortConv (no tree verify)"),
        (
            lambda: _attention("vllm.v1.attention.backends.flash_attn.FlashAttentionImpl"),
            "Attention (FlashAttentionImpl, not the tree attention",
        ),
        (lambda: _attention(sliding_window=4096), "Attention (sliding window)"),
        (lambda: _attention(logits_soft_cap=30.0), "Attention (logits soft cap)"),
        (lambda: _attention(sinks=torch.zeros(4)), "Attention (attention sinks)"),
        (lambda: _attention(alibi_slopes=torch.ones(4)), "Attention (ALiBi)"),
        (lambda: _attention(kv_cache_dtype="fp8"), "Attention (fp8 KV cache)"),
        (lambda: _gdn(beta_scale=2.0), "QwenGatedDeltaNetAttention (beta scale 2.0)"),
        (lambda: _gdn(head_k_dim=96), "QwenGatedDeltaNetAttention (key head dim 96, not a power of 2)"),
        (lambda: _gdn(conv_kernel_size=3), "QwenGatedDeltaNetAttention (conv width 3, not 4)"),
        (lambda: _mamba2(conv_kernel_size=3), "MambaMixer2 (conv width 3, not 4)"),
        (
            lambda: _mamba2(get_state_dtype=lambda: (torch.float32, torch.float32)),
            "MambaMixer2 (torch.float32 conv state, not 16-bit)",
        ),
        (lambda: _mamba2(get_state_dtype=lambda: (BF16, torch.int8)), "MambaMixer2 (torch.int8 state)"),
    ],
    ids=[
        "gdn subclass",
        "short conv",
        "backend",
        "sliding window",
        "soft cap",
        "sinks",
        "alibi",
        "fp8 kv",
        "beta scale",
        "key dim",
        "gdn conv width",
        "conv width",
        "fp32 conv",
        "int8 state",
    ],
)
def test_tree_mode_refuses_target_layers_the_tree_verify_does_not_cover(layer, message):
    """vLLM's own kernels (or the tree kernels on what they ignore) would verify every tree wrongly, so the target is
    refused at load, before any layer gets the extension."""
    from eagle_harness.vllm.gdn_tree_verify import attach_tree_verify

    gdn = _gdn()
    with pytest.raises(NotImplementedError, match="cannot verify the target's") as error:
        attach_tree_verify(_target(gdn, _attention(), _mamba2(), layer()))
    assert message in str(error.value) and "use chain mode" in str(error.value)
    assert "verify_extension" not in vars(gdn)


def test_draft_aux_norms_run_on_the_kernel_ops(monkeypatch):
    """``combine_hidden_states`` (called eagerly by the draft prefill) runs inside ``_kernel_ops``, so the per-chunk
    RMSNorms dispatch to vLLM's CUDA kernel rather than the native torch code."""
    import contextlib

    from eagle_harness.vllm import models

    events = []

    @contextlib.contextmanager
    def record():
        events.append("enter")
        yield
        events.append("exit")

    monkeypatch.setattr(models, "_kernel_ops", record)
    monkeypatch.setattr(
        models.Eagle3LlamaForCausalLM, "combine_hidden_states", lambda self, h: events.append("combine") or h
    )
    model = object.__new__(models.LlamaForCausalLMEagle4)
    hidden = object()
    assert model.combine_hidden_states(hidden) is hidden
    assert events == ["enter", "combine", "exit"]


@pytest.fixture
def unconfigured_vllm_logging(monkeypatch):
    """Logging as vLLM's CLI has it when it loads plugins (parser setup): nothing configured. Restores the loggers
    vLLM's configuration replaces."""
    import vllm.logger as vllm_logger

    loggers = [logging.getLogger(name) for name in ("eagle_harness", "vllm")]
    saved = [(logger.level, logger.propagate) for logger in loggers]
    for logger in loggers:
        monkeypatch.setattr(logger, "handlers", [])
        logger.setLevel(logging.NOTSET)
        logger.propagate = True
    monkeypatch.setattr(vllm_logger, "_last_configured_logging_config", None)
    factory = logging.getLogRecordFactory()
    yield
    logging.setLogRecordFactory(factory)
    for logger, (level, propagate) in zip(loggers, saved):
        logger.setLevel(level)
        logger.propagate = propagate


def test_tree_schedule_is_logged_through_vllm_logging_configured_after_plugin_load(unconfigured_vllm_logging, tmp_path):
    """vLLM's CLI loads plugins while it builds its parser and configures logging only after parsing; the tree
    schedule, resolved later, is logged at INFO through vLLM's handler with the rounds file's path, sha256 and widths."""
    import hashlib
    import io
    import shutil
    from importlib.resources import files

    from vllm.logger import configure_logging_from_args

    from eagle_harness.core.chain_width import TREE_ROUNDS_FILE
    from eagle_harness.vllm.config import measured_tree_schedule

    plugin._log_through_vllm()  # load_general_plugins() during parser setup
    configure_logging_from_args(SimpleNamespace())  # after parse_args()
    (handler,) = logging.getLogger("vllm").handlers
    stream = io.StringIO()
    handler.setStream(stream)
    rounds = tmp_path / TREE_ROUNDS_FILE
    rounds.parent.mkdir()
    shutil.copyfile(str(files("eagle_harness.core").joinpath("profiles/vllm-qwen38-tp4", TREE_ROUNDS_FILE)), rounds)
    parsed = parse_speculator_options(
        {"mode": "static", "node_top_k": 4, "tree_depth": 14, "max_verify_width": 16, "data_path": str(tmp_path)}
    )
    assert measured_tree_schedule(parsed) is not None
    (line,) = [line for line in stream.getvalue().splitlines() if "tree verify width per batch size" in line]
    assert " INFO " in line
    assert str(rounds) in line and hashlib.sha256(rounds.read_bytes()).hexdigest() in line
    assert "(1, 19, 16), (20, 512, 4)" in line  # the packaged schedule: 16 wide below batch 20, 4 from there


def test_bridge_keeps_a_users_own_logging(unconfigured_vllm_logging):
    ours = logging.getLogger("eagle_harness")
    own = logging.NullHandler()
    ours.addHandler(own)
    plugin._log_through_vllm()
    assert ours.handlers == [own] and ours.propagate


# A reduced-size Nemotron EAGLE-4 draft configuration with the same layer structures.
NEMOTRON35_DRAFT = dict(
    architectures=["LlamaForCausalLMEagle4"],
    num_hidden_layers=1,
    hidden_size=256,
    num_attention_heads=4,
    num_key_value_heads=4,
    intermediate_size=512,
    vocab_size=1000,
    efficient_lm_head_config={"type": "low_rank", "rank": 32, "num_candidates": 64},
    attn_norm=True,
    use_rope=False,
    layer_types=["sliding_attention"],
    sliding_window=64,
    hidden_act="relu2",
    enable_moe=True,
    moe_architecture="nemotron_latent_relu2",
    n_routed_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=64,
    moe_latent_size=32,
    n_shared_experts=1,
    moe_shared_expert_intermediate_size=128,
    scoring_func="sigmoid",
    topk_method="noaux_tc",
    routed_scaling_factor=5.0,
    norm_topk_prob=True,
    fc_norm=True,
    norm_output=True,
    eagle_config={"eagle_aux_hidden_state_layer_ids": [7, 47, 78]},
    max_position_embeddings=1048576,
)
NEMOTRON35_MAX_POSITIONS = 1048576


def test_base_layer_config_restores_after_constructor_failure():
    from eagle_harness.vllm.models import _base_layer_config

    config = SimpleNamespace(
        hidden_act="relu2",
        max_position_embeddings=4096,
        enable_moe=True,
        moe_architecture="nemotron_latent_relu2",
        use_rope=False,
    )
    original = vars(config).copy()
    with pytest.raises(RuntimeError, match="layer init failed"):
        with _base_layer_config(config):
            assert (config.hidden_act, config.max_position_embeddings) == ("silu", 1)
            raise RuntimeError("layer init failed")
    assert vars(config) == original


def test_vllm_builds_the_nemotron_draft_structures():
    """NoPE, attn_norm and the latent ReLU^2 MoE are built on vLLM; a SwiGLU MoE and the sandwich norm are not."""
    import transformers

    from eagle_harness.vllm.models import _base_layer_config, check_supported, uses_rope

    config = transformers.LlamaConfig(**NEMOTRON35_DRAFT)
    check_supported(config)
    assert not uses_rope(config) and uses_rope(transformers.LlamaConfig())
    with _base_layer_config(config):  # vLLM's EAGLE-3 layer builds a SiLU MLP and a 1-position rotary placeholder
        assert (config.hidden_act, config.max_position_embeddings) == ("silu", 1)
    assert config.hidden_act == "relu2" and config.max_position_embeddings == NEMOTRON35_MAX_POSITIONS
    swiglu_moe = {**NEMOTRON35_DRAFT, "moe_architecture": "sparse_swiglu", "hidden_act": "silu"}
    with pytest.raises(NotImplementedError, match="nemotron_latent_relu2"):
        check_supported(transformers.LlamaConfig(**swiglu_moe))
    with pytest.raises(NotImplementedError, match="enable_post_mlp_norm"):
        check_supported(transformers.LlamaConfig(**{**NEMOTRON35_DRAFT, "enable_post_mlp_norm": True}))


def test_attn_norm_modules_are_registered_on_the_draft_layer():
    """``eh_proj`` / ``pre_attention_layernorm`` must resolve to the registered submodules (a class-level ``None``
    default once shadowed them and the compiled prefill fed the 2H input to the H-wide qkv projection)."""
    import torch

    from eagle_harness.vllm.models import _Eagle4DecoderLayer

    layer = _Eagle4DecoderLayer.__new__(_Eagle4DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.eh_proj = layer.pre_attention_layernorm = None  # as _build_structures starts
    assert layer.eh_proj is None
    proj = torch.nn.Linear(4, 2)
    layer.eh_proj = proj
    assert layer.eh_proj is proj and dict(layer.named_children())["eh_proj"] is proj


def test_nemotron_draft_runs_its_shared_expert_inline(monkeypatch):
    """The draft's latent MoE replays inside the depth-stop conditional graphs, which cannot join the shared expert's
    auxiliary stream."""
    from types import SimpleNamespace

    import torch

    from eagle_harness.vllm import models

    calls = []
    shared = SimpleNamespace(disable_aux_stream=lambda: calls.append("disabled"))
    mlp = torch.nn.Module()
    mlp.experts = SimpleNamespace(shared_experts=shared)
    monkeypatch.setattr(models, "_latent_moe", lambda *args: mlp)
    model = models.LlamaForCausalLMEagle4.__new__(models.LlamaForCausalLMEagle4)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=4, enable_moe=True, moe_architecture=models.LATENT_MOE)
    model.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.self_attn = SimpleNamespace(attn=SimpleNamespace(layer_name="model.layers.0.self_attn.attn"))
    model.model.layers = torch.nn.ModuleList([layer])
    model._build_structures(None)
    assert calls == ["disabled"] and layer.mlp is mlp
