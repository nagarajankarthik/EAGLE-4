# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""``HarnessSpeculator`` at vLLM's speculator seams (CPU): the sampler hook and its accepted-path commit, the verify
staging, the draft prefill's ``skip_sample``, the tree verify's attach at load, the tree-mode graph managers and the
strided-kernel-block refusal."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm.v1.worker.gpu.spec_decode.speculator_config")

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import SpeculatorCudaGraphManager
from vllm.v1.worker.utils import AttentionGroup

from eagle_harness.vllm import speculator as module
from eagle_harness.vllm.speculator import HarnessSpeculator, check_contiguous_kernel_blocks
from eagle_harness.vllm.tree_accept import TreeRejectionSampler
from eagle_harness.vllm.verify_layout import TreeStore, VerifyStage

DEV = torch.device("cpu")
SLOTS, WIDTH = 4, 3
SPEC = SimpleNamespace(
    num_speculative_tokens=WIDTH - 1,
    enable_adaptive_verification=False,
    rejection_sample_method="standard",
    fly_entropy_threshold=0.3,
    fly_entropy_top_k=3,
)


def _speculator(tree: bool = True) -> HarnessSpeculator:
    speculator = HarnessSpeculator.__new__(HarnessSpeculator)
    speculator.tree_mode = tree
    speculator.speculative_config, speculator.device = SPEC, DEV
    speculator.store, speculator.stage = TreeStore(SLOTS, WIDTH, DEV), VerifyStage(SLOTS, 16, WIDTH, DEV)
    return speculator


def _defining(name: str) -> type:
    """The vLLM base class of ``HarnessSpeculator`` that defines ``name`` (the one ``super()`` reaches)."""
    return next(cls for cls in HarnessSpeculator.__mro__[1:] if name in vars(cls))


# ------------------------------------------------------------------ the sampler hook
def test_custom_sampler_supplies_the_tree_sampler_only_in_tree_mode():
    sampler = object()
    assert _speculator(tree=False).custom_sampler(sampler) is None
    speculator = _speculator()
    kept, rejection = speculator.custom_sampler(sampler)
    assert kept is sampler and isinstance(rejection, TreeRejectionSampler)
    assert speculator.rejection_sampler is rejection and rejection.sampler is sampler
    assert rejection.on_accept == speculator._commit_accepted


def test_the_commit_moves_only_a_verified_tree():
    speculator, calls = _speculator(), []
    bound = SimpleNamespace(
        kv=SimpleNamespace(compact=lambda *args: calls.append(("kv", args))),
        state=SimpleNamespace(commit=lambda *args: calls.append(("state", args))),
    )
    speculator._bind = lambda: bound
    batch = SimpleNamespace(
        idx_mapping=torch.tensor([2, 0]),
        query_start_loc=torch.tensor([0, 3, 6]),
        cu_num_logits=torch.tensor([0, 3, 6]),
        seq_lens=torch.tensor([9, 7]),
    )
    output = SimpleNamespace(sampled_token_ids=torch.ones(2, WIDTH, dtype=torch.int64))
    speculator.stage.active = False
    speculator._commit_accepted(batch, output)
    assert speculator.sampled_tokens is output.sampled_token_ids and calls == []
    speculator.stage.active = True
    speculator._commit_accepted(batch, output)
    (_, kv), (_, state) = calls
    store = speculator.store
    assert kv[0] is batch.idx_mapping and kv[4] is store.path and kv[5] is store.path_len
    assert state[0] is batch.idx_mapping and state[1] is store.path and state[2] is store.path_len


# ------------------------------------------------------------------ verify staging
def _verify_batch(**overrides) -> SimpleNamespace:
    positions = torch.arange(6) + 40
    batch = {
        "num_draft_tokens_per_req": np.array([2, 2]),
        "has_prefill": False,
        "has_structured_output_reqs": False,
        "idx_mapping": torch.tensor([1, 3], dtype=torch.int32),
        "idx_mapping_np": np.array([1, 3]),
        "query_start_loc": torch.tensor([0, 3, 6], dtype=torch.int32),
        "cu_num_logits": torch.tensor([0, 3, 6], dtype=torch.int32),
        "positions": positions,
        "num_reqs": 2,
        "num_tokens": 6,
    }
    return SimpleNamespace(**{**batch, **overrides})


@pytest.mark.parametrize(
    ("overrides", "reads_prefix", "tree"),
    [
        ({}, False, True),
        ({"has_structured_output_reqs": True}, False, False),  # vLLM's grammar masks are a chain's
        ({}, True, False),
        ({"num_draft_tokens_per_req": np.array([2, 0])}, False, False),
        ({"has_prefill": True}, False, False),
    ],
)
def test_a_batch_is_staged_as_trees_only_when_every_row_can_be_verified_as_one(overrides, reads_prefix, tree):
    speculator, staged = _speculator(), []
    speculator.stage = SimpleNamespace(width=WIDTH, stage=lambda *args, **kwargs: staged.append(kwargs))
    speculator.rejection_sampler = SimpleNamespace(reads_draft_prefix=lambda idx_mapping_np: reads_prefix)
    speculator.sampled_tokens = torch.zeros(2, WIDTH)
    batch = _verify_batch(**overrides)
    speculator.prepare_verify_inputs(batch, {"positions": batch.positions}, dummy_run=False)
    assert staged == [{"tree": tree, "model_positions": None}]
    assert speculator.sampled_tokens is None  # a step whose drafts are not verified leaves nothing to chainize


def test_a_dummy_run_keeps_the_last_verified_tokens():
    speculator = _speculator()
    speculator.stage = SimpleNamespace(width=WIDTH, stage=lambda *args, **kwargs: None)
    speculator.sampled_tokens = sampled = torch.zeros(2, WIDTH)
    batch = _verify_batch()
    speculator.prepare_verify_inputs(batch, {"positions": batch.positions}, dummy_run=True)
    assert speculator.sampled_tokens is sampled


# ------------------------------------------------------------------ draft prefill
def test_vllms_draft_prefill_skips_sampling_without_drafts():
    """The harness fakes vLLM's draft-prefill call below; this pins the call it fakes."""
    source = textwrap.dedent(inspect.getsource(_defining("propose").propose))
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._prefill"
    ]
    assert [{kw.arg: ast.unparse(kw.value) for kw in call.keywords}.get("skip_sample") for call in calls] == [
        "num_speculative_tokens == 0"
    ]
    assert "skip_sample" in inspect.signature(_defining("_prefill")._prefill).parameters


def test_chain_mode_forwards_skip_sample(monkeypatch):
    seen = []
    monkeypatch.setattr(_defining("_prefill"), "_prefill", lambda self, *args, **kwargs: seen.append(kwargs))
    _speculator(tree=False)._prefill(2, 6, None, None, None, skip_sample=True)
    assert seen == [{"skip_sample": True}]


def _tree_prefill_speculator(seeded: list) -> HarnessSpeculator:
    speculator = _speculator()
    speculator.last_token_indices = torch.tensor([2, 5, 0, 0])
    speculator._run_model = lambda num_tokens, *args, **kwargs: (torch.ones(num_tokens, 8), torch.zeros(num_tokens, 8))
    speculator.model = SimpleNamespace(
        candidate_topk=lambda normed, k: (torch.ones(normed.shape[0], k), torch.zeros(normed.shape[0], k))
    )
    speculator.options = SimpleNamespace(node_top_k=2)
    speculator.drafter = SimpleNamespace(seed=lambda num_reqs, *args: seeded.append(num_reqs), min_gain=None)
    return speculator


@pytest.mark.parametrize("count", [0, 2])
def test_tree_propose_on_the_eager_prefill_path(monkeypatch, count):
    """vLLM's non-FULL draft prefill calls ``_prefill(skip_sample=steps == 0)``: a round without drafts only writes the
    draft's KV; a round with drafts seeds the tree from the prefill and grows it."""
    seeded, grown, steps = [], [], []

    def vllm_propose(self, input_batch, attn_metadata, slot_mappings, *args):
        num_speculative_tokens = args[-1]
        steps.append(num_speculative_tokens)
        self._prefill(
            input_batch.num_reqs,
            input_batch.num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp=None,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            mm_inputs=None,
            skip_sample=num_speculative_tokens == 0,
        )

    monkeypatch.setattr(_defining("propose"), "propose", vllm_propose)
    speculator = _tree_prefill_speculator(seeded)
    speculator.num_speculative_steps = WIDTH - 1
    speculator.recorder, speculator.sampled_tokens = None, None
    speculator.draft_tokens = torch.zeros(SLOTS, WIDTH - 1, dtype=torch.int64)
    speculator._bound = SimpleNamespace(draft_group=0)
    speculator.block_tables = SimpleNamespace(input_block_tables=[torch.zeros(SLOTS, 4, dtype=torch.int32)])
    tokens, parent_rows = torch.tensor([[11, 12], [13, 14]]), torch.tensor([[-1, 0, 0], [-1, 0, 1]], dtype=torch.int32)

    def grow_and_select(num_reqs, count, committed, table):
        grown.append((num_reqs, count, committed.tolist()))
        return tokens[:, :count], parent_rows[:, : count + 1]

    speculator.drafter.grow_and_select = grow_and_select
    batch = SimpleNamespace(
        num_reqs=2, num_tokens=6, idx_mapping=torch.tensor([1, 3]), seq_lens=torch.tensor([20, 30], dtype=torch.int32)
    )
    num_rejected = torch.tensor([1, 0], dtype=torch.int32)
    hidden = torch.zeros(6, 8)
    zeros = torch.zeros(SLOTS)
    drafts = speculator.propose(
        batch, None, None, hidden, None, None, num_rejected, zeros, zeros, zeros, zeros, num_speculative_tokens=count
    )
    assert steps == [min(count, 1)]
    if count == 0:
        assert seeded == [] and grown == [] and (drafts == -1).all()
    else:
        assert seeded == [2] and grown == [(2, count, [19, 30])]
        assert drafts.tolist() == tokens.tolist()
        assert speculator.store.parents[[1, 3]].tolist() == parent_rows.tolist()


def test_tree_prefill_seeds_the_drafter_unless_told_to_skip_sampling():
    seeded = []
    speculator = _tree_prefill_speculator(seeded)
    speculator._prefill(2, 6, None, None, None, skip_sample=True)
    assert seeded == []
    speculator._prefill(2, 6, None, None, None)
    assert seeded == [2]


# ------------------------------------------------------------------ loading
@pytest.mark.parametrize("tree", [True, False])
def test_the_tree_verify_is_attached_to_the_target_in_tree_mode_only(monkeypatch, tree):
    attached, target = [], object()

    class Built(Exception):
        pass

    def drafter(*args, **kwargs):
        raise Built  # the drafter needs a real draft model; the attach must already have run

    monkeypatch.setattr(_defining("load_model"), "load_model", lambda self, target_model: None)
    monkeypatch.setattr(module, "attach_tree_verify", attached.append)
    monkeypatch.setattr(module, "TreeDrafter", drafter)
    speculator = _speculator(tree)
    speculator.options = SimpleNamespace(
        harness=SimpleNamespace(data_path=None), depth_stop_gain=None, node_top_k=4, tree_depth=3
    )
    speculator.draft_attn_layer_names = {"draft.attn"}
    speculator.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"draft.attn": object()})
    )
    speculator.max_num_reqs, speculator.model = 4, object()
    if tree:
        with pytest.raises(Built):
            speculator.load_model(target)
    else:
        speculator.load_model(target)
    assert attached == ([target] if tree else [])


# ------------------------------------------------------------------ graph managers
def test_tree_mode_replaces_the_draft_decode_graphs_and_needs_its_own_sampler(monkeypatch):
    built = []

    class Manager:
        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))

    monkeypatch.setattr(_defining("init_cudagraph_manager"), "init_cudagraph_manager", lambda self, mode: None)
    monkeypatch.setattr(module, "SpeculatorCudaGraphManager", Manager)
    speculator = _speculator()
    speculator.vllm_config, speculator.max_num_reqs = SimpleNamespace(), 8
    speculator._groups = list
    speculator.drafter = SimpleNamespace()

    class DiffusionModelState:
        pass

    speculator.model_state, speculator.rejection_sampler = DiffusionModelState(), None
    with pytest.raises(ValueError, match="needs its own rejection sampler, but DiffusionModelState supplies"):
        speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)
    speculator.rejection_sampler = object()
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)
    ((args, kwargs),) = built
    assert args[2] == CUDAGraphMode.NONE and kwargs == {"decode_query_lens": {1: 8}}
    inspect.signature(SpeculatorCudaGraphManager).bind(*args, **kwargs)
    assert speculator.drafter.graphs


def test_each_kv_cache_allocation_is_bound_afresh(monkeypatch):
    """vLLM allocates a profiling KV cache, frees it and allocates the served one, calling ``init_cudagraph_manager``
    before each: nothing bound to the first may outlive it."""
    monkeypatch.setattr(_defining("init_cudagraph_manager"), "init_cudagraph_manager", lambda self, mode: None)
    monkeypatch.setattr(module, "SpeculatorCudaGraphManager", lambda *args, **kwargs: None)
    speculator = _speculator()
    speculator.vllm_config, speculator.max_num_reqs = SimpleNamespace(), 8
    speculator.drafter, speculator.rejection_sampler = SimpleNamespace(), object()
    gdn, gone = SimpleNamespace(prefix="model.layers.0.linear_attn"), SimpleNamespace(prefix="model.layers.4.mixer")
    speculator._groups = lambda: [(0, 16, [gdn]), (1, 16, [gone])]
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)
    profiling = speculator.stage.state_slots[gdn.prefix]
    speculator._bound = SimpleNamespace()  # bound to the profiling caches by a dummy round
    mamba2 = SimpleNamespace(prefix="model.layers.2.mixer")
    speculator._groups = lambda: [(0, 16, [mamba2]), (1, 16, [gdn])]  # the served layout
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)
    assert speculator._bound is None
    assert set(speculator.stage.state_slots) == {gdn.prefix, mamba2.prefix}
    assert speculator.stage.state_slots[gdn.prefix] is not profiling


# ------------------------------------------------------------------ kernel blocks
def _group(gid: int, stride: int) -> AttentionGroup:
    names = [f"model.layers.{gid}.self_attn.attn", f"model.layers.{gid + 4}.self_attn.attn"]
    return AttentionGroup(None, names, None, gid, kernel_block_size=16, kernel_block_stride=stride)


def test_strided_kernel_blocks_are_refused_with_the_group_named():
    check_contiguous_kernel_blocks([[_group(0, 0)], [_group(1, 0)]])
    with pytest.raises(NotImplementedError) as error:
        check_contiguous_kernel_blocks([[_group(0, 0)], [_group(2, 64)]])
    message = str(error.value)
    assert "KV cache group 2 (model.layers.2.self_attn.attn, 2 layers)" in message
    assert "16-token kernel blocks" in message and "kernel_block_stride 64" in message


def test_bind_checks_the_target_and_draft_groups():
    speculator = _speculator()
    speculator._bound, speculator._groups = None, list
    speculator.block_tables = SimpleNamespace(input_block_tables=[])
    speculator.target_attn_groups, speculator.attn_groups = [[_group(0, 0)]], [[_group(3, 8)]]
    with pytest.raises(NotImplementedError, match="KV cache group 3"):
        speculator._bind()


@pytest.mark.parametrize("tree", [True, False], ids=["tree", "chain"])
def test_capture_refuses_strided_kernel_blocks_at_startup_in_tree_mode(monkeypatch, tree):
    captured = []
    monkeypatch.setattr(_defining("capture"), "capture", lambda self: captured.append(self))
    speculator = _speculator(tree)
    speculator.target_attn_groups, speculator.attn_groups = [[_group(0, 0)]], [[_group(3, 8)]]
    if tree:
        with pytest.raises(NotImplementedError, match="KV cache group 3"):
            speculator.capture()
        assert not captured
    else:
        speculator.capture()
        assert captured == [speculator]
