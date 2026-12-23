# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The Nemotron latent-MoE draft MLP on vLLM: built as vLLM's own ``NemotronHMoE`` (CPU), and replayable inside a CUDA
graph conditional node, as the depth-stop draft growth captures it (GPU)."""

import inspect
import os
from types import SimpleNamespace

import pytest
import torch
import transformers

pytest.importorskip("vllm")

from eagle_harness.vllm import models

NEMOTRON_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "golden", "nemotron35_super_eagle4_draft_config.json")


def test_the_latent_moe_is_vllms_nemotron_block(monkeypatch):
    import vllm.models.nemotron_h.common.model as nemotron

    signature, built = inspect.signature(nemotron.NemotronHMoE), []
    monkeypatch.setattr(nemotron, "NemotronHMoE", lambda *args, **kwargs: built.append(signature.bind(*args, **kwargs)))
    parallel = SimpleNamespace()
    models._latent_moe(
        transformers.LlamaConfig.from_json_file(NEMOTRON_CONFIG_PATH),
        SimpleNamespace(parallel_config=parallel),
        "model.layers.0.mlp",
    )
    (args,) = built
    config = args.arguments["config"]
    assert args.arguments["parallel_config"] is parallel and args.arguments["prefix"] == "model.layers.0.mlp"
    assert args.arguments["quant_config"] is None
    assert (config.n_routed_experts, config.moe_latent_size, config.mlp_hidden_act) == (512, 1024, "relu2")


@pytest.fixture
def one_rank(tmp_path):
    """vLLM's process groups and MoE workspace for one GPU, under a current ``VllmConfig``."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import cleanup_dist_env_and_memory, init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    config = VllmConfig()
    config.compilation_config.static_forward_context = {}
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0, distributed_init_method=f"file://{tmp_path / 'store'}", backend="nccl"
        )
        initialize_model_parallel(1, 1)
        init_workspace_manager(torch.device("cuda"))
        try:
            yield config
        finally:
            reset_workspace_manager()
            cleanup_dist_env_and_memory()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vLLM's fused MoE needs a GPU")
def test_latent_moe_draft_mlp_replays_in_conditional_graph(one_rank):
    """With its shared expert inline (as the draft builds it), the latent MoE captured in a conditional node the way
    the tree drafter captures one computes the eager output when the condition holds and nothing when it does not.

    The drafter runs each conditional body on its own stream entered with ``torch.cuda.stream``. vLLM's router gate
    (``GateLinear``) computes wrongly in a body captured on the node's own child stream, so the test goes through
    ``TreeDrafter._capture_if`` rather than capturing the body itself."""
    from vllm.forward_context import set_forward_context
    from vllm.utils.torch_utils import set_default_torch_dtype

    from eagle_harness.vllm.tree_drafter import TreeDrafter

    if not hasattr(torch.cuda.CUDAGraph(), "begin_capture_to_if_node"):
        pytest.skip("needs conditional CUDA graph nodes")
    config = transformers.LlamaConfig.from_json_file(NEMOTRON_CONFIG_PATH)
    tiny = {
        "hidden_size": 128,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_latent_size": 64,
        "moe_intermediate_size": 128,
        "moe_shared_expert_intermediate_size": 128,
    }
    for key, value in tiny.items():
        setattr(config, key, value)
    torch.manual_seed(0)
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        mlp = models._latent_moe(config, one_rank, "model.layers.0.mlp")
    for param in mlp.parameters():
        param.data.normal_(0.0, 0.05)
    for module in mlp.modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None and hasattr(quant_method, "process_weights_after_loading"):
            quant_method.process_weights_after_loading(module)
    mlp.experts.shared_experts.disable_aux_stream()

    x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    go = torch.ones((), dtype=torch.bool, device="cuda")
    drafter = SimpleNamespace(_go=go, _conditional_stream=torch.cuda.Stream(), device=go.device)
    out = torch.zeros_like(x)
    graph = torch.cuda.CUDAGraph()
    with set_forward_context(None, one_rank, num_tokens=x.shape[0]):
        want = mlp(x).clone()  # eager first, as the draft's first round of a shape runs
        with torch.cuda.graph(graph), TreeDrafter._capture_if(drafter, graph):
            out.copy_(mlp(x))
    graph.replay()
    torch.testing.assert_close(out, want, rtol=0, atol=0)
    assert want.abs().sum() > 0
    go.zero_()
    out.fill_(-1.0)
    graph.replay()
    assert torch.equal(out, torch.full_like(out, -1.0))
