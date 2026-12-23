# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Which vLLM hook carries which :class:`EngineAdapter` need (``eagle_core_map.md`` section 3).

:func:`missing_hooks` lists the named hooks the running vLLM lacks: the plugin refuses to register on such a vLLM
(``plugin.register``) and the CPU tests fail on it, so a vLLM refactor that drops a hook fails at load time and in
tests instead of in a GPU run. ``status`` is where the harness side
stands: ``cpu`` (implemented, CPU-tested), ``gpu`` (implemented, tested in GPU
jobs only), ``none`` (vLLM offers no hook; see VLLM_HOOKS.md open questions).
"""

from __future__ import annotations

import importlib
from typing import NamedTuple, Tuple


class HookUse(NamedTuple):
    need: str  # EngineAdapter method or engine-facing need
    hook: str  # "module:attribute[.attribute]" in vLLM, or "" when vLLM has none
    status: str


_SPEC = "vllm.v1.worker.gpu.spec_decode"
_VERIFY_EXTENSION = "vllm.model_executor.layers.mamba.verify_extension:LinearAttnVerifyExtension"

HOOK_MAP: Tuple[HookUse, ...] = (
    HookUse("algorithm registration", f"{_SPEC}.speculator_config:register_speculative_method", "cpu"),
    HookUse("EAGLE-3 draft setup the method builds on", f"{_SPEC}.eagle.config:Eagle3SpeculatorConfig", "cpu"),
    HookUse("H11 opaque algorithm config", "vllm.config.speculative:SpeculativeConfig.speculator_options", "cpu"),
    HookUse(
        "draft config (aux layer ids)",
        f"{_SPEC}.speculator_config:DraftModelSpeculatorConfig.adapt_draft_model_config",
        "cpu",
    ),
    HookUse(
        "max tree budget / per-batch K",
        f"{_SPEC}.speculator_config:DraftModelSpeculatorConfig.resolve_num_speculative_tokens",
        "cpu",
    ),
    HookUse(
        "per-batch K schedule", "vllm.config.speculative:SpeculativeConfig.num_speculative_tokens_per_batch_size", "cpu"
    ),
    HookUse("refused settings", f"{_SPEC}.speculator_config:SpeculatorConfig.apply_options", "cpu"),
    HookUse("H5 KV headroom (lookahead)", f"{_SPEC}.speculator_config:SpeculatorConfig.num_lookahead_tokens", "cpu"),
    HookUse("draft + KV slots (draft_forward, alloc_slots)", f"{_SPEC}.speculator:DraftModelSpeculator.propose", "gpu"),
    HookUse(
        "target_verify positions and tree mask (H9)", f"{_SPEC}.speculator:BaseSpeculator.prepare_verify_inputs", "gpu"
    ),
    HookUse(
        "verify accept (device_accept) and the accepted-path KV / state commit",
        f"{_SPEC}.speculator:BaseSpeculator.custom_sampler",
        "gpu",
    ),
    HookUse("H10 GDN tree verify of the spec-decode rows", f"{_VERIFY_EXTENSION}.forward_spec_rows", "gpu"),
    HookUse("H10 Mamba2 tree verify of the decode rows", f"{_VERIFY_EXTENSION}.forward_mamba2_spec_rows", "gpu"),
    HookUse(
        "verify extension of a GDN layer",
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn:QwenGatedDeltaNetAttention.verify_extension",
        "gpu",
    ),
    HookUse(
        "verify extension of a Mamba2 layer",
        "vllm.model_executor.layers.mamba.mamba_mixer2:MambaMixer2.verify_extension",
        "gpu",
    ),
    HookUse(
        "latent-MoE draft shared expert inline (conditional CUDA graphs)",
        "vllm.model_executor.layers.fused_moe.runner.shared_experts:SharedExperts.disable_aux_stream",
        "gpu",
    ),
    HookUse(
        "tree attention backend (H9 plan)", "vllm.v1.attention.backends.registry:AttentionBackendEnum.CUSTOM", "gpu"
    ),
    HookUse("H2 request admission (no logprobs, text only)", "", "none"),
    HookUse("H1 worker idle / batch released (deferred frees)", "", "none"),
)


def missing_hooks() -> list[str]:
    """The ``HOOK_MAP`` hooks this vLLM does not have (empty: every hook the harness uses is there)."""
    return [use.hook for use in HOOK_MAP if use.hook and not _exists(use.hook)]


def _exists(path: str) -> bool:
    module_name, _, attr_path = path.partition(":")
    try:
        obj = importlib.import_module(module_name)
    except ImportError:
        return False
    for part in attr_path.split("."):
        if hasattr(obj, part):
            obj = getattr(obj, part)
        else:  # a dataclass / pydantic field without a class-level default still counts
            return part in getattr(obj, "__dataclass_fields__", {}) or part in getattr(obj, "model_fields", {})
    return True
