# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The ``eagle_harness`` method in vLLM's ``SpeculatorConfig`` registry (registered by :mod:`.plugin`).

:class:`HarnessSpeculatorConfig` is based on vLLM's EAGLE-3 config, so vLLM sets ``method`` to ``eagle3``, keeps
``eagle_harness`` in ``custom_method``, and loads the draft checkpoint as for EAGLE-3. The harness's own setup
(:mod:`eagle_harness.vllm.config`) replaces EAGLE-3's draft config rewrite and its K, and refuses unsupported settings.
vLLM imports this module in every process, so it does not import the speculator.
"""

from __future__ import annotations

from typing import Any

from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig

from eagle_harness.vllm import config as harness


class HarnessSpeculatorConfig(Eagle3SpeculatorConfig):
    speculator_class = "eagle_harness.vllm.speculator.HarnessSpeculator"
    supported_options = frozenset({"speculator_options"})
    supports_watermarking = False

    @classmethod
    def configure(cls, spec: Any) -> None:
        if spec.model is None:
            raise ValueError(f"speculative method {harness.METHOD_NAME!r} needs the draft checkpoint as `model`.")
        super().configure(spec)

    @classmethod
    def adapt_draft_model_config(cls, spec: Any) -> None:
        harness.adapt_draft_hf_config(spec)

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: Any) -> None:
        harness.resolve_num_speculative_tokens(spec)

    @classmethod
    def apply_options(cls, spec: Any) -> None:
        if refused := harness.refused_settings(spec):
            raise ValueError(f"{harness.METHOD_NAME} does not support {'; '.join(refused)}.")

    @classmethod
    def supports_draft_eplb(cls, draft_model_config: Any) -> bool:
        return False

    @property
    def uses_aux_hidden_states(self) -> bool:
        return True

    @property
    def num_lookahead_tokens(self) -> int:
        return harness.num_lookahead_tokens(self.spec_config)


def check_tree_engine(vllm_config: Any) -> None:
    """Refuses the engine settings a tree verify does not cover that only the ``VllmConfig`` carries."""
    from vllm.platforms import current_platform
    from vllm.v1.kv_cache_interface import is_quantized_kv_cache

    checks = [
        (vllm_config.kv_transfer_config is not None, "a KV connector or KV offloading"),
        (vllm_config.aux_output_config.enabled, "auxiliary outputs (aux_output_config)"),
        (vllm_config.cache_config.use_replayssm, "ReplaySSM (use_replayssm)"),
        (is_quantized_kv_cache(vllm_config.cache_config.cache_dtype), "a quantized KV cache"),
        (not current_platform.is_cuda(), "a platform other than CUDA"),
    ]
    if refused := [setting for refused, setting in checks if refused]:
        raise ValueError(f"{harness.METHOD_NAME} does not support {'; '.join(refused)} in tree mode.")
