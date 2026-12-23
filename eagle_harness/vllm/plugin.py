# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""vLLM plugin entry point (group ``vllm.general_plugins``, see pyproject.toml).

vLLM calls :func:`register` in every process (API server, engine core, workers)
before it resolves the speculative config. It registers the ``eagle_harness``
speculative method (:class:`~eagle_harness.vllm.speculator_config.HarnessSpeculatorConfig`), the EAGLE-4 draft
architecture and the tree attention backend (``CUSTOM``) through vLLM's public registries; it patches nothing.

On a vLLM that lacks a hook (:func:`eagle_harness.vllm.adapter.missing_hooks`) it registers nothing and logs an error
with the vLLM version, the missing hooks and the fix (:mod:`eagle_harness.compat`); it never raises, so installing this
package can never break a vLLM install.
"""

from __future__ import annotations

import logging

from eagle_harness.vllm.config import METHOD_NAME

logger = logging.getLogger(__name__)

SPECULATOR_CONFIG = "eagle_harness.vllm.speculator_config.HarnessSpeculatorConfig"
TREE_ATTENTION = "eagle_harness.vllm.tree_attention.TreeFlashAttentionBackend"
DRAFT_ARCHITECTURE = "LlamaForCausalLMEagle4"
DRAFT_MODEL = "eagle_harness.vllm.models:LlamaForCausalLMEagle4"


def register() -> bool:
    """Register the method and the draft model (idempotent). False if vLLM lacks the hooks."""
    from eagle_harness.compat import check_for_registration

    _log_through_vllm()
    if not check_for_registration("vllm"):
        return False

    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

    register_speculative_method(METHOD_NAME, SPECULATOR_CONFIG)

    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    register_backend(AttentionBackendEnum.CUSTOM, TREE_ATTENTION)  # ``--attention-backend CUSTOM``

    from vllm.model_executor.models.registry import ModelRegistry

    if DRAFT_ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(DRAFT_ARCHITECTURE, DRAFT_MODEL)
    if "Eagle3ForHarness" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("Eagle3ForHarness", "eagle_harness.vllm.eagle3:Eagle3ForHarness")
    logger.info("eagle-harness: registered speculative method %s and draft %s", METHOD_NAME, DRAFT_ARCHITECTURE)
    return True


class _ThroughVllm(logging.Handler):
    """Hands each package record to vLLM's ``vllm`` logger, judged by that logger's level and handlers as they are
    when the record is made."""

    def emit(self, record: logging.LogRecord) -> None:
        engine = logging.getLogger("vllm")
        if engine.isEnabledFor(record.levelno):
            engine.handle(record)


def _log_through_vllm() -> None:
    """The package's loggers write where vLLM's do. vLLM configures only its own ``vllm`` logger, which does not
    propagate, and its CLI loads plugins before it configures logging: handlers copied at registration would be none,
    and the package's INFO records would stay below root's WARNING. So the records go to that logger when they are
    made, and its level is the gate."""
    ours = logging.getLogger("eagle_harness")
    if ours.handlers:  # bridged already, or configured by the user
        return
    ours.addHandler(_ThroughVllm())
    if ours.level == logging.NOTSET:
        ours.setLevel(logging.DEBUG)
    ours.propagate = False
