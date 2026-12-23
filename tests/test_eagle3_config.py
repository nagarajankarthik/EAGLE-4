# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Native EAGLE3 metadata must not be reinterpreted as EAGLE4 metadata."""

from types import SimpleNamespace

from eagle_harness.vllm.config import adapt_draft_hf_config


def test_native_eagle3_preserves_input_layer_ids():
    draft = SimpleNamespace(
        architectures=["Eagle3LlamaForCausalLM"],
        eagle_aux_hidden_state_layer_ids=[1, 16, 31],
    )
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=draft),
        update_arch_=lambda: None,
    )
    adapt_draft_hf_config(spec)
    assert draft.eagle_aux_hidden_state_layer_ids == [1, 16, 31]
    assert draft.architectures == ["Eagle3ForHarness"]
