# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""``--speculative-config`` options of the ``eagle_harness`` method on vLLM.

vLLM does not interpret ``SpeculativeConfig.speculator_options``; this module does.
The keys are :class:`~eagle_harness.core.config.HarnessConfig` (same names and
strict parsing as sglang's ``--speculative-algorithm-config``) plus three that
sglang takes from its own server arguments, and one of the vLLM tree drafter:

- ``max_verify_width``: the largest verify width (tree nodes including the root);
  vLLM's ``num_speculative_tokens`` is this minus one.
- ``node_top_k`` / ``tree_depth``: the draft tree shape, which sizes the draft's KV
  lookahead (``req_to_token_span`` in sglang terms).
- ``depth_stop_gain``: what one more draft step must add to the verify set's score sum (its
  expected accepted length) for a round to run it (:mod:`eagle_harness.vllm.depth_stop`).
  ``"derived"`` (default): the step's measured cost in accepted tokens, from the cost tables
  under ``data_path`` (:func:`~eagle_harness.vllm.depth_stop.round_costs`: the round's expected
  accept x draft step / (verify forward + steps run x draft step)); without tables that time
  this shape, automatic serving refuses startup. Static mode keeps a lossless stop.
  A number overrides it with a fixed gain;
  ``0.0`` stops only when no deeper node can enter the verify set, so the verify rows equal
  those of the full ``tree_depth``; ``null``: always ``tree_depth``.
- ``record_rounds`` (tree, default false): time the served decode rounds and merge them into
  ``<data_path>/rounds/tree.json`` (:mod:`eagle_harness.vllm.round_recorder`). A tree whose
  ``data_path`` holds those rounds verifies fewer rows from the first batch size where that
  measured faster (:func:`~eagle_harness.core.chain_width.served_tree_schedule`); smaller batches
  keep ``max_verify_width``. In the cost-model modes the measured width also caps each batch
  size's verify bucket.

Example::

    --speculative-config '{"method": "eagle_harness", "model": "eagle-ai/EAGLE-4-Qwen3.8-27B",
        "speculator_options": {"data_path": "/data/cost/qwen38-tp4", "max_verify_width": 32,
                               "node_top_k": 8, "tree_depth": 12}}'

:mod:`eagle_harness.vllm.speculator_config` hands vLLM's setup of the speculative config to this module, which also
lists the settings the harness refuses (:func:`refused_settings`). Pure Python over ``core``: no GPU and no vLLM
import.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from typing import Any, List, Literal, Mapping, Tuple

from eagle_harness.core.chain_width import (
    PROFILE_FILE,
    TREE_ROUNDS_FILE,
    chain_widths,
    load_tree_rounds,
    merge_ranges,
    served_tree_schedule,
    width_at,
)
from eagle_harness.core.config import HarnessConfig, harness_config_from_dict
from eagle_harness.core.limits import (
    MAX_CHAIN_VERIFY_NUM,
    MAX_VERIFY_NUM,
    ComputeIntensity,
    check_shape,
    cost_batch_sizes,
    max_batch_size,
    req_to_token_span,
    verify_buckets,
)
from eagle_harness.core.live_costs import CostKey
from eagle_harness.models.eagle4_structure import LATENT_MOE_ARCHITECTURE, draft_moe_architecture

METHOD_NAME = "eagle_harness"
# Keys of ``speculator_options`` that are not HarnessConfig fields.
VLLM_KEYS = ("max_verify_width", "node_top_k", "tree_depth", "depth_stop_gain", "record_rounds")
DEFAULT_NODE_TOP_K = 8
DEFAULT_TREE_DEPTH = 12
DERIVED = "derived"  # depth_stop_gain from the measured costs
NATIVE_DECODE_UNSUPPORTED = (
    "eagle_harness: the chain schedule selects native target decode (width 0) at some batch size, which the harness "
    "does not run on vLLM (K=0 still extends the draft KV). Run without speculative_config, or calibrate root-only "
    "width 1."
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VllmOptions:
    """Parsed ``speculator_options``."""

    harness: HarnessConfig
    max_verify_width: int  # tree nodes including the root; K = max_verify_width - 1
    node_top_k: int
    tree_depth: int
    depth_stop_gain: float | Literal["derived"] | None = DERIVED
    record_rounds: bool = False  # time served rounds into <data_path>/rounds/tree.json

    @property
    def num_speculative_tokens(self) -> int:
        return self.max_verify_width - 1

    @property
    def draft_kv_lookahead(self) -> int:
        """KV slots past the scheduled query that a round writes (draft or verify)."""
        return max(
            self.num_speculative_tokens, req_to_token_span(self.node_top_k, self.tree_depth, self.max_verify_width, 1)
        )


def default_max_verify_width(intensity: ComputeIntensity) -> int:
    return MAX_CHAIN_VERIFY_NUM if intensity is ComputeIntensity.CHAIN else 32


def speculator_options(spec_config: Any) -> Mapping[str, Any]:
    return spec_config.speculator_options or {}


def parse_options(spec_config: Any) -> VllmOptions:
    """The parsed ``speculator_options`` of a ``SpeculativeConfig``."""
    return parse_speculator_options(speculator_options(spec_config))


def parse_speculator_options(options: Mapping[str, Any]) -> VllmOptions:
    """Parse and validate ``SpeculativeConfig.speculator_options``. Unknown keys raise."""
    data = dict(options)
    extra = {key: data.pop(key) for key in VLLM_KEYS if key in data}
    harness = harness_config_from_dict(data)
    chain = harness.intensity is ComputeIntensity.CHAIN
    width = extra.get("max_verify_width", default_max_verify_width(harness.intensity))
    top_k = extra.get("node_top_k", 1 if chain else DEFAULT_NODE_TOP_K)
    depth = extra.get("tree_depth", MAX_CHAIN_VERIFY_NUM - 1 if chain else DEFAULT_TREE_DEPTH)
    for name, value in (("max_verify_width", width), ("node_top_k", top_k), ("tree_depth", depth)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"speculator_options.{name} must be an integer, got {value!r}.")
    if width > (MAX_CHAIN_VERIFY_NUM if chain else MAX_VERIFY_NUM):
        raise NotImplementedError(f"max_verify_width={width} is not supported for {harness.intensity.value}.")
    check_shape(harness.intensity, top_k, depth, width, 1)
    gain = extra.get("depth_stop_gain", DERIVED)
    if gain not in (None, DERIVED) and (isinstance(gain, bool) or not isinstance(gain, (int, float)) or gain < 0):
        raise ValueError(f'speculator_options.depth_stop_gain must be "derived", a number >= 0 or null, got {gain!r}.')
    record = extra.get("record_rounds", False)
    if not isinstance(record, bool):
        raise ValueError(f"speculator_options.record_rounds must be true or false, got {record!r}.")
    if record and not harness.data_path:
        raise ValueError("speculator_options.record_rounds needs a data_path to write rounds/tree.json under.")
    return VllmOptions(
        harness=harness,
        max_verify_width=width,
        node_top_k=top_k,
        tree_depth=depth,
        depth_stop_gain=gain if gain in (None, DERIVED) else float(gain),
        record_rounds=record,
    )


def verify_width_schedule(
    intensity: ComputeIntensity, max_verify_width: int, data_path: str | None = None, *, allow_unpriced: bool = False
) -> List[Tuple[int, int, int]]:
    """The draft-count schedule.

    Trees schedule the widest verify bucket minus its root. Chains use the
    canonical priced width minus one; a priced width zero (native target decode)
    raises. Unpriced chains require an explicit fixed width.
    """
    widths = _verify_widths(intensity, max_verify_width, data_path, allow_unpriced=allow_unpriced)
    if any(width == 0 for _, _, width in widths):
        raise ValueError(NATIVE_DECODE_UNSUPPORTED)
    return _draft_token_schedule(widths, max_batch_size(intensity))


def _verify_widths(
    intensity: ComputeIntensity,
    max_verify_width: int,
    data_path: str | None,
    *,
    allow_unpriced: bool,
    key: CostKey | None = None,
) -> List[Tuple[int, int, int]]:
    limit = max_batch_size(intensity)
    chain = intensity is ComputeIntensity.CHAIN
    widths = derived_chain_widths(data_path, max_verify_width, limit, key) if chain else None
    if widths is None and chain and not allow_unpriced:
        raise ValueError(
            f"eagle_harness: no priced chain schedule with an acceptance profile under {data_path} "
            f"({PROFILE_FILE}); calibrate the chain or explicitly set max_verify_width for a fixed unpriced chain."
        )
    if widths is None:
        widths = [(bs, bs, min(max(verify_buckets(bs, intensity)), max_verify_width)) for bs in cost_batch_sizes(limit)]
        measured = None if chain else measured_tree_widths(data_path, max_verify_width, limit, key)
        if measured is not None:
            widths = _narrowest(widths, measured)
    return widths


def _narrowest(widths: List[Tuple[int, int, int]], measured: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
    """Per batch size, the narrower of two schedules: ``widths`` per calibrated batch size (each covers the batch sizes
    after the previous one) and ``measured`` ranges."""
    firsts = [1] + [last + 1 for _, last, _ in widths[:-1]]
    buckets = [(first, last, width) for first, (_, last, width) in zip(firsts, widths)]
    cuts = sorted({first for first, _, _ in buckets} | {first for first, _, _ in measured if first <= widths[-1][1]})
    ends = [cut - 1 for cut in cuts[1:]] + [widths[-1][1]]
    return merge_ranges(
        (first, last, min(width_at(buckets, first), width_at(measured, first))) for first, last in zip(cuts, ends)
    )


def _draft_token_schedule(widths: List[Tuple[int, int, int]], limit: int) -> List[Tuple[int, int, int]]:
    # each range starts after the previous one: tree widths come per calibrated batch size, with gaps between them
    firsts = [1] + [last + 1 for _, last, _ in widths[:-1]]
    ranges = merge_ranges((first, last, max(0, width - 1)) for first, (_, last, width) in zip(firsts, widths))
    return ranges + [(limit + 1, 1 << 16, 0)]


def derived_chain_widths(
    data_path: str | None, max_verify_width: int, limit: int, key: CostKey | None = None
) -> List[Tuple[int, int, int]] | None:
    """The chain widths per batch size range priced by the served round times (else the cost tables) and the acceptance
    profile under ``data_path`` (:func:`eagle_harness.core.chain_width.chain_widths`); None when missing."""
    if not data_path:
        return None
    widths = chain_widths(data_path, max_verify_width, limit, allow_no_spec=True, key=key)

    if widths is not None:
        logger.info("eagle_harness: chain widths per batch size from %s: %s", data_path, widths)
    return widths


def aux_hidden_state_layers(draft_hf_config: Any) -> Tuple[int, ...]:
    """vLLM layer ids whose input the target captures for the draft (``()``: none named).

    The checkpoint names the layers whose *output* the draft was trained on (the sglang convention);
    vLLM captures the input of the layer it is given, one layer later.
    """
    named = (getattr(draft_hf_config, "eagle_config", None) or {}).get("eagle_aux_hidden_state_layer_ids") or ()
    return tuple(layer + 1 for layer in named)


def adapt_draft_hf_config(spec_config: Any) -> None:
    """``DraftModelSpeculatorConfig.adapt_draft_model_config``: the target layers an EAGLE-4 draft reads.

    The draft keeps its own architecture (vLLM's EAGLE wrapper would rename it); a native EAGLE-3 draft runs as
    ``Eagle3ForHarness``.
    """
    draft = spec_config.draft_model_config.hf_config
    architectures = set(getattr(draft, "architectures", None) or ())
    if "LlamaForCausalLMEagle4" in architectures:
        draft.eagle_aux_hidden_state_layer_ids = aux_hidden_state_layers(draft)
    elif architectures & {"Eagle3LlamaForCausalLM", "LlamaForCausalLMEagle3", "LlamaForCausalLM"}:
        # Native EAGLE3 top-level layer ids already name layer inputs.
        draft.architectures = ["Eagle3ForHarness"]
        spec_config.update_arch_()


def resolve_num_speculative_tokens(spec_config: Any) -> None:
    """``DraftModelSpeculatorConfig.resolve_num_speculative_tokens``: the batch-size schedule and K.

    ``num_speculative_tokens`` defaults to the widest verify the batch-size schedule runs, not to
    ``max_verify_width - 1``: vLLM reserves ``1 + num_speculative_tokens`` linear-attention state slots per request
    for the whole request, so a K no batch size verifies only costs running requests.
    """
    parsed = parse_options(spec_config)
    if spec_config.num_speculative_tokens_per_batch_size is None:
        if parsed.harness.mode.uses_cost_model:
            spec_config.num_speculative_tokens_per_batch_size = verify_width_schedule(
                parsed.harness.intensity,
                parsed.max_verify_width,
                parsed.harness.data_path,
                allow_unpriced="max_verify_width" in speculator_options(spec_config),
            )
        elif parsed.node_top_k > 1:
            spec_config.num_speculative_tokens_per_batch_size = measured_tree_schedule(parsed)
    schedule = spec_config.num_speculative_tokens_per_batch_size
    widest = parsed.num_speculative_tokens if schedule is None else max(1, max(k for _, _, k in schedule))
    if spec_config.num_speculative_tokens is None:
        spec_config.num_speculative_tokens = widest
    elif spec_config.num_speculative_tokens not in (widest, parsed.num_speculative_tokens):
        raise ValueError(
            f"num_speculative_tokens={spec_config.num_speculative_tokens} disagrees with "
            f"speculator_options.max_verify_width={parsed.max_verify_width} (they must differ by one); "
            "set only one of them."
        )


def refused_settings(spec_config: Any) -> List[str]:
    """The settings of a resolved ``SpeculativeConfig`` the harness does not serve (empty: none).

    Both modes refuse verification other than the standard lossless one (the schedules price exactly that), a
    schedule vLLM would drop, Qwen4Exp targets, a latent-MoE draft on all-to-all expert parallelism (its MoE runs
    collectives inside conditional CUDA graphs) and a latent-MoE draft on data parallelism with
    ``prefill_skip_draft_verification`` (idle ranks of vLLM builds that draft a full round in their dummy steps leave
    its gathers out of step). Tree mode also refuses what the tree verify does not cover, and a
    latent-MoE draft on data parallelism: its MoE gathers across data-parallel ranks, whose tree drafters do not run
    in step.
    """
    target, parallel = spec_config.target_model_config, spec_config.target_parallel_config
    model_type = target.hf_text_config.model_type
    scheduled = spec_config.num_speculative_tokens_per_batch_size is not None
    latent_moe = draft_moe_architecture(spec_config.draft_model_config.hf_config) == LATENT_MOE_ARCHITECTURE
    checks = [
        (spec_config.enable_adaptive_verification, "enable_adaptive_verification"),
        (
            spec_config.rejection_sample_method != "standard",
            f"rejection_sample_method={spec_config.rejection_sample_method!r}",
        ),
        (target.enable_trace_replay, "enable_trace_replay"),
        (model_type.startswith("qwen4_exp"), f"a Qwen4Exp target (model_type {model_type!r})"),
        (
            scheduled and target.is_moe and parallel.data_parallel_size > 1,
            "a batch-size schedule on a MoE target with data_parallel_size > 1, which vLLM drops",
        ),
        (
            scheduled and spec_config.prefill_skip_draft_verification,
            "prefill_skip_draft_verification with a batch-size schedule, which vLLM drops",
        ),
        (
            # vLLM's FusedMoEParallelConfig.use_all2all_kernels (model_executor/layers/fused_moe/config.py), which
            # needs the process groups. The draft MoE takes the target's ParallelConfig; its sequence-parallel case
            # needs data parallelism.
            latent_moe
            and parallel.enable_expert_parallel
            and (parallel.data_parallel_size > 1 or parallel.prefill_context_parallel_size > 1),
            (
                "a latent-MoE draft on all-to-all expert parallelism (enable_expert_parallel with data or prefill "
                "context parallelism)"
            ),
        ),
        (
            latent_moe and parallel.data_parallel_size > 1 and spec_config.prefill_skip_draft_verification,
            "a latent-MoE draft with data_parallel_size > 1 and prefill_skip_draft_verification",
        ),
    ]
    if parse_options(spec_config).node_top_k > 1:
        checks += [
            (parallel.pipeline_parallel_size > 1, "pipeline_parallel_size > 1 in tree mode"),
            (parallel.decode_context_parallel_size > 1, "decode_context_parallel_size > 1 in tree mode"),
            (parallel.use_ubatching, "microbatching (enable_dbo, ubatch_size) in tree mode"),
            (bool(parallel.enable_batch_sharded_sampling), "enable_batch_sharded_sampling in tree mode"),
            (spec_config.draft_sample_method == "probabilistic", "draft_sample_method='probabilistic' in tree mode"),
            (spec_config.prefill_skip_draft_verification, "prefill_skip_draft_verification in tree mode"),
            (
                latent_moe and parallel.data_parallel_size > 1,
                "a latent-MoE draft with data_parallel_size > 1 in tree mode",
            ),
        ]
    return [setting for refused, setting in checks if refused]


def measured_tree_schedule(parsed: VllmOptions, key: CostKey | None = None) -> List[Tuple[int, int, int]] | None:
    """The static tree's draft-count schedule from served rounds under ``data_path`` (None: one width throughout)."""
    limit = max_batch_size(parsed.harness.intensity)
    widths = measured_tree_widths(parsed.harness.data_path, parsed.max_verify_width, limit, key)
    return None if widths is None else _draft_token_schedule(widths, limit)


def measured_tree_widths(
    data_path: str | None, max_verify_width: int, limit: int, key: CostKey | None = None
) -> List[Tuple[int, int, int]] | None:
    """The tree's verify width ranges from served rounds under ``data_path`` (None: one width throughout)."""
    rounds = load_tree_rounds(data_path, key) if data_path else None
    if not rounds:
        return None
    widths = served_tree_schedule(rounds, max_verify_width, limit)
    if widths is None:
        return None
    path = os.path.join(data_path, TREE_ROUNDS_FILE)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    logger.info("eagle_harness: tree verify width per batch size from %s (sha256 %s): %s", path, digest, widths)
    return widths


def check_data_key(spec_config: Any, key: CostKey) -> None:
    """Refuse a ``data_path`` measured on another setup: re-read what :func:`resolve_num_speculative_tokens` sized the
    schedule from, with this server's ``key``. The config is resolved in the API process, which cannot name the GPU,
    so every worker checks before it serves."""
    parsed = parse_options(spec_config)
    harness = parsed.harness
    if harness.mode.uses_cost_model:
        _verify_widths(harness.intensity, parsed.max_verify_width, harness.data_path, allow_unpriced=True, key=key)
    elif parsed.node_top_k > 1:
        measured_tree_schedule(parsed, key)


def num_lookahead_tokens(spec_config: Any) -> int:
    """``SpeculatorConfig.num_lookahead_tokens`` (sglang hook H5's role)."""
    return parse_options(spec_config).draft_kv_lookahead
