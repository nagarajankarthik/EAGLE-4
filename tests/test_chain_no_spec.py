# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Native OFF is distinct from root-only speculative verification, and the vLLM harness does not run it."""

from types import SimpleNamespace

import pytest

from eagle_harness.core.chain_width import chain_widths, save_accept_profile, save_round_times, served_chain_width
from eagle_harness.core.limits import ComputeIntensity
from eagle_harness.vllm.config import resolve_num_speculative_tokens, verify_width_schedule
from tests.test_chain_width import PROFILE


def test_native_decode_is_a_distinct_opt_in_action(tmp_path):
    save_accept_profile(str(tmp_path), 100, [90, 80, 70])
    save_round_times(
        str(tmp_path),
        [
            {"batch_size": 1, "width": 0, "round_us": 100, "count": 10},
            {"batch_size": 1, "width": 1, "round_us": 200, "count": 10},
            {"batch_size": 1, "width": 4, "round_us": 1000, "count": 10},
        ],
    )
    assert chain_widths(str(tmp_path), 4, 4) == [(1, 4, 1)]
    assert chain_widths(str(tmp_path), 4, 4, allow_no_spec=True) == [(1, 4, 0)]
    # K=0 still runs draft extend on vLLM: never silently claim it is native OFF.
    with pytest.raises(ValueError, match="native target decode"):
        verify_width_schedule(ComputeIntensity.CHAIN, 4, str(tmp_path))


def _priced_spec(tmp_path, *, schedule=None, mode="serve"):
    save_accept_profile(str(tmp_path), 100, [90, 80, 70])
    save_round_times(
        str(tmp_path),
        [
            {"batch_size": batch, "width": width, "round_us": us, "count": 10}
            for batch, times in [(1, {0: 1000, 1: 100, 4: 1000}), (8, {0: 100, 1: 200, 4: 1000})]
            for width, us in times.items()
        ],
    )
    return SimpleNamespace(
        speculator_options={
            "mode": mode,
            "intensity": "chain_intensity",
            "max_verify_width": 4,
            "data_path": str(tmp_path),
        },
        num_speculative_tokens=None,
        num_speculative_tokens_per_batch_size=schedule,
    )


def test_a_priced_native_decode_range_refuses_startup(tmp_path):
    spec = _priced_spec(tmp_path)
    assert {width for _, _, width in chain_widths(str(tmp_path), 4, 512, allow_no_spec=True)} == {0, 1}
    with pytest.raises(ValueError, match="native target decode"):
        resolve_num_speculative_tokens(spec)


@pytest.mark.parametrize("mode,schedule", [("static", None), ("serve", [(1, 65536, 0)])])
def test_static_and_explicit_k_zero_are_not_native_decode(tmp_path, mode, schedule):
    spec = _priced_spec(tmp_path, schedule=schedule, mode=mode)
    resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens_per_batch_size == schedule


def test_native_decode_wins_ties_without_changing_existing_widths():
    assert served_chain_width({0: 100, 1: 100, 2: 190}, PROFILE, 2, allow_no_spec=True) == 0
    assert served_chain_width({0: 100, 1: 100, 2: 190}, PROFILE, 2) == 1
