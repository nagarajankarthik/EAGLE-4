# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The per-batch policy behind vLLM's optional ``verify_budget`` speculator hook."""

import logging
import sys
import types

import numpy as np
import pytest

from eagle_harness.vllm import batch_policy
from eagle_harness.vllm.batch_policy import BatchPolicy, host_speculator_hooks

HOOKS = frozenset(batch_policy.SPECULATOR_HOOKS)
SCHEDULE = [(1, 19, 15), (20, 512, 3), (513, 1 << 16, 0)]


def test_verify_budget_keeps_the_schedule_unless_the_batch_size_verifies_fewer():
    policy = BatchPolicy(SCHEDULE, 64)
    drafted_small = np.array([15, 15, 15], dtype=np.int32)
    # the batch drafted at its own batch size: vLLM keeps it as scheduled (same object)
    assert policy.verified_drafts(3, drafted_small) is drafted_small
    within = np.array([3, 2], dtype=np.int32)
    assert policy.verified_drafts(20, within) is within
    # drafted at batch size < 20 (width 16), verified in a batch of 20 (width 4)
    trimmed = policy.verified_drafts(20, np.array([15, 3, 0], dtype=np.int32))
    assert trimmed.tolist() == [3, 3, 0]
    # batch sizes past max_num_reqs take the last entry
    assert policy.verified_drafts(99, np.array([15], dtype=np.int32)).tolist() == [3]
    assert (policy.batches, policy.trimmed) == (4, 2)


def test_without_a_schedule_every_scheduled_draft_is_verified():
    drafts = np.array([7, 7], dtype=np.int32)
    assert BatchPolicy(None, 64).verified_drafts(2, drafts) is drafts
    empty = np.array([], dtype=np.int32)
    assert BatchPolicy(SCHEDULE, 64).verified_drafts(0, empty) is empty


def test_policy_logs_the_first_event_then_once_a_minute(caplog):
    now = [100.0]
    policy = BatchPolicy(SCHEDULE, 64, clock=lambda: now[0])
    with caplog.at_level(logging.INFO, logger=batch_policy.__name__):
        policy.verified_drafts(20, np.array([15], dtype=np.int32))
        policy.verified_drafts(20, np.array([15], dtype=np.int32))
        now[0] += batch_policy.LOG_INTERVAL_S
        policy.verified_drafts(20, np.array([15], dtype=np.int32))
    lines = [record.getMessage() for record in caplog.records]
    assert lines == [
        "eagle_harness: verify_budget trimmed 1 of 1 draft batches to their batch size's width",
        "eagle_harness: verify_budget trimmed 3 of 3 draft batches to their batch size's width",
    ]


def _fake_vllm(monkeypatch, base):
    module = types.ModuleType("vllm.v1.worker.gpu.spec_decode.speculator")
    module.BaseSpeculator = base
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_host_hooks_are_found_by_name_and_parameters(monkeypatch):
    class Without:
        pass

    class ReviewPr3:
        def verify_budget(self, req_ids, num_draft_tokens):
            return num_draft_tokens

    class Renamed:
        def verify_budget(self, batch, num_draft_tokens):
            return num_draft_tokens

    _fake_vllm(monkeypatch, Without)
    assert host_speculator_hooks() == frozenset()
    _fake_vllm(monkeypatch, ReviewPr3)
    assert host_speculator_hooks() == HOOKS
    _fake_vllm(monkeypatch, Renamed)
    assert host_speculator_hooks() == frozenset()


def test_installed_host_hooks_are_recognized_when_present():
    speculator = pytest.importorskip("vllm.v1.worker.gpu.spec_decode.speculator")
    present = {name for name in batch_policy.SPECULATOR_HOOKS if hasattr(speculator.BaseSpeculator, name)}
    # a hook vLLM has under another signature would be silently ignored: pin the contract
    assert host_speculator_hooks() == present


def test_speculator_hook_delegates_to_its_batch_policy():
    pytest.importorskip("vllm")
    from eagle_harness.vllm.speculator import HarnessSpeculator

    speculator = HarnessSpeculator.__new__(HarnessSpeculator)
    speculator.batch_policy = BatchPolicy(SCHEDULE, 64)
    trimmed = speculator.verify_budget([f"r{i}" for i in range(20)], np.full(20, 15, dtype=np.int32))
    assert trimmed.tolist() == [3] * 20
