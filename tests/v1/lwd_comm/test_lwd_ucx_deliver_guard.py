# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overflow / discard / expect-deadline guards of the UCX channel.

Regression tests for the fatal data-plane defects:

* an early-store overflow evicts the OLDEST parked frame (ERROR-logged),
  records its tag, and never tears the link down; a later recv for the
  evicted tag fails immediately as a per-request error;
* a pre-posted receive unanswered past the deadline fails only that recv op
  (a per-request error) instead of hanging forever or breaking the link;
* a discard pre-post (skip path) consumes a frame without occupying an
  expect slot, so it can dangle harmlessly and never trips the deadline.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import pytest

from vllm.v1.lwd_comm.data_comm import ucx_channel
from vllm.v1.lwd_comm.data_comm.ucx_channel import LwdUcxChannel, LwdUcxOp

_NOW = 100.0


class _Capture:
    """Logger stand-in recording error lines."""

    def __init__(self) -> None:
        self.error_lines: list[str] = []

    def error(self, message: str, *args: Any) -> None:
        self.error_lines.append(message % args)


@pytest.fixture()
def log(monkeypatch) -> _Capture:
    capture = _Capture()
    monkeypatch.setattr(ucx_channel, "logger", capture)
    return capture


def _channel(**state: Any) -> LwdUcxChannel:
    ch = object.__new__(LwdUcxChannel)
    ch._name = "t"
    ch._expects: dict[int, deque[LwdUcxOp]] = {}
    ch._expects_t0 = 0.0
    ch._early: dict[int, deque[bytes]] = {}
    ch._early_count = 0
    ch._early_max = 4
    ch._discard: dict[int, int] = {}
    ch._dropped: set[int] = set()
    ch._expect_timeout_s = 5.0
    for key, value in state.items():
        setattr(ch, key, value)
    return ch


def _patch_fail_all(monkeypatch: Any, failures: list[BaseException]) -> None:
    monkeypatch.setattr(
        LwdUcxChannel,
        "_fail_all_pending",
        lambda self, err: failures.append(err),
    )


# --- defect 1: overflow must not silently evict -----------------------

def test_early_store_overflow_drops_oldest_and_records_tag(monkeypatch, log) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    ch = _channel(
        _early={1: deque([b"a"]), 2: deque([b"b"])},
        _early_count=2,
        _early_max=2,
    )

    ch._deliver(3, b"c")

    # no link teardown on overflow: the channel is never failed
    assert failures == []
    # the OLDEST parked frame (tag=1) is evicted, the incoming (tag=3) parked
    assert ch._early == {2: deque([b"b"]), 3: deque([b"c"])}
    assert ch._early_count == 2
    # the evicted tag is recorded so a later recv for it fails
    assert ch._dropped == {1}
    assert log.error_lines


def test_recv_for_a_dropped_tag_fails_immediately(monkeypatch) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    op = LwdUcxOp(1)
    ch = _channel(_dropped={1})

    ch._do_recv(1, op)

    # the recv op fails at once (its frame was dropped), nothing parks
    assert op.done() and op.error is not None
    assert failures == []
    assert ch._dropped == set()
    assert ch._expects == {}


def test_early_store_within_capacity_parks_frames(monkeypatch, log) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    ch = _channel(_early_max=4)

    ch._deliver(7, b"x")

    assert failures == []
    assert ch._early == {7: deque([b"x"])}
    assert ch._early_count == 1


# --- discard pre-post (skip path) --------------------------------------

def test_do_discard_arms_counter_when_no_early_frame() -> None:
    ch = _channel()

    ch._do_discard(7)

    assert ch._discard == {7: 1}


def test_do_discard_drops_an_already_parked_frame() -> None:
    ch = _channel(_early={7: deque([b"x"])}, _early_count=1)

    ch._do_discard(7)

    assert ch._discard == {}
    assert ch._early == {}
    assert ch._early_count == 0


def test_dispatch_discard_task_arms_the_discard() -> None:
    ch = _channel()

    ch._dispatch(("discard", 9))

    assert ch._discard == {9: 1}


def test_deliver_consumes_an_armed_discard(monkeypatch, log) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    ch = _channel(_discard={7: 1})

    ch._deliver(7, b"x")

    assert ch._discard == {}
    assert ch._early == {}
    assert ch._early_count == 0
    assert failures == []


def test_deliver_pairs_a_real_expect_before_discard(monkeypatch) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    op = LwdUcxOp(7)
    ch = _channel(_expects={7: deque([op])}, _discard={7: 1})

    ch._deliver(7, b"x")

    assert op.done() and op.data == b"x"
    # the discard stays armed: a real expect takes the frame, not the discard
    assert ch._discard == {7: 1}
    assert failures == []


# --- defect 2: expect deadline -----------------------------------------

def test_expect_deadline_fails_only_the_stuck_recv(monkeypatch, log) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    op = LwdUcxOp(5)
    ch = _channel(
        _expects={5: deque([op])},
        _expects_t0=_NOW - 6.0,
        _expect_timeout_s=5.0,
    )

    ch._enforce_expect_timeout(_NOW)

    # the channel is never failed on a stuck recv
    assert failures == []
    # only the stuck recv op fails (a per-request error); the stream stays up
    assert op.done() and op.error is not None
    assert ch._expects == {}
    assert ch._expects_t0 == 0.0
    assert log.error_lines


def test_expect_deadline_ignores_fresh_pre_post(monkeypatch, log) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    ch = _channel(
        _expects={5: deque([LwdUcxOp(5)])},
        _expects_t0=_NOW - 1.0,
        _expect_timeout_s=5.0,
    )

    ch._enforce_expect_timeout(_NOW)

    assert failures == []
    assert log.error_lines == []


def test_expect_deadline_disabled_when_zero(monkeypatch, log) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    ch = _channel(
        _expects={5: deque([LwdUcxOp(5)])},
        _expects_t0=_NOW - 60.0,
        _expect_timeout_s=0.0,
    )

    ch._enforce_expect_timeout(_NOW)

    assert failures == []
    assert log.error_lines == []
