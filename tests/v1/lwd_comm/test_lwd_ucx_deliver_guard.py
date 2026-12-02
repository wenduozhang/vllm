# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overflow / discard / expect-deadline guards of the UCX channel.

Regression tests for the fatal data-plane defects:

* an early-store overflow must fail fast instead of silently evicting the
  oldest frame (the frame the consumer is about to receive);
* a pre-posted receive unanswered past the deadline must fail the link
  instead of hanging forever;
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

def test_early_store_overflow_fails_fast_instead_of_dropping(monkeypatch, log) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    ch = _channel(
        _early={1: deque([b"a"]), 2: deque([b"b"])},
        _early_count=2,
        _early_max=2,
    )

    ch._deliver(3, b"c")

    assert len(failures) == 1
    assert "overflow" in str(failures[0])
    # nothing parked and nothing silently evicted
    assert ch._early_count == 2
    assert 3 not in ch._early
    assert log.error_lines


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

def test_expect_deadline_fails_the_link(monkeypatch, log) -> None:
    failures: list[BaseException] = []
    _patch_fail_all(monkeypatch, failures)
    ch = _channel(
        _expects={5: deque([LwdUcxOp(5)])},
        _expects_t0=_NOW - 6.0,
        _expect_timeout_s=5.0,
    )

    ch._enforce_expect_timeout(_NOW)

    assert len(failures) == 1
    assert "unanswered" in str(failures[0])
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
