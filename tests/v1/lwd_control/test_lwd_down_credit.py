# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the experimental DOWN flow control (defects 3 and 4/C).

Defect 3 (edge-side DOWN in-flight gate) is exercised through
``LwdCloudDpAccount``; defect 4 scheme C (end-to-end DOWN credit) through the
message codec and the edge/cloud scheduler watermarks. All tests assert real
invariants on the pure logic and do not need a running engine.
"""

from __future__ import annotations

from vllm.config.lwd.topology import LwdConnectionId, LwdHostDataPlane
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_scheduler import (
    LwdCloudScheduler,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
    LwdEdgeScheduler,
)
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LwdDownAck,
    lwd_decode_edge_to_cloud,
    lwd_encode_message,
)

_CONN = LwdConnectionId(0, 0, 0)


# --- config knobs ------------------------------------------------------

def test_host_data_plane_flow_control_defaults_and_values() -> None:
    default = LwdHostDataPlane()
    assert default.max_down_inflight == 0
    assert default.down_credit_window == 0

    configured = LwdHostDataPlane(
        max_down_inflight=2048, down_credit_window=1024
    )
    assert configured.max_down_inflight == 2048
    assert configured.down_credit_window == 1024


# --- defect 4/C: control-plane message ---------------------------------

def test_lwd_down_ack_roundtrip() -> None:
    original = LwdDownAck(watermark=21043)
    decoded = lwd_decode_edge_to_cloud(lwd_encode_message(original))

    assert decoded == original
    assert isinstance(decoded, LwdDownAck)
    assert decoded.watermark == 21043


# --- defect 4/C: cloud scheduler watermarks and gate -------------------

def _cloud(window: int, sent: dict, acked: dict) -> LwdCloudScheduler:
    scheduler = object.__new__(LwdCloudScheduler)
    scheduler._lwd_down_window = window
    scheduler._lwd_down_sent = dict(sent)
    scheduler._lwd_down_acked = dict(acked)
    return scheduler


def test_cloud_gate_holds_when_in_flight_reaches_window() -> None:
    assert _cloud(10, {_CONN: 10}, {_CONN: 0})._lwd_down_gated() is True


def test_cloud_gate_opens_below_window() -> None:
    assert _cloud(10, {_CONN: 9}, {_CONN: 0})._lwd_down_gated() is False


def test_cloud_gate_disabled_when_window_is_zero() -> None:
    assert _cloud(0, {_CONN: 1000}, {_CONN: 0})._lwd_down_gated() is False


def test_cloud_gate_sums_in_flight_across_connections() -> None:
    scheduler = _cloud(10, {0: 6, 1: 4}, {0: 0, 1: 0})
    assert scheduler._lwd_down_gated() is True  # 6 + 4 == window

    scheduler._lwd_down_acked[1] = 2
    assert scheduler._lwd_down_gated() is False  # 6 + (4 - 2) < window


def test_cloud_note_down_ack_is_monotonic() -> None:
    scheduler = _cloud(10, {}, {})
    scheduler.lwd_note_down_ack(_CONN, 5)
    scheduler.lwd_note_down_ack(_CONN, 3)  # stale, must not regress

    assert scheduler._lwd_down_acked == {_CONN: 5}


def test_cloud_note_down_sent_ignores_negative_and_is_monotonic() -> None:
    scheduler = _cloud(10, {}, {})
    scheduler.lwd_note_down_sent(_CONN, -1)  # diag / zero-accepted notify
    assert scheduler._lwd_down_sent == {}

    scheduler.lwd_note_down_sent(_CONN, 7)
    scheduler.lwd_note_down_sent(_CONN, 4)  # stale, must not regress
    assert scheduler._lwd_down_sent == {_CONN: 7}


# --- defect 4/C: edge scheduler consumption watermark and ACK batching --

def _edge(window: int) -> tuple[LwdEdgeScheduler, list[tuple[LwdConnectionId, LwdDownAck]]]:
    scheduler = object.__new__(LwdEdgeScheduler)
    scheduler._lwd_down_credit_window = window
    scheduler._lwd_down_consumed = {}
    scheduler._lwd_down_last_acked = {}
    sent: list[tuple[LwdConnectionId, LwdDownAck]] = []
    scheduler.lwd_send_to_cloud = lambda conn, msg: sent.append((conn, msg))
    return scheduler, sent


def test_edge_acks_in_batches_not_every_consumption() -> None:
    # window=8 -> ack_batch = 8 // 4 = 2
    scheduler, sent = _edge(window=8)
    for seqno in range(4):
        scheduler._lwd_note_down_consumed(_CONN, seqno)

    assert [msg.watermark for _conn, msg in sent] == [1, 3]
    assert scheduler._lwd_down_last_acked == {_CONN: 3}


def test_edge_credit_disabled_sends_nothing() -> None:
    scheduler, sent = _edge(window=0)
    for seqno in range(10):
        scheduler._lwd_note_down_consumed(_CONN, seqno)

    assert sent == []


def test_edge_ignores_negative_down_seqno() -> None:
    scheduler, sent = _edge(window=8)
    scheduler._lwd_note_down_consumed(_CONN, -1)

    assert sent == []
    assert scheduler._lwd_down_consumed == {}
