"""Matched-action replay tests on a hand-built MBO stream with known fills, fallbacks and infeasible actions."""

import numpy as np
import pandas as pd
import pytest

from optimal_execution.mbo.normalize import SessionWindow, normalize_day
from optimal_execution.replay.accounting import cost_bps
from optimal_execution.replay.engine import DayWindow, ReplayConfig, arrival_times, replay_day

DAY = "2025-04-01"
OPEN = pd.Timestamp(f"{DAY}T13:30:00Z").value
CLOSE = pd.Timestamp(f"{DAY}T13:31:00Z").value
MS = 1_000_000
STUDY = {
    "arrivals": {"warmup_seconds": 0, "grid_seconds": 60, "close_buffer_seconds": 0},
    "markout_horizons_seconds": [1, 5],
    "actions": {
        "market_now": {"price_rule": "market", "patience_ms": 0},
        "join_best_500ms": {"price_rule": "join_best", "patience_ms": 500},
        "improve_one_tick_then_cross": {"price_rule": "improve_one_tick", "patience_ms": 500},
        "join_then_reprice_once": {"price_rule": "join_best", "patience_ms": 1000, "reprice_ms": 250},
    },
}


def raw_stream() -> pd.DataFrame:
    rows = []

    def add(ts, action, order_id, side, price, size, flags=128):
        rows.append({"ts_event": ts, "ts_recv": ts, "sequence": len(rows) + 1, "instrument_id": 1,
                     "order_id": order_id, "action": action, "side": side,
                     "price": np.nan if price is None else price * 0.25, "size": size, "flags": flags,
                     "channel_id": 1})

    start = pd.Timestamp(DAY, tz="UTC").value
    add(start, "R", 0, "N", None, 0, 32)
    add(start, "A", 1, "B", 400, 2, 32)
    add(start, "A", 2, "A", 401, 5, 32 | 128)
    add(OPEN + 10 * MS, "F", 1, "B", 400, 2, 0)
    add(OPEN + 10 * MS, "C", 1, "B", 400, 2)
    add(OPEN + 100 * MS, "A", 3, "B", 400, 1)
    add(OPEN + 150 * MS, "A", 4, "B", 399, 3)
    add(OPEN + 200 * MS, "F", 3, "B", 400, 1, 0)
    add(OPEN + 200 * MS, "C", 3, "B", 400, 1)
    add(OPEN + 1500 * MS, "A", 5, "A", 402, 1)
    add(OPEN + 6000 * MS, "A", 6, "B", 400, 1)
    frame = pd.DataFrame(rows)
    frame["ts_event"] = pd.to_datetime(frame.ts_event, unit="ns", utc=True)
    frame["ts_recv"] = pd.to_datetime(frame.ts_recv, unit="ns", utc=True)
    return frame


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory):
    root = tmp_path_factory.mktemp("replay")
    report = normalize_day([raw_stream()], root / "day", 0.25, SessionWindow(OPEN, CLOSE), 1)
    assert report["passed"], report["checks"]
    result = replay_day(root / "day", DayWindow(DAY, OPEN, CLOSE, CLOSE), ReplayConfig.from_study(STUDY))
    assert result.lifecycle_errors == 0
    return result.outcomes.set_index(["side", "action"])


def test_arrival_grid_leaves_room_for_the_longest_action():
    config = ReplayConfig.from_study(STUDY)
    assert arrival_times(DayWindow(DAY, OPEN, CLOSE, CLOSE), config) == [OPEN]
    assert arrival_times(DayWindow(DAY, OPEN, CLOSE, OPEN + 500 * MS), config) == []


def test_every_action_shares_one_arrival_state(outcomes):
    assert outcomes.groupby("decision_id").arrival_id.nunique().eq(1).all()
    assert len(outcomes) == 2 * len(STUDY["actions"])


def test_market_now_crosses_at_the_displayed_opposite_quote(outcomes):
    row = outcomes.loc[("buy", "market_now")]
    assert row.average_fill_price == 401 and row.completion_rate == 1
    assert row.total_execution_cost_bps == pytest.approx(cost_bps("buy", 401, 400.5))


def test_improve_is_infeasible_at_one_tick_spread_and_crosses_immediately(outcomes):
    row = outcomes.loc[("buy", "improve_one_tick_then_cross")]
    assert not row.action_feasible and row.average_fill_price == 401 and row.time_to_completion_ms == 0


def test_passive_buy_fills_after_queue_ahead_trades_out(outcomes):
    row = outcomes.loc[("buy", "join_best_500ms")]
    assert row.completion_rate == 1 and row.average_fill_price == 400
    assert row.time_to_completion_ms == 200 and row.traded_ahead_quantity == 2 and row.queue_ahead_at_arrival == 2


def test_unfilled_passive_sell_crosses_at_deadline(outcomes):
    row = outcomes.loc[("sell", "join_best_500ms")]
    assert row.completion_rate == 0 and row.deadline_fallback_quantity == 1
    assert row.average_fill_price == 399 and row.time_to_completion_ms == 500 and pd.isna(row.fill_latency_ms)
    assert row.total_execution_cost_bps == pytest.approx(cost_bps("sell", 399, 400.5))


def test_fill_before_reprice_is_kept(outcomes):
    row = outcomes.loc[("buy", "join_then_reprice_once")]
    assert row.completion_rate == 1 and row.time_to_completion_ms == 200


def test_markouts_use_first_valid_mid_after_each_horizon(outcomes):
    row = outcomes.loc[("buy", "join_best_500ms")]
    assert row.realized_markout_1s_bps == 0
    assert row.realized_markout_5s_bps == pytest.approx((400.5 - 400) / 400 * 1e4)
    assert row.adverse_selection_5s_bps == -row.realized_markout_5s_bps
