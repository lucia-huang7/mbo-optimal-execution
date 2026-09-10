"""Synthetic checks for exchange timing, causal decisions and inventory accounting."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optimal_execution.control import mpc, tape
from optimal_execution.control.__main__ import validate
from optimal_execution.control.experiment import verify
from optimal_execution.control.metrics import interval, latency_day
from optimal_execution.io import read_yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return read_yaml(ROOT / "configs/control.yaml")


def quotes(ts, bid, ask):
    return tape.Quotes(
        np.array(ts), np.array(bid), np.array(ask), np.ones(len(ts)), np.ones(len(ts))
    )


def test_decisions_see_only_observed_quotes():
    q = quotes([0, 1, 5, 10, tape.SECOND + 11], [9, 9, 10, 10, 9], [11, 11, 11, 12, 12])
    times = tape.triggers(q, 0, 3 * tape.SECOND)
    assert times["quote"].tolist() == [5, tape.SECOND + 11]
    assert times["clock"].tolist() == [0, tape.SECOND, 2 * tape.SECOND]
    assert q.mid([4, 5]).tolist() == [10, 10.5]
    with pytest.raises(ValueError, match="initial quote"):
        q.asof(-1)


def test_opposite_touch_only_while_resting():
    q = quotes([0, 1, 2, 3], [99, 98, 100, 101], [101, 99, 102, 103])
    entries = np.array([0, 0, 2])
    ends = np.array([0, 1, 3])
    assert tape.first_touch(q, entries, ends, np.full(3, 99), 1).tolist() == [-1, 1, -1]
    assert tape.first_touch(q, entries, ends, np.full(3, 101), -1).tolist() == [
        -1,
        -1,
        3,
    ]


def simulated(monkeypatch):
    # A second bid arrives exactly when the 10 us order enters. It goes ahead
    # of that order and behind the 1 us order. The last print is at expiry.
    records = [
        (0, 0, "R", "N", 0, 0, 0, 128),
        (1, 0, "A", "B", 100, 1, 1, 128),
        (2, 0, "A", "A", 101, 1, 2, 128),
        (3, 10000, "A", "B", 100, 1, 3, 128),
        (4, 11000, "F", "B", 100, 1, 1, 0),
        (5, 11000, "C", "B", 100, 1, 1, 128),
        (6, 12000, "A", "B", 100, 1, 4, 128),
        (7, 20000, "F", "B", 100, 1, 3, 0),
        (8, 20000, "C", "B", 100, 1, 3, 128),
        (9, 21000, "N", "N", 0, 0, 0, 128),
    ]
    monkeypatch.setattr(tape, "_events", lambda day: [records])
    q = quotes([0, 10000, 20000], [100] * 3, [101] * 3)
    q.bid_size[1] = 2
    requests = pd.DataFrame(
        {
            "sample": "clock",
            "decision": 0,
            "delay_us": [1, 10],
            "entry": [1000, 10000],
            "expiry": 20000,
            "bid": 100,
            "ask": 101,
            "bid_size": 1,
            "ask_size": 1,
        }
    )
    return tape.simulate(Path("."), q, requests, 1)


def test_delayed_placement_and_expiry_tie(monkeypatch):
    data = simulated(monkeypatch)
    buy = data[data.sign == 1]
    assert buy.ahead.tolist() == [1, 2]
    assert buy.filled.tolist() == [True, False]
    assert buy.price.tolist() == [100, 101]
    assert data[data.sign == -1].price.tolist() == [100, 100]


def test_later_marketable_limit_uses_current_opposite(monkeypatch):
    events = [
        (0, 0, "R", "N", 0, 0, 0, 128),
        (1, 0, "A", "B", 100, 1, 1, 128),
        (2, 0, "A", "A", 101, 1, 2, 128),
        (3, 5, "C", "B", 100, 1, 1, 0),
        (4, 5, "A", "B", 98, 1, 3, 0),
        (5, 5, "A", "A", 99, 1, 4, 128),
        (6, 21, "N", "N", 0, 0, 0, 128),
    ]
    monkeypatch.setattr(tape, "_events", lambda day: [events])
    data = tape.simulate(
        Path("."),
        quotes([0, 5], [100, 98], [101, 99]),
        pd.DataFrame(
            {
                "sample": "clock",
                "decision": 0,
                "delay_us": [1, 10],
                "entry": [1, 10],
                "expiry": 20,
                "bid": 100,
                "ask": 101,
                "bid_size": 1,
                "ask_size": 1,
            }
        ),
        1,
    )
    buy = data[data.sign == 1]
    assert buy.immediate.tolist() == [False, True]
    assert buy.touch.tolist() == [True, False]
    assert buy.price.tolist() == [100, 99]
    assert buy.fill_ns.tolist() == [5, 10]


def test_latency_pairing_and_dollar_sign(monkeypatch, cfg):
    data = simulated(monkeypatch).assign(day="test", mid=100.5, markout_mid=100.5)
    panel = pd.concat([data, data.assign(sample="quote")], ignore_index=True)
    cfg["latency"]["delays_us"] = [1, 10]
    with np.errstate(invalid="ignore"):
        r = latency_day(panel, cfg)[0]
    assert r["saving_usd"] == 6.25
    assert r["queue_changed"] == r["improved"] == r["fill_flips"] == 1
    panel.loc[0, "bid"] += 1
    with pytest.raises(ValueError, match="match"):
        latency_day(panel, cfg)


def test_no_future_state_information(cfg):
    df = pd.DataFrame(
        {"mid": [10, 10, 10, 12, 10], "own": [5] * 5, "other": 10, "bid": 9, "ask": 11}
    )
    original = mpc.states(df, cfg["mpc"])
    df.loc[3:, ["mid", "own"]] = [30, 50]
    changed = mpc.states(df, cfg["mpc"])
    assert np.array_equal(original[:3], changed[:3])
    assert original[3] != changed[3]


def path():
    # One two-lot buy. The first posted lot fills, then the mid moves up a tick.
    return {
        "mid": np.array([100.5, 101.5, 101.5]),
        "sign": 1,
        "state": np.array([0, 1, 0]),
        "drift": np.array([1.0, 0.0]),
        "filled": np.array([True, False, False]),
        "immediate": np.zeros(3, dtype=bool),
        "limit": np.array([-0.5, 0.5, 0.5]),
        "cross": np.tile([0.0, 0.5, 1.5], (3, 1)),
        "terminal": np.tile([0.0, 0.5, 1.5], (3, 1)),
    }


def test_shrinkage_and_conditional_fill_drift(cfg):
    spec = dict(cfg["mpc"], parent_size=2, steps=2, prior_count=1)
    law = mpc.fit([path()], spec)
    assert law.count.sum() == 2
    assert np.allclose((law.hit + law.miss).sum(1), 1)
    assert law.hit[0, 1] == pytest.approx(0.75)
    assert law.post_correction[0] == pytest.approx(-1.125)
    assert law.post_correction[2] == pytest.approx(-0.75)


def test_dynamic_program_prefers_post_then_cross_as_risk_rises():
    sweep = np.array([[0.0, 0.5, 1.0]])
    law = mpc.Law(
        np.ones(1),
        sweep,
        sweep,
        np.zeros(1),
        np.ones(1),
        np.array([-0.5]),
        np.ones((1, 1)),
        np.zeros((1, 1)),
    )
    assert mpc.solve(law, 2, 0)[2, 0, 2] == mpc.POST
    assert mpc.solve(law, 2, 2)[2, 0, 2] == 2


def test_realized_inventory_replans_after_fill_and_sweeps_residual(cfg):
    spec = dict(cfg["mpc"], parent_size=2, steps=2)
    p = path()
    law = mpc.fit([p], spec)
    policy = np.zeros((3, len(law.count), 3), dtype=int)
    policy[2, 0, 2] = mpc.POST
    policy[1, 1, 1] = 1
    result = mpc.evaluate_path(p, spec, law, "mpc", policy)
    assert result["cost"][0] == 0.5
    assert result["terminal"][0] == 0
    assert result["realized"][0] == 2
    assert result["action_counts"].tolist() == [1, 0, 1, 0]
    p["filled"][0] = False
    unfilled = mpc.evaluate_path(p, spec, law, "mpc", policy)
    assert unfilled["terminal"][0] == 1
    assert unfilled["cost"][0] == 1.75
    assert unfilled["exposure"][0] == 0.5


def test_walks_multiple_levels():
    class Levels:
        def top(self, side, n):
            return [(101, 1), (102, 3)] if side == "A" else [(100, 2), (99, 2)]

    assert tape.sweep(Levels(), 1, 3).tolist() == [101, 203, 305]
    assert tape.sweep(Levels(), -1, 4).tolist() == [100, 200, 299, 398]
    with pytest.raises(ValueError, match="depth"):
        tape.sweep(Levels(), 1, 5)


def test_split_and_time_checks(cfg):
    validate(cfg)
    with pytest.raises(ValueError, match="chronological"):
        validate(dict(cfg, test=[cfg["fit"][-1]]))
    cfg["latency"]["expiry_ms"] = 0
    with pytest.raises(ValueError, match="delays"):
        validate(cfg)


def test_bootstrap_resamples_days_with_zero_savings(cfg):
    estimate = interval([0, 0, 1], cfg["bootstrap"])
    assert estimate["mean"] == pytest.approx(1 / 3)
    assert estimate["positive_days"] == 1
    assert estimate["lower"] == 0


def test_published_control_tables(cfg):
    verify(ROOT, ROOT / "results/control", cfg)
