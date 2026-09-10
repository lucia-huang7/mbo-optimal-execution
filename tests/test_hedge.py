"""Risk conventions, date alignment, public figures and execution constraints."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optimal_execution.hedge.__main__ import verify
from optimal_execution.hedge.attribution import (
    bond_risk,
    fit,
    matched,
    premium,
    regress,
    sizing,
)
from optimal_execution.hedge.execution import solve_schedule
from optimal_execution.hedge.sources import factors, history
from optimal_execution.io import read_yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = read_yaml(ROOT / "configs/hedge.yaml")
OUT = ROOT / "results/hedge"
STUDY = json.loads((OUT / "study.json").read_text())


def test_bond_dv01_and_convexity():
    curve = {2: 0.04, 5: 0.041, 10: 0.043, 30: 0.046}
    bond = bond_risk(12, 0.05, curve, 0.01)
    assert sum(bond["key_rate_dv01"].values()) == pytest.approx(bond["dv01"], rel=1e-6)
    assert bond["duration"] == pytest.approx(bond["spread_duration"])
    assert bond["convexity"] > 0
    dy = 0.005
    exact = bond_risk(12, 0.05, curve, 0.01 + dy)["pv"] / bond["pv"] - 1
    first = -bond["duration"] * dy
    second = first + bond["convexity"] * dy**2 / 2
    assert abs(second - exact) < 0.03 * abs(first - exact)


def test_discount_does_not_adjust_for_dividends():
    d = pd.DataFrame({"close": [95, 101], "nav": [100, 100], "payout": [1, 2]})
    assert np.allclose(premium(d), [-5, 1])
    with pytest.raises(ValueError):
        premium(d.assign(nav=0))


def test_issuer_historical_worksheet(tmp_path):
    rows = [["As Of", "NAV per Share", "Ex-Dividends"], ["Mar 19, 2020", "100.1", "--"]]
    xml = "".join(
        "<ss:Row>"
        + "".join(f"<ss:Cell><ss:Data>{v}</ss:Data></ss:Cell>" for v in row)
        + "</ss:Row>"
        for row in rows
    )
    f = tmp_path / "test.xml"
    f.write_text(
        'x&y<ss:Worksheet ss:Name="Historical"><ss:Table>'
        + xml
        + "</ss:Table></ss:Worksheet>"
    )
    x = history(f)
    assert x.iloc[0].to_list() == [100.1, 0.0]


def test_matching_compounds_payout_before_calendar_join():
    dates = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03"])
    f = pd.DataFrame(
        {
            "nav": [100.0, 99.0, 100.0],
            "close": [100.0, 99.0, 100.0],
            "payout": [0.0, 1.0, 0.0],
        },
        index=dates,
    )
    y = pd.DataFrame(1.0, index=dates[[0, 2]], columns=factors(CFG))
    y.iloc[-1] += 0.01
    cfg = {**CFG, "test_end": "2024-01-03"}
    panel = matched({"LQD": f, "HYG": f}, y, cfg)
    assert panel.iloc[0].LQD_nav == pytest.approx(1e4 / 99)
    assert panel.iloc[0].DGS2 == pytest.approx(1.0)
    f.loc[dates[1], "close"] = np.nan
    with pytest.raises(ValueError, match="ex-date"):
        matched({"LQD": f}, y, cfg)


def test_regression_sign_intercept_and_fit_cutoff():
    x = np.array([[1, 2], [2, 1], [3, 5], [4, 3]])
    assert np.allclose(regress(x, 2 - x @ [8.0, 3.0]), [8.0, 3.0])
    with pytest.raises(ValueError, match="rank"):
        regress(np.ones((3, 2)), np.ones(3))
    with pytest.raises(ValueError, match="training"):
        fit(
            pd.DataFrame({"LQD_nav": [4]}, index=[pd.Timestamp(CFG["test_start"])]), CFG
        )


def test_futures_rounding_and_credit_direction():
    b = pd.DataFrame(STUDY["exposures"]).loc[factors(CFG)]
    legs = sizing(b, CFG)
    for k in CFG["rates"]:
        v = legs[k]
        assert abs(v["residual"]) <= v["unit_dv01"] / 2
        assert v["short_contracts"] > 0
    for f in CFG["funds"].values():
        leg = legs[f["spread"]]
        assert leg["protection_usd"] * f["risky_years"] * 1e-4 == pytest.approx(
            leg["target"]
        )


def test_ac_inverse_cost_limit_and_deadline():
    u = solve_schedule(
        np.array([1.0]), np.array([[100.0], [400.0]]), np.array([[25.0]]), 0.0
    )
    assert np.allclose(u[:, 0], [0.8, 0.2], atol=1e-6)
    fast = solve_schedule(
        np.array([1.0]), np.array([[100.0], [400.0]]), np.array([[25.0]]), 2.0
    )
    assert fast[0, 0] > 0.8 and np.allclose(fast.sum(0), 1)
    with pytest.raises(ValueError, match="convex"):
        solve_schedule(np.ones(1), np.ones((2, 1)), np.array([[-1.0]]), 1.0)


def test_schedule_uses_canonical_risk_order_and_no_early_shock():
    from optimal_execution.hedge.execution import schedules

    legs = {k: STUDY["sizing"][k] for k in STUDY["factors"]}
    runs = schedules(np.array(STUDY["factor_covariance_bp2"]), legs, CFG)
    for k, v in runs.items():
        assert v["score"] == pytest.approx(STUDY["execution"][k]["score"], rel=1e-6)
    t = CFG["execution"]["stress_bucket"]
    assert np.array_equal(runs["joint"]["trades"][:t], runs["replan"]["trades"][:t])
    assert runs["replan"]["score"] <= runs["joint"]["score"]


@pytest.mark.parametrize(
    "subset,label", [("full", None), ("omit", "omit_largest_basis")]
)
def test_dashboard_variance(subset, label):
    s = STUDY["metrics"]["test"]["combined"]
    if label:
        s = s[label]
    cov = np.array(STUDY["lab"][subset])
    for key, raw in [("close", [0, 0, 0.6, 0.4]), ("nav", [0.6, 0.4, 0, 0])]:
        w = np.array(raw + [0.6, 0.4, 0.6, 0.4])
        assert np.sqrt(w @ cov @ w) == pytest.approx(s[key]["rates_credit"])


def test_aggregates_and_es_paths():
    verify(OUT, CFG)
    folder = ROOT / "results/control"
    profiles = pd.read_csv(folder / "inventory.csv")
    m = json.loads((folder / "summary.json").read_text())["mpc_test"]
    for name, x in profiles.groupby("strategy"):
        assert x.lots.is_monotonic_decreasing
        assert x.lots.iloc[0] == 4
        assert x.lots.iloc[-1] / 4 == pytest.approx(m[name]["terminal_share"])
