"""Router selection, paired benchmark evaluation and trading-day cluster bootstrap tests."""

import numpy as np
import pandas as pd
import pytest

from optimal_execution.analysis.bootstrap import day_cluster_bootstrap
from optimal_execution.analysis.router import evaluate_routes, paired_with_benchmark, select_routes

ACTIONS = ["market_now", "join_best", "improve_one_tick_then_cross"]


def outcomes(days=4, decisions=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        for k in range(decisions):
            decision = f"2025-04-0{d + 1}:{k:04d}:buy"
            for urgency, edge in (("patient", 0.3), ("urgent", -0.4)):
                for action in ACTIONS:
                    cost = 1.0 if action == "market_now" else 1.0 - edge + rng.normal(0, 0.1)
                    rows.append({"trading_date": f"2025-04-0{d + 1}", "decision_id": decision,
                                 "arrival_id": decision[:-4], "urgency": urgency, "action": action,
                                 "total_execution_cost_bps": cost, "utility_bps": cost, "completion_rate": 1.0,
                                 "deadline_fallback_quantity": 0, "adverse_selection_5s_bps": 0.0})
    return pd.DataFrame(rows)


def test_routes_minimize_mean_utility_per_urgency():
    routes = select_routes(outcomes(), ACTIONS)
    assert routes["urgent"] == "market_now" and routes["patient"] != "market_now"


def test_ties_resolve_by_configured_action_order():
    frame = outcomes()
    frame["utility_bps"] = 1.0
    assert select_routes(frame, ACTIONS) == {"patient": "market_now", "urgent": "market_now"}


def test_paired_saving_is_benchmark_minus_choice_within_each_decision():
    paired = paired_with_benchmark(outcomes(), "patient", "join_best")
    assert paired.decision_id.is_unique and (paired.utility_saving_bps == 1.0 - paired.utility_bps).all()


def test_benchmark_route_has_zero_saving():
    reports, daily = evaluate_routes(outcomes(), {"urgent": "market_now"}, 200, 1)
    assert reports[0]["utility_saving_vs_market"]["mean"] == 0 and daily.utility_saving_bps.eq(0).all()


def test_bootstrap_resamples_days_and_is_reproducible():
    first = day_cluster_bootstrap([0.1, 0.2, 0.05, 0.3], 500, 42)
    assert first == day_cluster_bootstrap([0.1, 0.2, 0.05, 0.3], 500, 42)
    assert first["days"] == 4 and first["positive_days"] == 4
    assert first["ci_lower"] <= first["mean"] <= first["ci_upper"]
    assert first["mean"] == pytest.approx(0.1625)


def test_bootstrap_rejects_empty_input():
    with pytest.raises(ValueError):
        day_cluster_bootstrap([], 10, 1)
