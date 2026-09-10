"""Urgency router selection on calibration days and paired evaluation against market-now on held-out days."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from ..replay.actions import BENCHMARK_ACTION
from .bootstrap import day_cluster_bootstrap


def select_routes(outcomes: pd.DataFrame, action_order: Sequence[str]) -> dict[str, str]:
    routes = {}
    for urgency, frame in outcomes.groupby("urgency", sort=True):
        means = frame.groupby("action").utility_bps.mean().reindex(action_order).dropna()
        routes[urgency] = str(means.index[means.to_numpy().argmin()])
    return routes


def paired_with_benchmark(outcomes: pd.DataFrame, urgency: str, action: str) -> pd.DataFrame:
    frame = outcomes[outcomes.urgency.eq(urgency)]
    chosen = frame[frame.action.eq(action)]
    benchmark = (frame[frame.action.eq(BENCHMARK_ACTION)][["decision_id", "total_execution_cost_bps", "utility_bps"]]
                 .rename(columns={"total_execution_cost_bps": "benchmark_cost_bps", "utility_bps": "benchmark_utility_bps"}))
    paired = chosen.merge(benchmark, on="decision_id", validate="one_to_one")
    paired["cost_saving_bps"] = paired.benchmark_cost_bps - paired.total_execution_cost_bps
    paired["utility_saving_bps"] = paired.benchmark_utility_bps - paired.utility_bps
    return paired


def tail_metrics(costs: pd.Series) -> dict[str, float]:
    q90 = costs.quantile(0.90)
    return {"q95_cost_bps": float(costs.quantile(0.95)), "cvar90_cost_bps": float(costs[costs >= q90].mean())}


def evaluate_routes(outcomes: pd.DataFrame, routes: dict[str, str], repetitions: int,
                    seed: int) -> tuple[list[dict], pd.DataFrame]:
    reports, daily_frames = [], []
    for urgency in sorted(routes):
        action = routes[urgency]
        paired = paired_with_benchmark(outcomes, urgency, action)
        daily = (paired.groupby("trading_date", sort=True)
                 .agg(decisions=("decision_id", "nunique"), utility_saving_bps=("utility_saving_bps", "mean"),
                      cost_saving_bps=("cost_saving_bps", "mean"), completion=("completion_rate", "mean"),
                      fallback_rate=("deadline_fallback_quantity", "mean"))
                 .reset_index())
        daily.insert(0, "urgency", urgency)
        daily_frames.append(daily)
        reports.append({
            "urgency": urgency,
            "action": action,
            "decisions": int(len(paired)),
            "completion": float(paired.completion_rate.mean()),
            "fallback_rate": float(paired.deadline_fallback_quantity.mean()),
            "raw_cost_mean_bps": float(paired.total_execution_cost_bps.mean()),
            "utility_mean_bps": float(paired.utility_bps.mean()),
            "adverse_5s_mean_bps": float(paired.adverse_selection_5s_bps.mean()),
            **tail_metrics(paired.total_execution_cost_bps),
            "utility_saving_vs_market": day_cluster_bootstrap(daily.utility_saving_bps, repetitions, seed),
            "cost_saving_vs_market": day_cluster_bootstrap(daily.cost_saving_bps, repetitions, seed),
        })
    return reports, pd.concat(daily_frames, ignore_index=True)
