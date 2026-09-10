"""Descriptive action-level tables that summarize cost, completion and queue mechanics across matched outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..replay.actions import BENCHMARK_ACTION

QUEUE_BUCKETS = [-1, 0, 10, 50, 200, np.inf]
QUEUE_LABELS = ["0", "1-10", "11-50", "51-200", ">200"]


def action_summary(outcomes: pd.DataFrame) -> pd.DataFrame:
    return (outcomes.groupby(["urgency", "action"])
            .agg(decisions=("decision_id", "size"),
                 completion=("completion_rate", "mean"),
                 fallback_rate=("deadline_fallback_quantity", "mean"),
                 raw_cost_mean_bps=("total_execution_cost_bps", "mean"),
                 raw_cost_q95_bps=("total_execution_cost_bps", lambda s: s.quantile(0.95)),
                 utility_mean_bps=("utility_bps", "mean"),
                 time_to_completion_median_ms=("time_to_completion_ms", "median"),
                 adverse_5s_mean_bps=("adverse_selection_5s_bps", "mean"),
                 queue_ahead_mean=("queue_ahead_at_arrival", "mean"))
            .reset_index())


def queue_fill_table(outcomes: pd.DataFrame) -> pd.DataFrame:
    frame = outcomes.assign(
        queue_bucket=pd.cut(outcomes.queue_ahead_at_arrival, QUEUE_BUCKETS, labels=QUEUE_LABELS),
        passive_fill=outcomes.filled_quantity.gt(0),
    )
    return (frame.groupby(["urgency", "action", "queue_bucket"], observed=True)
            .agg(decisions=("decision_id", "size"), fill_rate=("passive_fill", "mean"))
            .reset_index()
            .assign(queue_bucket=lambda x: x.queue_bucket.astype(str)))


def execution_paths(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Count one fill path per action and decision, before applying urgency weights."""
    unique = outcomes.drop_duplicates(["decision_id", "action"])
    crosses = unique.action.eq(BENCHMARK_ACTION) | ~unique.action_feasible
    deadline = unique.deadline_fallback_quantity.gt(0)
    return (unique.assign(immediate_cross=crosses, passive_fill=~crosses & ~deadline, deadline_cross=deadline)
            .groupby(["trading_date", "action"], as_index=False)
            .agg(decisions=("decision_id", "size"), immediate_cross=("immediate_cross", "sum"),
                 passive_fill=("passive_fill", "sum"), deadline_cross=("deadline_cross", "sum")))
