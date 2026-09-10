"""Structural integrity checks that every matched action outcome table must pass before it is analyzed."""

from __future__ import annotations

import numpy as np
import pandas as pd

ACCOUNTING_TOLERANCE_BPS = 1e-8
QUEUE_COLUMNS = ["queue_ahead_at_arrival", "queue_ahead_remaining", "cancel_ahead_quantity", "traded_ahead_quantity"]
FINITE_COLUMNS = ["total_execution_cost_bps", "utility_bps", "completion_rate", "time_to_completion_ms",
                  "deadline_fallback_quantity", "realized_markout_1s_bps", "realized_markout_5s_bps"]


def check_outcomes(outcomes: pd.DataFrame, actions: list[str], urgencies: list[str],
                   lifecycle_errors: int) -> dict[str, bool]:
    keys = ["decision_id", "urgency", "action"]
    matrix = outcomes.groupby(["decision_id", "urgency"]).action.nunique()
    return {
        "lifecycle_errors_zero": lifecycle_errors == 0,
        "complete_action_matrix": bool(len(outcomes) == outcomes.decision_id.nunique() * len(urgencies) * len(actions)
                                       and matrix.eq(len(actions)).all()),
        "unique_rows": not outcomes.duplicated(keys).any(),
        "matched_future_per_decision": bool(outcomes.groupby("decision_id").arrival_id.nunique().eq(1).all()),
        "queue_nonnegative": bool(outcomes[QUEUE_COLUMNS].ge(0).all().all()),
        "fills_bounded": bool(outcomes.filled_quantity.between(0, outcomes.child_quantity).all()),
        "accounting_identity": bool(outcomes.accounting_error_bps.abs().max() <= ACCOUNTING_TOLERANCE_BPS),
        "finite_metrics": bool(np.isfinite(outcomes[FINITE_COLUMNS].to_numpy(float)).all()),
        "fill_latency_defined_when_filled": bool(outcomes.loc[outcomes.full_fill, "fill_latency_ms"].notna().all()),
    }
