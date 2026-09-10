"""Regression checks for the public out-of-sample figures and execution paths."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from optimal_execution.analysis.atlas import execution_paths
from optimal_execution.pipeline import Project, figure_inputs

ROOT = Path(__file__).resolve().parents[1]


def test_validation_tables_match_the_frozen_rule():
    route, daily, actions, queues = figure_inputs(Project(ROOT), "validation")
    paths = pd.read_csv(ROOT / "results/validation/execution_paths.csv")
    assert route["decisions"] == 6980
    assert set(paths.trading_date) == set(daily.trading_date)
    assert paths[["immediate_cross", "passive_fill", "deadline_cross"]].sum(axis=1).equals(paths.decisions)
    counts = paths.groupby("action").sum(numeric_only=True)
    summary = actions[actions.urgency.eq("patient")].set_index("action")
    assert counts.decisions.equals(summary.decisions)
    pd.testing.assert_series_equal(
        counts.deadline_cross / counts.decisions, summary.fallback_rate, check_names=False
    )
    posted = queues[queues.urgency.eq("patient") & queues.action.eq("join_best_500ms")]
    assert (posted.fill_rate * posted.decisions).sum() == pytest.approx(
        counts.loc["join_best_500ms", "passive_fill"]
    )


@pytest.mark.parametrize("field", ["decisions", "utility_saving_bps", "trading_date"])
def test_figure_inputs_reject_mixed_samples(tmp_path, field):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    folder = tmp_path / "results/validation"
    shutil.copytree(ROOT / "results/validation", folder)
    shutil.copy(ROOT / "results/router_lock.json", folder.parent)
    path = folder / "router_daily.csv"
    daily = pd.read_csv(path)
    first = daily.index[daily.urgency.eq("patient")][0]
    daily.at[first, field] = "2025-04-01" if field == "trading_date" else 11
    daily.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Daily"):
        figure_inputs(Project(tmp_path), "validation")


def test_execution_path_counts_each_decision_once():
    frame = pd.DataFrame(
        {
            "trading_date": ["2025-05-07"] * 4,
            "decision_id": [1, 2, 3, 1],
            "action": ["improve_one_tick_then_cross"] * 3 + ["market_now"],
            "action_feasible": [False, True, True, True],
            "deadline_fallback_quantity": [0, 0, 1, 0],
        }
    )
    scored = pd.concat([frame.assign(urgency=u) for u in ("patient", "balanced", "urgent")])
    counts = execution_paths(scored).set_index("action")
    assert counts.immediate_cross.tolist() == [1, 1]
    assert counts.passive_fill.tolist() == [1, 0]
    assert counts.deadline_cross.tolist() == [1, 0]
