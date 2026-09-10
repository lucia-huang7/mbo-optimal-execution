"""Cost sign conventions, the accounting identity and the urgency utility formula."""

import pandas as pd
import pytest

from optimal_execution.replay.accounting import cost_bps, execution_costs, markout_bps
from optimal_execution.replay.actions import passive_price
from optimal_execution.replay.utility import UrgencyProfile, add_utilities

PATIENT = UrgencyProfile("patient", 0.002, 1.0, 0.25, 0.05)


def test_paying_up_is_a_positive_cost_on_both_sides():
    assert cost_bps("buy", 101, 100) > 0 and cost_bps("sell", 99, 100) > 0
    assert markout_bps("buy", 100, 99) < 0 and markout_bps("sell", 100, 101) < 0


def test_deadline_fallback_is_charged_and_accounting_identity_holds():
    costs = execution_costs("buy", 1, 100.5, [], 101)
    assert costs["deadline_fallback_quantity"] == 1 and costs["completion_rate"] == 0
    assert costs["total_execution_cost_bps"] == pytest.approx(cost_bps("buy", 101, 100.5))
    mixed = execution_costs("sell", 3, 100.5, [(1, 101, 1), (2, 102, 1)], 99)
    assert abs(mixed["accounting_error_bps"]) < 1e-10 and mixed["fallback_cost_bps"] > 0


def test_improve_never_crosses_and_is_infeasible_at_one_tick():
    assert passive_price("improve_one_tick", "buy", 100, 101) is None
    assert passive_price("improve_one_tick", "buy", 100, 102) == 101
    assert passive_price("improve_one_tick", "sell", 100, 102) == 101
    assert passive_price("join_best", "sell", 100, 102) == 102


def outcome(**overrides):
    row = {"total_execution_cost_bps": 1.0, "time_to_completion_ms": 100.0, "completion_rate": 0.5,
           "deadline_fallback_quantity": 0.5, "adverse_selection_5s_bps": 2.0}
    row.update(overrides)
    return pd.DataFrame([row])


def test_utility_adds_every_penalty_in_basis_points():
    utility = add_utilities(outcome(), [PATIENT]).utility_bps.iloc[0]
    assert utility == pytest.approx(1 + 0.1 * 0.002 + 0.5 * 1.0 + 0.5 * 0.25 + 2 * 0.05)


def test_favorable_markout_is_not_rewarded():
    assert add_utilities(outcome(adverse_selection_5s_bps=-10.0), [PATIENT]).adverse_penalty_bps.eq(0).all()


def test_every_profile_scores_the_same_outcomes():
    profiles = [PATIENT, UrgencyProfile("urgent", 0.1, 4.0, 1.5, 0.2)]
    scored = add_utilities(outcome(), profiles)
    assert scored.urgency.tolist() == ["patient", "urgent"] and scored.total_execution_cost_bps.nunique() == 1


def test_undefined_completion_time_is_rejected():
    with pytest.raises(ValueError):
        add_utilities(outcome(time_to_completion_ms=None), [PATIENT])
