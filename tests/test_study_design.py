"""Checks that the configured study design is calendar-driven, chronologically separated and internally consistent."""

from datetime import date
from pathlib import Path

import yaml

from optimal_execution.mbo.calendar import eligible_days, exclusion_reason
from optimal_execution.replay.actions import load_actions
from optimal_execution.replay.utility import load_profiles

ROOT = Path(__file__).resolve().parents[1]
DATA = yaml.safe_load((ROOT / "configs/data.yaml").read_text())
STUDY = yaml.safe_load((ROOT / "configs/study.yaml").read_text())
DAYS = {name: [d if isinstance(d, date) else date.fromisoformat(d) for d in days] for name, days in DATA["days"].items()}


def test_days_are_the_first_eligible_april_sessions():
    april = eligible_days(date(2025, 4, 1), date(2025, 4, 30))
    assert DAYS["development"] + DAYS["audit"] == april[:15]
    assert exclusion_reason(date(2025, 4, 18)) == "good_friday_holiday"


def test_router_selection_precedes_and_audit_follows_development():
    assert set(DAYS["router_selection"]) <= set(DAYS["development"])
    assert max(DAYS["development"]) < min(DAYS["audit"])


def test_actions_and_profiles_are_well_formed():
    actions = load_actions(STUDY["actions"])
    assert len(actions) == 8 and actions["market_now"].is_market
    assert [actions[f"join_best_{ms}ms"].patience_ms for ms in (100, 250, 500, 1000)] == [100, 250, 500, 1000]
    profiles = {p.name: p for p in load_profiles(STUDY["urgency_profiles"])}
    assert list(profiles) == ["patient", "balanced", "urgent"]
    assert profiles["patient"].latency_penalty_bps_per_second < profiles["urgent"].latency_penalty_bps_per_second


def test_credentials_never_live_in_the_repository():
    text = "".join(p.read_text() for p in ROOT.glob("configs/*.yaml"))
    assert "DATABENTO_API_KEY" not in text and "db-" not in text
