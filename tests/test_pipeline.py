"""End-to-end pipeline test on synthetic days that also enforces the freeze-before-audit discipline."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from optimal_execution import pipeline
from optimal_execution.mbo.normalize import SessionWindow, normalize_day
from synthetic import SyntheticDay, chunks

REPO = Path(__file__).resolve().parents[1]
DAYS = {"router_selection": ["2025-04-01"], "development": ["2025-04-01", "2025-04-02"], "audit": ["2025-04-03"],
        "validation": ["2025-04-04"]}
CRITERIA = {"validation": {"urgency": "patient", "ci_lower_above_zero": True, "min_positive_days": 1}}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    (root / "configs").mkdir()
    data = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    data["session"].update(rth_open_utc="13:30:00", rth_close_utc="13:40:00")
    data["days"] = DAYS
    data["holdout_criteria"] = CRITERIA
    (root / "configs/data.yaml").write_text(yaml.safe_dump(data))
    study = yaml.safe_load((REPO / "configs/study.yaml").read_text())
    study["arrivals"] = {"warmup_seconds": 60, "grid_seconds": 60, "close_buffer_seconds": 60}
    study["bootstrap"]["repetitions"] = 200
    (root / "configs/study.yaml").write_text(yaml.safe_dump(study))
    project = pipeline.Project(root)
    for seed, day in enumerate(sorted({d for days in DAYS.values() for d in days})):
        window = SessionWindow(project.session_ns(day, "rth_open_utc"), project.session_ns(day, "rth_close_utc"))
        frame = SyntheticDay(day, seed).generate("13:30:00", "13:40:00")
        assert normalize_day(chunks(frame), project.day_dir("normalized", day), 0.25, window, 500)["passed"]
    return project


def test_audit_days_cannot_be_replayed_before_the_router_is_frozen(project):
    for group in ("audit", "validation"):
        with pytest.raises(RuntimeError, match="audit days"):
            pipeline.replay(project, DAYS[group], 1)
    with pytest.raises(RuntimeError, match="held-out"):
        pipeline.audit(project, "development")
    with pytest.raises(RuntimeError, match="not frozen"):
        pipeline.audit(project)


def test_full_pipeline_produces_complete_results(project):
    pipeline.replay(project, DAYS["development"], 1)
    pipeline.select_router(project)
    pipeline.evaluate(project)
    pipeline.audit(project)
    pipeline.audit(project, "validation")
    results = project.path("results")
    lock = json.loads((results / "router_lock.json").read_text())
    assert set(lock["routes"]) == {"patient", "balanced", "urgent"} and lock["selection_days"] == DAYS["router_selection"]
    validation = json.loads((results / "validation" / "summary.json").read_text())
    assert set(validation["criteria"]["checks"]) == {"ci_lower_above_zero", "min_positive_days"}
    assert validation["criteria"]["passed"] == all(validation["criteria"]["checks"].values())
    for name, days in (("development", DAYS["development"]), ("audit", DAYS["audit"]), ("validation", DAYS["validation"])):
        summary = json.loads((results / name / "summary.json").read_text())
        assert all(summary["integrity"].values())
        assert summary["dataset"]["action_rows"] == summary["dataset"]["urgency_contexts"] * 8
        assert summary["days"] == days
        daily = pd.read_csv(results / name / "router_daily.csv")
        assert set(daily.trading_date) == set(days)


def test_replay_is_deterministic(project):
    day = DAYS["development"][0]
    before = pd.read_parquet(project.day_dir("replay", day) / "outcomes.parquet")
    shutil.rmtree(project.day_dir("replay", day))
    pipeline.replay(project, [day], 1)
    pd.testing.assert_frame_equal(before, pd.read_parquet(project.day_dir("replay", day) / "outcomes.parquet"))


def test_changing_the_study_after_freezing_is_rejected(project):
    path = project.root / "configs/study.yaml"
    original = path.read_text()
    try:
        path.write_text(original + "\n")
        with pytest.raises(RuntimeError, match="changed after the router was frozen"):
            pipeline.evaluate(project)
    finally:
        path.write_text(original)


def test_quality_table_keeps_rows_for_days_not_normalized_locally(project):
    path = project.path("results") / "data_quality.csv"
    pd.DataFrame([{"trading_date": "2025-03-31", "role": "development", "passed": True}]).to_csv(path, index=False)
    pipeline.write_quality_table(project)
    table = pd.read_csv(path, dtype={"trading_date": str})
    assert "2025-03-31" in set(table.trading_date)
    assert set(table.loc[table.trading_date.eq("2025-04-04"), "role"]) == {"validation"}
    assert table.trading_date.is_unique
