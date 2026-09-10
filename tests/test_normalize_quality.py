"""Normalization and day-quality gate tests on synthetic MBO days, including crossed-state truncation."""

import json

import pandas as pd
import pytest

from optimal_execution.mbo.normalize import SessionWindow, normalize_day
from synthetic import SyntheticDay, chunks

DAY = "2025-04-01"
WINDOW = SessionWindow(pd.Timestamp(f"{DAY}T13:30:00Z").value, pd.Timestamp(f"{DAY}T13:45:00Z").value)


def normalize(tmp_path, frame, name="day", stride=500):
    return normalize_day(chunks(frame), tmp_path / name, 0.25, WINDOW, stride)


def test_clean_day_passes_and_reference_book_agrees(tmp_path):
    report = normalize(tmp_path, SyntheticDay(DAY, 1).generate("13:30:00", "13:45:00"))
    assert report["passed"], report["checks"]
    assert report["evidence"]["reference_crosscheck_points"] > 10
    assert report["replay_window"]["rth_fraction_replayed"] == 1.0
    events = pd.read_parquet(tmp_path / "day" / "events")
    assert events.source_record_id.is_monotonic_increasing and not events.excluded.any()
    assert json.loads((tmp_path / "day" / "quality.json").read_text())["passed"]


def test_invalid_lifecycle_records_are_excluded_and_fail_the_gate(tmp_path):
    frame = SyntheticDay(DAY, 2, invalid_cancel_prob=0.01).generate("13:30:00", "13:45:00")
    report = normalize(tmp_path, frame)
    events = pd.read_parquet(tmp_path / "day" / "events")
    assert not report["passed"] and not report["checks"]["valid_lifecycle"]
    assert events.excluded.sum() == report["evidence"]["exclusions"]["invalid_cancel"] > 0


def test_off_tick_price_is_excluded(tmp_path):
    frame = SyntheticDay(DAY, 3).generate("13:30:00", "13:45:00")
    index = frame.index[frame.action.eq("A")][-1]
    frame.loc[index, "price"] += 0.1
    report = normalize(tmp_path, frame)
    assert report["evidence"]["exclusions"] == {"invalid_tick": 1}


def test_crossed_state_truncates_replay_window_when_reference_confirms(tmp_path):
    frame = SyntheticDay(DAY, 4).generate("13:30:00", "13:45:00", crossed_at="13:40:00")
    report = normalize(tmp_path, frame)
    window = report["replay_window"]
    assert report["passed"] and window["truncated_at_crossed_state"]
    assert pd.Timestamp(window["valid_end_utc"]) >= pd.Timestamp(f"{DAY}T13:40:00Z")
    assert pd.Timestamp(window["valid_end_utc"]) < pd.Timestamp(f"{DAY}T13:40:01Z")
    assert window["rth_fraction_replayed"] == pytest.approx(10 / 15, abs=1e-3)


def test_normalization_is_deterministic(tmp_path):
    frame = SyntheticDay(DAY, 5).generate("13:30:00", "13:40:00")
    first, second = normalize(tmp_path, frame, "a"), normalize(tmp_path, frame, "b")
    assert first == second
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "a" / "snapshots"), pd.read_parquet(tmp_path / "b" / "snapshots"))


def test_existing_day_is_never_overwritten(tmp_path):
    frame = SyntheticDay(DAY, 6).generate("13:30:00", "13:35:00")
    normalize(tmp_path, frame)
    with pytest.raises(FileExistsError):
        normalize(tmp_path, frame)
