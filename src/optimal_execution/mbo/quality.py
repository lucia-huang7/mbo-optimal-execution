"""Day-level data quality gate that decides whether and up to which timestamp a normalized day may be replayed."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .normalize import DayStats, SessionWindow


def evaluate_day(stats: "DayStats", window: "SessionWindow") -> dict:
    crossed = stats.first_crossed_rth_ns is not None
    checks = {
        "single_instrument": len(stats.instruments) == 1,
        "no_flagged_bad_book": stats.flagged_bad_book == 0,
        "valid_lifecycle": sum(stats.exclusions.values()) == 0,
        "nonnegative_quantity": stats.negative_quantity == 0,
        "no_live_timestamp_reversal": stats.live_timestamp_reversals == 0,
        "snapshot_recovery_complete": stats.final_ready and not stats.final_in_snapshot,
        "book_ready_through_rth": stats.rth_records_before_ready == 0,
        "reference_book_agrees": stats.crosscheck_points > 0 and stats.crosscheck_mismatches == 0,
        "crossed_state_confirmed_by_reference": not crossed or bool(stats.reference_confirms_crossing),
    }
    valid_end_ns = stats.first_crossed_rth_ns if crossed else window.rth_close_ns
    session = window.rth_close_ns - window.rth_open_ns
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "replay_window": {
            "rth_open_utc": pd.Timestamp(window.rth_open_ns, tz="UTC"),
            "valid_end_utc": pd.Timestamp(valid_end_ns, tz="UTC"),
            "truncated_at_crossed_state": crossed,
            "rth_fraction_replayed": (valid_end_ns - window.rth_open_ns) / session,
        },
        "evidence": {
            "records": stats.records,
            "instrument_ids": sorted(stats.instruments),
            "exclusions": dict(stats.exclusions),
            "flagged_bad_book": stats.flagged_bad_book,
            "negative_quantity": stats.negative_quantity,
            "live_timestamp_reversals": stats.live_timestamp_reversals,
            "rth_records_before_ready": stats.rth_records_before_ready,
            "reference_crosscheck_points": stats.crosscheck_points,
            "reference_crosscheck_mismatches": stats.crosscheck_mismatches,
            "first_crossed_rth_record": stats.first_crossed_rth_record,
        },
        "descriptive": {
            "venue_sequence_discontinuities": stats.sequence_discontinuities,
            "bad_ts_recv_in_snapshot": stats.bad_ts_recv_snapshot,
        },
    }
