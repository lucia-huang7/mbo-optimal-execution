"""Urgency-specific execution utility that prices latency, incompletion, fallback and adverse selection in basis points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd


@dataclass(frozen=True)
class UrgencyProfile:
    name: str
    latency_penalty_bps_per_second: float
    incomplete_penalty_bps: float
    fallback_penalty_bps: float
    adverse_penalty_weight: float


def load_profiles(config: Mapping[str, Mapping[str, Any]]) -> list[UrgencyProfile]:
    return [UrgencyProfile(name, float(p["latency_penalty_bps_per_second"]), float(p["incomplete_penalty_bps"]),
                           float(p["fallback_penalty_bps"]), float(p["adverse_penalty_weight"]))
            for name, p in config.items()]


def add_utilities(outcomes: pd.DataFrame, profiles: list[UrgencyProfile]) -> pd.DataFrame:
    if outcomes["time_to_completion_ms"].isna().any():
        raise ValueError("time_to_completion_ms must be defined for every action outcome")
    frames = []
    for profile in profiles:
        frame = outcomes.copy()
        frame["urgency"] = profile.name
        frame["latency_penalty_bps"] = frame.time_to_completion_ms / 1000 * profile.latency_penalty_bps_per_second
        frame["incomplete_penalty_bps"] = (1 - frame.completion_rate) * profile.incomplete_penalty_bps
        frame["fallback_penalty_bps"] = frame.deadline_fallback_quantity * profile.fallback_penalty_bps
        frame["adverse_penalty_bps"] = frame.adverse_selection_5s_bps.clip(lower=0) * profile.adverse_penalty_weight
        frame["utility_bps"] = (frame.total_execution_cost_bps + frame.latency_penalty_bps
                                + frame.incomplete_penalty_bps + frame.fallback_penalty_bps
                                + frame.adverse_penalty_bps)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
