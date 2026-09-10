"""Trading-day cluster bootstrap that treats each day, not each intraday decision, as the independent unit."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def day_cluster_bootstrap(daily_values: Sequence[float], repetitions: int, seed: int) -> dict[str, float | int]:
    values = np.asarray(daily_values, dtype=float)
    if len(values) == 0:
        raise ValueError("at least one trading day is required")
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(repetitions)])
    return {
        "mean": float(values.mean()),
        "se": float(draws.std(ddof=1)),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
        "days": int(len(values)),
        "positive_days": int((values > 0).sum()),
        "repetitions": int(repetitions),
        "seed": int(seed),
    }
