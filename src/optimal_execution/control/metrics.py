"""Paired comparisons within timestamp and side, with uncertainty across sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def latency_day(panel, cfg):
    spec = cfg["latency"]
    records = []
    for sample in ("clock", "quote"):
        subset = panel[panel["sample"].eq(sample)]
        pairs = {}
        for delay, x in subset.groupby("delay_us"):
            pairs[delay] = x.set_index(
                ["decision", "sign"], drop=False, verify_integrity=True
            ).sort_index()
        if set(pairs) != set(spec["delays_us"]):
            raise ValueError("missing latency scenario")
        ref = pairs[spec["reference_us"]]
        if (
            not ref.sign.isin([-1, 1]).all()
            or not ref.sign.groupby(level=0).size().eq(2).all()
        ):
            raise ValueError("each decision must have both sides")
        for delay, x in pairs.items():
            fields = ["day", "mid", "bid", "ask"]
            if not ref[fields].equals(x[fields]):
                raise ValueError("latency decisions and prices must match")
            resting = ~x.immediate
            both = resting & ~ref.immediate
            passive = resting & x.filled
            adverse = x.sign * (x.price - x.markout_mid)
            gain = x.sign * (ref.price - x.price)
            ahead = (ref.ahead - x.ahead)[both]
            records.append(
                {
                    "day": x.day.iloc[0],
                    "sample": sample,
                    "delay_us": delay,
                    "pairs": len(x),
                    "queue_mean": x.ahead[resting].mean(),
                    "both_resting": both.sum(),
                    "queue_changed": (ahead != 0).sum(),
                    "queue_gain": ahead.mean(),
                    "fill_rate": x.filled.mean(),
                    "immediate_rate": x.immediate.mean(),
                    "passive_rate": passive.mean(),
                    "touch_rate": x.touch.mean(),
                    "fill_flips": (x.filled != ref.filled).sum(),
                    "adverse_ticks": adverse.mean(),
                    "passive_adverse_ticks": adverse[passive].mean(),
                    "cost_ticks": (x.sign * (x.price - x.mid)).mean(),
                    "worst_ticks": gain.min(),
                    "best_ticks": gain.max(),
                    "improved": (gain > 0).sum(),
                    "worse": (gain < 0).sum(),
                    "saving_usd": gain.mean() * cfg["tick_usd"],
                    "taker_saving_usd": (x.sign * (ref.taker - x.taker)).mean()
                    * cfg["tick_usd"],
                    "fifo_saving_usd": (x.sign * (ref.fifo_price - x.fifo_price)).mean()
                    * cfg["tick_usd"],
                }
            )
    return records


def interval(values, cfg):
    """Percentile interval for the equal-session mean, including zero-effect days."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.integers(0, len(values), (cfg["repetitions"], len(values)))
    lower, upper = np.quantile(values[idx].mean(axis=1), [0.025, 0.975])
    return {
        "mean": values.mean(),
        "lower": lower,
        "upper": upper,
        "positive_days": (values > 0).sum(),
        "negative_days": (values < 0).sum(),
    }


def latency_summary(daily, cfg):
    spec = cfg["latency"]
    out = {}
    counts = [
        "pairs",
        "both_resting",
        "queue_changed",
        "fill_flips",
        "improved",
        "worse",
    ]
    means = [
        "queue_mean",
        "queue_gain",
        "fill_rate",
        "passive_rate",
        "immediate_rate",
        "touch_rate",
        "adverse_ticks",
        "passive_adverse_ticks",
        "cost_ticks",
    ]
    for sample in ("clock", "quote"):
        table = daily[daily["sample"] == sample]
        ref = (
            table[table.delay_us == spec["reference_us"]].set_index("day").sort_index()
        )
        out[sample] = {}
        for delay in spec["delays_us"]:
            x = table[table.delay_us == delay].set_index("day").sort_index()
            if not x.pairs.equals(ref.pairs) or not np.allclose(
                (ref.cost_ticks - x.cost_ticks) * cfg["tick_usd"],
                x.saving_usd,
                atol=1e-12,
            ):
                raise ValueError("inconsistent matched shortfall")
            out[sample][str(delay)] = {
                **x[counts].sum().to_dict(),
                "worst_ticks": x.worst_ticks.min(),
                "best_ticks": x.best_ticks.max(),
                **x[means].mean().to_dict(),
                "fill_change_pp": interval(
                    100 * (x.fill_rate - ref.fill_rate), cfg["bootstrap"]
                ),
                **{
                    c: interval(x[c], cfg["bootstrap"])
                    for c in ["saving_usd", "taker_saving_usd", "fifo_saving_usd"]
                },
            }
    return out


def mpc_summary(daily, cfg):
    # Both sides face the same set of start times and get equal weight.
    if not daily.groupby("day").parents.nunique().eq(1).all():
        raise ValueError("different parent counts across sides or strategies")
    m = cfg["mpc"]
    if not np.allclose(
        daily.cost_ticks + m["primary_weight"] * daily.exposure_risk, daily.loss_ticks
    ):
        raise ValueError("inconsistent risk objective")
    means = [
        "cost_ticks",
        "exposure_risk",
        "loss_ticks",
        "realized_risk",
        "terminal_share",
        "forced_parent_rate",
        "passive_share",
        "first_cross_share",
        "inventory_seconds",
    ]
    averages = daily.groupby(["strategy", "day"])[means].mean()
    primary = averages.loc["mpc"]
    out = {}
    for name, group in averages.groupby(level=0):
        x = group.droplevel(0)
        diff = x - primary
        out[name] = {
            **x.mean().to_dict(),
            "parents": daily.loc[daily.strategy.eq(name), "parents"].sum(),
            "mpc_cost_saving_ticks": interval(diff.cost_ticks, cfg["bootstrap"]),
            "mpc_loss_saving_ticks": interval(diff.loss_ticks, cfg["bootstrap"]),
            "mpc_realized_loss_saving_ticks": interval(
                diff.cost_ticks + m["primary_weight"] * diff.realized_risk,
                cfg["bootstrap"],
            ),
        }
    return out


def summarize(latency: pd.DataFrame, control: pd.DataFrame, cfg):
    train, test = cfg["fit"], cfg["test"]
    for frame, keys, indexes in (
        (
            latency,
            ["day", "sample", "delay_us"],
            [train + test, ["clock", "quote"], cfg["latency"]["delays_us"]],
        ),
        (
            control,
            ["day", "fill_rule", "sign", "strategy"],
            [
                test,
                ["touch", "fifo"],
                [-1, 1],
                ["market", "twap", "passive", "one_step", "mpc"]
                + [
                    f"mpc_risk_{w:g}"
                    for w in cfg["mpc"]["risk_weights"]
                    if w != cfg["mpc"]["primary_weight"]
                ],
            ],
        ),
    ):
        actual = frame.set_index(keys, verify_integrity=True)
        expected = pd.MultiIndex.from_product(indexes, names=keys)
        if (
            not actual.index.sort_values().equals(expected.sort_values())
            or not np.isfinite(actual.to_numpy()).all()
        ):
            raise ValueError("incomplete or invalid daily results")
    return {
        "fit": train,
        "test": test,
        "bootstrap": cfg["bootstrap"],
        "latency_reference_us": cfg["latency"]["reference_us"],
        "tick_usd": cfg["tick_usd"],
        "latency_all": latency_summary(latency, cfg),
        "latency_test": latency_summary(latency[latency.day.isin(test)], cfg),
        "mpc_test": mpc_summary(control[control.fill_rule.eq("touch")], cfg),
        "mpc_test_fifo": mpc_summary(control[control.fill_rule.eq("fifo")], cfg),
    }
