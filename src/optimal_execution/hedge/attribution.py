"""Freeze NAV exposures, then apply the same offsets to two distinct price marks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .sources import factors


def premium(x):
    if x[["close", "nav"]].isna().any().any() or (x[["close", "nav"]] <= 0).any().any():
        raise ValueError("missing price or NAV")
    return (x.close / x.nav - 1) * 100


def matched(funds, curve, cfg):
    # Compound fund returns *before* matching dates. A closed Treasury market
    # may span several ETF observations and an ex-dividend date.
    x = curve[factors(cfg)].loc["2023-12-20" : cfg["test_end"]].dropna()
    levels = {}
    for ticker, obs in funds.items():
        sample = obs.loc["2023-12-20" : cfg["test_end"]]
        # The issuer also marks NAV on some exchange holidays and month ends.
        missing = sample.close.isna()
        if (sample.payout[missing] != 0).any() or sample.index[missing].intersection(
            x.index
        ).size:
            raise ValueError("missing close on an ex-date or a common trading day")
        sample = sample.loc[~missing]
        premium(sample)
        for mark in ("nav", "close"):
            gross = (sample[mark] + sample.payout) / sample[mark].shift()
            levels[ticker + "_" + mark] = gross.fillna(1).cumprod()
    total = pd.DataFrame(levels).dropna()
    dates = x.index.intersection(total.index).sort_values()
    if len(dates) < 2 or dates[0] >= pd.Timestamp(cfg["fit_start"]):
        raise ValueError("missing factor history before fit window")
    panel = pd.concat(
        [
            x.loc[dates].diff() * 100,
            total.loc[dates].pct_change(fill_method=None) * 1e4,
        ],
        axis=1,
    )
    panel = panel.loc[cfg["fit_start"] : cfg["test_end"]]
    if panel.isna().any().any() or panel.index[-1] != pd.Timestamp(cfg["test_end"]):
        raise ValueError("incomplete sample")
    return panel


def regress(x, y):
    design = np.column_stack([np.ones(len(x)), x])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("rank deficient regression")
    # Positive exposure loses money as the corresponding yield/spread rises.
    return -beta[1:]


def fit(train, cfg):
    if train.empty or train.index.max() > pd.Timestamp(cfg["fit_end"]):
        raise ValueError("invalid training window")
    exposures = {}
    for t, fund in cfg["funds"].items():
        columns = [*cfg["rates"], fund["spread"]]
        b = regress(train[columns], train[t + "_nav"])
        exposures[t] = dict(zip(columns, b, strict=True))
    return pd.DataFrame(exposures, index=factors(cfg)).fillna(0)


def mark_stats(returns, rate, credit):
    residual = returns + rate + credit
    return {
        "unhedged": returns.std(),
        "rates": (returns + rate).std(),
        "rates_credit": residual.std(),
        "worst_abs_residual": residual.abs().max(),
        "variance_reduction": 1 - residual.var() / returns.var(),
    }


def evaluate(panel, exposure, cfg):
    nr = len(cfg["rates"])
    weights = pd.Series({k: v["dollars"] for k, v in cfg["funds"].items()})
    weights /= weights.sum()
    summary = {}
    series = None
    for label, start, end in (
        ("test", cfg["test_start"], cfg["test_end"]),
        ("stress", cfg["stress_start"], cfg["test_end"]),
    ):
        rows = panel.loc[start:end]
        daily = rows[factors(cfg)]
        result = {"n": len(rows)}
        for t in [*cfg["funds"], "combined"]:
            w = (
                weights
                if t == "combined"
                else weights.index.to_series().eq(t).astype(float)
            )
            b = exposure @ w
            rate = daily.iloc[:, :nr] @ b.iloc[:nr]
            credit = daily.iloc[:, nr:] @ b.iloc[nr:]
            marks = {
                k: sum(w[i] * rows[f"{i}_{k}"] for i in w.index)
                for k in ("close", "nav")
            }
            basis = marks["close"] - marks["nav"]
            result[t] = {k: mark_stats(r, rate, credit) for k, r in marks.items()}
            result[t]["basis_sd_bp"] = basis.std()
            result[t]["worst_basis_day"] = basis.abs().idxmax().date().isoformat()
            result[t]["worst_basis_bp"] = basis.loc[basis.abs().idxmax()]
            if label == "test" and t == "combined":
                series = pd.DataFrame(
                    {
                        "raw_bp": marks["close"],
                        "nav_residual_bp": marks["nav"] + rate + credit,
                        "close_residual_bp": marks["close"] + rate + credit,
                        "basis_bp": basis,
                    }
                )
                drop = basis.abs().idxmax()
                result[t]["omit_largest_basis"] = {
                    k: mark_stats(r.drop(drop), rate.drop(drop), credit.drop(drop))
                    for k, r in marks.items()
                }
        summary[label] = result
    return summary, series


def sizing(exposure, cfg):
    """Map statistical sensitivities into stylized contracts and protection."""
    dollars = pd.Series({k: v["dollars"] for k, v in cfg["funds"].items()})
    target = exposure @ dollars / 1e4
    legs = {}
    for key, params in cfg["rates"].items():
        unit = params["ctd_dv01"] / params["conversion"]
        contracts = int(np.rint(target[key] / unit))
        legs[key] = {
            "target": target[key],
            "short_contracts": contracts,
            "unit_dv01": unit,
            "residual": target[key] - contracts * unit,
        }
    for f in cfg["funds"].values():
        key = f["spread"]
        legs[key] = {
            "target": target[key],
            "index": f["index"],
            "protection_usd": target[key] * 1e4 / f["risky_years"],
            "residual": 0.0,
        }
    return legs


def bond_risk(years, coupon, zeros, spread, face=100.0):
    """Coupon-date fixed cash flows. Continuously compounded zero rates, decimal units."""
    tenors = np.array(sorted(zeros))
    base = np.array([zeros[k] for k in tenors])
    times = np.arange(1, 2 * years + 1) / 2
    cf = np.full(len(times), face * coupon / 2)
    cf[-1] += face

    def pv(rates, s):
        return cf @ np.exp(-(np.interp(times, tenors, rates) + s) * times)

    p = pv(base, spread)
    bump = 1e-4
    lo, hi = pv(base - bump, spread), pv(base + bump, spread)
    kr = [
        (pv(base - bump * e, spread) - pv(base + bump * e, spread)) / 2
        for e in np.eye(len(base))
    ]
    return {
        "pv": p,
        "duration": (lo - hi) / (2 * bump * p),
        "dv01": (lo - hi) / 2,
        "convexity": (lo + hi - 2 * p) / (bump * bump * p),
        "spread_duration": (pv(base, spread - bump) - pv(base, spread + bump))
        / (2 * bump * p),
        "key_rate_dv01": dict(zip(map(str, tenors), kr, strict=True)),
    }


def lab_inputs(panel, exposure, cfg):
    """Sufficient statistics for the two-fund variance explorer, in basis points."""
    test = panel.loc[cfg["test_start"] : cfg["test_end"]]
    nr = len(cfg["rates"])
    dx = test[factors(cfg)]
    rates = dx.iloc[:, :nr] @ exposure.iloc[:nr]
    credit = dx.iloc[:, nr:] @ exposure.iloc[nr:]
    # Every pair follows the portfolio order in the configuration.
    symbols = list(cfg["funds"])
    if symbols != ["LQD", "HYG"]:
        raise ValueError("dashboard expects LQD then HYG")
    pieces = pd.concat(
        [test[[f"{t}_{k}" for t in symbols]] for k in ("nav", "close")]
        + [rates, credit],
        axis=1,
    )
    return {
        "full": pieces.cov().to_numpy(),
        "omit": pieces.drop(pd.Timestamp("2025-04-09")).cov().to_numpy(),
        "loadings": exposure.to_numpy(),
        "count": len(test),
    }
