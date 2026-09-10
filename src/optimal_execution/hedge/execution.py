"""Six-leg cost/risk schedules with a hard completion constraint."""

import numpy as np


def solve_schedule(remaining, impact, covariance, penalty):
    """Each column trades a fraction of its original hedge. No reversals."""
    from scipy.optimize import minimize

    n, d = impact.shape
    if (
        np.any(impact <= 0)
        or penalty < 0
        or np.linalg.eigvalsh(covariance).min() < -1e-7
    ):
        raise ValueError("non-convex inputs")

    def objective(flat):
        u = flat.reshape(n, d)
        residual = remaining - u.cumsum(axis=0)
        risk = penalty * (residual @ covariance)
        value = (impact * u * u + risk * residual).sum()
        gradient = 2 * (impact * u - risk[::-1].cumsum(axis=0)[::-1])
        return value / 1000, gradient.ravel() / 1000

    a = np.tile(np.eye(d), (1, n))
    opt = minimize(
        objective,
        np.tile(remaining / n, n),
        method="SLSQP",
        jac=True,
        constraints={
            "type": "eq",
            "fun": lambda z: a @ z - remaining,
            "jac": lambda z: a,
        },
        bounds=[(0, 1)] * (n * d),
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not opt.success or not np.allclose(a @ opt.x, remaining, atol=1e-8):
        raise ValueError(opt.message)
    return opt.x.reshape(n, d)


def schedules(covariance, legs, cfg):
    spec = cfg["execution"]
    n = spec["buckets"]
    size = np.array([item["target"] for item in legs.values()])
    risk = covariance * np.outer(size, size) * spec["minutes"] / spec["session_minutes"]
    penalty = spec["risk_aversion"] / 2
    base = np.tile(np.array(spec["impact_usd"], float), (n, 1))
    shock = base.copy()
    t = spec["stress_bucket"]
    shock[t : t + spec["stress_length"], len(cfg["rates"]) :] *= spec[
        "credit_multiplier"
    ]
    full = np.ones(len(size))
    fixed = solve_schedule(full, base, risk, penalty)
    remaining = full - fixed[:t].sum(axis=0)
    adaptive = np.vstack(
        [fixed[:t], solve_schedule(remaining, shock[t:], risk, penalty)]
    )
    runs = {
        "twap": np.tile(full / n, (n, 1)),
        "independent": solve_schedule(full, base, np.diag(np.diag(risk)), penalty),
        "joint": fixed,
        "replan": adaptive,
    }
    results = {}
    for name, u in runs.items():
        residual = full - u.cumsum(axis=0)
        var = np.sum((residual @ risk) * residual)
        cost = (shock * u**2).sum()
        results[name] = {
            "trades": u,
            "cost": cost,
            "penalty": penalty * var,
            "score": cost + penalty * var,
            "risk_sd": np.sqrt(max(0, var)),
        }
    return results


def impact_stress(funds, train, cfg):
    """Indicative peak response for a $1m ETF trade. No fitted impact coefficient."""
    rows = {}
    for ticker, frame in funds.items():
        observations = frame.loc[cfg["fit_start"] : cfg["fit_end"]].dropna(
            subset=["close"]
        )
        adv = (observations.close * observations.volume).mean()
        vol = train[ticker + "_close"].std()
        rows[ticker] = {
            "adv_usd": adv,
            "vol_bp": vol,
            "peak_bp_by_usd": {
                str(amount): {
                    str(y): y * vol * np.sqrt(amount / adv)
                    for y in cfg["execution"]["square_root_Y"]
                }
                for amount in (100_000, 1_000_000, 10_000_000)
            },
        }
    return rows
