"""Receding-horizon execution under an empirical joint fill / next-quote law.

Positive integers cross that many lots, 0 waits and -1 posts one lot for a step.
Value functions use signed tick-contracts relative to the current mid. The
inventory drift term transports continuation values between consecutive mids.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .tape import MS

POST, WAIT = -1, 0


def states(frame: pd.DataFrame, cfg: dict) -> np.ndarray:
    """One side of one session, in time order. Features stop at the decision."""
    own, other = frame.own.to_numpy(), frame.other.to_numpy()
    imbalance = (own - other) / (own + other)
    direction = np.searchsorted(cfg["imbalance_cuts"], imbalance)
    ahead = np.searchsorted(cfg["queue_cuts"], own)
    wide = (frame.ask.to_numpy() - frame.bid.to_numpy() > 1).astype(int)
    moves = frame.mid.diff().fillna(0).pow(2)
    trailing = moves.rolling(1000 // cfg["step_ms"], min_periods=1).sum()
    fast = trailing.to_numpy() >= cfg["volatility_cut_ticks"] ** 2
    return (
        (wide * (1 + len(cfg["queue_cuts"])) + ahead) * (1 + len(cfg["imbalance_cuts"]))
        + direction
    ) * 2 + fast


def _sweep_costs(x, prefix, q, mid, sign):
    totals = x[[f"{prefix}{k}" for k in q]].to_numpy()
    return np.column_stack((np.zeros(len(mid)), sign * (totals - mid[:, None] * q)))


def load_steps(panel: pd.DataFrame, cfg: dict):
    """Keep episode boundaries and day/side boundaries explicit."""
    sample = panel[panel["sample"].eq("mpc")]
    for sign in (1, -1):
        x = sample[sample.sign.eq(sign)].reset_index(drop=True)
        if (
            len(x) < cfg["steps"] + 1
            or x.day.nunique() != 1
            or not x.delay_us.eq(cfg["delay_us"]).all()
        ):
            raise ValueError("invalid MPC tape")
        if not np.all(np.diff(x.decision) == cfg["step_ms"] * MS):
            raise ValueError("missing or unordered control interval")
        if (len(x) - 1) % cfg["steps"]:
            raise ValueError("incomplete parent at session boundary")
        mid = x.mid.to_numpy()
        q = np.arange(1, cfg["parent_size"] + 1)

        yield {
            "day": x.day.iloc[0],
            "sign": sign,
            "state": states(x, cfg),
            "mid": mid,
            "filled": x.filled.to_numpy(bool),
            "immediate": x.immediate.to_numpy(bool),
            "limit": sign * (x.price.to_numpy() - mid),
            "cross": _sweep_costs(x, "cross", q, mid, sign),
            "terminal": _sweep_costs(x, "terminal", q, mid, sign),
            "drift": sign * np.diff(mid),
        }


@dataclass
class Law:
    count: np.ndarray
    cross: np.ndarray
    terminal: np.ndarray
    drift: np.ndarray
    second: np.ndarray
    post_correction: np.ndarray
    hit: np.ndarray
    miss: np.ndarray

    def dump(self):
        return {k: v.tolist() for k, v in vars(self).items()}


def fit(paths, cfg: dict) -> Law:
    """Sufficient statistics per state. Shrink each row toward the pooled sample."""
    n = 4 * (1 + len(cfg["queue_cuts"])) * (1 + len(cfg["imbalance_cuts"]))
    width = cfg["parent_size"] + 1
    totals = np.zeros((n, 2 * width + 3))
    count = np.zeros(n)
    transitions = np.zeros((2, n, n))
    for p in paths:
        s, nxt, change = p["state"][:-1], p["state"][1:], p["drift"]
        hit = p["filled"][:-1].astype(int)
        # The execution price and the next mid can be correlated conditional on a fill.
        corrections = hit * (p["limit"][:-1] - change)
        vals = np.column_stack(
            (p["cross"][:-1], p["terminal"][:-1], change, change**2, corrections)
        )
        count += np.bincount(s, minlength=n)
        for k, col in enumerate(vals.T):
            totals[:, k] += np.bincount(s, weights=col, minlength=n)
        transitions += np.bincount(
            (hit * n + s) * n + nxt, minlength=2 * n * n
        ).reshape(2, n, n)
    prior = cfg["prior_count"]
    if prior <= 0 or count.sum() == 0:
        raise ValueError(
            "positive shrinkage and at least one training transition required"
        )

    def smooth(a):
        return (a + prior * a.sum(0) / count.sum()) / (count[:, None] + prior)

    m = smooth(totals)
    miss, hit = map(smooth, transitions)
    if not np.allclose((miss + hit).sum(1), 1) or not np.isfinite(m).all():
        raise ValueError("invalid transition law")
    return Law(
        count,
        m[:, :width],
        m[:, width : 2 * width],
        m[:, -3],
        m[:, -2],
        m[:, -1],
        hit,
        miss,
    )


def solve(law: Law, horizon: int, weight: float):
    """Backward recursion for every possible observed state and inventory.

    At the lookahead boundary use the expected cost of an immediate sweep.
    Only the first action is executed. The next grid point restarts the horizon
    from the actual state, clipped to the remaining time.
    """
    value = law.terminal.copy()
    policy = np.zeros((horizon + 1, *value.shape), dtype=np.int16)
    transition = law.hit + law.miss
    for h in range(1, horizon + 1):
        continuation = transition @ value
        new = np.zeros_like(value)
        for q in range(1, value.shape[1]):
            # Penalize posted quantity until the end of the interval, even for an early fill.
            choices = []
            for k in range(q + 1):
                r = q - k
                choices.append(
                    law.cross[:, k]
                    + r * law.drift
                    + weight * r * r * law.second
                    + continuation[:, r]
                )
            post = (
                q * law.drift
                + law.post_correction
                + weight * q * q * law.second
                + law.hit @ value[:, q - 1]
                + law.miss @ value[:, q]
            )
            costs = np.column_stack([*choices, post])
            best = costs.argmin(1)
            policy[h, :, q] = np.where(best == q + 1, POST, best)
            new[:, q] = costs.min(1)
        value = new
    return policy


def evaluate_path(
    p: dict, cfg: dict, law: Law, name: str, policy: np.ndarray | None = None
) -> dict:
    """Replay nonoverlapping parents. Action lookup has no access to next-step outcomes."""
    size, steps = cfg["parent_size"], cfg["steps"]
    start = np.arange(0, len(p["drift"]), steps)
    q = np.full(len(start), size, dtype=int)
    cost = np.zeros(len(start))
    risk = np.zeros_like(cost)
    realized = np.zeros_like(cost)
    executed_total = np.zeros_like(q)
    passive = np.zeros_like(q)
    first_cross = np.zeros_like(q)
    exposure = np.zeros_like(cost)
    inventory_path = [float(size)]
    action_counts = np.zeros(size + 2, dtype=int)
    for step in range(steps):
        i = start + step
        s = p["state"][i]
        if policy is not None:
            action = policy[min(steps - step, len(policy) - 1), s, q]
        elif name == "market":
            action = q.copy()
        elif name == "twap":
            # Evenly spaced, front edge of each time bucket.
            target = ((step + 1) * size + steps - 1) // steps
            action = q - (size - target)
        elif name == "passive":
            action = np.where(q > 0, POST, WAIT)
        else:
            raise ValueError(name)
        if (
            np.any(action > q)
            or np.any(action < POST)
            or np.any(action[q == 0] != WAIT)
        ):
            raise ValueError("infeasible control")
        action_counts += np.bincount(action[q > 0] + 1, minlength=size + 2)
        crossed = np.maximum(action, 0)
        if step == 0:
            first_cross = crossed
        hit = (action == POST) & p["filled"][i]
        passive += hit & ~p["immediate"][i]
        # Measure realized implementation shortfall directly from the parent mid.
        executed = crossed + hit
        cost += (
            p["cross"][i, crossed]
            + hit * p["limit"][i]
            + executed * p["sign"] * (p["mid"][i] - p["mid"][start])
        )
        risk += (q - crossed) ** 2 * law.second[s]
        exposure += (q - crossed) * cfg["step_ms"] / 1000
        realized += (q - crossed) ** 2 * p["drift"][i] ** 2
        executed_total += executed
        q -= executed
        inventory_path.append(float(q.mean()))
    end = start + steps
    cost += p["terminal"][end, q] + q * p["sign"] * (p["mid"][end] - p["mid"][start])
    if np.any(executed_total + q != size):
        raise ValueError("parent quantity mismatch")
    if np.any(q < 0) or np.any(q > size) or not np.isfinite(cost).all():
        raise ValueError("invalid final inventory or shortfall")
    return {
        "cost": cost / size,
        "risk": risk / size,
        "passive": passive / size,
        "terminal": q / size,
        "first_cross": first_cross / size,
        "exposure": exposure / size,
        "action_counts": action_counts,
        "inventory_path": inventory_path,
        "realized": realized / size,
    }


def evaluate_day(panel: pd.DataFrame, law: Law, cfg: dict):
    weight = cfg["primary_weight"]
    policies = {
        "market": None,
        "twap": None,
        "passive": None,
        "one_step": solve(law, 1, weight),
        "mpc": solve(law, cfg["horizon"], weight),
    }
    for alternative in cfg["risk_weights"]:
        if alternative != weight:
            policies[f"mpc_risk_{alternative:g}"] = solve(
                law, cfg["horizon"], alternative
            )
    records, actions = [], []
    for p in load_steps(panel, cfg):
        for name, policy in policies.items():
            m = evaluate_path(p, cfg, law, name, policy)
            loss = m["cost"] + weight * m["risk"]
            records.append(
                {
                    "day": p["day"],
                    "sign": p["sign"],
                    "strategy": name,
                    "parents": len(loss),
                    "cost_ticks": m["cost"].mean(),
                    "exposure_risk": m["risk"].mean(),
                    "realized_risk": m["realized"].mean(),
                    "loss_ticks": loss.mean(),
                    "cost_p95_ticks": np.quantile(m["cost"], 0.95),
                    "terminal_share": m["terminal"].mean(),
                    "forced_parent_rate": (m["terminal"] > 0).mean(),
                    "passive_share": m["passive"].mean(),
                    "first_cross_share": m["first_cross"].mean(),
                    "inventory_seconds": m["exposure"].mean(),
                }
            )
            actions.append(
                dict(
                    day=p["day"],
                    sign=p["sign"],
                    strategy=name,
                    **dict(
                        zip(
                            ["post", "wait"]
                            + [f"cross_{i + 1}" for i in range(cfg["parent_size"])],
                            m["action_counts"],
                        )
                    ),
                )
            )
    return records, actions
