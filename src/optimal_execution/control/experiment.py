"""Fit on early sessions and evaluate the fixed policies on later sessions."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..io import sha256_file, to_native, write_csv, write_json
from .metrics import latency_day, summarize
from .mpc import Law, evaluate_day, fit, load_steps, solve


def report(folder, out, cfg, manifest):
    sessions = manifest["sessions"]
    if [s["day"] for s in sessions] != cfg["fit"] + cfg["test"]:
        raise ValueError("panel dates do not match the protocol")
    for s in sessions:
        path = folder / (s["day"] + ".parquet")
        if sha256_file(path) != s["panel_sha256"]:
            raise ValueError(f"stale panel {path}")

    def panel(day):
        data = pd.read_parquet(folder / f"{day}.parquet")
        if not data.day.eq(day).all():
            raise ValueError("incorrect panel date")
        return data

    m = cfg["mpc"]
    law = fit((p for day in cfg["fit"] for p in load_steps(panel(day), m)), m)
    model = {
        "fit": cfg["fit"],
        "law": law.dump(),
        "primary_actions": solve(law, m["horizon"], m["primary_weight"]),
    }
    lat, daily, actions = [], [], []
    for day in cfg["fit"] + cfg["test"]:
        data = panel(day)
        lat.extend(latency_day(data, cfg))
        if day in cfg["test"]:
            steps = data[data["sample"].eq("mpc")].copy()
            for rule in ("touch", "fifo"):
                if rule == "fifo":
                    # Stress the same policies under the original fill convention.
                    steps["filled"], steps["price"] = (
                        steps.fifo_filled,
                        steps.fifo_price,
                    )
                stats, counts = evaluate_day(steps, law, m)
                daily.extend({"fill_rule": rule, **x} for x in stats)
                actions.extend({"fill_rule": rule, **x} for x in counts)
    latency, control = pd.DataFrame(lat), pd.DataFrame(daily)
    summary = summarize(latency, control, cfg)
    write_json(out / "policy.json", model)
    write_csv(out / "latency_daily.csv", latency)
    write_csv(out / "mpc_daily.csv", control)
    write_csv(out / "actions.csv", pd.DataFrame(actions))
    write_json(out / "summary.json", summary)
    files = [
        "latency_daily.csv",
        "mpc_daily.csv",
        "actions.csv",
        "policy.json",
        "summary.json",
    ]
    write_json(
        out / "manifest.json",
        {**manifest, "outputs": {f: sha256_file(out / f) for f in files}},
    )


def verify(root, out, cfg):
    manifest = json.loads((out / "manifest.json").read_text())
    for base, key in [(root, "inputs"), (out, "outputs")]:
        for name, digest in manifest[key].items():
            if sha256_file(base / name) != digest:
                raise ValueError(f"checksum mismatch for {name}")
    sessions = manifest["sessions"]
    quality = pd.read_csv(root / "results/data_quality.csv").set_index("trading_date")
    if [s["day"] for s in sessions] != cfg["fit"] + cfg["test"] or any(
        s["mbo_sha256"] != quality.loc[s["day"], "raw_sha256"] for s in sessions
    ):
        raise ValueError("sample mismatch")
    model = json.loads((out / "policy.json").read_text())
    law = Law(**{k: np.asarray(v) for k, v in model["law"].items()})
    m = cfg["mpc"]
    transitions = sum(s["control_rows"] - 2 for s in sessions if s["day"] in cfg["fit"])
    if (
        model["fit"] != cfg["fit"]
        or law.count.sum() != transitions
        or not np.allclose((law.hit + law.miss).sum(1), 1)
    ):
        raise ValueError("invalid fitted sample or transition probabilities")
    if not np.array_equal(
        solve(law, m["horizon"], m["primary_weight"]), model["primary_actions"]
    ):
        raise ValueError("inconsistent saved policy")
    latency = pd.read_csv(out / "latency_daily.csv", float_precision="round_trip")
    control = pd.read_csv(out / "mpc_daily.csv", float_precision="round_trip")
    for s in sessions:
        if (
            latency.loc[latency.day == s["day"], "pairs"].sum() + s["control_rows"]
            != s["rows"]
        ):
            raise ValueError("missing latency pairs")
        if s["day"] in cfg["test"]:
            parents = control.loc[control.day == s["day"], "parents"]
            if not (parents * m["steps"] * 2 + 2 == s["control_rows"]).all():
                raise ValueError("missing evaluation parents")
    actual = to_native(summarize(latency, control, cfg))
    expected = json.loads((out / "summary.json").read_text())
    if actual != expected:
        raise ValueError("saved results differ from daily estimates")
