"""Produce the daily factor study or verify the published aggregates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import read_yaml, sha256_file, to_native, write_csv, write_json
from .attribution import bond_risk, evaluate, fit, lab_inputs, matched, premium, sizing
from .execution import impact_stress, schedules
from .sources import factors, fetch, read_inputs


def run(folder, out, cfg):
    funds, yields, hashes = read_inputs(folder, cfg)
    gaps = pd.DataFrame({t: premium(x.loc["2020-03"]) for t, x in funds.items()})
    if len(gaps) != 22 or gaps.isna().any().any():
        raise ValueError("incomplete March discount history")
    panel = matched(funds, yields, cfg)
    train = panel.loc[cfg["fit_start"] : cfg["fit_end"]]
    model = fit(train, cfg)
    metrics, path = evaluate(panel, model, cfg)
    legs = sizing(model, cfg)
    cov = train[factors(cfg)].cov().to_numpy()
    lab = to_native(lab_inputs(panel, model, cfg))
    result = {
        "lab": lab,
        "n_fit": len(train),
        "factors": factors(cfg),
        "exposures": model.to_dict(),
        "metrics": metrics,
        "sizing": legs,
        "factor_covariance_bp2": cov,
        "execution": schedules(cov, legs, cfg),
        "impact_stress": impact_stress(funds, train, cfg),
        "bond_example": bond_risk(
            12, 0.05, {2: 0.04, 5: 0.042, 10: 0.045, 30: 0.047}, 0.012, 1e6
        ),
    }
    page = Path("docs/desk.html")
    before, after = page.read_text().split(
        '<script id="inputs" type="application/json">'
    )
    tail = after.split("</script>", 1)[1]
    page.write_text(
        before
        + '<script id="inputs" type="application/json">'
        + json.dumps(lab, separators=(",", ":"))
        + "</script>"
        + tail
    )
    write_json(out / "study.json", result)
    write_csv(out / "discounts.csv", gaps.rename_axis("date").reset_index())
    write_csv(out / "residuals.csv", path.rename_axis("date").reset_index())
    write_json(
        out / "manifest.json",
        {
            "source_sha256": hashes,
            "config_sha256": sha256_file(Path("configs/hedge.yaml")),
            "outputs": {
                f: sha256_file(out / f)
                for f in ["study.json", "discounts.csv", "residuals.csv"]
            },
        },
    )


def inventory(cache, control):
    """Aggregate the evaluated ES paths without exposing the order-level panel."""
    from ..control.mpc import Law, evaluate_path, load_steps, solve

    cfg = read_yaml(Path("configs/control.yaml"))
    spec = cfg["mpc"]
    model = json.loads((control / "policy.json").read_text())
    law = Law(**{k: np.array(v) for k, v in model["law"].items()})
    policy = {
        "market": None,
        "passive": None,
        "twap": None,
        "mpc": np.array(model["primary_actions"]),
        "one_step": solve(law, 1, spec["primary_weight"]),
    }
    manifest = json.loads((cache / "manifest.json").read_text())
    published = (
        pd.read_csv(control / "mpc_daily.csv")
        .query("fill_rule=='touch'")
        .set_index(["day", "sign", "strategy"])
    )
    rows = []
    for day in cfg["test"]:
        src = cache / f"{day}.parquet"
        expected = next(s for s in manifest["sessions"] if s["day"] == day)
        if sha256_file(src) != expected["panel_sha256"]:
            raise ValueError("panel checksum mismatch")
        for p in load_steps(pd.read_parquet(src), spec):
            for name, rule in policy.items():
                stats = evaluate_path(p, spec, law, name, rule)
                if not np.isclose(
                    stats["cost"].mean(),
                    published.loc[(day, p["sign"], name), "cost_ticks"],
                ):
                    raise ValueError("ES replay mismatch")
                for step, lots in enumerate(stats["inventory_path"]):
                    rows.append((day, p["sign"], name, step * spec["step_ms"], lots))
    daily = pd.DataFrame(rows, columns=["day", "sign", "strategy", "ms", "lots"])
    write_csv(
        control / "inventory.csv",
        daily.groupby(["strategy", "ms"]).lots.mean().reset_index(),
    )


def verify(out, cfg):
    meta = json.loads((out / "manifest.json").read_text())
    if meta["config_sha256"] != sha256_file(Path("configs/hedge.yaml")):
        raise ValueError("configuration mismatch")
    for file, h in meta["outputs"].items():
        if sha256_file(out / file) != h:
            raise ValueError(file)
    study = json.loads((out / "study.json").read_text())
    source = Path("docs/desk.html").read_text()
    inputs = source.split('<script id="inputs" type="application/json">')[1].split(
        "</script>"
    )[0]
    if json.loads(inputs) != study["lab"]:
        raise ValueError("offline variance explorer is stale")
    path = pd.read_csv(out / "residuals.csv")
    if not np.allclose(path.close_residual_bp - path.nav_residual_bp, path.basis_bp):
        raise ValueError("basis mismatch")
    for key, col in [("nav", path.nav_residual_bp), ("close", path.close_residual_bp)]:
        if not np.isclose(
            col.std(), study["metrics"]["test"]["combined"][key]["rates_credit"]
        ):
            raise ValueError("incorrect validation volatility")
    for row in study["execution"].values():
        u = np.asarray(row["trades"])
        if (u < 0).any() or not np.allclose(u.sum(axis=0), 1):
            raise ValueError("incorrect terminal inventory")
    print("Verified discount and factor artifacts, paired marks and hedge completion.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--download", action="store_true", help="fetch missing public inputs"
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="check published files without data access",
    )
    ap.add_argument(
        "--inventory",
        action="store_true",
        help="regenerate the separate ES inventory profiles",
    )
    args = ap.parse_args()
    folder, out = Path("data/etf"), Path("results/hedge")
    cfg = read_yaml(Path("configs/hedge.yaml"))
    if (
        not cfg["fit_start"]
        <= cfg["fit_end"]
        < cfg["test_start"]
        <= cfg["stress_start"]
        <= cfg["test_end"]
    ):
        raise ValueError("invalid chronological split")
    if args.inventory:
        inventory(Path("data/control"), Path("results/control"))
        return
    if not args.verify:
        if args.download:
            fetch(folder, cfg)
        run(folder, out, cfg)
    verify(out, cfg)


if __name__ == "__main__":
    main()
