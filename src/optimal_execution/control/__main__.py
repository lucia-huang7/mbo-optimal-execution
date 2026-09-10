"""Replay the May experiment locally or audit its published aggregate results."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..io import read_yaml, sha256_file, write_json
from .tape import extract


def validate(cfg):
    train, test = cfg["fit"], cfg["test"]
    if not train or not test or train + test != sorted(set(train + test)):
        raise ValueError("sessions must be unique and in chronological fit/test order")
    lat, m = cfg["latency"], cfg["mpc"]
    delays = lat["delays_us"]
    if (
        delays != sorted(set(delays))
        or lat["reference_us"] not in delays
        or min(delays) <= 0
        or lat["markout_ms"] < 0
        or cfg["warmup_s"] < 0
        or max(delays) >= lat["expiry_ms"] * 1000
        or not 0 < m["delay_us"] < m["step_ms"] * 1000
    ):
        raise ValueError("invalid entry delays or reference")
    if (
        not 1 <= m["horizon"] <= m["steps"]
        or m["parent_size"] < 1
        or m["step_ms"] <= 0
        or 1000 % m["step_ms"]
        or m["primary_weight"] not in m["risk_weights"]
        or min(m["risk_weights"]) < 0
        or m["prior_count"] <= 0
    ):
        raise ValueError("invalid MPC specification")


def inputs(root):
    paths = [
        "configs/control.yaml",
        "results/data_quality.csv",
        "src/optimal_execution/control/tape.py",
        "src/optimal_execution/mbo/book.py",
        "src/optimal_execution/replay/shadow.py",
        "src/optimal_execution/replay/queue.py",
    ]
    return {p: sha256_file(root / p) for p in paths}


def replay(root, folder, cfg, workers):
    checksums = inputs(root)
    days = cfg["fit"] + cfg["test"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract, root, day, cfg, folder) for day in days]
        sessions = []
        for future in futures:
            info = future.result()
            print(info["day"], info["rows"], "side/scenario rows", flush=True)
            info["panel_sha256"] = sha256_file(folder / (info["day"] + ".parquet"))
            sessions.append(info)
    write_json(folder / "manifest.json", {"inputs": checksums, "sessions": sessions})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument(
        "--verify",
        action="store_true",
        help="check saved tables without any market data",
    )
    flags.add_argument(
        "--reuse", action="store_true", help="reuse matching local panels and refit"
    )
    flags.add_argument(
        "--extract-only", action="store_true", help="write only the local panels"
    )
    args = parser.parse_args()
    root = Path.cwd()
    cfg = read_yaml(root / "configs/control.yaml")
    validate(cfg)
    folder, out = root / "data/control", root / "results/control"
    if not args.verify and not args.reuse:
        replay(root, folder, cfg, args.workers)
        if args.extract_only:
            return
    from .experiment import report, verify

    if not args.verify:
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["inputs"] != inputs(root):
            raise ValueError(
                "configuration, quality file or replay code changed, rerun without --reuse"
            )
        report(folder, out, cfg, manifest)
    verify(root, out, cfg)
    print("Verified the model, daily aggregates and paired comparisons.")


if __name__ == "__main__":
    main()
