"""Command-line pipeline that runs every research stage from raw Databento files to the committed results."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from typing import Any

import pandas as pd

from .analysis.atlas import action_summary, execution_paths, queue_fill_table
from .analysis.bootstrap import day_cluster_bootstrap
from .analysis.router import evaluate_routes, select_routes
from .io import read_yaml, sha256_file, write_csv, write_json, write_parquet
from .replay.engine import DayWindow, ReplayConfig, replay_day
from .replay.integrity import check_outcomes
from .replay.utility import add_utilities, load_profiles

HOLDOUT_GROUPS = ("audit", "validation")


@dataclass(frozen=True)
class Project:
    root: Path

    @property
    def data(self) -> dict[str, Any]:
        return read_yaml(self.root / "configs/data.yaml")

    @property
    def study(self) -> dict[str, Any]:
        return read_yaml(self.root / "configs/study.yaml")

    @property
    def study_sha256(self) -> str:
        return sha256_file(self.root / "configs/study.yaml")

    def path(self, key: str) -> Path:
        return self.root / self.data["paths"][key]

    def day_dir(self, key: str, day: str) -> Path:
        return self.path(key) / f"day={day}"

    @property
    def groups(self) -> dict[str, list[str]]:
        return {name: [str(d) for d in values] for name, values in self.data["days"].items()}

    def days(self, selector: str) -> list[str]:
        return self.groups[selector] if selector in self.groups else selector.split(",")

    def role(self, day: str) -> str:
        for name in (*HOLDOUT_GROUPS, "development"):
            if day in self.groups.get(name, []):
                return name
        return "other"

    def session_ns(self, day: str, key: str) -> int:
        return pd.Timestamp(f"{day}T{self.data['session'][key]}Z").value

    def window(self, day: str) -> DayWindow:
        quality = json.loads((self.day_dir("normalized", day) / "quality.json").read_text())
        if not quality["passed"]:
            failed = [name for name, ok in quality["checks"].items() if not ok]
            raise RuntimeError(f"{day} failed data quality: {failed}")
        valid_end = pd.Timestamp(quality["replay_window"]["valid_end_utc"]).value
        return DayWindow(day, self.session_ns(day, "rth_open_utc"), self.session_ns(day, "rth_close_utc"), valid_end)

    @property
    def lock_path(self) -> Path:
        return self.path("results") / "router_lock.json"

    def load_lock(self) -> dict[str, Any]:
        if not self.lock_path.exists():
            raise RuntimeError("router is not frozen yet; run select-router first")
        lock = json.loads(self.lock_path.read_text())
        if lock["study_sha256"] != self.study_sha256:
            raise RuntimeError("configs/study.yaml changed after the router was frozen")
        return lock


def download(project: Project, days: list[str]) -> None:
    from .mbo.databento import download_day

    for day in days:
        print(json.dumps(download_day(day, project.data, project.day_dir("raw", day))))


def normalize(project: Project, days: list[str]) -> None:
    from .mbo.databento import iter_mbo_chunks
    from .mbo.normalize import SessionWindow, normalize_day

    cfg = project.data
    for day in days:
        window = SessionWindow(project.session_ns(day, "rth_open_utc"), project.session_ns(day, "rth_close_utc"))
        chunks = iter_mbo_chunks(project.day_dir("raw", day) / "mbo.dbn.zst", cfg["normalization"]["chunk_records"])
        report = normalize_day(chunks, project.day_dir("normalized", day), float(cfg["tick_size"]), window,
                               int(cfg["normalization"]["reference_crosscheck_stride"]))
        print(json.dumps({"day": day, "passed": report["passed"], **report["replay_window"]}, default=str))
    write_quality_table(project)


def write_quality_table(project: Project) -> None:
    rows = []
    for path in sorted(project.path("normalized").glob("day=*/quality.json")):
        report = json.loads(path.read_text())
        day = path.parent.name.removeprefix("day=")
        raw_manifest = project.day_dir("raw", day) / "raw_manifest.json"
        raw_sha256 = json.loads(raw_manifest.read_text())["mbo_sha256"] if raw_manifest.exists() else None
        rows.append({"trading_date": day, "role": project.role(day), "passed": report["passed"],
                     **report["replay_window"],
                     "raw_sha256": raw_sha256, "records": report["evidence"]["records"],
                     "reference_crosscheck_points": report["evidence"]["reference_crosscheck_points"],
                     "reference_crosscheck_mismatches": report["evidence"]["reference_crosscheck_mismatches"]})
    path = project.path("results") / "data_quality.csv"
    table = pd.DataFrame(rows)
    if path.exists():
        existing = pd.read_csv(path, dtype={"trading_date": str})
        table = pd.concat([existing[~existing.trading_date.isin(table.trading_date)], table], ignore_index=True)
    write_csv(path, table.sort_values("trading_date"))


def _replay_one(args: tuple[Project, str]) -> dict[str, Any]:
    project, day = args
    study = project.study
    result = replay_day(project.day_dir("normalized", day), project.window(day), ReplayConfig.from_study(study))
    outcomes = add_utilities(result.outcomes, load_profiles(study["urgency_profiles"]))
    target = project.day_dir("replay", day)
    write_parquet(target / "decisions.parquet", result.decisions)
    write_parquet(target / "outcomes.parquet", outcomes)
    summary = {"trading_date": day, "decisions": len(result.decisions), "outcome_rows": len(outcomes),
               "lifecycle_errors": result.lifecycle_errors, "study_sha256": project.study_sha256}
    write_json(target / "replay.json", summary)
    return summary


def replay(project: Project, days: list[str], workers: int) -> None:
    holdout_days = {day for name in HOLDOUT_GROUPS for day in project.groups.get(name, [])}
    if holdout_days & set(days):
        raise RuntimeError("audit days are replayed only by the audit stage after the router is frozen")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for summary in pool.map(_replay_one, [(project, day) for day in days]):
            print(json.dumps(summary))


def load_outcomes(project: Project, days: list[str]) -> tuple[pd.DataFrame, int]:
    frames, errors = [], 0
    for day in days:
        target = project.day_dir("replay", day)
        summary = json.loads((target / "replay.json").read_text())
        if summary["study_sha256"] != project.study_sha256:
            raise RuntimeError(f"{day} was replayed with a different study config")
        errors += summary["lifecycle_errors"]
        frames.append(pd.read_parquet(target / "outcomes.parquet"))
    return pd.concat(frames, ignore_index=True), errors


def select_router(project: Project) -> None:
    days = project.days("router_selection")
    outcomes, _ = load_outcomes(project, days)
    routes = select_routes(outcomes, list(project.study["actions"]))
    lock = {"routes": routes, "selection_days": days, "study_sha256": project.study_sha256}
    if project.lock_path.exists() and json.loads(project.lock_path.read_text()) != lock:
        raise RuntimeError("a different router lock already exists; delete it deliberately to re-select")
    write_json(project.lock_path, lock)
    print(json.dumps(lock, indent=2))


def evaluate_criteria(routes: list[dict], criteria: dict[str, Any]) -> dict[str, Any]:
    stats = next(route for route in routes if route["urgency"] == criteria["urgency"])["utility_saving_vs_market"]
    checks = {}
    if criteria.get("ci_lower_above_zero"):
        checks["ci_lower_above_zero"] = stats["ci_lower"] > 0
    if "min_positive_days" in criteria:
        checks["min_positive_days"] = stats["positive_days"] >= int(criteria["min_positive_days"])
    return {"specification": criteria, "checks": checks, "passed": bool(checks) and all(checks.values())}


def _write_evaluation(project: Project, name: str, days: list[str], outcomes: pd.DataFrame,
                      lifecycle_errors: int, seed: int, criteria: dict[str, Any] | None = None) -> dict[str, Any]:
    study, lock = project.study, project.load_lock()
    integrity = check_outcomes(outcomes, list(study["actions"]), list(study["urgency_profiles"]), lifecycle_errors)
    if not all(integrity.values()):
        raise RuntimeError(f"integrity checks failed: {[k for k, ok in integrity.items() if not ok]}")
    routes, daily = evaluate_routes(outcomes, lock["routes"], int(study["bootstrap"]["repetitions"]), seed)
    out = project.path("results") / name
    summary = {
        "days": days,
        "dataset": {"trading_days": len(days), "physical_decisions": int(outcomes.decision_id.nunique()),
                    "urgency_contexts": int(outcomes.groupby(["decision_id", "urgency"]).ngroups),
                    "action_rows": len(outcomes), "actions_per_context": len(study["actions"])},
        "integrity": integrity,
        "router_lock_sha256": sha256_file(project.lock_path),
        "routes": routes,
    }
    if criteria:
        summary["criteria"] = evaluate_criteria(routes, criteria)
    write_json(out / "summary.json", summary)
    write_csv(out / "router_daily.csv", daily)
    write_csv(out / "action_summary.csv", action_summary(outcomes))
    write_csv(out / "queue_fill.csv", queue_fill_table(outcomes))
    write_csv(out / "execution_paths.csv", execution_paths(outcomes))
    return summary


def evaluate(project: Project) -> None:
    project.load_lock()
    days = project.days("development")
    outcomes, errors = load_outcomes(project, days)
    summary = _write_evaluation(project, "development", days, outcomes, errors,
                                int(project.study["bootstrap"]["seed_development"]))
    print(json.dumps(summary["dataset"]))


def audit(project: Project, group: str = "audit") -> None:
    if group not in HOLDOUT_GROUPS or group not in project.groups:
        raise RuntimeError(f"audit stage runs only on held-out day groups {HOLDOUT_GROUPS} defined in configs/data.yaml")
    project.load_lock()
    days = project.days(group)
    study = project.study
    frames, errors = [], 0
    for day in days:
        result = replay_day(project.day_dir("normalized", day), project.window(day), ReplayConfig.from_study(study))
        frames.append(add_utilities(result.outcomes, load_profiles(study["urgency_profiles"])))
        errors += result.lifecycle_errors
    outcomes = pd.concat(frames, ignore_index=True)
    criteria = project.data.get("holdout_criteria", {}).get(group)
    summary = _write_evaluation(project, group, days, outcomes, errors, int(study["bootstrap"]["seed_audit"]), criteria)
    print(json.dumps(summary["dataset"]))


def figure_inputs(project: Project, group: str) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Check that all three panels describe the same frozen-router evaluation."""
    if group not in ("development", *HOLDOUT_GROUPS):
        raise ValueError("Choose development, audit or validation for figures")
    folder = project.path("results") / group
    report = json.loads((folder / "summary.json").read_text())
    lock = project.load_lock()
    if report["router_lock_sha256"] != sha256_file(project.lock_path) or not all(report["integrity"].values()):
        raise ValueError("Evaluation does not match the frozen router or failed integrity checks")
    patient = next(route for route in report["routes"] if route["urgency"] == "patient")
    daily, actions, queues = [
        pd.read_csv(folder / f"{table}.csv", float_precision="round_trip")
        for table in ("router_daily", "action_summary", "queue_fill")
    ]
    days = daily[daily.urgency.eq("patient")].sort_values("trading_date")
    n = report["dataset"]["physical_decisions"]
    if (patient["action"] != lock["routes"]["patient"] or patient["decisions"] != n
            or days.trading_date.tolist() != report["days"] or report["days"] != project.days(group)
            or days.decisions.sum() != n):
        raise ValueError("Daily table and sample definition disagree")
    stats = patient["utility_saving_vs_market"]
    daily_stats = day_cluster_bootstrap(days.utility_saving_bps, stats["repetitions"], stats["seed"])
    if not all(isclose(daily_stats[k], stats[k], abs_tol=1e-12) for k in ("mean", "ci_lower", "ci_upper")):
        raise ValueError("Daily savings do not reproduce the reported mean and confidence interval")
    expected = {name: n for name in project.study["actions"]}
    for frame in (actions, queues):
        if frame[frame.urgency.eq("patient")].groupby("action").decisions.sum().to_dict() != expected:
            raise ValueError("Mismatched decision counts in figure inputs")
    return patient, daily, actions, queues


def figures(project: Project, group: str = "validation") -> None:
    from .analysis import figures as plots

    patient, daily, actions, queues = figure_inputs(project, group)
    dates = pd.to_datetime(daily.loc[daily.urgency.eq("patient"), "trading_date"])
    label = {"development": "Development", "audit": "Audit", "validation": "Out-of-sample validation"}[group]
    sample = (f"{label} of {patient['decisions']:,} matched ES orders "
              f"from {dates.min().day} {dates.min():%B} to {dates.max().day} {dates.max():%B %Y}")
    folder = project.path("results") / "figures"
    if group != "validation":
        folder = folder / group
    plots.queue_fill_heatmap(queues, sample, folder / "queue_fill_heatmap.png")
    plots.action_frontier(actions, sample, folder / "action_frontier.png")
    plots.patient_daily_saving(daily, patient, sample, folder / "patient_daily_saving.png")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m optimal_execution")
    parser.add_argument("stage", choices=["download", "normalize", "replay", "select-router", "evaluate", "audit", "figures"])
    parser.add_argument("--days", default=None, help="day group from configs/data.yaml or comma-separated dates")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    project = Project(args.root.resolve())
    selector = args.days or ("audit" if args.stage == "audit" else "development")
    stages = {
        "download": lambda: download(project, project.days(selector)),
        "normalize": lambda: normalize(project, project.days(selector)),
        "replay": lambda: replay(project, project.days(selector), args.workers),
        "select-router": lambda: select_router(project),
        "evaluate": lambda: evaluate(project),
        "audit": lambda: audit(project, selector),
        "figures": lambda: figures(project, args.days or "validation"),
    }
    stages[args.stage]()
