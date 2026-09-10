"""Single-pass matched-action replay that runs every action from the same arrival state over the same historical future."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from .accounting import execution_costs, markout_bps
from .actions import ActionSpec, load_actions, passive_price
from .queue import QueueTracker
from .shadow import ShadowOrder

NS_PER_MS = 1_000_000
NS_PER_SECOND = 1_000_000_000
CHILD_QUANTITY = 1
SIDES = ("buy", "sell")
OPEN_PERIOD_ARRIVALS = 90
CLOSE_PERIOD_AFTER_ARRIVAL = 300
HIGH_IMBALANCE = 0.25
DEEP_TOP_OF_BOOK = 40
EVENT_COLUMNS = ["source_record_id", "ts_event", "order_id", "action", "side", "price_ticks",
                 "quantity", "flags", "excluded"]
NEVER = np.iinfo(np.int64).max


@dataclass(frozen=True)
class ReplayConfig:
    actions: dict[str, ActionSpec]
    warmup_seconds: int
    grid_seconds: int
    close_buffer_seconds: int
    markout_horizons_seconds: tuple[int, ...]

    @classmethod
    def from_study(cls, study: Mapping[str, Any]) -> "ReplayConfig":
        arrivals = study["arrivals"]
        return cls(load_actions(study["actions"]), int(arrivals["warmup_seconds"]),
                   int(arrivals["grid_seconds"]), int(arrivals["close_buffer_seconds"]),
                   tuple(int(h) for h in study["markout_horizons_seconds"]))

    @property
    def max_patience_ns(self) -> int:
        return max(spec.patience_ms for spec in self.actions.values()) * NS_PER_MS


@dataclass(frozen=True)
class DayWindow:
    trading_date: str
    rth_open_ns: int
    rth_close_ns: int
    valid_end_ns: int


@dataclass
class ActionCase:
    decision_id: str
    side: str
    spec: ActionSpec
    arrival_ns: int
    arrival_mid: float
    feasible: bool = True
    shadow: ShadowOrder | None = None
    fills: list[tuple[int, int, int]] = field(default_factory=list)
    fallback_price: float | None = None
    done: bool = False
    queue_ahead_at_arrival: int = 0

    @property
    def deadline_ns(self) -> int:
        return self.arrival_ns + self.spec.patience_ms * NS_PER_MS

    @property
    def reprice_pending(self) -> bool:
        return (self.spec.reprice_ms is not None and self.shadow is not None
                and self.shadow.reprices == 0 and self.shadow.filled == 0)

    @property
    def next_due_ns(self) -> int:
        if self.reprice_pending:
            return self.arrival_ns + self.spec.reprice_ms * NS_PER_MS
        return self.deadline_ns


@dataclass
class DayReplay:
    decisions: pd.DataFrame
    outcomes: pd.DataFrame
    lifecycle_errors: int


def arrival_times(window: DayWindow, config: ReplayConfig) -> list[int]:
    start = window.rth_open_ns + config.warmup_seconds * NS_PER_SECOND
    end = min(window.rth_close_ns - config.close_buffer_seconds * NS_PER_SECOND,
              window.valid_end_ns - config.max_patience_ns)
    step = config.grid_seconds * NS_PER_SECOND
    return list(range(start, end + 1, step)) if end >= start else []


class DayReplayer:
    def __init__(self, window: DayWindow, config: ReplayConfig, decisions_only: bool = False) -> None:
        self.window = window
        self.config = config
        self.decisions_only = decisions_only
        self.tracker = QueueTracker()
        self.arrivals = arrival_times(window, config)
        self.next_arrival = 0
        self.decisions: list[dict[str, Any]] = []
        self.cases: list[ActionCase] = []
        self.active: list[ActionCase] = []
        self.next_due = NEVER
        self.lifecycle_errors = 0

    def run(self, events_dir: Path) -> None:
        for batch in iter_event_batches(events_dir, self.window.valid_end_ns):
            for record in batch:
                self.step(record)
        for case in self.cases:
            if case.shadow is not None:
                case.fills = list(case.shadow.fills)
                if case.fallback_price is None:
                    case.fallback_price = self.tracker.cross_price(case.side)

    def step(self, record: dict[str, Any]) -> None:
        ts = record["ts_ns"]
        while self.next_arrival < len(self.arrivals) and ts >= self.arrivals[self.next_arrival]:
            self.launch(self.arrivals[self.next_arrival])
        if record["excluded"]:
            return
        if ts >= self.next_due:
            self.process_due(ts)
        if self.tracker.apply(record, record["source_record_id"], ts) is not None:
            self.lifecycle_errors += 1

    def launch(self, arrival_ns: int) -> None:
        index = self.next_arrival
        self.next_arrival += 1
        book = self.tracker.book
        if not book.is_tradable():
            return
        bids, asks = book.top("B", 5), book.top("A", 5)
        bid, ask = bids[0][0], asks[0][0]
        mid = (bid + ask) / 2
        bid_depth, ask_depth = sum(q for _, q in bids), sum(q for _, q in asks)
        imbalance = (bid_depth - ask_depth) / max(bid_depth + ask_depth, 1)
        regime = (("high" if abs(imbalance) > HIGH_IMBALANCE else "low") + "_imbalance_"
                  + ("deep" if bids[0][1] + asks[0][1] >= DEEP_TOP_OF_BOOK else "thin"))
        period = ("open" if index < OPEN_PERIOD_ARRIVALS
                  else "close" if index > CLOSE_PERIOD_AFTER_ARRIVAL else "middle")
        arrival_id = f"{self.window.trading_date}:{index:04d}"
        for side in SIDES:
            decision_id = f"{arrival_id}:{side}"
            self.decisions.append({
                "trading_date": self.window.trading_date, "arrival_id": arrival_id,
                "decision_id": decision_id, "ts_event": arrival_ns, "side": side,
                "market_regime": regime, "intraday_period": period, "arrival_mid_ticks": mid,
                "spread_ticks": ask - bid, "bid_depth_1": bids[0][1], "ask_depth_1": asks[0][1],
                "bid_depth_5": bid_depth, "ask_depth_5": ask_depth, "depth_imbalance": imbalance,
            })
            if not self.decisions_only:
                for spec in self.config.actions.values():
                    self._start_case(ActionCase(decision_id, side, spec, arrival_ns, mid), bid, ask)

    def _start_case(self, case: ActionCase, bid: int, ask: int) -> None:
        self.cases.append(case)
        price = None if case.spec.is_market else passive_price(case.spec.price_rule, case.side, bid, ask)
        if price is None:
            case.feasible = case.spec.is_market
            cross = self.tracker.cross_price(case.side)
            case.fallback_price = cross
            case.fills = [] if cross is None else [(case.arrival_ns, cross, CHILD_QUANTITY)]
            case.done = True
            return
        case.shadow = self.tracker.place(case.side, price, CHILD_QUANTITY)
        case.queue_ahead_at_arrival = case.shadow.queue_ahead
        self.active.append(case)
        self.next_due = min(self.next_due, case.next_due_ns)

    def process_due(self, ts: int) -> None:
        book = self.tracker.book
        for case in self.active:
            if case.reprice_pending and ts >= case.next_due_ns:
                case.shadow.cancel()
                bid, ask = book.best("B"), book.best("A")
                if bid and ask:
                    case.shadow = self.tracker.place(case.side, passive_price("join_best", case.side, bid[0], ask[0]),
                                                     CHILD_QUANTITY)
                    case.shadow.reprices = 1
            if ts >= case.deadline_ns:
                case.shadow.cancel()
                case.fallback_price = self.tracker.cross_price(case.side)
                case.done = True
        self.active = [case for case in self.active if not case.done]
        self.tracker.drop_inactive()
        self.next_due = min((case.next_due_ns for case in self.active), default=NEVER)


def iter_event_batches(events_dir: Path, valid_end_ns: int):
    dataset = ds.dataset(events_dir, format="parquet")
    last_id = -1
    for fragment in sorted(dataset.get_fragments(), key=lambda f: str(f.path)):
        for batch in fragment.to_batches(columns=EVENT_COLUMNS, batch_size=250_000):
            ts = batch.column("ts_event").cast(pa.int64()).to_numpy()
            keep = ts < valid_end_ns
            if not keep.any():
                continue
            ids = batch.column("source_record_id").to_numpy()[keep]
            if ids[0] <= last_id or (np.diff(ids) <= 0).any():
                raise ValueError("normalized events must be in source order")
            last_id = int(ids[-1])
            kept_ts = ts[keep]
            columns = {name: batch.column(name).to_numpy(zero_copy_only=False)[keep] for name in EVENT_COLUMNS[2:]}
            yield [
                {"source_record_id": int(ids[i]), "ts_ns": int(kept_ts[i]), "order_id": int(columns["order_id"][i]),
                 "action": columns["action"][i], "side": columns["side"][i],
                 "price_ticks": int(columns["price_ticks"][i]), "quantity": int(columns["quantity"][i]),
                 "flags": int(columns["flags"][i]), "excluded": bool(columns["excluded"][i])}
                for i in range(len(ids))
            ]


def future_mids(snapshots_dir: Path, targets: list[int], valid_end_ns: int) -> dict[int, float]:
    wanted = np.array(sorted(set(targets)), dtype=np.int64)
    found: dict[int, float] = {}
    cursor = 0
    if not len(wanted):
        return found
    columns = ["ts_event", "best_bid_ticks", "best_ask_ticks", "book_ready", "crossed_locked", "is_snapshot"]
    dataset = ds.dataset(snapshots_dir, format="parquet")
    for fragment in sorted(dataset.get_fragments(), key=lambda f: str(f.path)):
        for batch in fragment.to_batches(columns=columns, batch_size=500_000):
            frame = batch.to_pandas()
            ts = frame["ts_event"].astype("int64").to_numpy()
            two_sided = frame["best_bid_ticks"].notna().to_numpy() & frame["best_ask_ticks"].notna().to_numpy()
            valid = (frame["book_ready"].to_numpy(bool) & ~frame["crossed_locked"].to_numpy(bool)
                     & ~frame["is_snapshot"].to_numpy(bool) & two_sided & (ts < valid_end_ns))
            if not valid.any():
                continue
            ts = ts[valid]
            mids = ((frame["best_bid_ticks"] + frame["best_ask_ticks"]) / 2).to_numpy(float)[valid]
            while cursor < len(wanted) and wanted[cursor] <= ts[-1]:
                found[int(wanted[cursor])] = float(mids[np.searchsorted(ts, wanted[cursor], side="left")])
                cursor += 1
            if cursor >= len(wanted):
                return found
    return found


def outcome_rows(replayer: DayReplayer, snapshots_dir: Path) -> list[dict[str, Any]]:
    config, window = replayer.config, replayer.window
    horizons = config.markout_horizons_seconds
    targets = [case.fills[0][0] + h * NS_PER_SECOND for case in replayer.cases if case.fills for h in horizons]
    mids = future_mids(snapshots_dir, targets, window.valid_end_ns)
    rows = []
    for case in replayer.cases:
        fallback_price = case.fallback_price if case.fallback_price is not None else case.arrival_mid
        costs = execution_costs(case.side, CHILD_QUANTITY, case.arrival_mid, case.fills, fallback_price)
        first_fill = case.fills[0] if case.fills else None
        reference_price = first_fill[1] if first_fill else fallback_price
        time_to_completion = ((first_fill[0] - case.arrival_ns) / NS_PER_MS if first_fill
                              else float(case.spec.patience_ms))
        row = {
            "trading_date": window.trading_date, "decision_id": case.decision_id,
            "arrival_id": case.decision_id.rsplit(":", 1)[0], "side": case.side, "action": case.spec.name,
            "child_quantity": CHILD_QUANTITY, "action_feasible": case.feasible, **costs,
            "full_fill": costs["filled_quantity"] == CHILD_QUANTITY,
            "time_to_completion_ms": time_to_completion,
            "fill_latency_ms": time_to_completion if costs["filled_quantity"] == CHILD_QUANTITY else None,
            "queue_ahead_at_arrival": case.queue_ahead_at_arrival,
            "queue_ahead_remaining": case.shadow.queue_ahead if case.shadow else 0,
            "cancel_ahead_quantity": case.shadow.cancel_ahead_quantity if case.shadow else 0,
            "traded_ahead_quantity": case.shadow.traded_ahead_quantity if case.shadow else 0,
        }
        for h in horizons:
            markout = 0.0
            if first_fill:
                future = mids.get(first_fill[0] + h * NS_PER_SECOND, reference_price)
                markout = markout_bps(case.side, reference_price, future)
            row[f"realized_markout_{h}s_bps"] = markout
            row[f"adverse_selection_{h}s_bps"] = -markout
        rows.append(row)
    return rows


def replay_day(day_dir: Path, window: DayWindow, config: ReplayConfig, decisions_only: bool = False) -> DayReplay:
    replayer = DayReplayer(window, config, decisions_only)
    replayer.run(Path(day_dir) / "events")
    decisions = pd.DataFrame(replayer.decisions)
    if decisions_only:
        return DayReplay(decisions, pd.DataFrame(), replayer.lifecycle_errors)
    outcomes = pd.DataFrame(outcome_rows(replayer, Path(day_dir) / "snapshots"))
    return DayReplay(decisions, outcomes, replayer.lifecycle_errors)
