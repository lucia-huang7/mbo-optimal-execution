"""Single-pass normalization of one trading day of raw MBO records into replay-ready Parquet partitions."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..io import write_json
from .book import F_BAD_TS_RECV, F_LAST, F_MAYBE_BAD_BOOK, F_SNAPSHOT, UNDEF_PRICE, MBOBook
from .quality import evaluate_day
from .reference import ReferenceBook, reference_is_crossed, states_match

RAW_COLUMNS = ("ts_event", "ts_recv", "sequence", "instrument_id", "order_id", "action", "side",
               "price", "size", "flags", "channel_id")


@dataclass(frozen=True)
class SessionWindow:
    rth_open_ns: int
    rth_close_ns: int


@dataclass
class DayStats:
    records: int = 0
    instruments: set[int] = field(default_factory=set)
    exclusions: Counter = field(default_factory=Counter)
    flagged_bad_book: int = 0
    bad_ts_recv_snapshot: int = 0
    negative_quantity: int = 0
    live_timestamp_reversals: int = 0
    sequence_discontinuities: int = 0
    rth_records_before_ready: int = 0
    crosscheck_points: int = 0
    crosscheck_mismatches: int = 0
    first_crossed_rth_ns: int | None = None
    first_crossed_rth_record: int | None = None
    reference_confirms_crossing: bool | None = None
    final_ready: bool = False
    final_in_snapshot: bool = False


def price_ticks(prices: np.ndarray, tick_size: float) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(prices)
    ticks = np.full(len(prices), UNDEF_PRICE, dtype=np.int64)
    ticks[finite] = np.round(prices[finite] / tick_size).astype(np.int64)
    off_tick = finite & ~np.isclose(prices, ticks.astype(float) * tick_size, atol=1e-9)
    return ticks, off_tick


class DayNormalizer:
    def __init__(self, tick_size: float, window: SessionWindow, crosscheck_stride: int) -> None:
        if crosscheck_stride <= 0:
            raise ValueError("crosscheck_stride must be positive")
        self.tick_size = tick_size
        self.window = window
        self.crosscheck_stride = crosscheck_stride
        self.book = MBOBook()
        self.reference = ReferenceBook()
        self.stats = DayStats()
        self._last_live_ns: int | None = None
        self._last_sequence: int | None = None
        self._ready_states = 0

    def process(self, chunk: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        missing = set(RAW_COLUMNS) - set(chunk.columns)
        if missing:
            raise ValueError(f"missing MBO columns: {sorted(missing)}")
        ts_event = pd.to_datetime(chunk["ts_event"], utc=True)
        ts_recv = pd.to_datetime(chunk["ts_recv"], utc=True)
        event_ns = ts_event.astype("int64").to_numpy()
        flags = chunk["flags"].astype("int64").to_numpy()
        actions = chunk["action"].astype(str).to_numpy()
        sides = chunk["side"].astype(str).to_numpy()
        order_ids = chunk["order_id"].astype("int64").to_numpy()
        quantities = chunk["size"].astype("int64").to_numpy()
        sequences = chunk["sequence"].astype("int64").to_numpy()
        instruments = chunk["instrument_id"].astype("int64").to_numpy()
        ticks, off_tick = price_ticks(chunk["price"].astype(float).to_numpy(), self.tick_size)
        first_id = self.stats.records

        reasons: list[str] = []
        ready_flags: list[bool] = []
        snapshots: list[dict] = []
        for i in range(len(chunk)):
            record_id = first_id + i
            flag = int(flags[i])
            is_snapshot = bool(flag & F_SNAPSHOT)
            self._track_ordering(int(event_ns[i]), int(sequences[i]), is_snapshot)
            self.stats.instruments.add(int(instruments[i]))
            self.stats.flagged_bad_book += int(bool(flag & F_MAYBE_BAD_BOOK))
            self.stats.bad_ts_recv_snapshot += int(is_snapshot and bool(flag & F_BAD_TS_RECV))
            self.stats.negative_quantity += int(quantities[i] < 0)

            record = {"action": actions[i], "order_id": int(order_ids[i]), "side": sides[i],
                      "price_ticks": int(ticks[i]), "quantity": int(quantities[i]), "flags": flag}
            if off_tick[i]:
                reason = "invalid_tick"
            else:
                reason = self.book.apply(record, record_id)
                self.reference.apply(record, record_id)
            if reason is not None:
                self.stats.exclusions[reason] += 1
            reasons.append(reason or "")
            ready_flags.append(self.book.ready)

            live_rth = not is_snapshot and self.window.rth_open_ns <= event_ns[i] < self.window.rth_close_ns
            if live_rth and not self.book.ready:
                self.stats.rth_records_before_ready += 1
            if flag & F_LAST and self.book.ready:
                state = self.book.snapshot()
                snapshots.append({"source_record_id": record_id, "ts_event": ts_event.iloc[i],
                                  "is_snapshot": is_snapshot, **state})
                self._crosscheck(record_id, int(event_ns[i]), live_rth and state["crossed_locked"])

        self.stats.records += len(chunk)
        self.stats.final_ready = self.book.ready
        self.stats.final_in_snapshot = self.book.in_snapshot
        events = pd.DataFrame({
            "source_record_id": np.arange(first_id, first_id + len(chunk), dtype=np.int64),
            "ts_event": ts_event.array, "ts_recv": ts_recv.array,
            "sequence": sequences, "instrument_id": instruments, "order_id": order_ids,
            "action": actions, "side": sides, "price_ticks": ticks, "quantity": quantities,
            "flags": flags, "channel_id": chunk["channel_id"].astype("int64").to_numpy(),
            "is_snapshot": (flags & F_SNAPSHOT).astype(bool),
            "excluded": np.array([bool(r) for r in reasons]), "exclusion_reason": reasons,
            "book_ready": np.array(ready_flags, dtype=bool),
        })
        return events, pd.DataFrame(snapshots)

    def _track_ordering(self, event_ns: int, sequence: int, is_snapshot: bool) -> None:
        if not is_snapshot:
            if self._last_live_ns is not None and event_ns < self._last_live_ns:
                self.stats.live_timestamp_reversals += 1
            self._last_live_ns = event_ns
        if self._last_sequence is not None and sequence > self._last_sequence + 1:
            self.stats.sequence_discontinuities += 1
        self._last_sequence = sequence

    def _crosscheck(self, record_id: int, event_ns: int, crossed_in_rth: bool) -> None:
        if not self.reference.ready:
            return
        self._ready_states += 1
        if self._ready_states % self.crosscheck_stride == 0:
            self.stats.crosscheck_points += 1
            self.stats.crosscheck_mismatches += int(not states_match(self.book, self.reference))
        if crossed_in_rth and self.stats.first_crossed_rth_ns is None:
            self.stats.first_crossed_rth_ns = event_ns
            self.stats.first_crossed_rth_record = record_id
            self.stats.reference_confirms_crossing = (reference_is_crossed(self.reference)
                                                      and states_match(self.book, self.reference))


def normalize_day(chunks: Iterable[pd.DataFrame], output_dir: Path, tick_size: float,
                  window: SessionWindow, crosscheck_stride: int) -> dict:
    output_dir = Path(output_dir)
    if (output_dir / "quality.json").exists():
        raise FileExistsError(f"{output_dir} is already normalized")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    normalizer = DayNormalizer(tick_size, window, crosscheck_stride)
    try:
        for part, chunk in enumerate(chunks):
            events, snapshots = normalizer.process(chunk)
            (staging / "events").mkdir(exist_ok=True)
            events.to_parquet(staging / "events" / f"part-{part:05d}.parquet", index=False, compression="zstd")
            if len(snapshots):
                (staging / "snapshots").mkdir(exist_ok=True)
                snapshots.to_parquet(staging / "snapshots" / f"part-{part:05d}.parquet", index=False, compression="zstd")
        report = evaluate_day(normalizer.stats, window)
        write_json(staging / "quality.json", report)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        os.replace(staging, output_dir)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)
