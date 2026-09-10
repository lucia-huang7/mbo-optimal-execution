"""Synthetic Databento-style MBO stream with snapshots, FIFO trades and fill-then-cancel pairs for tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

F_LAST, F_SNAPSHOT = 128, 32
TICK = 0.25


class SyntheticDay:
    def __init__(self, day: str, seed: int, improve_prob: float = 0.9, invalid_cancel_prob: float = 0.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.start_ns = pd.Timestamp(day, tz="UTC").value
        self.improve_prob = improve_prob
        self.invalid_cancel_prob = invalid_cancel_prob
        self.orders: dict[int, list] = {}
        self.next_id = 1000
        self.records: list[dict] = []

    def emit(self, ts: int, action: str, order_id: int, side: str, price: int | None, size: int, flags: int) -> None:
        self.records.append({"ts_event": ts, "ts_recv": ts + 1000, "sequence": len(self.records) + 1,
                             "instrument_id": 42, "order_id": order_id, "action": action, "side": side,
                             "price": np.nan if price is None else price * TICK, "size": size,
                             "flags": flags, "channel_id": 1})

    def best(self, side: str) -> int | None:
        prices = [o[1] for o in self.orders.values() if o[0] == side]
        if not prices:
            return None
        return max(prices) if side == "B" else min(prices)

    def add(self, ts: int, side: str, price: int, size: int, flags: int = F_LAST) -> None:
        self.orders[self.next_id] = [side, price, size]
        self.emit(ts, "A", self.next_id, side, price, size, flags)
        self.next_id += 1

    def snapshot(self, mid: int = 22000) -> None:
        items = [(side, mid - 1 - k if side == "B" else mid + 1 + k, int(self.rng.integers(1, 15)))
                 for k in range(6) for _ in range(3) for side in ("B", "A")]
        self.emit(self.start_ns, "R", 0, "N", None, 0, F_SNAPSHOT)
        for i, (side, price, size) in enumerate(items):
            self.add(self.start_ns, side, price, size, F_SNAPSHOT | (F_LAST if i == len(items) - 1 else 0))

    def trade(self, ts: int) -> None:
        aggressor = "B" if self.rng.random() < 0.5 else "A"
        resting = "A" if aggressor == "B" else "B"
        price = self.best(resting)
        queue = [oid for oid, o in self.orders.items() if o[0] == resting and o[1] == price]
        size = min(int(self.rng.integers(1, 25)), sum(self.orders[o][2] for o in queue))
        self.emit(ts, "T", 0, aggressor, price, size, 0)
        pairs, remaining = [], size
        for oid in queue:
            if remaining == 0:
                break
            take = min(remaining, self.orders[oid][2])
            remaining -= take
            pairs.append((oid, take))
        for oid, take in pairs:
            self.emit(ts, "F", oid, resting, price, take, 0)
        for i, (oid, take) in enumerate(pairs):
            self.orders[oid][2] -= take
            if self.orders[oid][2] == 0:
                del self.orders[oid]
            self.emit(ts, "C", oid, resting, price, take, F_LAST if i == len(pairs) - 1 else 0)

    def live_event(self, ts: int) -> None:
        r = self.rng.random()
        bid, ask = self.best("B"), self.best("A")
        if bid is None or ask is None or len(self.orders) < 20 or r < 0.42:
            side = "B" if self.rng.random() < 0.5 else "A"
            reference = (bid if bid is not None else ask - 1) if side == "B" else (ask if ask is not None else bid + 1)
            if bid is not None and ask is not None and ask - bid > 1 and self.rng.random() < self.improve_prob:
                price = reference + 1 if side == "B" else reference - 1
            else:
                offset = int(self.rng.integers(0, 4))
                price = reference - offset if side == "B" else reference + offset
            self.add(ts, side, price, int(self.rng.integers(1, 12)))
        elif r < 0.66:
            if self.rng.random() < self.invalid_cancel_prob:
                self.emit(ts, "C", 999_999_999, "B", bid, 1, F_LAST)
                return
            oid = int(self.rng.choice(list(self.orders)))
            side, price, size = self.orders[oid]
            take = size if self.rng.random() < 0.6 else int(self.rng.integers(1, size + 1))
            self.orders[oid][2] -= take
            if self.orders[oid][2] == 0:
                del self.orders[oid]
            self.emit(ts, "C", oid, side, price, take, F_LAST)
        elif r < 0.74:
            oid = int(self.rng.choice(list(self.orders)))
            side, price, size = self.orders[oid]
            u = self.rng.random()
            if u < 0.4 and size > 1:
                size = int(self.rng.integers(1, size))
            elif u < 0.7:
                size += int(self.rng.integers(1, 5))
            else:
                price = price - 1 if side == "B" else price + 1
            self.orders[oid] = [side, price, size]
            self.emit(ts, "M", oid, side, price, size, F_LAST)
        else:
            self.trade(ts)

    def generate(self, rth_open: str, rth_close: str, rate: float = 150.0, crossed_at: str | None = None) -> pd.DataFrame:
        self.snapshot()
        day = pd.Timestamp(self.start_ns, tz="UTC").date()
        open_ns, close_ns = pd.Timestamp(f"{day}T{rth_open}Z").value, pd.Timestamp(f"{day}T{rth_close}Z").value
        cross_ns = pd.Timestamp(f"{day}T{crossed_at}Z").value if crossed_at else None
        ts = open_ns - 60 * 1_000_000_000
        while True:
            ts += int(self.rng.exponential(1e9 / rate)) + 1
            if ts >= close_ns:
                break
            if cross_ns is not None and ts >= cross_ns:
                self.add(ts, "B", self.best("A") + 2, 5)
                cross_ns = None
                continue
            self.live_event(ts)
        frame = pd.DataFrame(self.records)
        frame["ts_event"] = pd.to_datetime(frame.ts_event, unit="ns", utc=True)
        frame["ts_recv"] = pd.to_datetime(frame.ts_recv, unit="ns", utc=True)
        return frame


def chunks(frame: pd.DataFrame, size: int = 50_000):
    return (frame.iloc[start:start + size] for start in range(0, len(frame), size))
