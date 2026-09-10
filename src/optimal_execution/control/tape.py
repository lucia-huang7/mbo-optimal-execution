"""Construct decision times and delayed limit-order outcomes from a checked MBO tape.

Orders use the limit observed at decision time. No future quote is used to set a
price. Expiry and market orders are priced by walking observed displayed depth.
All event times are integer nanoseconds, all prices are integer ES ticks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..io import sha256_file, write_parquet
from ..mbo.book import F_SNAPSHOT
from ..replay.queue import QueueTracker

SECOND = 1_000_000_000
MS = 1_000_000
BBO = ["ts_event", "best_bid_ticks", "best_ask_ticks", "bid_depth_1", "ask_depth_1"]
EVENTS = [
    "source_record_id",
    "ts_event",
    "action",
    "side",
    "price_ticks",
    "quantity",
    "order_id",
    "flags",
    "excluded",
]


@dataclass
class Quotes:
    ts: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray

    def asof(self, when):
        idx = self.ts.searchsorted(when, side="right") - 1
        if np.any(idx < 0):
            raise ValueError("missing initial quote")
        return idx

    def mid(self, when):
        i = self.asof(when)
        return (self.bid[i] + self.ask[i]) * 0.5

    def changes(self):
        return (
            np.flatnonzero(
                (self.bid[1:] != self.bid[:-1]) | (self.ask[1:] != self.ask[:-1])
            )
            + 1
        )


def read_quotes(day: Path, start: int, end: int) -> Quotes:
    chunks = []
    for file in sorted((day / "snapshots").glob("*.parquet")):
        table = pq.ParquetFile(file).read(
            columns=BBO + ["is_snapshot", "book_ready", "crossed_locked"]
        )
        ts = table["ts_event"].cast("int64").to_numpy()
        # Include the last quote before the session, even if there is a gap.
        mask = (
            ~table["is_snapshot"].to_numpy()
            & table["book_ready"].to_numpy()
            & ~table["crossed_locked"].to_numpy()
            & (ts < end)
        )
        take = np.flatnonzero(mask)
        if len(take):
            if ts[take[-1]] < start:
                chunks.clear()
                take = take[-1:]
            chunks.append(
                (
                    ts[take],
                    *(table[c].to_numpy()[take].astype("int32") for c in BBO[1:]),
                )
            )
    arrays = [np.concatenate(parts) for parts in zip(*chunks)]
    # All events tied at a timestamp precede a simulated entry at that time.
    ts = arrays[0]
    if np.any(ts[1:] < ts[:-1]):
        raise ValueError("quote time reversal")
    keep = np.r_[ts[:-1] != ts[1:], True]
    quotes = Quotes(*(a[keep] for a in arrays))
    i = quotes.asof(start)
    if (
        np.any(quotes.bid[i:] >= quotes.ask[i:])
        or min(quotes.bid_size[i:].min(), quotes.ask_size[i:].min()) <= 0
    ):
        raise ValueError("invalid two-sided book")
    return quotes


def triggers(quotes: Quotes, start: int, stop: int) -> dict[str, np.ndarray]:
    """First completed best-price change in each second, plus an independent clock grid."""
    grid = np.arange(start, stop, SECOND, dtype=np.int64)
    changes = quotes.ts[quotes.changes()]
    changes = changes[(changes >= start) & (changes < stop)]
    bins = (changes - start) // SECOND
    return {
        "clock": grid,
        "quote": changes[np.r_[True, bins[1:] != bins[:-1]]] if len(bins) else changes,
    }


def sweep(book, sign: int, lots: int) -> np.ndarray:
    """Cumulative ticks paid for buying (or received for selling) 1 through lots."""
    prices = []
    for price, size in book.top("A" if sign == 1 else "B", lots):
        prices.extend([price] * min(lots - len(prices), size))
        if len(prices) == lots:
            return np.cumsum(prices)
    raise ValueError("insufficient observable depth for the parent")


def _requests(quotes, start, stop, cfg):
    lat, mpc = cfg["latency"], cfg["mpc"]
    frames = []
    for sample, times in triggers(quotes, start, stop).items():
        for delay in lat["delays_us"]:
            frames.append(
                pd.DataFrame(
                    {
                        "sample": sample,
                        "decision": times,
                        "delay_us": delay,
                        "ttl": lat["expiry_ms"],
                    }
                )
            )
    dt = mpc["step_ms"] * MS
    # Include the last boundary for terminal sweeps and the last training transition.
    grid = np.arange(start, stop + 1, dt, dtype=np.int64)
    frames.append(
        pd.DataFrame(
            {
                "sample": "mpc",
                "decision": grid,
                "delay_us": mpc["delay_us"],
                "ttl": mpc["step_ms"],
            }
        )
    )
    frame = pd.concat(frames, ignore_index=True)
    when = frame.decision.to_numpy()
    i = quotes.asof(when)
    frame["bid"], frame["ask"] = quotes.bid[i], quotes.ask[i]
    frame["bid_size"], frame["ask_size"] = quotes.bid_size[i], quotes.ask_size[i]
    frame["entry"] = frame.decision + frame.delay_us * 1000
    frame["expiry"] = frame.decision + frame.ttl * MS
    return frame


def _events(day):
    previous = -1
    for file in sorted((day / "events").glob("*.parquet")):
        table = pq.ParquetFile(file).read(columns=EVENTS, use_threads=False)
        ids = table["source_record_id"].to_numpy()
        if (
            ids[0] != previous + 1
            or np.any(np.diff(ids) != 1)
            or table["excluded"].to_numpy().any()
        ):
            raise ValueError("incomplete or excluded MBO event stream")
        previous = ids[-1]
        ts = table["ts_event"].cast("int64").to_numpy()
        # Avoid constructing pandas rows in the event loop.
        yield zip(
            ids.tolist(), ts.tolist(), *(table[c].to_pylist() for c in EVENTS[2:-1])
        )


def first_touch(quotes: Quotes, entries, ends, limit, sign):
    """First completed opposing quote at or through a resting order in (entry, end]."""
    px = quotes.ask if sign == 1 else quotes.bid
    changes = np.flatnonzero(px[1:] != px[:-1]) + 1
    times, prices = quotes.ts[changes], px[changes]
    idx = times.searchsorted(entries, side="right")
    stop = times.searchsorted(ends, side="right")
    out = np.full(len(entries), -1, dtype=np.int64)
    active = np.flatnonzero(idx < stop)
    while len(active):
        k = idx[active]
        hit = sign * (limit[active] - prices[k]) >= 0
        out[active[hit]] = times[k[hit]]
        active = active[~hit]
        idx[active] += 1
        active = active[idx[active] < stop[active]]
    return out


def simulate(
    day: Path, quotes: Quotes, requests: pd.DataFrame, lots: int
) -> pd.DataFrame:
    """One historical book, two sides, independent shadows for every timing scenario."""
    n = len(requests)
    entries = requests.entry.to_numpy()
    expiry = requests.expiry.to_numpy()
    is_control = requests["sample"].eq("mpc").to_numpy()
    decision = requests.decision.to_numpy()
    bid, ask = requests.bid.to_numpy(), requests.ask.to_numpy()
    # Market depth at decision time is needed only for the hard terminal sweep.
    controls = np.flatnonzero(is_control)
    events = np.concatenate([entries, expiry, decision[controls]])
    schedule = np.argsort(events, kind="stable")
    entry_idx = quotes.asof(entries)
    deadline_idx = quotes.asof(expiry)
    queue = np.zeros((2, n), dtype=np.int32)
    hit_time = np.full((2, n), -1, dtype=np.int64)
    hit_px = np.zeros((2, n), dtype=np.int32)
    immediate = np.zeros((2, n), dtype=bool)
    market = np.zeros((2, n, lots), dtype=np.int32)
    terminal = np.zeros_like(market)
    tracker = QueueTracker()
    book = tracker.book
    pending = {}

    def check_top(k):
        a, ask_size = book.best("A")
        b, bid_size = book.best("B")
        if (a, b, ask_size, bid_size) != (
            quotes.ask[k],
            quotes.bid[k],
            quotes.ask_size[k],
            quotes.bid_size[k],
        ):
            raise ValueError(f"event and snapshot books differ at {quotes.ts[k]}")
        return a, b

    def execute(j):
        if not book.is_tradable():
            raise ValueError("invalid book at a scheduled boundary")
        if j >= 2 * n:
            idx = controls[j - 2 * n]
            for side, sign in enumerate((1, -1)):
                terminal[side, idx] = sweep(book, sign, lots)
            return
        if j >= n:
            idx = j - n
            check_top(deadline_idx[idx])
            for side in (0, 1):
                shadow = pending.pop((side, idx), None)
                if shadow is not None:
                    if shadow.fills:
                        hit_time[side, idx], hit_px[side, idx], _ = shadow.fills[0]
                    shadow.cancel()
            tracker.drop_inactive()
            return
        idx = j
        a, b = check_top(entry_idx[idx])
        for side, sign in enumerate((1, -1)):
            limit = int(bid[idx] if side == 0 else ask[idx])
            opposite = a if side == 0 else b
            if is_control[idx]:
                market[side, idx] = sweep(book, sign, lots)
            if sign * (limit - opposite) >= 0:
                immediate[side, idx] = True
                hit_time[side, idx], hit_px[side, idx] = entries[idx], opposite
            else:
                shadow = tracker.place("buy" if side == 0 else "sell", limit, 1)
                queue[side, idx] = shadow.queue_ahead
                pending[side, idx] = shadow

    pos = 0
    due = int(events[schedule[0]])
    last = -1
    for batch in _events(day):
        for source_id, ts, action, side, price, qty, oid, flags in batch:
            if not flags & F_SNAPSHOT:
                if ts < last:
                    raise ValueError("non-monotone live feed")
                last = ts
                if ts > due:
                    while pos < len(schedule) and int(events[schedule[pos]]) < ts:
                        execute(int(schedule[pos]))
                        pos += 1
                    if pos == len(schedule):
                        break
                    due = int(events[schedule[pos]])
            record = {
                "action": action,
                "side": side,
                "price_ticks": price,
                "quantity": qty,
                "order_id": oid,
                "flags": flags,
            }
            reason = tracker.apply(record, source_id, ts)
            if reason:
                raise ValueError(f"invalid order lifecycle at {source_id}: {reason}")
        if pos == len(schedule):
            break
    if pos != len(schedule) or pending:
        raise ValueError("feed ended before the final scheduled expiry")
    outputs = []
    for side, sign in enumerate((1, -1)):
        x = requests[["sample", "decision", "delay_us", "bid", "ask"]].copy()
        x["sign"] = sign
        x["own"] = requests.bid_size if side == 0 else requests.ask_size
        x["other"] = requests.ask_size if side == 0 else requests.bid_size
        x["ahead"] = queue[side]
        x["immediate"] = immediate[side]
        x["filled"] = hit_time[side] >= 0
        x["fill_ns"] = np.where(x.filled, hit_time[side], expiry)
        x["price"] = np.where(
            x.filled,
            hit_px[side],
            (quotes.ask if side == 0 else quotes.bid)[deadline_idx],
        )
        # Retain the original traded-volume convention for a sensitivity check.
        x["fifo_filled"] = x.filled
        x["fifo_price"] = x.price
        limit = bid if side == 0 else ask
        touch = first_touch(quotes, entries, x.fill_ns.to_numpy(), limit, sign)
        use = (touch >= 0) & (~x.filled.to_numpy() | (touch < x.fill_ns.to_numpy()))
        x["touch"] = use
        x.loc[use, "filled"] = True
        x.loc[use, "fill_ns"] = touch[use]
        x.loc[use, "price"] = limit[use]
        x["taker"] = (quotes.ask if side == 0 else quotes.bid)[entry_idx]
        for k in range(lots):
            x[f"cross{k + 1}"] = market[side, :, k]
            x[f"terminal{k + 1}"] = terminal[side, :, k]
        outputs.append(x)
    return pd.concat(outputs, ignore_index=True)


def extract(root: Path, day: str, cfg: dict, folder: Path):
    base = root / "data/normalized" / f"day={day}"
    raw = root / "data/raw" / f"day={day}"
    report = json.loads((base / "quality.json").read_text())
    manifest = json.loads((raw / "raw_manifest.json").read_text())
    if (
        not report["passed"]
        or not all(report["checks"].values())
        or manifest["contract"] != "ESM5"
    ):
        raise ValueError(f"invalid source for {day}")
    for kind in ("mbo", "definition"):
        if sha256_file(raw / f"{kind}.dbn.zst") != manifest[f"{kind}_sha256"]:
            raise ValueError(f"raw file checksum mismatch for {day}")
    quality = pd.read_csv(root / "results/data_quality.csv").set_index("trading_date")
    if (
        quality.loc[day, "raw_sha256"] != manifest["mbo_sha256"]
        or manifest["trading_date"] != day
    ):
        raise ValueError("MBO hash does not match the published source")
    w = report["replay_window"]
    opening = pd.Timestamp(w["rth_open_utc"]).value
    end = pd.Timestamp(w["valid_end_utc"]).value
    start = opening + cfg["warmup_s"] * SECOND
    # A strict whole-second cutoff also handles the truncated May 1 window.
    stop = (end // SECOND - cfg["close_buffer_s"]) * SECOND
    if (
        start >= stop
        or cfg["close_buffer_s"] * 1000
        < cfg["latency"]["expiry_ms"] + cfg["latency"]["markout_ms"] + 1000
    ):
        raise ValueError("insufficient valid session length or close buffer")
    if (stop - start) % (cfg["mpc"]["steps"] * cfg["mpc"]["step_ms"] * MS):
        raise ValueError("window does not contain a whole number of parent orders")
    quotes = read_quotes(base, opening, end)
    requests = _requests(quotes, start, stop, cfg)
    panel = simulate(base, quotes, requests, cfg["mpc"]["parent_size"])
    panel["mid"] = (panel.bid + panel.ask) * 0.5
    panel["markout_mid"] = quotes.mid(
        panel.fill_ns.to_numpy() + cfg["latency"]["markout_ms"] * MS
    )
    panel["day"] = day
    write_parquet(folder / f"{day}.parquet", panel)
    gaps = np.diff(quotes.ts[(quotes.ts >= start) & (quotes.ts < stop)])
    info = {
        "day": day,
        "start_ns": start,
        "stop_ns": stop,
        "records": report["evidence"]["records"],
        "mbo_sha256": manifest["mbo_sha256"],
        "truncated": w["truncated_at_crossed_state"],
        "distinct_times": len(gaps) + 1,
        "gaps_le_10us": int((gaps <= 10_000).sum()),
        "rows": len(panel),
        "control_rows": int((panel["sample"] == "mpc").sum()),
    }
    return info
