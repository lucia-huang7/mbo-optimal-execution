"""Level-3 FIFO order book that applies Databento MBO records under the official state semantics."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping

F_LAST = 128
F_TOB = 64
F_SNAPSHOT = 32
F_MBP = 16
F_BAD_TS_RECV = 8
F_MAYBE_BAD_BOOK = 4
UNDEF_PRICE = 9223372036854775807
MBO_ACTIONS = frozenset("ACMRTFN")
STATE_NEUTRAL_ACTIONS = frozenset("TFN")


@dataclass
class RestingOrder:
    order_id: int
    side: str
    price_ticks: int
    quantity: int
    priority: int


class MBOBook:
    def __init__(self) -> None:
        self.orders: dict[int, RestingOrder] = {}
        self.levels: dict[str, dict[int, OrderedDict[int, RestingOrder]]] = {"B": {}, "A": {}}
        self.level_sizes: dict[str, dict[int, int]] = {"B": {}, "A": {}}
        self.prices: dict[str, list[int]] = {"B": [], "A": []}
        self.resets = 0
        self.ready = False
        self.in_snapshot = False

    def clear(self, snapshot: bool = False) -> None:
        self.orders.clear()
        self.levels = {"B": {}, "A": {}}
        self.level_sizes = {"B": {}, "A": {}}
        self.prices = {"B": [], "A": []}
        self.resets += 1
        self.ready = False
        self.in_snapshot = snapshot

    def apply(self, record: Mapping[str, Any], priority: int) -> str | None:
        action = str(record["action"])
        order_id = int(record["order_id"])
        side = str(record["side"])
        quantity = int(record["quantity"])
        price = int(record["price_ticks"])
        flags = int(record.get("flags", 0))
        is_last = bool(flags & F_LAST)

        if flags & (F_TOB | F_MBP):
            return "unsupported_aggregated_semantics"
        if action not in MBO_ACTIONS:
            return "unknown_action"
        if quantity < 0:
            return "negative_quantity"
        if action == "R":
            self.clear(bool(flags & F_SNAPSHOT))
            self.ready = is_last
            self.in_snapshot = bool(flags & F_SNAPSHOT) and not self.ready
            return None
        if action in STATE_NEUTRAL_ACTIONS:
            self._finish_snapshot(is_last)
            return None
        if side not in self.levels:
            return "invalid_side"

        error = self._apply_order_change(action, order_id, side, price, quantity, priority)
        if error is not None:
            return error
        self._finish_snapshot(is_last)
        return None

    def _apply_order_change(self, action: str, order_id: int, side: str, price: int,
                            quantity: int, priority: int) -> str | None:
        if action == "A":
            if order_id in self.orders:
                return "duplicate_add"
            if quantity <= 0 or price == UNDEF_PRICE:
                return "invalid_add"
            self._insert(RestingOrder(order_id, side, price, quantity, priority))
            return None

        existing = self.orders.get(order_id)
        if existing is None:
            return "invalid_cancel" if action == "C" else "invalid_modify"

        if action == "C":
            if quantity <= 0 or quantity > existing.quantity:
                return "invalid_cancel_quantity"
            existing.quantity -= quantity
            self.level_sizes[existing.side][existing.price_ticks] -= quantity
            if existing.quantity == 0:
                self._remove(existing)
            return None

        if quantity <= 0 or price == UNDEF_PRICE:
            return "invalid_modify_quantity"
        if loses_priority(existing, side, price, quantity):
            self._remove(existing)
            self._insert(RestingOrder(order_id, side, price, quantity, priority))
        else:
            self.level_sizes[existing.side][existing.price_ticks] += quantity - existing.quantity
            existing.quantity = quantity
        return None

    def _finish_snapshot(self, is_last: bool) -> None:
        if self.in_snapshot and is_last:
            self.ready = True
            self.in_snapshot = False

    def _insert(self, order: RestingOrder) -> None:
        side_levels = self.levels[order.side]
        if order.price_ticks not in side_levels:
            side_levels[order.price_ticks] = OrderedDict()
            self.level_sizes[order.side][order.price_ticks] = 0
            insort(self.prices[order.side], order.price_ticks)
        side_levels[order.price_ticks][order.order_id] = order
        self.level_sizes[order.side][order.price_ticks] += order.quantity
        self.orders[order.order_id] = order

    def _remove(self, order: RestingOrder) -> None:
        level = self.levels[order.side][order.price_ticks]
        level.pop(order.order_id, None)
        self.level_sizes[order.side][order.price_ticks] -= order.quantity
        if not level:
            del self.levels[order.side][order.price_ticks]
            del self.level_sizes[order.side][order.price_ticks]
            prices = self.prices[order.side]
            index = bisect_left(prices, order.price_ticks)
            if index < len(prices) and prices[index] == order.price_ticks:
                prices.pop(index)
        self.orders.pop(order.order_id, None)

    def queue_at(self, side: str, price_ticks: int) -> dict[int, int]:
        level = self.levels[side].get(price_ticks, {})
        return {order_id: order.quantity for order_id, order in level.items()}

    def top(self, side: str, depth: int) -> list[tuple[int, int]]:
        prices = self.prices[side][-depth:][::-1] if side == "B" else self.prices[side][:depth]
        return [(price, self.level_sizes[side][price]) for price in prices]

    def best(self, side: str) -> tuple[int, int] | None:
        level = self.top(side, 1)
        return level[0] if level else None

    def is_tradable(self) -> bool:
        bid, ask = self.best("B"), self.best("A")
        return self.ready and bid is not None and ask is not None and bid[0] < ask[0]

    def snapshot(self) -> dict[str, Any]:
        bids, asks = self.top("B", 10), self.top("A", 10)
        state: dict[str, Any] = {}
        for depth in (1, 5, 10):
            state[f"bid_depth_{depth}"] = sum(size for _, size in bids[:depth])
            state[f"ask_depth_{depth}"] = sum(size for _, size in asks[:depth])
        depth_5 = state["bid_depth_5"] + state["ask_depth_5"]
        state["best_bid_ticks"] = bids[0][0] if bids else None
        state["best_ask_ticks"] = asks[0][0] if asks else None
        state["spread_ticks"] = asks[0][0] - bids[0][0] if bids and asks else None
        state["imbalance_5"] = (state["bid_depth_5"] - state["ask_depth_5"]) / depth_5 if depth_5 else None
        state["resting_order_count"] = len(self.orders)
        state["crossed_locked"] = bool(bids and asks and bids[0][0] >= asks[0][0])
        state["book_ready"] = self.ready
        return state


def loses_priority(existing: RestingOrder, side: str, price: int, quantity: int) -> bool:
    return existing.side != side or existing.price_ticks != price or quantity > existing.quantity
