"""Deliberately simple second MBO book implementation used to cross-check the production book state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .book import F_LAST, F_MBP, F_SNAPSHOT, F_TOB, UNDEF_PRICE, MBOBook

COMPARED_LEVELS = 5


@dataclass
class _Order:
    side: str
    price: int
    size: int
    priority: int


class ReferenceBook:
    def __init__(self) -> None:
        self.orders: dict[int, _Order] = {}
        self.ready = False
        self.in_snapshot = False

    def apply(self, record: Mapping[str, Any], priority: int) -> str | None:
        action = str(record["action"])
        flags = int(record.get("flags", 0))
        if flags & (F_TOB | F_MBP):
            return "unsupported_aggregated_semantics"
        if action == "R":
            self.orders.clear()
            self.in_snapshot = bool(flags & F_SNAPSHOT)
            self.ready = bool(flags & F_LAST)
            return None
        if action in "TFN":
            self._finish_snapshot(flags)
            return None

        order_id, side = int(record["order_id"]), str(record["side"])
        price, size = int(record["price_ticks"]), int(record["quantity"])
        existing = self.orders.get(order_id)
        if action == "A":
            if existing is not None or side not in "AB" or size <= 0 or price == UNDEF_PRICE:
                return "invalid_add"
            self.orders[order_id] = _Order(side, price, size, priority)
        elif action == "C":
            if existing is None or size <= 0 or size > existing.size:
                return "invalid_cancel"
            existing.size -= size
            if existing.size == 0:
                del self.orders[order_id]
        elif action == "M":
            if existing is None or side not in "AB" or size <= 0 or price == UNDEF_PRICE:
                return "invalid_modify"
            keeps = existing.side == side and existing.price == price and size <= existing.size
            self.orders[order_id] = _Order(side, price, size, existing.priority if keeps else priority)
        else:
            return "unknown_action"
        self._finish_snapshot(flags)
        return None

    def _finish_snapshot(self, flags: int) -> None:
        if self.in_snapshot and flags & F_LAST:
            self.in_snapshot, self.ready = False, True

    def state(self) -> dict[str, Any]:
        levels: dict[str, dict[int, int]] = {"B": {}, "A": {}}
        for order in self.orders.values():
            levels[order.side][order.price] = levels[order.side].get(order.price, 0) + order.size
        bids = sorted(levels["B"].items(), reverse=True)[:COMPARED_LEVELS]
        asks = sorted(levels["A"].items())[:COMPARED_LEVELS]
        return {"bids": bids, "asks": asks, "resting_order_count": len(self.orders)}


def production_state(book: MBOBook) -> dict[str, Any]:
    return {"bids": book.top("B", COMPARED_LEVELS), "asks": book.top("A", COMPARED_LEVELS),
            "resting_order_count": len(book.orders)}


def states_match(book: MBOBook, reference: ReferenceBook) -> bool:
    return production_state(book) == reference.state()


def reference_is_crossed(reference: ReferenceBook) -> bool:
    state = reference.state()
    return bool(state["bids"] and state["asks"] and state["bids"][0][0] >= state["asks"][0][0])
