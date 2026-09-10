"""Historical control book plus the conservative FIFO rules that move shadow orders forward in the queue."""

from __future__ import annotations

from typing import Any, Mapping

from ..mbo.book import MBOBook, loses_priority
from .shadow import ShadowOrder

BOOK_SIDE = {"buy": "B", "sell": "A"}
OPPOSITE_SIDE = {"buy": "A", "sell": "B"}


class QueueTracker:
    def __init__(self) -> None:
        self.book = MBOBook()
        self.shadows: list[ShadowOrder] = []
        self.unmatched_fills: dict[int, int] = {}

    def place(self, side: str, price_ticks: int, quantity: int) -> ShadowOrder:
        shadow = ShadowOrder(side, price_ticks, quantity, ahead=self.book.queue_at(BOOK_SIDE[side], price_ticks))
        self.shadows.append(shadow)
        return shadow

    def drop_inactive(self) -> None:
        self.shadows = [shadow for shadow in self.shadows if shadow.active]

    def cross_price(self, side: str) -> int | None:
        level = self.book.best(OPPOSITE_SIDE[side])
        return level[0] if level is not None and level[1] >= 1 else None

    def mid(self) -> float | None:
        bid, ask = self.book.best("B"), self.book.best("A")
        return (bid[0] + ask[0]) / 2 if bid and ask else None

    def apply(self, record: Mapping[str, Any], priority: int, ts_ns: int) -> str | None:
        action = str(record["action"])
        order_id = int(record["order_id"])
        quantity = int(record["quantity"])
        price = int(record["price_ticks"])
        if action == "F":
            self._on_fill(order_id, price, quantity, ts_ns)
        elif action in ("C", "M"):
            self._on_reduction(action, order_id, str(record["side"]), price, quantity)
        elif action == "R":
            for shadow in self.shadows:
                shadow.cancel()
        return self.book.apply(record, priority)

    def _on_fill(self, order_id: int, price: int, quantity: int, ts_ns: int) -> None:
        self.unmatched_fills[order_id] = self.unmatched_fills.get(order_id, 0) + quantity
        for shadow in self.shadows:
            if shadow.active and shadow.price_ticks == price:
                shadow.on_fill(order_id, price, quantity, ts_ns)

    def _on_reduction(self, action: str, order_id: int, side: str, price: int, quantity: int) -> None:
        existing = self.book.orders.get(order_id)
        matched = 0
        if action == "C":
            matched = min(quantity, self.unmatched_fills.get(order_id, 0))
            if matched:
                self.unmatched_fills[order_id] -= matched
        for shadow in self.shadows:
            if not shadow.active or order_id not in shadow.ahead:
                continue
            if action == "C":
                shadow.reduce_ahead(order_id, max(0, quantity - matched), traded=False)
            elif existing is not None:
                if loses_priority(existing, side, price, quantity):
                    shadow.reduce_ahead(order_id, existing.quantity, traded=False)
                elif quantity < existing.quantity:
                    shadow.reduce_ahead(order_id, existing.quantity - quantity, traded=False)
