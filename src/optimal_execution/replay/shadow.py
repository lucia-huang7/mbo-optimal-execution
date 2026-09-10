"""Hypothetical resting order that tracks the displayed quantity ahead of it without touching the historical book."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ShadowOrder:
    side: str
    price_ticks: int
    quantity: int
    ahead: dict[int, int] = field(default_factory=dict)
    filled: int = 0
    fills: list[tuple[int, int, int]] = field(default_factory=list)
    cancel_ahead_quantity: int = 0
    traded_ahead_quantity: int = 0
    active: bool = True
    reprices: int = 0

    @property
    def queue_ahead(self) -> int:
        return sum(self.ahead.values())

    @property
    def remaining(self) -> int:
        return self.quantity - self.filled

    def reduce_ahead(self, order_id: int, quantity: int, traded: bool) -> int:
        taken = min(max(quantity, 0), self.ahead.get(order_id, 0))
        if order_id in self.ahead:
            self.ahead[order_id] -= taken
            if self.ahead[order_id] == 0:
                del self.ahead[order_id]
        if traded:
            self.traded_ahead_quantity += taken
        else:
            self.cancel_ahead_quantity += taken
        return taken

    def on_fill(self, order_id: int, price_ticks: int, quantity: int, ts_ns: int) -> None:
        consumed = self.reduce_ahead(order_id, quantity, traded=True)
        available = quantity - consumed
        if self.queue_ahead == 0 and order_id not in self.ahead and available > 0 and self.remaining > 0:
            taken = min(available, self.remaining)
            self.filled += taken
            self.fills.append((ts_ns, price_ticks, taken))
            if self.remaining == 0:
                self.active = False

    def cancel(self) -> None:
        self.active = False
