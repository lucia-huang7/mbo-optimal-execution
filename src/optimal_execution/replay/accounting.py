"""Side-consistent implementation shortfall, deadline fallback and markout accounting in basis points."""

from __future__ import annotations

from typing import Sequence


def side_sign(side: str) -> int:
    return 1 if side == "buy" else -1


def cost_bps(side: str, price: float, reference: float) -> float:
    return side_sign(side) * (price - reference) / reference * 10_000


def markout_bps(side: str, fill_price: float, future_mid: float) -> float:
    return side_sign(side) * (future_mid - fill_price) / fill_price * 10_000


def execution_costs(side: str, quantity: int, arrival_mid: float, fills: Sequence[tuple[int, int, int]],
                    fallback_price: float, fee_bps: float = 0.0) -> dict[str, float]:
    filled = sum(size for _, _, size in fills)
    fallback = quantity - filled
    average_price = (sum(price * size for _, price, size in fills) + fallback_price * fallback) / quantity
    shortfall = cost_bps(side, average_price, arrival_mid)
    passive_component = sum(cost_bps(side, price, arrival_mid) * size for _, price, size in fills) / quantity
    fallback_component = cost_bps(side, fallback_price, arrival_mid) * fallback / quantity
    return {
        "filled_quantity": filled,
        "completion_rate": filled / quantity,
        "deadline_fallback_quantity": fallback,
        "average_fill_price": average_price,
        "implementation_shortfall_bps": shortfall,
        "fallback_cost_bps": fallback_component,
        "fee_bps": fee_bps,
        "total_execution_cost_bps": shortfall + fee_bps,
        "accounting_error_bps": passive_component + fallback_component - shortfall,
    }
