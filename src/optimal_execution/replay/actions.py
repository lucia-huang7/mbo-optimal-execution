"""Execution action definitions and the passive price each action posts at arrival."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

PRICE_RULES = ("market", "join_best", "improve_one_tick")
BENCHMARK_ACTION = "market_now"


@dataclass(frozen=True)
class ActionSpec:
    name: str
    price_rule: str
    patience_ms: int
    reprice_ms: int | None = None

    def __post_init__(self) -> None:
        if self.price_rule not in PRICE_RULES:
            raise ValueError(f"{self.name}: unknown price rule {self.price_rule}")
        if self.reprice_ms is not None and not 0 < self.reprice_ms < self.patience_ms:
            raise ValueError(f"{self.name}: reprice must happen before the deadline")

    @property
    def is_market(self) -> bool:
        return self.price_rule == "market"


def load_actions(config: Mapping[str, Mapping[str, Any]]) -> dict[str, ActionSpec]:
    actions = {name: ActionSpec(name, spec["price_rule"], int(spec["patience_ms"]), spec.get("reprice_ms"))
               for name, spec in config.items()}
    if BENCHMARK_ACTION not in actions or not actions[BENCHMARK_ACTION].is_market:
        raise ValueError(f"{BENCHMARK_ACTION} must be defined as the market benchmark")
    return actions


def passive_price(rule: str, side: str, bid: int, ask: int) -> int | None:
    if rule == "improve_one_tick":
        if ask - bid <= 1:
            return None
        return bid + 1 if side == "buy" else ask - 1
    return bid if side == "buy" else ask
