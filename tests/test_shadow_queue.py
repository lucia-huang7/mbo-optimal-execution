"""Conservative FIFO shadow-order tests for queue depletion, fill attribution, priority loss and resets."""

from optimal_execution.mbo.book import F_LAST
from optimal_execution.replay.queue import QueueTracker
from optimal_execution.replay.shadow import ShadowOrder


def record(action, order_id, quantity, price=100, side="B"):
    return {"action": action, "order_id": order_id, "quantity": quantity, "price_ticks": price,
            "side": side, "flags": F_LAST}


def tracker_with_ready_book():
    tracker = QueueTracker()
    tracker.apply(record("R", 0, 0, 0, "N"), 0, 0)
    return tracker


def test_shadow_joins_behind_all_displayed_orders():
    tracker = tracker_with_ready_book()
    tracker.apply(record("A", 1, 3), 1, 1)
    tracker.apply(record("A", 2, 4), 2, 2)
    shadow = tracker.place("buy", 100, 1)
    tracker.apply(record("A", 3, 9), 3, 3)
    assert shadow.ahead == {1: 3, 2: 4} and shadow.queue_ahead == 7


def test_cancel_ahead_advances_queue_without_fill():
    tracker = tracker_with_ready_book()
    tracker.apply(record("A", 1, 2), 1, 1)
    shadow = tracker.place("buy", 100, 1)
    tracker.apply(record("C", 1, 1), 2, 2)
    assert shadow.queue_ahead == 1 and shadow.cancel_ahead_quantity == 1 and shadow.filled == 0


def test_fill_then_cancel_pair_is_not_double_counted():
    tracker = tracker_with_ready_book()
    tracker.apply(record("A", 1, 2), 1, 1)
    shadow = tracker.place("buy", 100, 1)
    tracker.apply(record("F", 1, 2), 2, 2)
    tracker.apply(record("C", 1, 2), 3, 2)
    assert shadow.traded_ahead_quantity == 2 and shadow.cancel_ahead_quantity == 0 and shadow.filled == 0


def test_shadow_fills_only_when_an_order_behind_it_trades():
    tracker = tracker_with_ready_book()
    tracker.apply(record("A", 1, 1), 1, 1)
    shadow = tracker.place("buy", 100, 1)
    tracker.apply(record("A", 2, 5), 2, 2)
    tracker.apply(record("F", 1, 1), 3, 3)
    assert shadow.filled == 0 and shadow.queue_ahead == 0
    tracker.apply(record("F", 2, 1), 4, 4)
    assert shadow.filled == 1 and shadow.fills == [(4, 100, 1)] and not shadow.active


def test_modify_that_loses_priority_leaves_the_queue_ahead():
    tracker = tracker_with_ready_book()
    tracker.apply(record("A", 1, 2), 1, 1)
    tracker.apply(record("A", 2, 2), 2, 2)
    shadow = tracker.place("buy", 100, 1)
    tracker.apply(record("M", 1, 3), 3, 3)
    tracker.apply(record("M", 2, 1), 4, 4)
    assert shadow.ahead == {2: 1} and shadow.cancel_ahead_quantity == 3


def test_reset_cancels_every_shadow_order():
    tracker = tracker_with_ready_book()
    tracker.apply(record("A", 1, 2), 1, 1)
    shadow = tracker.place("buy", 100, 1)
    tracker.apply(record("R", 0, 0, 0, "N"), 2, 2)
    assert not shadow.active


def test_shadow_state_is_deterministic():
    first, second = ShadowOrder("buy", 100, 2, ahead={1: 1}), ShadowOrder("buy", 100, 2, ahead={1: 1})
    for shadow in (first, second):
        shadow.on_fill(1, 100, 2, 5)
        shadow.on_fill(9, 100, 1, 6)
    assert first == second and first.filled == 2 and first.fills == [(5, 100, 1), (6, 100, 1)]
