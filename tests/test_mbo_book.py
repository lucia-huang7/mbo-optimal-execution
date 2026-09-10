"""Order-book semantics tests for Databento MBO actions, flags, priority and the independent reference book."""

import numpy as np

from optimal_execution.mbo.book import F_LAST, F_MBP, F_SNAPSHOT, F_TOB, UNDEF_PRICE, MBOBook
from optimal_execution.mbo.reference import ReferenceBook, states_match


def record(action="A", order_id=1, side="B", price=400, quantity=10, flags=F_LAST):
    return {"action": action, "order_id": order_id, "side": side, "price_ticks": price,
            "quantity": quantity, "flags": flags}


def test_partial_and_full_cancel_and_invalid_cancel():
    book = MBOBook()
    assert book.apply(record(), 0) is None
    assert book.apply(record("C", quantity=4), 1) is None
    assert book.orders[1].quantity == 6
    assert book.apply(record("C", quantity=7), 2) == "invalid_cancel_quantity"
    assert book.apply(record("C", quantity=6), 3) is None
    assert not book.orders and not book.prices["B"]
    assert book.apply(record("C"), 4) == "invalid_cancel"


def test_modify_keeps_priority_only_for_same_price_size_reduction():
    book = MBOBook()
    book.apply(record(order_id=1), 0)
    book.apply(record(order_id=2), 1)
    book.apply(record("M", order_id=1, quantity=5), 2)
    assert list(book.levels["B"][400]) == [1, 2]
    book.apply(record("M", order_id=1, quantity=7), 3)
    assert list(book.levels["B"][400]) == [2, 1]
    book.apply(record("M", order_id=2, price=401, quantity=7), 4)
    assert list(book.levels["B"][401]) == [2]


def test_trade_fill_none_do_not_change_displayed_state():
    book = MBOBook()
    book.apply(record(), 0)
    before = book.snapshot()
    for action in "TFN":
        assert book.apply(record(action, quantity=3), 1) is None
    assert book.snapshot() == before


def test_aggregated_flags_and_undefined_prices_fail_closed():
    book = MBOBook()
    assert book.apply(record(flags=F_TOB), 0) == "unsupported_aggregated_semantics"
    assert book.apply(record(flags=F_MBP), 0) == "unsupported_aggregated_semantics"
    assert book.apply(record(price=UNDEF_PRICE), 0) == "invalid_add"
    assert book.apply(record(action="X"), 0) == "unknown_action"


def test_snapshot_becomes_ready_only_after_last_record():
    book = MBOBook()
    book.apply(record("R", 0, "N", 0, 0, F_SNAPSHOT), 0)
    assert not book.ready and book.in_snapshot
    book.apply(record(order_id=1, flags=F_SNAPSHOT), 1)
    assert not book.ready
    book.apply(record(order_id=2, side="A", price=402, flags=F_SNAPSHOT | F_LAST), 2)
    assert book.ready and book.is_tradable()
    state = book.snapshot()
    assert state["spread_ticks"] == 2 and state["bid_depth_1"] == 10 and not state["crossed_locked"]


def test_crossed_book_is_detected():
    book = MBOBook()
    book.apply(record(order_id=1, price=400), 0)
    book.apply(record(order_id=2, side="A", price=401), 1)
    book.apply(record(order_id=3, price=401, quantity=1), 2)
    assert book.snapshot()["crossed_locked"] and not book.is_tradable()


def test_reference_book_agrees_on_random_lifecycle():
    rng = np.random.default_rng(7)
    book, reference = MBOBook(), ReferenceBook()
    for book_ in (book, reference):
        book_.apply(record("R", 0, "N", 0, 0, F_LAST), 0)
    live: dict[int, list] = {}
    for i in range(1, 5000):
        if not live or rng.random() < 0.5:
            side = "B" if rng.random() < 0.5 else "A"
            price = int(400 - rng.integers(0, 5)) if side == "B" else int(401 + rng.integers(0, 5))
            item = record("A", 10_000 + i, side, price, int(rng.integers(1, 9)))
            live[10_000 + i] = [side, price, item["quantity"]]
        elif rng.random() < 0.6:
            order_id = int(rng.choice(list(live)))
            side, price, size = live[order_id]
            take = int(rng.integers(1, size + 1))
            item = record("C", order_id, side, price, take)
            live[order_id][2] -= take
            if live[order_id][2] == 0:
                del live[order_id]
        else:
            order_id = int(rng.choice(list(live)))
            side, price, size = live[order_id]
            new_price = price + int(rng.integers(-1, 2))
            new_size = int(rng.integers(1, 12))
            item = record("M", order_id, side, new_price, new_size)
            live[order_id] = [side, new_price, new_size]
        assert book.apply(item, i) is None
        assert reference.apply(item, i) is None
        if i % 250 == 0:
            assert states_match(book, reference)
