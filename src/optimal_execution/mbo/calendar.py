"""Calendar rules that make trading-day selection depend only on the exchange calendar and never on outcomes."""

from __future__ import annotations

from datetime import date, timedelta

CME_CLOSED_OR_SHORTENED = {
    date(2025, 4, 18): "good_friday_holiday",
    date(2025, 5, 26): "memorial_day_early_close",
    date(2025, 6, 19): "juneteenth_early_close",
}
ROLL_WINDOW_DAYS = 2


def third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(4 - first.weekday()) % 7 + 14)


def exclusion_reason(day: date) -> str | None:
    if day.weekday() >= 5:
        return "weekend"
    if day in CME_CLOSED_OR_SHORTENED:
        return CME_CLOSED_OR_SHORTENED[day]
    if day.month in {3, 6, 9, 12} and abs((day - third_friday(day.year, day.month)).days) <= ROLL_WINDOW_DAYS:
        return "quarterly_roll_window"
    return None


def eligible_days(start: date, end: date) -> list[date]:
    days, day = [], start
    while day <= end:
        if exclusion_reason(day) is None:
            days.append(day)
        day += timedelta(days=1)
    return days
