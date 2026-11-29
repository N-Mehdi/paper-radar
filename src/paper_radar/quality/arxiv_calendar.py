"""arXiv announcement calendar.

Source: https://info.arxiv.org/help/availability.html (read 2026-11-28).
Announcements happen Sunday to Thursday at 20:00 ET, so their OAI datestamp is the
next day in UTC: Monday to Friday. Holidays are announcement days (ET) with no mailing.
Update the list each year.
"""

from __future__ import annotations

from datetime import date, timedelta

ARXIV_HOLIDAYS = frozenset(
    (
        date(2026, 1, 1),
        date(2026, 1, 19),
        date(2026, 6, 19),
        date(2026, 7, 3),
        date(2026, 9, 7),
        date(2026, 10, 12),
        date(2026, 11, 11),
        date(2026, 11, 26),
        date(2026, 12, 25),
        date(2027, 1, 1),
        date(2027, 1, 18),
        date(2027, 2, 15),
        date(2027, 5, 31),
        date(2027, 6, 18),
        date(2027, 7, 5),
        date(2027, 9, 6),
        date(2027, 10, 11),
        date(2027, 11, 11),
        date(2027, 11, 25),
        date(2027, 12, 24),
        date(2027, 12, 31),
    )
)

LAST_LISTED_YEAR = 2027

# Monday is 0. ET announcement days: Sunday to Thursday.
ANNOUNCEMENT_WEEKDAYS_ET = (6, 0, 1, 2, 3)


def is_announcement_datestamp(day: date) -> bool:
    """True when new papers are expected with this UTC datestamp."""
    announced_et = day - timedelta(days=1)
    if announced_et.weekday() not in ANNOUNCEMENT_WEEKDAYS_ET:
        return False
    return announced_et not in ARXIV_HOLIDAYS
