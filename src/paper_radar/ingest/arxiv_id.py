"""Submission month encoded in arXiv identifiers.

Old format: archive[.subject]/YYMMNNN, for example math/9201001 or math.AG/9901001.
New format: YYMM.NNNN or YYMM.NNNNN, for example 0704.0001 or 2311.12345.
Two-digit years from 91 belong to the 1900s, the others to the 2000s.
"""

from __future__ import annotations

import re

OLD_FORMAT = r"^[a-z][a-z-]*(\.[A-Z]{2})?/(\d{2})(\d{2})\d{3}$"
NEW_FORMAT = r"^(\d{2})(\d{2})\.\d{4,5}$"
FIRST_1900S_YEAR = 91

_OLD = re.compile(OLD_FORMAT)
_NEW = re.compile(NEW_FORMAT)


def full_year(two_digits: int) -> int:
    if two_digits >= FIRST_1900S_YEAR:
        return 1900 + two_digits
    return 2000 + two_digits


def id_year_month(arxiv_id: str) -> tuple[int, int] | None:
    """(year, month) from an identifier without version suffix, None if not recognized."""
    match = _NEW.match(arxiv_id)
    if match is not None:
        yy, mm = match.group(1), match.group(2)
    else:
        match = _OLD.match(arxiv_id)
        if match is None:
            return None
        yy, mm = match.group(2), match.group(3)
    month = int(mm)
    if month < 1 or month > 12:
        return None
    return full_year(int(yy)), month
