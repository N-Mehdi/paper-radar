"""Author keys from the arXiv authors field, for the related-paper validation set.

The field lists names separated by commas and "and", with affiliations in parentheses. A key
is the last name and the first initial, without accents, in lower case ("korner j").
Collaborations, "et al." and one-word names give no key.
"""

from __future__ import annotations

import re
import unicodedata

from paper_radar.text.normalize import normalize_text

_SEPARATORS = re.compile(r",|;|\band\b|&")
_SUFFIXES = frozenset(("jr", "sr", "ii", "iii", "iv"))
_SKIP = ("collaboration", "et al", "team", "group", "consortium")
_NON_LETTER = re.compile(r"[^a-z\s'-]")


def without_parentheses(text: str) -> str:
    """Drop every parenthesized part, nested ones included."""
    kept = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            kept.append(char)
    return "".join(kept)


def ascii_lower(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    letters = []
    for char in decomposed:
        if not unicodedata.combining(char):
            letters.append(char)
    return "".join(letters).lower()


def name_key(name: str) -> str | None:
    cleaned = _NON_LETTER.sub(" ", ascii_lower(name.replace(".", ". ")))
    tokens = []
    for token in cleaned.split():
        if token not in _SUFFIXES:
            tokens.append(token)
    if len(tokens) < 2:
        return None
    return tokens[-1] + " " + tokens[0][0]


def author_keys(authors: str | None) -> list[str]:
    """Distinct keys in order of appearance."""
    if not authors:
        return []
    text = without_parentheses(normalize_text(authors))
    keys = []
    for part in _SEPARATORS.split(text):
        name = part.strip()
        lowered = name.lower()
        if not name or any(word in lowered for word in _SKIP):
            continue
        key = name_key(name)
        if key is not None and key not in keys:
            keys.append(key)
    return keys
