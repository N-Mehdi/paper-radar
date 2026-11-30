"""Sentence splitting for normalized abstracts.

A sentence ends at ., ! or ? followed by spaces and a capital letter, a digit or an opening
bracket, unless the word before the period is a common abbreviation (e.g., et al., Fig.) or
a single capital letter (an initial). Decimal numbers never split, since no space follows.
"""

from __future__ import annotations

import re

ABBREVIATIONS = frozenset(
    (
        "al",
        "approx",
        "cf",
        "e.g",
        "eg",
        "eq",
        "eqs",
        "etc",
        "fig",
        "figs",
        "i.e",
        "ie",
        "no",
        "nos",
        "ref",
        "refs",
        "resp",
        "sec",
        "secs",
        "tab",
        "vol",
        "vs",
        "viz",
        "dr",
        "prof",
        "mr",
        "ms",
        "st",
    )
)
_BOUNDARY = re.compile(r"[.!?]+[\"')\]]*\s+(?=[A-Z0-9(\[])")
_LAST_WORD = re.compile(r"([A-Za-z][A-Za-z.]*)\.$")
_WORDS = re.compile(r"\S+")


def is_abbreviation(before: str) -> bool:
    """True when the text before a period ends with an abbreviation or an initial."""
    match = _LAST_WORD.search(before + ".")
    if match is None:
        return False
    word = match.group(1).rstrip(".")
    if len(word) == 1 and word.isupper():
        return True
    return word.lower() in ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    sentences = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        end = match.start()
        if text[end] == "." and is_abbreviation(text[start:end]):
            continue
        sentence = text[start : match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def word_count(text: str) -> int:
    return len(_WORDS.findall(text))
