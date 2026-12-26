"""arXiv identifiers cited in square brackets."""

from __future__ import annotations

import re

# Some models write lenticular brackets, narrow spaces and non-breaking hyphens.
PLAIN = str.maketrans({0x3010: "[", 0x3011: "]", 0x202F: " ", 0x00A0: " ", 0x2011: "-"})
BRACKETS = re.compile(r"\s*\[([^\[\]]+)\]")
IDENTIFIER = re.compile(
    r"^(?:arxiv:\s*)?(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?$", re.IGNORECASE
)


def identifiers(content: str) -> list[str] | None:
    """Identifiers of one bracket, None when it holds anything else."""
    found = []
    for part in re.split(r"[,;]", content):
        match = IDENTIFIER.match(part.strip())
        if match is None:
            return None
        found.append(match.group(1))
    return found


def check(text: str, allowed: list[str]) -> tuple[str, list[str], list[str]]:
    """(text without the unknown citations, valid ids in order of citation, unknown ids)."""
    names = {}
    for arxiv_id in allowed:
        names[arxiv_id.lower()] = arxiv_id
    valid: list[str] = []
    unknown: list[str] = []

    def replace(match: re.Match[str]) -> str:
        found = identifiers(match.group(1))
        if found is None:
            return match.group(0)
        kept = []
        for arxiv_id in found:
            known = names.get(arxiv_id.lower())
            if known is None:
                if arxiv_id not in unknown:
                    unknown.append(arxiv_id)
                continue
            if known not in kept:
                kept.append(known)
            if known not in valid:
                valid.append(known)
        return f" [{', '.join(kept)}]" if kept else ""

    return BRACKETS.sub(replace, text.translate(PLAIN)).strip(), valid, unknown
