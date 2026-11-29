"""Text given to the encoder and to BM25, for documents and queries alike."""

from __future__ import annotations

import re

from paper_radar.text.latex import normalize_latex

_SPACES = re.compile(r"\s+")


def clean_spaces(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    return normalize_latex(clean_spaces(text))


def document_text(title: str | None, abstract: str | None) -> str:
    """Title then abstract, separated by a space, as MTEB joins BEIR title and text."""
    return clean_spaces(normalize_text(title) + " " + normalize_text(abstract))
