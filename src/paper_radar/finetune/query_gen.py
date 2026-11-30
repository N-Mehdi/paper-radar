"""Synthetic search queries for fine-tuning pairs, written by an instruction LLM from abstracts.

Each paper gets one of two formats, half and half, from a hash of its arXiv id:

- question: one natural-language question, 5 to 30 words, ending with "?";
- keywords: 2 to 8 words as typed in a search bar, no "?" and no full sentence.

The shape checks below run before the retrieval filter (the base model must find the paper
in its top 20), which applies to both formats.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from paper_radar.eval.scidocs_leaks import title_key
from paper_radar.finetune.sentences import word_count
from paper_radar.text.normalize import clean_spaces, normalize_text

FORMATS = ("question", "keywords")
# Candidate generators, Apache 2.0, pinned to Hub commits; the benchmark kernel picks one.
GENERATORS = {
    "granite": ("ibm-granite/granite-4.1-3b", "c0650403e44e78ec0262dab1c90914c65b196c4e"),
    "smollm3": ("HuggingFaceTB/SmolLM3-3B", "a07cc9a04f16550a088caea529712d1d335b0ac1"),
}
# Chat template arguments: SmolLM3 answers without its reasoning trace.
TEMPLATE_KWARGS = {"granite": {}, "smollm3": {"enable_thinking": False}}
# The SmolLM3 template writes the current date into the system prompt. A fixed date (the day
# of the phase 4 export) keeps prompts, and so greedy generations, reproducible.
TEMPLATE_DATE = "29 November 2026"
TEMPLATE_PATCHES = {"smollm3": ('strftime_now("%d %B %Y")', f'"{TEMPLATE_DATE}"')}
ABSTRACT_MAX_TOKENS = 384
TOP_N = 20
SYSTEM = "You write queries for a search engine over scientific papers."
# Invented examples of the keyword form, from fields unrelated to one another. Generated
# queries that reuse one are counted (copies_example).
KEYWORD_EXAMPLES = (
    "sparse attention long documents",
    "dark matter dwarf galaxy rotation curves",
    "graph coloring approximation lower bounds",
)


def _quoted(items: tuple[str, ...]) -> str:
    parts = []
    for item in items:
        parts.append(f'"{item}"')
    return ", ".join(parts)


_EXAMPLES_TEXT = _quoted(KEYWORD_EXAMPLES)
PROMPTS = {
    "question": (
        "Here is the abstract of a research paper.\n\n"
        "Abstract: {abstract}\n\n"
        "Write one question, at most 25 words, that a researcher looking for papers could type "
        "into the search engine and that this paper answers. Ask about the problem, the method "
        "or the finding in your own words; do not copy long phrases from the abstract. Do not "
        'mention the title, the authors, "this paper" or "the abstract". Reply with the '
        "question only."
    ),
    "keywords": (
        "Here is the abstract of a research paper.\n\n"
        "Abstract: {abstract}\n\n"
        "Write one search query of 2 to 8 words in total, as typed in a search bar: a few key "
        "terms in a row, not a list, no commas, no question mark. Examples of the form, from "
        "other fields: " + _EXAMPLES_TEXT + ". Use your own words and do not copy long phrases "
        'from the abstract. Do not mention the title, the authors, "this paper" or "the '
        'abstract". Reply with the query only.'
    ),
}
MAX_NEW_TOKENS = {"question": 48, "keywords": 24}
WORDS = {"question": (5, 30), "keywords": (2, 8)}
# A run of this many words shared with the abstract counts as a copied long phrase. Shorter
# runs are mostly technical terms (measured on the first benchmark: 6 rejected 29 to 37% of
# the questions).
COPY_RUN = 8
TITLE_RATIO = 0.9
FORBIDDEN = ("this paper", "this study", "this work", "the abstract", "the authors")
_PREFIX = re.compile(r"^(question|keywords?|query|search)\s*:\s*", re.IGNORECASE)
# Straight, typographic double and typographic single quotes.
_QUOTES = "\"'`\u201c\u201d\u2018\u2019"


def format_of(arxiv_id: str) -> str:
    """question or keywords, from the parity of the first byte of sha256(arxiv_id)."""
    return FORMATS[hashlib.sha256(arxiv_id.encode("utf-8")).digest()[0] % 2]


def fixed_template(name: str, template: str) -> str:
    """The chat template with its date call replaced by TEMPLATE_DATE. Fails if the call is
    not found exactly once, or if a template without a patch reads the clock."""
    patch = TEMPLATE_PATCHES.get(name)
    if patch is None:
        if "strftime_now" in template:
            raise ValueError(f"{name}: the chat template reads the date and has no patch")
        return template
    old, new = patch
    if template.count(old) != 1:
        raise ValueError(f"{name}: expected the date call once in the chat template")
    return template.replace(old, new)


def prepare_tokenizer(name: str, tokenizer: Any) -> Any:
    """Fix the chat template of a generator tokenizer, in place, and return it."""
    tokenizer.chat_template = fixed_template(name, tokenizer.chat_template)
    return tokenizer


def render_prompt(name: str, tokenizer: Any, abstract: str, kind: str) -> str:
    """Chat-formatted prompt, the abstract normalized and cut at ABSTRACT_MAX_TOKENS."""
    ids = tokenizer(normalize_text(abstract), add_special_tokens=False)["input_ids"]
    cut = tokenizer.decode(ids[:ABSTRACT_MAX_TOKENS])
    return tokenizer.apply_chat_template(
        messages(cut, kind), tokenize=False, add_generation_prompt=True, **TEMPLATE_KWARGS[name]
    )


def messages(abstract: str, kind: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPTS[kind].format(abstract=abstract)},
    ]


def clean_output(text: str) -> str:
    """First non-empty line, without a label such as "Question:" and surrounding quotes."""
    line = ""
    for candidate in text.strip().splitlines():
        if candidate.strip():
            line = candidate.strip()
            break
    line = _PREFIX.sub("", line).strip().strip(_QUOTES).strip()
    return clean_spaces(line)


def copies_example(query: str) -> bool:
    """True when the query contains one of the invented keyword examples."""
    key = title_key(query)
    for example in KEYWORD_EXAMPLES:
        if title_key(example) in key:
            return True
    return False


def shares_run(query: str, abstract: str, run: int = COPY_RUN) -> bool:
    """True when the query and the abstract share run consecutive words (title keys)."""
    query_words = title_key(query).split()
    abstract_words = title_key(abstract).split()
    if len(query_words) < run:
        return False
    grams = set()
    for start in range(len(abstract_words) - run + 1):
        grams.add(tuple(abstract_words[start : start + run]))
    for start in range(len(query_words) - run + 1):
        if tuple(query_words[start : start + run]) in grams:
            return True
    return False


def shape_problems(query: str, kind: str, title: str, abstract: str) -> list[str]:
    """Reasons to drop a generated query before the retrieval filter. Empty when kept."""
    import difflib

    found = []
    if not query:
        return ["empty"]
    low, high = WORDS[kind]
    count = word_count(query)
    if not low <= count <= high:
        found.append("length")
    if kind == "question" and not query.endswith("?"):
        found.append("no question mark")
    if kind == "keywords" and ("?" in query or query.endswith((".", "!"))):
        found.append("sentence punctuation")
    lowered = query.lower()
    for phrase in FORBIDDEN:
        if phrase in lowered:
            found.append("forbidden phrase")
            break
    query_key = title_key(query)
    title_text = title_key(normalize_text(title))
    if title_text and (
        title_text in query_key
        or difflib.SequenceMatcher(None, query_key, title_text, autojunk=False).ratio()
        >= TITLE_RATIO
    ):
        found.append("title copied")
    if shares_run(query, normalize_text(abstract)):
        found.append("long phrase copied")
    return found
