"""LaTeX markup in arXiv titles and abstracts.

normalize_latex keeps the content and drops the markup: math delimiters, font and
spacing commands, citations, grouping braces, and the backslash of named symbols
(\\alpha becomes alpha). TeX accents become Unicode letters.
"""

from __future__ import annotations

import re
import unicodedata

# Private-use characters protect escaped symbols while the markup is removed.
_ESCAPES = {
    "\\$": "\ue000",
    "\\{": "\ue001",
    "\\}": "\ue002",
    "\\%": "%",
    "\\&": "&",
    "\\#": "#",
    "\\_": "_",
}
_RESTORE = {"\ue000": "$", "\ue001": "{", "\ue002": "}"}
# Same length as an escaped dollar, so math offsets stay valid.
_HIDDEN_DOLLAR = "\ue003\ue003"

_COMBINING = {
    "'": "\u0301",
    "`": "\u0300",
    "^": "\u0302",
    '"': "\u0308",
    "~": "\u0303",
    "=": "\u0304",
    ".": "\u0307",
    "u": "\u0306",
    "v": "\u030c",
    "H": "\u030b",
    "c": "\u0327",
    "k": "\u0328",
    "r": "\u030a",
}
_SYMBOL_ACCENT = re.compile(r"\\(['`^\"~=.])\s*(?:\{\s*(\\[ij]|[A-Za-z])\s*\}|(\\[ij]|[A-Za-z]))")
# Letter accents need braces, so \vec or \underline never match.
_LETTER_ACCENT = re.compile(r"\\([uvHckr])\s*\{\s*(\\[ij]|[A-Za-z])\s*\}")

_SPECIAL_LETTERS = {
    "ss": "ß",
    "o": "ø",
    "O": "Ø",
    "ae": "æ",
    "AE": "Æ",
    "oe": "œ",
    "OE": "Œ",
    "aa": "å",
    "AA": "Å",
    "l": "ł",
    "L": "Ł",
}
# TeX drops the space after a control word: \ss e is one word.
_SPECIAL_LETTER = re.compile(r"\\(ss|o|O|ae|AE|oe|OE|aa|AA|l|L)(?![A-Za-z]) ?")

MATH_SPAN = re.compile(r"\$\$.+?\$\$|\$[^$]+\$|\\\(.+?\\\)|\\\[.+?\\\]", re.DOTALL)
_MATH_DELIMITER = re.compile(r"\$|\\\(|\\\)|\\\[|\\\]")

_DROP_WITH_ARGUMENT = re.compile(
    r"\\(?:cite[a-zA-Z]*|ref|eqref|label)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}"
)
_HREF = re.compile(r"\\href\s*\{[^{}]*\}\s*\{([^{}]*)\}")
_URL = re.compile(r"\\url\s*\{([^{}]*)\}")

_FONT_COMMANDS = (
    "mathrm",
    "mathbf",
    "mathit",
    "mathsf",
    "mathtt",
    "mathcal",
    "mathbb",
    "mathfrak",
    "mathscr",
    "mathnormal",
    "boldsymbol",
    "bm",
    "operatorname*",
    "operatorname",
    "textrm",
    "textbf",
    "textit",
    "textsc",
    "textsf",
    "texttt",
    "textup",
    "textnormal",
    "text",
    "emph",
    "mbox",
    "hbox",
    "underline",
)
_FONT_COMMAND = re.compile(
    r"\\(?:" + "|".join(_FONT_COMMANDS).replace("*", r"\*") + r")(?![A-Za-z])"
)
_FONT_SWITCH = re.compile(
    r"\\(?:rm|bf|it|em|sl|sc|tt|sf|cal|bb|frak|boldmath|unboldmath)(?![A-Za-z])"
)

_SPACING = re.compile(
    r"\\[,;:! ]|\\(?:quad|qquad|left|right|[Bb]igg?[lr]?|displaystyle|textstyle|scriptstyle"
    r"|limits|nolimits|noindent|newline)(?![A-Za-z])"
)
_LINE_BREAK = re.compile(r"\\\\")

_SYMBOLS = {
    "leq": "<=",
    "le": "<=",
    "geq": ">=",
    "ge": ">=",
    "neq": "!=",
    "ne": "!=",
    "ll": "<<",
    "gg": ">>",
    "sim": "~",
    "simeq": "~",
    "approx": "~",
    "times": "x",
    "cdot": "*",
    "pm": "+-",
    "to": "->",
    "rightarrow": "->",
    "infty": "infinity",
    "colon": ":",
}
_NAMED_COMMAND = re.compile(r"\\([A-Za-z]+)")
_NORM_BARS = re.compile(r"\\\|")
_STRAY_BACKSLASH = re.compile(r"\\")
_ADJACENT_GROUPS = re.compile(r"\}\s*\{")
_BRACES = re.compile(r"[{}]")
_SPACES = re.compile(r"\s+")


def _protect_escapes(text: str) -> str:
    for escaped, replacement in _ESCAPES.items():
        text = text.replace(escaped, replacement)
    return text


def _restore_escapes(text: str) -> str:
    for placeholder, symbol in _RESTORE.items():
        text = text.replace(placeholder, symbol)
    return text


def _accented(command: str, letter: str) -> str:
    if letter in ("\\i", "\\j"):
        letter = letter[1]
    return unicodedata.normalize("NFC", letter + _COMBINING[command])


def _symbol_accent(match: re.Match[str]) -> str:
    letter = match.group(2) if match.group(2) is not None else match.group(3)
    return _accented(match.group(1), letter)


def _letter_accent(match: re.Match[str]) -> str:
    return _accented(match.group(1), match.group(2))


def _named_command(match: re.Match[str]) -> str:
    name = match.group(1)
    return " " + _SYMBOLS.get(name, name) + " "


def convert_accents(text: str) -> str:
    """TeX accents and special letters to Unicode, for example \\'e to e with acute."""
    text = _SYMBOL_ACCENT.sub(_symbol_accent, text)
    text = _LETTER_ACCENT.sub(_letter_accent, text)
    return _SPECIAL_LETTER.sub(lambda match: _SPECIAL_LETTERS[match.group(1)], text)


def _hide_dollars(text: str) -> str:
    return text.replace("\\$", _HIDDEN_DOLLAR)


def math_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of inline and display math, delimiters included."""
    spans = []
    for match in MATH_SPAN.finditer(_hide_dollars(text)):
        spans.append(match.span())
    return spans


def has_math(text: str) -> bool:
    return MATH_SPAN.search(_hide_dollars(text)) is not None


def strip_math(text: str) -> str:
    """Text with every math span removed. Used to measure the weight of math."""
    stripped = MATH_SPAN.sub(" ", _hide_dollars(text))
    stripped = stripped.replace(_HIDDEN_DOLLAR, "\\$")
    return _SPACES.sub(" ", stripped).strip()


def has_latex(text: str) -> bool:
    return "\\" in text or has_math(text)


def normalize_latex(text: str) -> str:
    text = _protect_escapes(text)
    text = _LINE_BREAK.sub(" ", text)
    text = convert_accents(text)
    text = _DROP_WITH_ARGUMENT.sub(" ", text)
    text = _HREF.sub(r"\1", text)
    text = _URL.sub(r"\1", text)
    text = _MATH_DELIMITER.sub("", text)
    text = _FONT_COMMAND.sub("", text)
    text = _FONT_SWITCH.sub(" ", text)
    text = _SPACING.sub(" ", text)
    text = _NAMED_COMMAND.sub(_named_command, text)
    text = _NORM_BARS.sub("||", text)
    text = _STRAY_BACKSLASH.sub(" ", text)
    text = _ADJACENT_GROUPS.sub(" ", text)
    text = _BRACES.sub("", text)
    text = _restore_escapes(text)
    text = unicodedata.normalize("NFC", text)
    return _SPACES.sub(" ", text).strip()
