import pytest

from paper_radar.text.latex import (
    convert_accents,
    has_latex,
    has_math,
    math_spans,
    normalize_latex,
    strip_math,
)
from paper_radar.text.normalize import document_text, normalize_text

CASES = [
    ("the critical exponent $\\eta$ is small", "the critical exponent eta is small"),
    ("$^{14}$N nucleus of 2.86 GeV$^2$", "^14N nucleus of 2.86 GeV^2"),
    ("an $\\mathcal{O}(1)$ term", "an O(1) term"),
    ("$\\mathcal{N}=4$ SYM", "N=4 SYM"),
    ("space ${\\bf R}^3.$", "space R^3."),
    ("on $\\mathbb C$", "on C"),
    ("$n\\geq 3$ and $x \\leq y$", "n >= 3 and x <= y"),
    ("$f\\colon M\\to N$", "f : M -> N"),
    ("$2.3\\times10^{46}$ erg", "2.3 x 10^46 erg"),
    ("energy is $\\sim$ -1 eV", "energy is ~ -1 eV"),
    ("\\emph{new} result", "new result"),
    ("{\\it Chandra} data", "Chandra data"),
    ("as shown in \\cite{smith2020} and \\cite[p. 2]{doe}.", "as shown in and ."),
    ("see \\url{https://example.org/x}", "see https://example.org/x"),
    ("see \\href{https://example.org}{our code}", "see our code"),
    ('Schr\\"odinger and Schr\\"{o}dinger', "Schrödinger and Schrödinger"),
    ("Erd\\H{o}s and Ho\\v{s}ek", "Erdős and Hošek"),
    ("Mart\\'{\\i}nez", "Martínez"),
    ("Stra\\ss e and \\o", "Straße and ø"),
    ("costs \\$10 and 50\\% more", "costs $10 and 50% more"),
    ("the set $\\{1, 2\\}$", "the set {1, 2}"),
    ("$\\frac{1}{2}$", "frac 1 2"),
    ("$\\|f\\|_2$", "||f||_2"),
    ("$\\left( x \\right)$ and $a\\,b$", "( x ) and a b"),
    ("line one\\\\line two", "line one line two"),
    ("\\[ E = mc^2 \\] holds", "E = mc^2 holds"),
    ("$$ x $$ and \\( y \\)", "x and y"),
    ("plain text, no markup", "plain text, no markup"),
]


@pytest.mark.parametrize(("raw", "expected"), CASES)
def test_normalize_latex(raw, expected):
    assert normalize_latex(raw) == expected


def test_normalize_is_stable_without_literal_symbols():
    for _, expected in CASES:
        if "$" in expected or "{" in expected:
            continue
        assert normalize_latex(expected) == expected


def test_accents_without_braces_on_letter_commands_are_kept():
    assert convert_accents("\\vec{x} and \\underline{y}") == "\\vec{x} and \\underline{y}"


def test_math_spans_ignore_escaped_dollars():
    text = "costs \\$5, while $x$ and $$y$$"
    spans = math_spans(text)
    assert len(spans) == 2
    first, second = spans
    assert text[first[0] : first[1]] == "$x$"
    assert text[second[0] : second[1]] == "$$y$$"


def test_strip_math():
    assert strip_math("energy $E=mc^2$ and \\$5 only") == "energy and \\$5 only"
    assert strip_math("no math here") == "no math here"


def test_has_latex():
    assert has_math("a $x$ b")
    assert not has_math("costs \\$5")
    assert has_latex("\\emph{a}")
    assert not has_latex("plain")


def test_document_text_joins_title_and_abstract():
    assert document_text(" A $\\beta$ title ", "Abstract\n  with\tspaces.") == (
        "A beta title Abstract with spaces."
    )
    assert document_text("Title", None) == "Title"
    assert normalize_text(None) == ""
