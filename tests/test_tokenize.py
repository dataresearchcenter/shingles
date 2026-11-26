import re
import sys
from functools import cache

import regex
from hypothesis import given, settings
from hypothesis import strategies as st
from reference import juditha_v1

from shingles.normalize import icu_normalize
from shingles.tokenize import FOLD_V1, tokenize, tokenize_forms

CHARS = [chr(cp) for cp in range(sys.maxunicode + 1) if not 0xD800 <= cp <= 0xDFFF]
MARK = regex.compile(r"\p{M}")
RE_WORD = re.compile(r"\w")
REGEX_WORD = regex.compile(r"[\p{L}\p{N}_]")


def _tuples(tokens):
    return [(t.form, t.original, t.start, t.end) for t in tokens]


def _expands(c):
    """A word character that normalizes to text with whitespace."""
    if not REGEX_WORD.match(c):
        return False
    form = icu_normalize(c)
    return form != "".join(form.split())


def _skewed(c):
    # `re` follows the interpreter's Unicode version, `regex` its own
    return (RE_WORD.match(c) is None) != (REGEX_WORD.match(c) is None)


@cache
def _changed(c):
    """Characters FOLD_V1 deliberately handles unlike juditha 4.8.1."""
    return bool(MARK.match(c)) or _skewed(c) or _expands(c)


def test_tokenize_basic():
    tokens = tokenize("Jane Doe")
    assert _tuples(tokens) == [("jane", "Jane", 0, 4), ("doe", "Doe", 5, 8)]


def test_tokenize_punctuation():
    forms = [t.form for t in tokenize("Mr. Smith, Jr.")]
    assert forms == ["mr", "smith", "jr"]


def test_tokenize_unicode():
    text = "Müller Straße Владимир"
    tokens = tokenize(text)
    assert [t.form for t in tokens] == ["muller", "strasse", "vladimir"]
    assert [text[t.start : t.end] for t in tokens] == ["Müller", "Straße", "Владимир"]


def test_tokenize_strip_and_drop():
    # hyphens and apostrophes stay inside, are stripped at the ends, and a
    # token that is nothing else is dropped
    assert [t.form for t in tokenize("Jean-Pierre O'Brien -- 'x'")] == [
        "jean-pierre",
        "o'brien",
        "x",
    ]


def test_tokenize_combining_marks():
    for text in ("हिन्दी भाषा", "মুহাম্মদ ইউনূস", "مُحَمَّد بن سلمان"):
        assert [t.original for t in tokenize(text)] == text.split()
    assert tokenize_forms("हिन्दी") != tokenize_forms("हन्द")
    # decomposed accents stay inside the token's span
    assert _tuples(tokenize("Café Noir")) == [
        ("cafe", "Café", 0, 5),
        ("noir", "Noir", 6, 10),
    ]
    # a mark without a base character is not a token
    assert _tuples(tokenize("́abc")) == [("abc", "abc", 1, 4)]


def test_tokenize_no_whitespace_in_forms():
    (token,) = tokenize("محمد ﷺ")[1:]
    assert (token.original, token.start, token.end) == ("ﷺ", 5, 6)
    assert token.form == "".join(icu_normalize("ﷺ").split())
    assert tokenize("ﹰ") == []  # isolated fathatan normalizes to a space


def test_tokenize_forms():
    assert tokenize_forms("Jane Doe") == ("jane", "doe")
    assert tokenize_forms("Jane Doe", FOLD_V1) == ("jane", "doe")
    assert tokenize_forms("") == ()


@given(st.text())
@settings(max_examples=2000)
def test_parity_random(text):
    text = "".join(c for c in text if not _changed(c))
    assert _tuples(tokenize(text)) == _tuples(juditha_v1.tokenize(text))


def test_parity_lone_surrogates():
    for text in ("a\ud800b", "\udfff", "x \ud83d y"):
        assert _tuples(tokenize(text)) == _tuples(juditha_v1.tokenize(text))


def test_parity_codepoint_sweep():
    """Every unchanged codepoint, alone and inside / at the edge of a word."""
    same = [c for c in CHARS if not _changed(c)]
    for i in range(0, len(same), 4096):
        text = " ".join(f"a{c}b -{c}' {c}" for c in same[i : i + 4096])
        assert _tuples(tokenize(text)) == _tuples(juditha_v1.tokenize(text))


def test_changed_codepoint_sweep():
    """Marks join the word they follow; no form contains whitespace."""
    for c in CHARS:
        if not _changed(c) or _skewed(c):
            continue
        tokens = tokenize(f"a{c}b")
        assert [(t.original, t.start, t.end) for t in tokens] == [(f"a{c}b", 0, 3)]
        assert not any(ch.isspace() for ch in tokens[0].form)
        if MARK.match(c):
            assert [(t.start, t.end) for t in tokenize(f"{c}b")] == [(1, 2)]
