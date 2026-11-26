"""Frozen copy of the juditha 4.8.1 tokenizer (`juditha/normalizer.py`) and
Aho-Corasick extraction (`juditha/extraction.py`), the parity oracle for
`PhraseMatcher` and for `FOLD_V1` on text without the characters it handles
differently on purpose (see `tests/test_tokenize.py`). Copied verbatim except
that `extract` returns tuples instead of juditha `Mention`s. Do not change."""

import re
from dataclasses import dataclass

import ahocorasick_rs
from rigour.text.normalize import Normalize, normalize
from rigour.text.translit import maybe_ascii

_NORMALIZE_FLAGS = Normalize.NFKC | Normalize.CASEFOLD


def icu_normalize(text: str) -> str:
    normalized = normalize(text, _NORMALIZE_FLAGS)
    if normalized is None:
        return ""
    return maybe_ascii(normalized)


_TOKEN_RE = re.compile(r"[\w'-]+", re.UNICODE)


@dataclass(frozen=True)
class NormalizedToken:
    form: str
    original: str
    start: int
    end: int


def tokenize(text: str) -> list[NormalizedToken]:
    tokens = []
    for match in _TOKEN_RE.finditer(text):
        original = match.group()
        form = icu_normalize(original).strip("'-")
        if form:
            tokens.append(
                NormalizedToken(
                    form=form,
                    original=original,
                    start=match.start(),
                    end=match.end(),
                )
            )
    return tokens


TOKEN_SEP = "  "


def build_automaton(patterns: list[str]) -> ahocorasick_rs.AhoCorasick:
    wrapped = (f" {p.replace(' ', TOKEN_SEP)} " for p in patterns)
    return ahocorasick_rs.AhoCorasick(
        wrapped,
        matchkind=ahocorasick_rs.MATCHKIND_LEFTMOST_LONGEST,
        store_patterns=False,
    )


def extract(
    ac: ahocorasick_rs.AhoCorasick, text: str
) -> list[tuple[int, int, int, int, int]]:
    """(pattern, first token, last token, start, end) per mention."""
    tokens = tokenize(text)
    if not tokens:
        return []
    norm_text = " " + TOKEN_SEP.join(t.form for t in tokens) + " "
    char_to_token: list[int] = [-1]
    for i, tok in enumerate(tokens):
        if i > 0:
            char_to_token.extend([-1] * len(TOKEN_SEP))
        for _ in tok.form:
            char_to_token.append(i)
    char_to_token.append(-1)
    matches = ac.find_matches_as_indexes(norm_text)
    seen: set[tuple[int, int]] = set()
    mentions: list[tuple[int, int, int, int, int]] = []
    for pattern_idx, match_start, match_end in matches:
        content_start = match_start + 1
        content_end = match_end - 1
        start_tok = char_to_token[content_start]
        end_tok = char_to_token[content_end - 1]
        if start_tok < 0 or end_tok < 0:
            continue
        orig_start = tokens[start_tok].start
        orig_end = tokens[end_tok].end
        span_key = (orig_start, orig_end)
        if span_key in seen:
            continue
        seen.add(span_key)
        mentions.append((pattern_idx, start_tok, end_tok, orig_start, orig_end))
    return mentions
