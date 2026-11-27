from bisect import bisect_right
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

import ahocorasick_rs

from shingles.tokenize import FOLD_V1, Profile, tokenize_forms
from shingles.types import Token

SEP = "  "
"""Token separator in the matched stream and inside patterns. Two spaces: a
pattern is wrapped as `" berlin "`, its trailing space is the first of the pair
and an adjacent pattern's leading space the second. With one space the first
match would consume the only boundary, and since leftmost-longest matches don't
overlap, an adjacent phrase ("Berlin Hamburg") could never match."""


@dataclass(frozen=True, slots=True)
class Match:
    """A phrase found in a token sequence.

    Attributes:
        pattern: Index of the matched pattern, in build order.
        first: Index of the first matched token.
        last: Index of the last matched token (inclusive).
        start: Offset of the match in the original text.
        end: Offset after the match in the original text.
    """

    pattern: int
    first: int
    last: int
    start: int
    end: int


class PhraseMatcher:
    """Aho-Corasick matcher for phrases of normalized token forms.

    Matches are leftmost-longest, non-overlapping and aligned to whole tokens.
    Patterns and tokens must come from the same tokenizer profile.

    Args:
        patterns: Phrases as token forms joined by single spaces, e.g. the
            output of `" ".join(tokenize_forms(name))`. Consumed once, so a
            generator avoids holding a second copy of large pattern lists.

    Example:
        ```python
        matcher = PhraseMatcher(["european parliament", "european council"])
        text = "The European Parliament and the European Council met."
        for m in matcher.find(tokenize(text)):
            print(m.pattern, text[m.start : m.end])
        ```
    """

    def __init__(self, patterns: Iterable[str]) -> None:
        wrapped = (f" {p.replace(' ', SEP)} " for p in patterns)
        self._ac = ahocorasick_rs.AhoCorasick(
            wrapped,
            matchkind=ahocorasick_rs.MATCHKIND_LEFTMOST_LONGEST,
            store_patterns=False,
        )

    def find(self, tokens: Sequence[Token]) -> Iterator[Match]:
        """Find all pattern occurrences in `tokens`.

        Args:
            tokens: Tokens of one text, in text order.

        Returns:
            Matches in text order.
        """
        if not tokens:
            return
        # the stream is " form1  form2  ... formN ", starts[i] is the position
        # of token i in it
        starts: list[int] = []
        pos = 1
        for token in tokens:
            starts.append(pos)
            pos += len(token.form) + len(SEP)
        stream = " " + SEP.join(t.form for t in tokens) + " "
        for pattern, start, end in self._ac.find_matches_as_indexes(stream):
            # matches include the wrapping spaces of their pattern
            first = _token_at(starts, tokens, start + 1)
            last = _token_at(starts, tokens, end - 2)
            if first < 0 or last < 0:
                continue
            yield Match(pattern, first, last, tokens[first].start, tokens[last].end)


def _token_at(starts: list[int], tokens: Sequence[Token], pos: int) -> int:
    """Index of the token covering stream position `pos`, -1 in a gap."""
    i = bisect_right(starts, pos) - 1
    if i < 0 or pos >= starts[i] + len(tokens[i].form):
        return -1
    return i


def phrase_patterns(phrases: Iterable[str], profile: Profile = FOLD_V1) -> list[str]:
    """[PhraseMatcher][shingles.match.PhraseMatcher] patterns for phrases as
    written, tokenized with `profile`.

    Args:
        phrases: Phrases in any form.
        profile: Tokenizer profile of the texts to match.

    Returns:
        Sorted unique patterns, without phrases that have no tokens.
    """
    return sorted({" ".join(tokenize_forms(p, profile)) for p in phrases} - {""})


def phrase_mask(
    tokens: Sequence[Token], phrases: Iterable[str], profile: Profile = FOLD_V1
) -> list[tuple[int, int]]:
    """Token ranges where any of `phrases` occurs, to leave out of counting,
    translating or vectorizing, e.g. the names a document mentions (ftm-analyze
    `peopleMentioned`) or known entities. Phrases are tokenized with `profile`,
    which must be the profile `tokens` come from: under a lemma profile the
    nominative "Анна Каренина" also finds "Анны Карениной".

    Args:
        tokens: Tokens of one text.
        phrases: Phrases as written, in any form.
        profile: Tokenizer profile of `tokens`.

    Returns:
        Inclusive `(first, last)` token indexes, in text order, as `mask` for
        [NgramCounter.update][shingles.stats.NgramCounter.update].

    Example:
        ```python
        tokens = tokenize(text, profile)
        mask = phrase_mask(tokens, entity.get("peopleMentioned"), profile)
        counter.update([t.form for t in tokens], breaks, mask)
        ```
    """
    patterns = phrase_patterns(phrases, profile)
    if not patterns or not tokens:
        return []
    return [(m.first, m.last) for m in PhraseMatcher(patterns).find(tokens)]
