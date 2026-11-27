import json
import math
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Iterator, Literal, Self, Sequence

from anystore.io import smart_open, smart_stream
from anystore.types import Uri

from shingles.types import Span, Token

Ngram = tuple[str, ...]
"""Token forms of one n-gram."""


@dataclass(frozen=True, slots=True)
class Phrase:
    """A scored n-gram.

    Attributes:
        forms: Token forms.
        tf: Number of occurrences.
        df: Number of documents it occurs in.
        score: Collocation score.
    """

    forms: Ngram
    tf: int
    df: int
    score: float


class NgramCounter:
    """Streaming term and document frequencies of the n-grams of token forms.

    One `update` call counts one document. N-grams of 1 to `n` tokens never
    cross a break or a masked token. Above `max_terms` distinct n-grams the
    rarest are pruned, like gensim `Phrases` does: every n-gram counted at most
    `threshold` times is dropped and the threshold rises. From then on counts
    are lower bounds: a dropped n-gram that occurs again starts from zero.

    Args:
        n: Longest n-gram, in tokens.
        max_terms: Distinct n-grams to hold before pruning.
        tag: Tag of the profile the forms come from (`Profile.tag`); only
            counters with equal tags merge.

    Example:
        ```python
        profile = profile_for("ru")
        counter = NgramCounter(tag=profile.tag)
        for text, names in documents:
            tokens = tokenize(text, profile)
            breaks = token_breaks(tokens, sentences(text, "ru"))
            mask = phrase_mask(tokens, names, profile)
            counter.update([t.form for t in tokens], breaks, mask)
        counter.save("phrases.tsv")
        ```
    """

    def __init__(self, n: int = 3, max_terms: int = 5_000_000, tag: str = "") -> None:
        if n < 1:
            raise ValueError(f"Invalid n-gram length: {n}")
        self.n = n
        self.max_terms = max_terms
        self.tag = tag
        self.tf: Counter[Ngram] = Counter()
        self.df: Counter[Ngram] = Counter()
        self.totals = [0] * (n + 1)
        """Number of k-grams counted, at index k."""
        self.docs = 0
        self.threshold = 0
        """N-grams counted at most this often may have been pruned."""

    def update(
        self,
        forms: Sequence[str],
        breaks: Iterable[int] = (),
        mask: Iterable[tuple[int, int]] = (),
    ) -> None:
        """Count the n-grams of one document.

        Args:
            forms: Token forms in text order. They must not contain whitespace,
                which tokenizer profiles guarantee.
            breaks: Token indexes an n-gram must not cross, e.g. the first token
                of each sentence (see [token_breaks][shingles.stats.token_breaks]).
            mask: Inclusive token index ranges to leave out, e.g. the names the
                document mentions (see [phrase_mask][shingles.match.phrase_mask]);
                they also break n-grams.
        """
        seen: set[Ngram] = set()
        for start, end in _segments(len(forms), breaks, mask):
            segment = tuple(forms[start:end])
            for k in range(1, min(self.n, len(segment)) + 1):
                grams = [segment[i : i + k] for i in range(len(segment) - k + 1)]
                self.tf.update(grams)
                self.totals[k] += len(grams)
                seen.update(grams)
        self.df.update(seen)
        self.docs += 1
        self._prune()

    def merge(self, other: "NgramCounter") -> None:
        """Add the counts of `other`, e.g. of another worker's documents.

        Raises:
            ValueError: `other` counts other n-gram lengths or another profile.
        """
        if other.n != self.n or other.tag != self.tag:
            raise ValueError(
                f"Can't merge n={other.n} tag={other.tag!r} into n={self.n} tag={self.tag!r}"
            )
        self.tf.update(other.tf)
        self.df.update(other.df)
        self.totals = [a + b for a, b in zip(self.totals, other.totals)]
        self.docs += other.docs
        self.threshold = max(self.threshold, other.threshold)
        self._prune()

    def save(self, uri: Uri) -> None:
        """Write the counts as UTF-8 TSV (`forms`, `tf`, `df`), most frequent
        first, after a `#` header line with the counter's settings and totals."""
        header = {
            "n": self.n,
            "max_terms": self.max_terms,
            "tag": self.tag,
            "docs": self.docs,
            "threshold": self.threshold,
            "totals": self.totals,
        }
        # bytes: text mode would use the locale's encoding
        with smart_open(uri, "wb") as fh:
            fh.write(f"# {json.dumps(header)}\n".encode())
            for gram, count in self.tf.most_common():
                fh.write(f"{' '.join(gram)}\t{count}\t{self.df[gram]}\n".encode())

    @classmethod
    def load(cls, uri: Uri) -> Self:
        """Read counts written by [save][shingles.stats.NgramCounter.save].

        Raises:
            ValueError: `uri` doesn't hold such counts.
        """
        raw: Iterator[bytes] = smart_stream(uri)
        lines = (line.decode() for line in raw)
        head = next(lines, "")
        if not head.startswith("# {"):
            raise ValueError(f"Not n-gram counts: {uri}")
        header = json.loads(head[2:])
        counter = cls(header["n"], header["max_terms"], header["tag"])
        counter.docs = header["docs"]
        counter.threshold = header["threshold"]
        counter.totals = header["totals"]
        for line in lines:
            forms, tf, df = line.rstrip("\n").split("\t")
            gram = tuple(forms.split(" "))
            counter.tf[gram] = int(tf)
            counter.df[gram] = int(df)
        return counter

    def _prune(self) -> None:
        while len(self.tf) > self.max_terms:
            self.threshold += 1
            for gram in [g for g, c in self.tf.items() if c <= self.threshold]:
                del self.tf[gram]
                self.df.pop(gram, None)


def token_breaks(tokens: Sequence[Token], spans: Iterable[Span]) -> list[int]:
    """Index of the first token of each span, e.g. of each sentence from
    [sentences][shingles.segment.sentences], to use as `breaks`.

    Args:
        tokens: Tokens of the text.
        spans: Character spans in the same text.

    Returns:
        Token indexes in span order.
    """
    starts = [t.start for t in tokens]
    return [bisect_left(starts, start) for start, _ in spans]


def score(
    counter: NgramCounter,
    measure: Literal["npmi", "llr"] = "npmi",
    min_count: int = 5,
) -> Iterator[Phrase]:
    """Collocation scores of the n-grams of 2 or more tokens counted at least
    `min_count` times, in no particular order.

    An n-gram scores as its weakest split into two parts, so every part has to
    belong to the rest. `npmi` (normalized pointwise mutual information) is in
    [-1, 1], 1 meaning the parts only occur together. `llr` (Dunning's
    log-likelihood ratio) is unbounded and more reliable for rare n-grams; it
    is negative where the parts occur together less often than by chance.
    Probabilities are taken over the number of tokens counted, as in gensim
    `Phrases`. N-grams with a pruned part are skipped. Choosing and ranking
    phrases is left to the caller.

    Args:
        counter: Counts to score.
        measure: `npmi` or `llr`.
        min_count: Skip n-grams counted less often.

    Returns:
        Phrases with their counts and score.

    Example:
        ```python
        phrases = score(counter, "npmi", min_count=20)
        top = heapq.nlargest(1000, phrases, key=lambda p: p.score)
        ```
    """
    fn = {"npmi": _npmi, "llr": _llr}[measure]
    tf, tokens = counter.tf, counter.totals[1]
    for gram, count in tf.items():
        if len(gram) < 2 or count < min_count:
            continue
        values = []
        for i in range(1, len(gram)):
            left, right = tf.get(gram[:i]), tf.get(gram[i:])
            if not left or not right:
                break
            values.append(fn(count, left, right, tokens))
        else:
            yield Phrase(gram, count, counter.df[gram], min(values))


def _npmi(xy: int, x: int, y: int, n: int) -> float:
    # probabilities over the tokens counted, like gensim: an n-gram never
    # occurs more often than its parts, which keeps the score in [-1, 1]
    p_xy = xy / n
    if p_xy >= 1:
        return 1.0
    return math.log(p_xy / ((x / n) * (y / n))) / -math.log(p_xy)


def _xlogx(value: float) -> float:
    return value * math.log(value) if value > 0 else 0.0


def _llr(xy: int, x: int, y: int, n: int) -> float:
    # 2x2 contingency table of the parts over the n tokens counted
    cells = (xy, x - xy, y - xy, n - x - y + xy)
    if min(cells) < 0:
        return 0.0
    margins = (x, n - x, y, n - y)
    g2 = 2 * (sum(map(_xlogx, cells)) - sum(map(_xlogx, margins)) + _xlogx(n))
    return g2 if xy * n >= x * y else -g2


def _segments(
    length: int, breaks: Iterable[int], mask: Iterable[tuple[int, int]]
) -> Iterator[tuple[int, int]]:
    """Half-open token ranges between breaks, without the masked tokens."""
    cuts = sorted({0, length, *(b for b in breaks if 0 < b < length)})
    holes = sorted(
        (max(first, 0), min(last + 1, length)) for first, last in mask if first <= last
    )
    h = 0
    for start, end in zip(cuts, cuts[1:]):
        pos = start
        while h < len(holes) and holes[h][1] <= pos:
            h += 1
        j = h
        while j < len(holes) and holes[j][0] < end:
            if holes[j][0] > pos:
                yield pos, holes[j][0]
            pos = max(pos, holes[j][1])
            j += 1
        if pos < end:
            yield pos, end
