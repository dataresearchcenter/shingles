from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Iterator

from shingles.fingerprint import MinHashLSH, Signature, seen_mask, similarity, winnow
from shingles.tokenize import FOLD_V1, Profile, tokenize


@dataclass(frozen=True, slots=True)
class Overlap:
    """A passage a text shares with an earlier text.

    Attributes:
        index: Position of the text among the input texts, from 0.
        start: Offset of the passage in that text.
        end: Offset after the passage in that text.
        text: The passage as written.
    """

    index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class NearDuplicate:
    """A text that nearly repeats an earlier text.

    Attributes:
        index: Position of the text among the input texts, from 0.
        similar_to: Position of the earlier text.
        similarity: Estimated Jaccard similarity of their shingle sets.
    """

    index: int
    similar_to: int
    similarity: float


def overlaps(
    texts: Iterable[str], profile: Profile = FOLD_V1, k: int = 5, window: int = 5
) -> Iterator[Overlap]:
    """Passages each text shares with the texts before it, e.g. quoted replies
    in an email thread, from [winnow][shingles.fingerprint.winnow] and
    [seen_mask][shingles.fingerprint.seen_mask].

    The fingerprints of all texts stay in memory. For a corpus beyond that,
    use the two functions with a store of your own.

    Args:
        texts: Original texts.
        profile: Tokenizer profile.
        k: Shingle length in tokens.
        window: Shingles per window.

    Returns:
        Passages in input order, within a text in text order.

    Example:
        ```python
        for passage in overlaps(mails):
            print(passage.index, passage.text)
        ```
    """
    seen: set[int] = set()
    for index, text in enumerate(texts):
        tokens = tokenize(text, profile)
        shingles = winnow(tokens, k, window)
        for first, last in seen_mask(shingles, seen):
            start, end = tokens[first].start, tokens[last].end
            yield Overlap(index, start, end, text[start:end])
        seen.update(s.hash for s in shingles)


def near_duplicates(
    texts: Iterable[str], lsh: MinHashLSH | None = None, threshold: float = 0.8
) -> Iterator[NearDuplicate]:
    """Texts that nearly repeat an earlier text, e.g. forwarded emails or OCR
    variants of one scan: candidates share a band key of `lsh`, confirmed with
    [similarity][shingles.fingerprint.similarity].

    Every signature stays in memory, 1 KB per text with the default settings.
    For a corpus beyond that, keep the band keys in a store of your own (see
    [MinHashLSH][shingles.fingerprint.MinHashLSH]).

    Args:
        texts: Original texts.
        lsh: Signature and band settings, the defaults if omitted.
        threshold: Least estimated Jaccard similarity.

    Returns:
        One record per similar pair, in input order.

    Example:
        ```python
        for dup in near_duplicates(mails, MinHashLSH(profile), threshold=0.9):
            print(dup.index, "repeats", dup.similar_to)
        ```
    """
    lsh = lsh or MinHashLSH()
    buckets: defaultdict[str, list[int]] = defaultdict(list)
    signatures: list[Signature] = []
    for index, text in enumerate(texts):
        signature = lsh.signature(text)
        candidates: set[int] = set()
        for key in lsh.keys(signature):
            candidates.update(buckets[key])
            buckets[key].append(index)
        for other in sorted(candidates):
            score = similarity(signatures[other], signature)
            if score >= threshold:
                yield NearDuplicate(index, other, score)
        signatures.append(signature)
