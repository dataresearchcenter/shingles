import re
from dataclasses import dataclass
from typing import Iterable

from rigour.text.normalize import Normalize, normalize

from shingles.segment import PUNKT, SentenceSplitter, paragraphs
from shingles.types import Span

_WORD = re.compile(r"\S+")
_SPACE = re.compile(r"\s")

# NFKC repairs OCR artifacts (ligatures, full-width forms), squashing joins
# hard-wrapped lines; no casefold
_TEXT_FLAGS = Normalize.NFKC | Normalize.SQUASH_SPACES | Normalize.STRIP


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of a text cut on structural boundaries.

    Attributes:
        text: The span's text, NFKC normalized, whitespace squashed to single
            spaces.
        index: Position among the text's chunks, from 0.
        start: Offset of the chunk in the original text.
        end: Offset after the chunk in the original text. The next chunk starts
            before it when chunks overlap.
    """

    text: str
    index: int
    start: int
    end: int


def chunk_text(
    text: str,
    lang: str | None = None,
    target_chars: int = 1500,
    max_chars: int = 3000,
    overlap_chars: int = 100,
    splitter: SentenceSplitter = PUNKT,
) -> list[Chunk]:
    """Split `text` into chunks on paragraph and sentence boundaries.

    Adjacent paragraphs are packed while they fit into `target_chars`.
    Paragraphs up to `max_chars` stay whole, a coherent paragraph beats a cut
    in the middle. Longer ones are split into sentences packed up to
    `target_chars`, sentences longer than `max_chars` on whitespace, words
    longer than `target_chars` by hard slices. Every chunk after the first then
    starts inside its predecessor: at the predecessor's last sentence if that
    is at most `2 * overlap_chars` long, else about `overlap_chars` back, at a
    word start.

    Args:
        text: Original text.
        lang: ISO 639-1 or 639-3 language code, selects the punkt model.
        target_chars: Size to pack paragraphs and sentences up to.
        max_chars: Largest paragraph kept whole; at least `target_chars`.
        overlap_chars: Approximate overlap of consecutive chunks, 0 for none.
        splitter: Sentence boundary detection.

    Returns:
        Chunks in text order, none for text without visible characters.

    Example:
        ```python
        for chunk in chunk_text(text, "de"):
            key = exact(chunk.text)  # e.g. an embedding cache key
            raw = text[chunk.start : chunk.end]
        ```
    """
    if target_chars < 1:
        raise ValueError(f"Invalid target_chars: {target_chars}")
    limit = max(max_chars, target_chars)
    spans: list[Span] = []
    for span in _pack(paragraphs(text), target_chars):
        if span[1] - span[0] <= limit:
            spans.append(span)
        else:
            spans.extend(_split(text, span, lang, target_chars, limit, splitter))

    chunks: list[Chunk] = []
    prev: Span | None = None
    for span in spans:
        start, end = span
        if prev is not None and overlap_chars > 0:
            start = _overlap_start(text, prev, overlap_chars, lang, splitter)
        normalized = normalize(text[start:end], _TEXT_FLAGS)
        if normalized:
            chunks.append(Chunk(normalized, len(chunks), start, end))
            prev = span
    return chunks


def _pack(spans: Iterable[Span], limit: int) -> list[Span]:
    """Merge consecutive spans while the merged span fits into `limit`."""
    packed: list[Span] = []
    for span in spans:
        if packed and span[1] - packed[-1][0] <= limit:
            packed[-1] = (packed[-1][0], span[1])
        else:
            packed.append(span)
    return packed


def _split(
    text: str,
    span: Span,
    lang: str | None,
    target: int,
    limit: int,
    splitter: SentenceSplitter,
) -> list[Span]:
    """Sentences of an oversized paragraph, packed up to `target`."""
    bounded: list[Span] = []
    for start, end in splitter.spans(text[span[0] : span[1]], lang):
        sentence = (span[0] + start, span[0] + end)
        if sentence[1] - sentence[0] <= limit:
            bounded.append(sentence)
        else:
            bounded.extend(_hard_split(text, sentence, target))
    return _pack(bounded, target)


def _hard_split(text: str, span: Span, limit: int) -> list[Span]:
    """Words of a span without sentence structure packed up to `limit`, words
    longer than that sliced."""
    words: list[Span] = []
    for match in _WORD.finditer(text, span[0], span[1]):
        start, end = match.span()
        if end - start <= limit:
            words.append((start, end))
        else:
            words.extend(
                (pos, min(pos + limit, end)) for pos in range(start, end, limit)
            )
    return _pack(words, limit)


def _overlap_start(
    text: str, prev: Span, overlap: int, lang: str | None, splitter: SentenceSplitter
) -> int:
    prev_start, prev_end = prev
    window_start = max(prev_start, prev_end - 4 * overlap)
    sentences = list(splitter.spans(text[window_start:prev_end], lang))
    if sentences:
        last_start = window_start + sentences[-1][0]
        if prev_end - last_start <= 2 * overlap:
            return last_start
    # the first word starting after about `overlap` chars from the end
    pos = max(prev_start, prev_end - overlap)
    space = _SPACE.search(text, pos, prev_end)
    if space:
        word = _WORD.search(text, space.end(), prev_end)
        if word:
            return word.start()
    return pos
