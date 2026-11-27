"""Frozen copy of the ftm-vectorize chunker (`ftm_vectorize/chunking.py`,
uncommitted working tree of 2026-06-05), the parity oracle for
`shingles.chunk`. Copied verbatim except that `Settings` is replaced by its
defaults (1500 / 3000 / 100 chars). Its paragraph regex splits single `\r\n`
line breaks, which `shingles.segment` fixed. Do not change."""

import re
from dataclasses import dataclass
from functools import cache

from anystore.logging import get_logger
from nltk.tokenize import PunktTokenizer
from rigour.text.normalize import Normalize, normalize

log = get_logger(__name__)

# A span of [start, end) character offsets into the raw input text
Span = tuple[int, int]

# Two or more line breaks (with only spaces/tabs between) separate paragraphs
_PARAGRAPH_SEP_RE = re.compile(r"(?:\r\n|\r|\n)(?:[ \t]*(?:\r\n|\r|\n))+")
_WORD_RE = re.compile(r"\S+")
_SPACE_RE = re.compile(r"\s")

# NFKC fixes OCR artifacts (ligatures, full-width forms), squashing joins
# hard-wrapped lines and paragraph breaks within a chunk to single spaces.
# No CASEFOLD: ß -> ss would break MUSE vocab lookups.
_NORMALIZE_FLAGS = Normalize.NFKC | Normalize.SQUASH_SPACES | Normalize.STRIP

# ISO 639-1 -> NLTK punkt model name (languages shipped with punkt_tab)
_PUNKT_LANGUAGES = {
    "cs": "czech",
    "da": "danish",
    "de": "german",
    "el": "greek",
    "en": "english",
    "es": "spanish",
    "et": "estonian",
    "fi": "finnish",
    "fr": "french",
    "it": "italian",
    "ml": "malayalam",
    "nl": "dutch",
    "no": "norwegian",
    "pl": "polish",
    "pt": "portuguese",
    "ru": "russian",
    "sl": "slovene",
    "sv": "swedish",
    "tr": "turkish",
}


@dataclass
class Chunk:
    text: str
    """Normalized text of the chunk's raw span"""
    index: int
    """0-based chunk position in the document"""
    start: int
    """Character offset into the raw input text (inclusive)"""
    end: int
    """Character offset into the raw input text (exclusive). Consecutive
    chunks overlap by roughly `chunk_overlap_chars`."""


def _punkt_language(lang: str | None) -> str:
    """Map a 2-letter ISO code to a punkt model name (english fallback)."""
    return _PUNKT_LANGUAGES.get(lang or "", "english")


@cache
def _punkt_tokenizer(language: str) -> PunktTokenizer:
    """Per-language punkt tokenizer, downloading punkt_tab data on first
    use (honors NLTK_DATA)."""
    try:
        return PunktTokenizer(language)
    except LookupError:
        import nltk

        log.info("Downloading NLTK punkt data", package="punkt_tab")
        nltk.download("punkt_tab", quiet=True)
        return PunktTokenizer(language)


def _sentence_spans(text: str, lang: str | None) -> list[Span]:
    """Sentence spans in `text` via NLTK punkt."""
    tokenizer = _punkt_tokenizer(_punkt_language(lang))
    return list(tokenizer.span_tokenize(text))


def _strip_span(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def paragraph_spans(text: str) -> list[Span]:
    """Spans of blank-line separated paragraphs in the raw text,
    stripped of surrounding whitespace."""
    spans: list[Span] = []
    pos = 0
    for match in _PARAGRAPH_SEP_RE.finditer(text):
        spans.append((pos, match.start()))
        pos = match.end()
    spans.append((pos, len(text)))
    stripped = (_strip_span(text, start, end) for start, end in spans)
    return [(start, end) for start, end in stripped if end > start]


def _pack_spans(spans: list[Span], limit: int) -> list[Span]:
    """Greedily merge consecutive spans while the merged raw length stays
    within `limit`. A single span longer than `limit` is kept on its own."""
    packed: list[Span] = []
    for span in spans:
        if packed and span[1] - packed[-1][0] <= limit:
            packed[-1] = (packed[-1][0], span[1])
        else:
            packed.append(span)
    return packed


def _hard_split_span(text: str, span: Span, limit: int) -> list[Span]:
    """Bound a span without usable sentence structure: split on
    whitespace, hard-slicing single oversized tokens as the last resort
    (guarantees termination)."""
    word_spans: list[Span] = []
    for match in _WORD_RE.finditer(text, span[0], span[1]):
        start, end = match.span()
        if end - start <= limit:
            word_spans.append((start, end))
        else:
            word_spans.extend(
                (pos, min(pos + limit, end)) for pos in range(start, end, limit)
            )
    return _pack_spans(word_spans, limit)


def _split_oversized(
    text: str, span: Span, lang: str | None, target: int, limit: int
) -> list[Span]:
    """Split a span larger than `limit` on sentence boundaries, packing
    sentences toward `target`. Sentences up to `limit` are kept whole;
    longer ones fall back to whitespace/character splitting."""
    bounded: list[Span] = []
    for start, end in _sentence_spans(text[span[0] : span[1]], lang):
        sentence = (span[0] + start, span[0] + end)
        if sentence[1] - sentence[0] <= limit:
            bounded.append(sentence)
        else:
            bounded.extend(_hard_split_span(text, sentence, target))
    return _pack_spans(bounded, target)


def _overlap_start(text: str, prev: Span, overlap: int, lang: str | None) -> int:
    """Start offset extending a chunk backwards into its predecessor:
    the predecessor's last sentence when reasonably short (<= 2x
    `overlap`), else roughly `overlap` chars snapped to a word start."""
    prev_start, prev_end = prev
    window_start = max(prev_start, prev_end - 4 * overlap)
    sentences = _sentence_spans(text[window_start:prev_end], lang)
    if sentences:
        last_start = window_start + sentences[-1][0]
        if prev_end - last_start <= 2 * overlap:
            return last_start
    # fall back to the first word starting after ~overlap chars from the end
    pos = max(prev_start, prev_end - overlap)
    space = _SPACE_RE.search(text, pos, prev_end)
    if space:
        word = _WORD_RE.search(text, space.end(), prev_end)
        if word:
            return word.start()
    return pos


def chunk_text(
    text: str,
    lang: str | None = None,
    target_chars: int | None = None,
    max_chars: int | None = None,
    overlap_chars: int | None = None,
) -> list[Chunk]:
    """Split text into coherent, overlapping chunks cut on structural
    boundaries.

    Short adjacent paragraphs are merged up toward `target_chars`;
    blocks beyond `max_chars` are split on punkt sentence boundaries
    (whitespace and character slices as last resorts). Blocks between
    target and ceiling are emitted as-is — a slightly large coherent
    paragraph beats a mid-paragraph cut. Each chunk is then extended
    backwards into its predecessor by roughly one sentence
    (`overlap_chars`).

    Args:
        text: The raw text to chunk
        lang: Optional 2-letter ISO code for sentence splitting
        target_chars: Soft chunk size target (default from settings)
        max_chars: Hard chunk size ceiling (default from settings)
        overlap_chars: Approximate chunk overlap, 0 disables
            (default from settings)
        settings: Optional settings instance

    Returns:
        Ordered chunks with exact `[start, end)` offsets into `text`
        (empty for empty/whitespace-only input)
    """
    target = target_chars or 1500
    limit = max(max_chars or 3000, target)
    overlap = 100 if overlap_chars is None else overlap_chars

    spans: list[Span] = []
    for span in _pack_spans(paragraph_spans(text), target):
        if span[1] - span[0] <= limit:
            spans.append(span)
        else:
            spans.extend(_split_oversized(text, span, lang, target, limit))

    chunks: list[Chunk] = []
    prev: Span | None = None
    for span in spans:
        start, end = span
        if prev is not None and overlap > 0:
            start = _overlap_start(text, prev, overlap, lang)
        norm = normalize(text[start:end], _NORMALIZE_FLAGS)
        if norm:
            chunks.append(Chunk(text=norm, index=len(chunks), start=start, end=end))
            prev = span
    return chunks
