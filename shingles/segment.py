import re
from functools import cache
from typing import Iterator, Protocol

import nltk
from anystore.logging import get_logger
from nltk.tokenize import PunktTokenizer
from rigour.langs import iso_639_alpha2

from shingles.types import Span

log = get_logger(__name__)

# two or more line breaks with only spaces or tabs between them; "\r\n" is one
# break, not "\r" followed by "\n"
_LINE_BREAK = r"(?:\r\n|\r(?!\n)|\n)"
_PARAGRAPH_SEP = re.compile(rf"{_LINE_BREAK}(?:[ \t]*{_LINE_BREAK})+")

# ISO 639-1 -> nltk punkt model (the languages shipped with punkt_tab)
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


class SentenceSplitter(Protocol):
    """Finds sentence boundaries within one paragraph."""

    def spans(self, text: str, lang: str | None = None) -> Iterator[Span]:
        """Sentence spans in `text`, as offsets into `text`."""


class PunktSplitter:
    """Sentence boundaries from nltk punkt, one model per language, English for
    languages without a model.

    The nltk `punkt_tab` data is downloaded on first use (to `NLTK_DATA` or
    `~/nltk_data`). Where downloads fail, e.g. behind a proxy, which nltk
    refuses unless `NLTK_ALLOW_PROXIED_URLOPEN=1`, fetch it beforehand with
    `python -c "import nltk; nltk.download('punkt_tab')"`.
    """

    def spans(self, text: str, lang: str | None = None) -> Iterator[Span]:
        code = iso_639_alpha2(lang) if lang else None
        model = _punkt(_PUNKT_LANGUAGES.get(code or "", "english"))
        yield from model.span_tokenize(text)


PUNKT = PunktSplitter()


@cache
def _punkt(language: str) -> PunktTokenizer:
    try:
        return PunktTokenizer(language)
    except LookupError:
        log.info("Downloading nltk punkt data", package="punkt_tab")
        nltk.download("punkt_tab", quiet=True)
        return PunktTokenizer(language)


def paragraphs(text: str) -> Iterator[Span]:
    """Blank-line separated paragraphs of `text`.

    Args:
        text: Original text.

    Returns:
        Spans in text order, stripped of surrounding whitespace, never empty.
    """
    pos = 0
    for match in _PARAGRAPH_SEP.finditer(text):
        yield from _stripped(text, pos, match.start())
        pos = match.end()
    yield from _stripped(text, pos, len(text))


def sentences(
    text: str, lang: str | None = None, splitter: SentenceSplitter = PUNKT
) -> Iterator[Span]:
    """Sentences of `text`. A sentence never crosses a paragraph boundary.

    Args:
        text: Original text.
        lang: ISO 639-1 or 639-3 language code, selects the punkt model.
        splitter: Sentence boundary detection within a paragraph.

    Returns:
        Spans in text order, stripped of surrounding whitespace, never empty.

    Example:
        ```python
        text = "Письмо от 16.07.2024 г. получено. Т.е. всё в порядке!"
        [text[s:e] for s, e in sentences(text, "rus")]
        # ["Письмо от 16.07.2024 г. получено.", "Т.е. всё в порядке!"]
        ```
    """
    for start, end in paragraphs(text):
        for sent_start, sent_end in splitter.spans(text[start:end], lang):
            yield from _stripped(text, start + sent_start, start + sent_end)


def _stripped(text: str, start: int, end: int) -> Iterator[Span]:
    """The span without surrounding whitespace, nothing if that is empty."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        yield start, end
