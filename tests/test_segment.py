from typing import Iterator

from hypothesis import given, settings
from hypothesis import strategies as st

from shingles.segment import paragraphs, sentences
from shingles.types import Span


def _texts(text, spans):
    return [text[s:e] for s, e in spans]


def test_paragraphs():
    text = "  First para\nstill first.\n\nSecond.\r\n \t\r\nThird \n\n\n"
    assert _texts(text, paragraphs(text)) == [
        "First para\nstill first.",
        "Second.",
        "Third",
    ]
    assert list(paragraphs("")) == []
    assert list(paragraphs(" \n\n \n")) == []
    # Windows and old Mac line endings
    text = "One\r\nline.\r\n\r\nTwo.\r\rThree."
    assert _texts(text, paragraphs(text)) == ["One\r\nline.", "Two.", "Three."]
    assert _texts(text, sentences(text)) == ["One\r\nline.", "Two.", "Three."]


def test_sentences_english():
    text = "  Mr. Smith went to Washington D.C. on Monday. He arrived late.  "
    assert _texts(text, sentences(text, "en")) == [
        "Mr. Smith went to Washington D.C. on Monday.",
        "He arrived late.",
    ]


def test_sentences_russian():
    text = (
        "Федеральная служба гос. статистики, г. Иркутск, ул. Чкалова, д. 39. "
        "Письмо от 16.07.2024 г. получено. Т.е. всё в порядке!"
    )
    expected = [
        "Федеральная служба гос. статистики, г. Иркутск, ул. Чкалова, д. 39.",
        "Письмо от 16.07.2024 г. получено.",
        "Т.е. всё в порядке!",
    ]
    assert _texts(text, sentences(text, "ru")) == expected
    assert _texts(text, sentences(text, "rus")) == expected


def test_sentences_never_cross_paragraphs():
    text = "A heading without a dot\n\nThe body. And more."
    assert _texts(text, sentences(text)) == [
        "A heading without a dot",
        "The body.",
        "And more.",
    ]


def test_sentences_language_fallback():
    text = "One sentence. Another one."
    assert list(sentences(text, "xx")) == list(sentences(text)) == [(0, 13), (14, 26)]


def test_sentences_custom_splitter():
    class Pipes:
        def spans(self, text: str, lang: str | None = None) -> Iterator[Span]:
            pos = 0
            for part in text.split("|"):
                yield pos, pos + len(part)
                pos += len(part) + 1

    text = "a | b\n\n c|d"
    assert _texts(text, sentences(text, splitter=Pipes())) == ["a", "b", "c", "d"]


@given(st.text())
@settings(max_examples=500)
def test_sentence_spans(text):
    paras = list(paragraphs(text))
    spans = list(sentences(text))
    previous = 0
    for start, end in spans:
        assert previous <= start < end <= len(text)
        assert not text[start].isspace() and not text[end - 1].isspace()
        assert any(p_start <= start and end <= p_end for p_start, p_end in paras)
        previous = end
