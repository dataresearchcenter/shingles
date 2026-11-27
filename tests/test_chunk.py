import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reference import ftm_vectorize_chunking
from rigour.text.normalize import normalize

from shingles.chunk import _TEXT_FLAGS, Chunk, chunk_text


def _normalized(text: str) -> str:
    return normalize(text, _TEXT_FLAGS) or ""


def _sentences(n: int) -> str:
    return " ".join(f"Sentence number {i} talks about a topic." for i in range(n))


def test_chunk_offsets_match_text():
    text = "\n\n".join(
        f"Paragraph number {i} talks about topic {i}." for i in range(20)
    )
    chunks = chunk_text(text, target_chars=150, max_chars=300, overlap_chars=50)
    assert len(chunks) > 1
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.text == _normalized(text[c.start : c.end])


def test_chunk_normalizes_text():
    # NFKC repairs ligatures, no casefold (ß stays), wrapped lines are joined
    text = "Straße  und \t ﬁnanzielle\nBerichte"
    assert chunk_text(text) == [Chunk("Straße und finanzielle Berichte", 0, 0, 33)]


def test_chunk_packs_paragraphs():
    text = "\n\n".join(f"Paragraph number {i} is short." for i in range(10))
    chunks = chunk_text(text, target_chars=100, max_chars=200, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 100 for c in chunks)
    assert " ".join(c.text for c in chunks) == _normalized(text)
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.start >= prev.end


def test_chunk_keeps_paragraphs_up_to_max():
    text = " ".join(["word"] * 50)
    chunks = chunk_text(text, target_chars=100, max_chars=400, overlap_chars=0)
    assert [c.text for c in chunks] == [text]


def test_chunk_splits_oversized_paragraphs():
    text = _sentences(30)
    chunks = chunk_text(text, "en", target_chars=150, max_chars=300, overlap_chars=0)
    assert len(chunks) > 1 and all(len(c.text) <= 300 for c in chunks)
    # sentences stay whole
    assert " ".join(c.text for c in chunks) == text
    # a word longer than the target is sliced
    chunks = chunk_text("x" * 9000, None, 1000, 2000, overlap_chars=0)
    assert [len(c.text) for c in chunks] == [1000] * 9


def test_chunk_overlap():
    text = _sentences(30)
    chunks = chunk_text(text, "en", target_chars=200, max_chars=400, overlap_chars=80)
    plain = chunk_text(text, "en", target_chars=200, max_chars=400, overlap_chars=0)
    assert len(chunks) == len(plain) > 1
    for prev, cur, cur_plain in zip(chunks, chunks[1:], plain[1:]):
        assert cur.start < prev.end
        # the predecessor's last sentence (~40 chars, <= 2 x overlap)
        assert text[cur.start : cur_plain.start].startswith("Sentence number")
        assert cur.text == _normalized(text[cur.start : cur.end])


def test_chunk_empty():
    assert chunk_text("") == []
    assert chunk_text("  \n\n \t ") == []
    assert chunk_text("​") == []
    with pytest.raises(ValueError):
        chunk_text("text", target_chars=0)


def test_chunk_windows_line_breaks():
    # ftm-vectorize split paragraphs on single "\r\n" line breaks
    text = "One\r\nline.\r\n\r\nTwo."
    chunks = chunk_text(text, target_chars=8, overlap_chars=0)
    assert [c.text for c in chunks] == ["One line.", "Two."]


def _reference(text, lang, target, limit, overlap):
    chunks = ftm_vectorize_chunking.chunk_text(text, lang, target, limit, overlap)
    return [(c.text, c.index, c.start, c.end) for c in chunks]


_piece = st.one_of(
    st.text(st.characters(codec="utf-8", exclude_characters="\r"), max_size=40),
    st.sampled_from(
        [" ", ". ", "! ", "\n", "\n\n", "\n \t\n", "Dr. ", "ﬁ", " ", "x" * 70]
    ),
)


@settings(max_examples=300, deadline=None)
@given(
    st.lists(_piece, max_size=60).map("".join),
    st.sampled_from([None, "en", "de", "ru"]),
    st.integers(1, 120),
    st.integers(1, 240),
    st.integers(0, 60),
)
def test_chunk_parity(text, lang, target, limit, overlap):
    chunks = chunk_text(text, lang, target, limit, overlap)
    expected = _reference(text, lang, target, limit, overlap)
    assert [(c.text, c.index, c.start, c.end) for c in chunks] == expected
