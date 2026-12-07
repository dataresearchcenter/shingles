import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reference import juditha_v1

from shingles import match
from shingles.match import (
    Match,
    PhraseMatcher,
    PhraseMatcherBuilder,
    phrase_mask,
    phrase_patterns,
)
from shingles.tokenize import tokenize, tokenize_forms


def _pattern(name):
    return " ".join(tokenize_forms(name))


def _find(patterns, text):
    matcher = PhraseMatcher(_pattern(p) for p in patterns)
    return list(matcher.find(tokenize(text)))


def test_match_offsets():
    text = "xxxx European Parliament is important."
    (m,) = _find(["European Parliament"], text)
    assert m == Match(0, 1, 2, 5, 24)
    assert text[m.start : m.end] == "European Parliament"


def test_match_adjacent():
    text = "European Parliament European Council met."
    matches = _find(["European Parliament", "European Council"], text)
    assert [text[m.start : m.end] for m in matches] == [
        "European Parliament",
        "European Council",
    ]


def test_match_folded():
    text = "Treffen mit MÜLLER GmbH und Владимир Путин."
    matches = _find(["Müller GmbH", "Vladimir Putin"], text)
    assert [text[m.start : m.end] for m in matches] == [
        "MÜLLER GmbH",
        "Владимир Путин",
    ]


def test_match_token_boundaries():
    assert _find(["Berlin"], "Berliner Strasse") == []
    assert _find(["Berlin"], "WestBerlin") == []
    (m,) = _find(["Berlin"], "(Berlin)")
    assert (m.start, m.end) == (1, 7)


def test_match_leftmost_longest():
    text = "The European Parliament Committee met."
    patterns = ["European Parliament", "European Parliament Committee"]
    (m,) = _find(patterns, text)
    assert m.pattern == 1
    assert text[m.start : m.end] == "European Parliament Committee"


def test_match_empty():
    assert _find(["Berlin"], "") == []
    assert _find(["Berlin"], "...") == []
    assert _find([], "Berlin") == []


def test_match_invalid_patterns():
    # a name without tokens gives an empty pattern
    for pattern in ("", _pattern("!!!"), " berlin", "berlin ", "new  york"):
        with pytest.raises(ValueError):
            PhraseMatcher(["berlin", pattern])


def test_match_duplicate_patterns():
    (m,) = _find(["Berlin", "Hamburg", "Berlin"], "in Berlin")
    assert m.pattern == 0


def test_match_batches(monkeypatch):
    monkeypatch.setattr(match, "_BATCH", 2)
    text = "European Parliament and European Council in Berlin"
    patterns = ["European Parliament", "Berlin", "European Council", "European"]
    matches = _find(patterns, text)
    assert [(m.pattern, text[m.start : m.end]) for m in matches] == [
        (0, "European Parliament"),
        (2, "European Council"),
        (1, "Berlin"),
    ]


def test_match_builder(monkeypatch):
    monkeypatch.setattr(match, "_BATCH", 2)
    builder = PhraseMatcherBuilder()
    for pattern in ["berlin", "new york", "berlin", "hamburg", "new york"]:
        builder.add(pattern)
    matcher, kept = builder.finish()
    assert kept.tolist() == [0, 1, 0, 3, 1]
    text = "Berlin, New York, Hamburg"
    assert [m.pattern for m in matcher.find(tokenize(text))] == [0, 1, 3]
    empty, kept = PhraseMatcherBuilder().finish()
    assert kept.size == 0
    assert list(empty.find(tokenize(text))) == []


def test_match_builder_errors(monkeypatch):
    monkeypatch.setattr(match, "_BATCH", 2)
    monkeypatch.setattr(match, "_MAX_PATTERNS", 3)
    builder = PhraseMatcherBuilder()
    builder.add("a")
    with pytest.raises(ValueError, match="Invalid pattern 1"):
        builder.add("")
    builder.add("b")
    builder.add("c")
    with pytest.raises(ValueError, match="More than 3 patterns"):
        builder.add("d")
    matcher, kept = builder.finish()
    assert kept.tolist() == [0, 1, 2]
    with pytest.raises(RuntimeError):
        builder.add("d")
    with pytest.raises(RuntimeError):
        builder.finish()


def test_match_surrogates():
    matcher = PhraseMatcher(["a\ud800 b"])
    assert matcher.values.tolist().count(0) == 1


def test_match_keys():
    # saved matchers hold these keys, never change them
    matcher = PhraseMatcher(["berlin", "new york"])
    assert [int(k) for k in matcher.keys] == [
        0x3EAC58C6497CDBB4,
        0x84A17169D85B9016,
        0xA365A23B31795EEB,
    ]
    assert matcher.values.tolist() == [0, -1, 1]
    matcher = PhraseMatcher(["berlin", "new  york", "new . york"], gaps=True)
    assert [int(k) for k in matcher.keys] == [
        0x06FD11CD6E872F60,
        0x103D6C52E6FC05DD,
        0x3EAC58C6497CDBB4,
        0x84A17169D85B9016,
    ]
    assert matcher.values.tolist() == [2, 1, 0, -1]


def _find_gaps(phrases, text):
    matcher = PhraseMatcher(phrase_patterns(phrases, gaps=True), gaps=True)
    return [text[m.start : m.end] for m in matcher.find(tokenize(text), text)]


@pytest.mark.parametrize(
    "phrases,text,found",
    [
        (["support@microsoft.com"], "Visit support.microsoft.com", []),
        (
            ["support@microsoft.com"],
            "at support@microsoft.com.",
            ["support@microsoft.com"],
        ),
        (["Jane Doe"], "I met Jane. Doe was there.", []),
        (["Jane Doe"], "Smith, Jane; Doe, John", []),
        (["Jane Doe"], "Jane\nDoe", ["Jane\nDoe"]),
        (["Jane Doe"], "Jane  Doe", ["Jane  Doe"]),
        # the rejected longer match doesn't hide the shorter one
        (["Jane Doe", "Jane"], "I met Jane. Doe was there.", ["Jane"]),
        # typographic apostrophes and hyphens fold, as inside words
        (["Acme ' Inc"], "Acme ’ Inc", ["Acme ’ Inc"]),
    ],
)
def test_match_gaps(phrases, text, found):
    assert _find_gaps(phrases, text) == found


def test_match_gaps_patterns():
    assert phrase_patterns(["Jane Doe", "support@microsoft.com", "!!!"], gaps=True) == [
        "jane  doe",
        "support @ microsoft . com",
    ]
    for pattern in ("", "jane ", "jane  ", " doe", "jane . . doe"):
        with pytest.raises(ValueError):
            PhraseMatcher([pattern], gaps=True)
    with pytest.raises(ValueError, match="text"):
        list(PhraseMatcher(["jane"], gaps=True).find(tokenize("Jane")))


@pytest.mark.parametrize(
    "uri,mmap",
    [(None, True), (None, False), ("memory://shingles-test/matcher", True)],
)
def test_match_save_load(tmp_path, uri, mmap):
    uri = uri or str(tmp_path / "matcher")
    text = "European Parliament and European Council met."
    matcher = PhraseMatcher(["european parliament", "european council"], "t1")
    matcher.save(uri)
    loaded = PhraseMatcher.load(uri, mmap=mmap, tag="t1")
    assert loaded.tag == "t1"
    tokens = tokenize(text)
    assert list(loaded.find(tokens)) == list(matcher.find(tokens))
    with pytest.raises(ValueError, match="tag"):
        PhraseMatcher.load(uri, tag="t2")
    PhraseMatcher(["european  council"], gaps=True).save(uri)
    loaded = PhraseMatcher.load(uri, mmap=mmap)
    assert loaded.gaps
    assert [m.first for m in loaded.find(tokens, text)] == [3]


WORDS = ["berlin", "Hamburg", "Müller", "GmbH", "Владимир", "Путин", "o'neil", "x"]
SEPARATORS = [" ", ", ", ". ", " - ", "\n", "  "]


@given(
    patterns=st.lists(
        st.lists(st.sampled_from(WORDS), min_size=1, max_size=3).map(" ".join),
        max_size=6,
    ),
    words=st.lists(st.sampled_from(WORDS), max_size=20),
    seps=st.lists(st.sampled_from(SEPARATORS), min_size=20, max_size=20),
)
@settings(max_examples=2000)
def test_match_parity(patterns, words, seps):
    norm = sorted({_pattern(p) for p in patterns})
    text = "".join(w + s for w, s in zip(words, seps))
    expected = juditha_v1.extract(juditha_v1.build_automaton(norm), text)
    matches = PhraseMatcher(norm).find(tokenize(text))
    assert [(m.pattern, m.first, m.last, m.start, m.end) for m in matches] == expected


def test_phrase_mask():
    text = "Angela Merkel und Frau Merkel trafen MERKEL."
    tokens = tokenize(text)
    mask = phrase_mask(tokens, ["Angela Merkel", "Merkel", " ", "", "Merkel"])
    assert mask == [(0, 1), (4, 4), (6, 6)]
    assert [text[tokens[a].start : tokens[b].end] for a, b in mask] == [
        "Angela Merkel",
        "Merkel",
        "MERKEL",
    ]
    assert phrase_mask(tokens, []) == []
    assert phrase_mask([], ["Merkel"]) == []
