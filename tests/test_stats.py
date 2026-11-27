import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from shingles.match import phrase_mask
from shingles.segment import sentences
from shingles.stats import NgramCounter, _segments, score, token_breaks
from shingles.tokenize import FOLD_V1, tokenize


def _counter(*docs, n=3, **kwargs):
    counter = NgramCounter(n=n, **kwargs)
    for doc in docs:
        counter.update(doc.split())
    return counter


def test_counts():
    counter = _counter("a b c", "a b")
    assert counter.tf[("a",)] == 2 and counter.df[("a",)] == 2
    assert counter.tf[("a", "b")] == 2 and counter.tf[("a", "b", "c")] == 1
    assert counter.totals == [0, 5, 3, 1]
    assert counter.docs == 2
    counter = _counter("a a a")
    assert counter.tf[("a",)] == 3 and counter.df[("a",)] == 1
    assert counter.tf[("a", "a")] == 2


def test_breaks_and_mask():
    assert list(_segments(6, [3], [])) == [(0, 3), (3, 6)]
    assert list(_segments(6, [], [(1, 2)])) == [(0, 1), (3, 6)]
    # a masked range crossing a break, masks out of order
    assert list(_segments(8, [3], [(6, 7), (2, 4)])) == [(0, 2), (5, 6)]
    assert list(_segments(3, [0, 3, 9], [(0, 2)])) == []
    counter = NgramCounter()
    counter.update("a b c d".split(), breaks=[2])
    assert ("b", "c") not in counter.tf and ("a", "b") in counter.tf
    counter = NgramCounter()
    counter.update("a b c d".split(), mask=[(1, 1)])
    assert ("b",) not in counter.tf and ("a", "c") not in counter.tf
    assert ("c", "d") in counter.tf


def test_token_breaks():
    text = "Erster Satz hier. Zweiter Satz. Dritter."
    tokens = tokenize(text)
    breaks = token_breaks(tokens, sentences(text, "de"))
    assert breaks == [0, 3, 5]
    counter = NgramCounter()
    counter.update([t.form for t in tokens], breaks)
    assert ("hier", "zweiter") not in counter.tf


def test_mask_from_matches():
    text = "Treffen mit Angela Merkel in Berlin"
    tokens = tokenize(text)
    mask = phrase_mask(tokens, ["Angela Merkel"])
    counter = NgramCounter()
    counter.update([t.form for t in tokens], mask=mask)
    assert ("angela",) not in counter.tf and ("mit", "in") not in counter.tf


@given(
    st.lists(st.lists(st.sampled_from("abcd"), max_size=12), max_size=8),
    st.integers(0, 8),
)
@settings(max_examples=300)
def test_merge_equals_one_pass(docs, split):
    one = NgramCounter()
    left, right = NgramCounter(), NgramCounter()
    for i, doc in enumerate(docs):
        one.update(doc)
        (left if i < split else right).update(doc)
    left.merge(right)
    assert (left.tf, left.df, left.totals, left.docs) == (
        one.tf,
        one.df,
        one.totals,
        one.docs,
    )


def test_merge_checks_compatibility():
    with pytest.raises(ValueError):
        NgramCounter(tag="a").merge(NgramCounter(tag="b"))
    with pytest.raises(ValueError):
        NgramCounter(n=2).merge(NgramCounter(n=3))


def test_prune():
    counter = _counter("a b", "a c", "a d", n=1, max_terms=2)
    # at "a c" three unigrams exceed max_terms: everything counted once goes;
    # "d" arrives after pruning, so rare counts are lower bounds
    assert dict(counter.tf) == {("a",): 3, ("d",): 1}
    assert counter.threshold == 1 and ("b",) not in counter.df


def test_npmi():
    # "new york" always together, "the" everywhere
    docs = [
        "new york is big",
        "the city new york",
        "the cat is big",
        "the dog is small",
    ] * 5
    counter = _counter(*docs)
    phrases = {p.forms: p for p in score(counter, "npmi", min_count=5)}
    assert phrases[("new", "york")].score > 0.9
    assert phrases[("new", "york")].tf == 10 and phrases[("new", "york")].df == 10
    assert phrases[("new", "york")].score > phrases[("is", "big")].score
    assert all(-1 <= p.score <= 1 for p in phrases.values())
    # a trigram scores as its weakest split
    trigram = phrases[("new", "york", "is")]
    assert trigram.score <= phrases[("new", "york")].score
    assert all(len(f) > 1 and p.tf >= 5 for f, p in phrases.items())


def test_llr():
    docs = [
        "new york is big",
        "the city new york",
        "the cat is big",
        "the dog is small",
    ] * 5
    counter = _counter(*docs)
    phrases = {p.forms: p for p in score(counter, "llr", min_count=5)}
    assert phrases[("new", "york")].score > phrases[("the", "city")].score > 0
    assert math.isfinite(phrases[("new", "york")].score)


def test_score_skips_pruned_parts():
    counter = _counter("x y", n=2)
    del counter.tf[("y",)]
    assert list(score(counter, min_count=1)) == []


def test_save_load(tmp_path):
    counter = NgramCounter(tag=FOLD_V1.tag)
    text = "Die Ermittlungen des Bundesamtes. Die Ermittlungen dauern an."
    tokens = tokenize(text)
    counter.update(
        [t.form for t in tokens], token_breaks(tokens, sentences(text, "de"))
    )
    counter.threshold = 2
    path = tmp_path / "counts.tsv"
    counter.save(path)
    loaded = NgramCounter.load(path)
    assert (loaded.tf, loaded.df, loaded.totals, loaded.docs) == (
        counter.tf,
        counter.df,
        counter.totals,
        counter.docs,
    )
    assert (loaded.n, loaded.tag, loaded.threshold) == (3, FOLD_V1.tag, 2)
    lines = path.read_text().splitlines()
    assert lines[0].startswith("# ") and lines[1] == "die\t2\t1"


def test_save_load_encoding(tmp_path):
    counter = NgramCounter()
    counter.update(["東京", "都"])
    path = tmp_path / "counts.tsv"
    counter.save(path)
    assert "東京 都\t1\t1\n".encode() in path.read_bytes()
    assert NgramCounter.load(path).tf == counter.tf


def test_load_invalid(tmp_path):
    path = tmp_path / "counts.tsv"
    for content in ("", "a b\t1\t1\n", "# {broken\n"):
        path.write_text(content)
        with pytest.raises(ValueError):
            NgramCounter.load(path)
