import random

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from rigour.text.normalize import Normalize

from shingles.fingerprint import (
    MinHashLSH,
    Shingle,
    exact,
    exact_forms,
    minhash,
    seen_mask,
    shingle_hashes,
    similarity,
    winnow,
)
from shingles.normalize import Normalizer
from shingles.tokenize import FOLD_V1, Profile, tokenize, tokenize_forms

_words = st.lists(st.text("abcdefgh", min_size=1, max_size=3), max_size=40)


def test_exact_golden():
    # the byte layout is fixed: changing it breaks persisted cache keys
    key = exact_forms(["muller", "strasse"], "t")
    assert key == "exact:t:45bcb42df5c92267b2d9f5f6c1c02c20"
    assert exact_forms([], "t") == "exact:t:99aa06d3014798d86001c324468d497f"


def test_exact():
    key = exact("Müller, Straße!")
    assert key.startswith(f"exact:{FOLD_V1.tag}:")
    assert key == exact("  MULLER\n strasse ") == exact("Müller; Straße")
    assert key == exact_forms(["muller", "strasse"], FOLD_V1.tag)
    assert key != exact("Straße Müller")
    assert key != exact("Müller Straße Berlin")
    assert exact("") == exact("...!") == exact_forms([], FOLD_V1.tag)


def test_exact_profile_in_key():
    cased = Profile("cased", FOLD_V1.pattern, Normalizer(Normalize.NFKC))
    assert exact("Berlin", cased) != exact("Berlin")
    assert exact("Berlin", cased).startswith(f"exact:{cased.tag}:")


@given(st.text())
def test_exact_forms_matches_exact(text):
    assert exact(text) == exact_forms(tokenize_forms(text), FOLD_V1.tag)


def test_shingle_hashes():
    # the byte layouts are fixed: changing them breaks stored hashes and keys
    assert shingle_hashes(["a", "b", "c"], 2) == [
        9242785727729118284,
        15222964541269322796,
    ]
    assert shingle_hashes(["a"], 5) == [16629034431890738719]
    assert shingle_hashes([], 5) == []
    with pytest.raises(ValueError):
        shingle_hashes(["a"], 0)


def test_winnow():
    tokens = tokenize(" ".join(f"w{i}" for i in range(3000)))
    shingles = winnow(tokens, k=5, window=5)
    # about 2 / (window + 1) of the shingles, at least one per window
    assert 0.25 < len(shingles) / 2996 < 0.42
    firsts = [s.first for s in shingles]
    assert firsts == sorted(set(firsts))
    assert max(b - a for a, b in zip(firsts, firsts[1:])) <= 5
    s = shingles[0]
    assert (s.last, s.start, s.end) == (
        s.first + 4,
        tokens[s.first].start,
        tokens[s.last].end,
    )
    # texts shorter than k tokens give one shingle of all tokens
    tokens = tokenize("only three words")
    assert [(s.first, s.last, s.start, s.end) for s in winnow(tokens)] == [
        (0, 2, 0, 16)
    ]
    assert winnow(tokenize("")) == []
    # a repeated shingle is selected once per window it stays the minimum
    assert len(winnow(tokenize("a " * 40))) <= 8
    with pytest.raises(ValueError):
        winnow(tokens, window=0)


@given(_words, _words, _words, st.integers(9, 20))
def test_winnow_finds_shared_passages(before, after, shared, length):
    # a shared passage of window + k - 1 = 9 tokens always gives a common hash
    passage = [f"p{i}" for i in range(length)]
    a = tokenize(" ".join(before + passage + shared))
    b = tokenize(" ".join(after + passage))
    assert {s.hash for s in winnow(a)} & {s.hash for s in winnow(b)}


def test_seen_mask():
    shingles = [Shingle(1, 0, 4, 0, 0), Shingle(2, 3, 7, 0, 0), Shingle(3, 8, 12, 0, 0)]
    assert seen_mask(shingles, {1, 2, 3}) == [(0, 12)]
    assert seen_mask(shingles, {1, 3}) == [(0, 4), (8, 12)]
    assert seen_mask(shingles, set()) == []
    original = "The quarterly budget report is attached and needs approval by Friday."
    reply = f"Thanks, approved. > {original}"
    seen = {s.hash for s in winnow(tokenize(original))}
    tokens = tokenize(reply)
    [(first, last)] = seen_mask(winnow(tokens), seen)
    assert first > 1 and reply[tokens[first].start : tokens[last].end] in original


def test_minhash():
    assert [int(v) for v in minhash([1, 2, 3], num_perm=4)] == [
        4455725808831290745,
        658006869215568080,
        2030074137839920733,
        3306590402656975348,
    ]
    assert (minhash([3, 1, 2, 2]) == minhash([1, 2, 3])).all()
    assert not (minhash([1, 2, 3], seed=1) == minhash([1, 2, 3])).all()
    assert (minhash([]) == np.uint64(2**64 - 1)).all()
    assert len(minhash(range(5000), num_perm=64)) == 64
    with pytest.raises(ValueError):
        minhash([1], num_perm=0)


def test_similarity():
    rng = random.Random(1)
    common = [rng.getrandbits(64) for _ in range(300)]
    a = common + [rng.getrandbits(64) for _ in range(150)]
    b = common + [rng.getrandbits(64) for _ in range(150)]
    assert abs(similarity(minhash(a), minhash(b)) - 0.5) < 0.15
    assert similarity(minhash(a), minhash(a)) == 1.0
    assert similarity(minhash(a[:100]), minhash(b[-100:])) < 0.05
    with pytest.raises(ValueError):
        similarity(minhash(a), minhash(a, num_perm=64))


def test_minhash_lsh():
    lsh = MinHashLSH()
    assert lsh.tag == f"{FOLD_V1.tag}.k5.b16r8.s0"
    signature = np.arange(128, dtype=np.uint64)
    keys = lsh.keys(signature)
    assert len(keys) == 16
    assert keys[0] == f"lsh:{lsh.tag}:0:185da3e01d77dfc0"
    text = " ".join(f"word{i}" for i in range(200))
    edited = text.replace("word100", "changed")
    unrelated = " ".join(f"other{i}" for i in range(200))
    a, b, c = (set(lsh.keys(lsh.signature(t))) for t in (text, edited, unrelated))
    assert a & b and not a & c
    assert similarity(lsh.signature(text), lsh.signature(edited)) > 0.9
    # other parameters never share keys
    assert not a & set(MinHashLSH(k=4).keys(MinHashLSH(k=4).signature(text)))
    assert lsh.keys(lsh.signature("...")) == []
    with pytest.raises(ValueError):
        lsh.keys(signature[:64])
    with pytest.raises(ValueError):
        MinHashLSH(bands=0)
