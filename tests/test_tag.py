import re
from dataclasses import replace

import pytest
from rigour.text.translit import maybe_ascii

from shingles.normalize import Normalizer
from shingles.tokenize import FOLD_V1, _form


def test_fold_v1_tag():
    """Pinned. A different value means FOLD_V1 now tokenizes differently, e.g.
    after a rigour or regex update: juditha stores and anything else keyed by
    the old tag are stale. Update it deliberately and say so in the changelog."""
    assert FOLD_V1.tag == "fold1.29ba554e.e7e62b80"


def test_tag_format():
    assert re.fullmatch(r"fold1\.[0-9a-f]{8}\.[0-9a-f]{8}", FOLD_V1.tag)


def test_tag_follows_settings():
    name, config, canary = FOLD_V1.tag.split(".")
    assert replace(FOLD_V1, name="other").tag == f"other.{config}.{canary}"
    unstripped = replace(FOLD_V1, strip="").tag.split(".")
    assert unstripped[1] != config and unstripped[2] != canary
    unfolded = replace(FOLD_V1, normalizer=Normalizer(FOLD_V1.normalizer.flags))
    assert unfolded.tag.split(".")[1:] != [config, canary]


def test_tag_follows_behaviour(monkeypatch):
    """Same settings, different output (a changed dependency): new canary."""
    before = replace(FOLD_V1, name="probe").tag
    monkeypatch.setattr("shingles.normalize.maybe_ascii", lambda text: text)
    _form.cache_clear()
    try:
        after = replace(FOLD_V1, name="probe").tag
    finally:
        _form.cache_clear()
    assert before.split(".")[:2] == after.split(".")[:2]
    assert before.split(".")[2] != after.split(".")[2]


@pytest.mark.parametrize("letter", ["х", "ю", "ä", "ψ", "ệ", "ղ", "ჭ"])
def test_tag_follows_single_letter(monkeypatch, letter):
    """A changed romanization of one letter is a new canary."""
    before = replace(FOLD_V1, name="probe").tag
    monkeypatch.setattr(
        "shingles.normalize.maybe_ascii",
        lambda text: maybe_ascii(text.replace(letter, "?")),
    )
    _form.cache_clear()
    try:
        after = replace(FOLD_V1, name="probe").tag
    finally:
        _form.cache_clear()
    assert before.split(".")[2] != after.split(".")[2]
