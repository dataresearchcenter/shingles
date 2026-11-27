from rigour.text.normalize import Normalize

from shingles.normalize import ICU_FOLD, Normalizer


def test_icu_fold():
    assert ICU_FOLD("café") == "cafe"
    assert ICU_FOLD("ﬁ") == "fi"
    assert ICU_FOLD("Straße") == "strasse"
    assert ICU_FOLD("Müller") == "muller"
    assert ICU_FOLD("Élève") == "eleve"
    assert ICU_FOLD("Łódź") == "lodz"
    assert ICU_FOLD("GmbH") == "gmbh"
    assert ICU_FOLD("Владимир") == "vladimir"
    assert ICU_FOLD("") == ""


def test_typographic_punctuation():
    # rigour folds these only in the scripts it transliterates
    assert (
        ICU_FOLD("O\u2019Brien \u2018x\u2019 a\u2010b a\u2011b")
        == "o'brien 'x' a-b a-b"
    )
    assert ICU_FOLD("\u05e6\u2019\u05d9\u05e4\u05e1") == "\u05e6'\u05d9\u05e4\u05e1"
    assert ICU_FOLD("\u4e2d\u2010\u6587") == "\u4e2d-\u6587"
    assert Normalizer(Normalize.CASEFOLD)("A\u2019B") == "a\u2019b"


def test_normalizer_without_ascii():
    casefold = Normalizer(Normalize.CASEFOLD)
    assert casefold("Владимир") == "владимир"
    assert casefold("  ") == "  "
    assert Normalizer(Normalize.STRIP)("  ") == ""
