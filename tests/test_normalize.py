from rigour.text.normalize import Normalize

from shingles.normalize import ICU_FOLD, Normalizer, icu_normalize


def test_icu_normalize():
    assert icu_normalize("café") == "cafe"
    assert icu_normalize("ﬁ") == "fi"
    assert icu_normalize("Straße") == "strasse"
    assert icu_normalize("Müller") == "muller"
    assert icu_normalize("Élève") == "eleve"
    assert icu_normalize("Łódź") == "lodz"
    assert icu_normalize("GmbH") == "gmbh"
    assert icu_normalize("Владимир") == "vladimir"
    assert icu_normalize("") == ""
    assert ICU_FOLD("Müller") == "muller"


def test_normalizer_without_ascii():
    casefold = Normalizer(Normalize.CASEFOLD)
    assert casefold("Владимир") == "владимир"
    assert casefold("  ") == "  "
    assert Normalizer(Normalize.STRIP)("  ") == ""
