import pytest

from shingles.fingerprint import exact
from shingles.match import PhraseMatcher, phrase_mask
from shingles.tokenize import FOLD_V1, tokenize, tokenize_forms

pytest.importorskip("pymorphy3")
pytest.importorskip("simplemma")

from shingles.lemma.profiles import profile_for  # noqa: E402
from shingles.lemma.russian import RussianLemmatizer  # noqa: E402
from shingles.lemma.simple import SimplemmaLemmatizer  # noqa: E402

RU = profile_for("ru")


def test_profile_for():
    assert profile_for("rus") is RU
    assert isinstance(RU.normalizer.lemmatizer, RussianLemmatizer)
    for lang, code in (("eng", "en"), ("de", "de"), ("ukr", "uk"), ("srp", "hbs")):
        lemmatizer = profile_for(lang).normalizer.lemmatizer
        assert isinstance(lemmatizer, SimplemmaLemmatizer)
        assert lemmatizer.lang == code
    for lang in ("zh", "xx", "", None):
        assert profile_for(lang) is FOLD_V1


def test_inflections_collapse():
    forms = {
        tokenize_forms(text, RU)
        for text in ("налоговая проверка", "налоговой проверки", "налоговую проверку")
    }
    assert len(forms) == 1


def test_names_line_up_with_fold_v1():
    assert tokenize_forms("Владимира Путина", RU) == ("vladimir", "putin")
    assert tokenize_forms("Владимир Путин", FOLD_V1) == ("vladimir", "putin")


def test_offsets_are_original():
    text = "Письмо Путину"
    assert [(t.original, t.start, t.end) for t in tokenize(text, RU)] == [
        (t.original, t.start, t.end) for t in tokenize(text, FOLD_V1)
    ]


def test_russian_letters_only():
    text = "Київ Müller 2024 covid-19 -москвы-"
    assert tokenize_forms(text, RU) == tokenize_forms(text, FOLD_V1)
    assert RussianLemmatizer()("київ") == "київ"


def test_simplemma_languages():
    assert tokenize_forms("Companies were investigated", profile_for("en")) == (
        "company",
        "be",
        "investigate",
    )
    # simplemma's capitalized German nouns are casefolded
    assert tokenize_forms("Ermittlungen gegen Häuser", profile_for("deu")) == (
        "ermittlung",
        "gegen",
        "haus",
    )
    assert tokenize_forms("у Харкові та Львова", profile_for("uk")) == (
        "u",
        "harkiv",
        "ta",
        "lviv",
    )
    with pytest.raises(ValueError):
        SimplemmaLemmatizer("xx")


def test_lemmatizers_see_original_case():
    # lowercased, simplemma reads these German nouns as verbs
    assert tokenize_forms("Verkehr an dieser Stelle", profile_for("de")) == (
        "verkehr",
        "an",
        "dieser",
        "stelle",
    )
    assert tokenize_forms("the US", profile_for("en")) == ("the", "us")
    assert tokenize_forms("ПУТИНА", RU) == ("putin",)


def test_match_inflected():
    pattern = " ".join(tokenize_forms("налоговая проверка", RU))
    text = "По итогам налоговой проверки компании"
    (m,) = PhraseMatcher([pattern]).find(tokenize(text, RU))
    assert text[m.start : m.end] == "налоговой проверки"


def test_lemma_profile_tags():
    """Pinned, one per backend. A different value means the profile now produces
    other forms, e.g. after a pymorphy3, simplemma or dictionary update: phrase
    tables and caches keyed by the old tag are stale. Update it deliberately."""
    assert RU.tag == "fold1-ru.101e51b6.10950231"
    assert profile_for("en").tag == "fold1-en.befabc67.5e06eb9b"
    assert profile_for("uk").tag == "fold1-uk.f874522d.ade758a9"
    tags = {profile_for(lang).tag for lang in ("ru", "en", "de", "uk", "fr")}
    assert len(tags) == 5 and FOLD_V1.tag not in tags


def test_phrase_mask_inflected():
    text = "Письмо от Анны Карениной получено"
    names = ["Анна Каренина"]
    assert phrase_mask(tokenize(text, RU), names, RU) == [(2, 3)]
    # without lemmas the nominative doesn't find the genitive
    assert phrase_mask(tokenize(text), names) == []


def test_exact_inflected():
    assert exact("Владимира Путина", RU) == exact("Владимир Путин", RU)
    assert exact("Владимира Путина") != exact("Владимир Путин")
    # equal forms under different profiles still give different keys
    assert exact("2024", RU) != exact("2024")
