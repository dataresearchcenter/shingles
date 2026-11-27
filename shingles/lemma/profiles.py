from functools import cache

from rigour.langs import iso_639_alpha2

from shingles.lemma.main import Lemmatizer
from shingles.lemma.russian import RussianLemmatizer
from shingles.lemma.simple import SimplemmaLemmatizer
from shingles.normalize import ICU_FOLD, Normalizer
from shingles.tokenize import FOLD_V1, Profile

# simplemma has one code for Serbian, Croatian and Bosnian, and none for
# generic Norwegian (rigour maps "nor" and "nno" to "no")
_SIMPLEMMA_CODES = {"sr": "hbs", "hr": "hbs", "bs": "hbs", "sh": "hbs", "no": "nb"}


def profile_for(lang: str | None) -> Profile:
    """[FOLD_V1][shingles.tokenize.FOLD_V1] with lemmas for `lang`, taken from
    the word in its original case, before casefolding and transliteration.
    Russian uses pymorphy3, the other 54 simplemma languages simplemma; any
    other language gets `FOLD_V1`.

    Lemmas collapse inflections ("налоговой проверки" and "налоговую проверку"
    both give `nalogovy proverka`) and line up inflected names with nominative
    ones under `FOLD_V1` ("Владимира Путина" gives `vladimir putin`). Feminine
    Russian surnames reduce to the masculine form ("Карениной" -> `karenin`),
    so patterns to match against a lemma profile should be built with it too.

    Args:
        lang: ISO 639-1 or 639-3 language code.

    Returns:
        The profile, the same instance for every code of a language.

    Example:
        ```python
        tokenize_forms("Ermittlungen gegen Unternehmen", profile_for("deu"))
        # ("ermittlung", "gegen", "unternehmen")
        ```
    """
    code = (iso_639_alpha2(lang) or lang.lower()) if lang else ""
    return _profile(code)


@cache
def _profile(code: str) -> Profile:
    lemmatizer = _lemmatizer(code)
    if lemmatizer is None:
        return FOLD_V1
    return Profile(
        name=f"fold1-{code}",
        pattern=FOLD_V1.pattern,
        normalizer=Normalizer(ICU_FOLD.flags, ascii=True, lemmatizer=lemmatizer),
        strip=FOLD_V1.strip,
    )


def _lemmatizer(code: str) -> Lemmatizer | None:
    if not code:
        return None
    if code == "ru":
        return RussianLemmatizer()
    try:
        return SimplemmaLemmatizer(_SIMPLEMMA_CODES.get(code, code))
    except ValueError:
        return None
