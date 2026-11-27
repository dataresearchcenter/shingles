from functools import cached_property
from importlib.metadata import version

import pymorphy3
import regex

# pymorphy3 guesses lemmas for words outside its dictionary, which mangles
# other Cyrillic languages (Ukrainian "київ" -> "киїть"): only Russian letters
_RUSSIAN_WORD = regex.compile(r"[а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)*")


class RussianLemmatizer:
    """Russian lemmas from pymorphy3, most probable parse, no context. It knows
    names ("путина" -> "путин"), unlike simplemma. Words not written in Russian
    letters pass through unchanged. Not cached: profiles memoize token forms.

    Example:
        ```python
        lemmatize = RussianLemmatizer()
        lemmatize("налоговой")  # "налоговый"
        lemmatize("Путина")  # "путин"
        ```
    """

    @cached_property
    def id(self) -> str:
        return f"pymorphy3-{version('pymorphy3')}-ru-{version('pymorphy3-dicts-ru')}"

    @cached_property
    def _morph(self) -> pymorphy3.MorphAnalyzer:
        return pymorphy3.MorphAnalyzer(lang="ru")

    def __call__(self, form: str) -> str:
        if not _RUSSIAN_WORD.fullmatch(form):
            return form
        lemma: str = self._morph.parse(form)[0].normal_form
        return lemma
