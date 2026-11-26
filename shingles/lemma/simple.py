from functools import cached_property
from importlib.metadata import version

import simplemma
from rigour.text.normalize import Normalize, normalize


class SimplemmaLemmatizer:
    """Dictionary lemmas from simplemma for one of its 54 languages, no context.
    Lemmas are casefolded (simplemma returns dictionary casing, e.g. capitalized
    German nouns); unknown words pass through unchanged.

    Args:
        lang: simplemma language code, e.g. `en`, `de`, `uk`, `hbs`.

    Raises:
        ValueError: simplemma doesn't support `lang`.

    Example:
        ```python
        lemmatize = SimplemmaLemmatizer("de")
        lemmatize("ermittlungen")  # "ermittlung"
        ```
    """

    def __init__(self, lang: str) -> None:
        simplemma.lemmatize("a", lang=lang)
        self.lang = lang

    @cached_property
    def id(self) -> str:
        return f"simplemma-{version('simplemma')}-{self.lang}"

    def __call__(self, form: str) -> str:
        lemma = simplemma.lemmatize(form, lang=self.lang)
        return normalize(lemma, Normalize.CASEFOLD) or form
