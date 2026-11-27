from functools import cached_property
from importlib.metadata import version

import simplemma


class SimplemmaLemmatizer:
    """Dictionary lemmas from simplemma for one of its 54 languages, no context.
    simplemma uses case to tell German nouns from verbs ("Verkehr" stays,
    "verkehr" becomes "verkehren"), so pass words in their original case. The
    flip side: capitalized adjectives (headings, sentence starts) stay as they
    are ("Kommunale"). Lemmas keep simplemma's dictionary casing; unknown words
    pass through unchanged.

    Args:
        lang: simplemma language code, e.g. `en`, `de`, `uk`, `hbs`.

    Raises:
        ValueError: simplemma doesn't support `lang`.

    Example:
        ```python
        lemmatize = SimplemmaLemmatizer("de")
        lemmatize("Ermittlungen")  # "Ermittlung"
        ```
    """

    def __init__(self, lang: str) -> None:
        simplemma.lemmatize("a", lang=lang)
        self.lang = lang

    @cached_property
    def id(self) -> str:
        return f"simplemma-{version('simplemma')}-{self.lang}"

    def __call__(self, form: str) -> str:
        lemma: str = simplemma.lemmatize(form, lang=self.lang)
        return lemma
