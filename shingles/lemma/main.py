from typing import Protocol


class Lemmatizer(Protocol):
    """Maps one word to its lemma, e.g. `Путина` -> `путин`. The word is
    NFKC-normalized but keeps its case; the case of the lemma doesn't matter,
    profiles casefold it."""

    @property
    def id(self) -> str:
        """Lemmatizer and data version, part of the tags of profiles using it."""

    def __call__(self, form: str) -> str:
        """The lemma of `form`, or `form` itself."""
