from typing import Protocol


class Lemmatizer(Protocol):
    """Maps one normalized word to its lemma, e.g. `путина` -> `путин`."""

    @property
    def id(self) -> str:
        """Lemmatizer and data version, part of the tags of profiles using it."""

    def __call__(self, form: str) -> str:
        """The lemma of `form`, or `form` itself."""
