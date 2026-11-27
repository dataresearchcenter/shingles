from dataclasses import dataclass

from rigour.text.normalize import Normalize, normalize
from rigour.text.translit import maybe_ascii

from shingles.lemma import Lemmatizer

# typographic apostrophes and hyphens; maybe_ascii folds them only inside the
# scripts it transliterates
_PUNCTUATION = str.maketrans("\u2018\u2019\u2010\u2011", "''--")


@dataclass(frozen=True)
class Normalizer:
    """Normalize a string with rigour `Normalize` flags, optionally transliterated
    to ASCII via rigour `maybe_ascii`.

    Normalizers run on single tokens, never on whole texts, so that original
    offsets stay exact even where normalization changes the length.

    Attributes:
        flags: rigour normalization flags.
        ascii: Transliterate the result (Latin, Cyrillic, Greek, Armenian,
            Georgian, Hangul; other scripts pass through). Typographic
            apostrophes and hyphens (U+2018, U+2019, U+2010, U+2011) become
            `'` and `-` in every script, before lemmatizing.
        lemmatizer: Applied between normalization and transliteration. It
            sees the word in its original case (casefolding runs on its
            output), which tells nouns from verbs ("Verkehr", "verkehren").
    """

    flags: Normalize
    ascii: bool = False
    lemmatizer: Lemmatizer | None = None

    def __call__(self, text: str) -> str:
        if self.ascii:
            text = text.translate(_PUNCTUATION)
        if self.lemmatizer is None:
            normalized = normalize(text, self.flags)
        else:
            cased = normalize(text, self.flags & ~Normalize.CASEFOLD)
            normalized = (
                normalize(self.lemmatizer(cased), self.flags) if cased else None
            )
        if normalized is None:
            return ""
        if self.ascii:
            return maybe_ascii(normalized)
        return normalized


ICU_FOLD = Normalizer(Normalize.NFKC | Normalize.CASEFOLD, ascii=True)
"""NFKC casefold plus transliteration, like the Elasticsearch ICU chain
(`NFKC_Casefold` -> `Latin-ASCII`) extended to Cyrillic, Greek and others.

Example:
    ```python
    ICU_FOLD("Straße")  # "strasse"
    ICU_FOLD("ﬁnance")  # "finance"
    ICU_FOLD("Владимир")  # "vladimir"
    ```
"""
