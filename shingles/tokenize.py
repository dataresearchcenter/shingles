from dataclasses import dataclass
from functools import cached_property, lru_cache

import regex
import xxhash

from shingles.canary import CANARY, LEMMA_CANARY
from shingles.normalize import ICU_FOLD, Normalizer
from shingles.types import Token


@dataclass(frozen=True)
class Profile:
    """How text is split into tokens and how each token is normalized.

    Attributes:
        name: Profile identifier.
        pattern: Regex matching one token in the original text.
        normalizer: Applied to each token on its own.
        strip: Characters stripped from both ends of a normalized form.
    """

    name: str
    pattern: regex.Pattern[str]
    normalizer: Normalizer
    strip: str = ""

    def __hash__(self) -> int:
        # profiles key the per-token cache, the generated field hash is slow
        return hash(self.name)

    @cached_property
    def tag(self) -> str:
        """Version of this profile's behaviour: `{name}.{config}.{canary}`.

        `config` hashes the declared settings, `canary` the profile's output on
        [CANARY][shingles.canary.CANARY], plus
        [LEMMA_CANARY][shingles.canary.LEMMA_CANARY] for profiles with a
        lemmatizer. The tag changes when the settings
        change, and when a rigour, regex or Unicode update changes what the
        profile produces; it stays the same for updates that change nothing.
        Store it with anything derived from the profile's output (patterns,
        fingerprints, caches) and treat a different tag as stale.
        """
        settings = [
            self.pattern.pattern,
            str(self.pattern.flags),
            str(int(self.normalizer.flags)),
            str(self.normalizer.ascii),
            self.strip,
        ]
        if self.normalizer.lemmatizer is not None:
            settings.append(self.normalizer.lemmatizer.id)
        config = "\x1f".join(settings)
        text = CANARY
        if self.normalizer.lemmatizer is not None:
            text = f"{CANARY}\n{LEMMA_CANARY}"
        output = "".join(
            f"{t.form}\x1f{t.start}\x1f{t.end}\x1e" for t in tokenize(text, self)
        )
        return f"{self.name}.{_hash8(config)}.{_hash8(output)}"


# apostrophes and hyphens include the typographic U+2018, U+2019, U+2010, U+2011
_WORD = r"\p{L}\p{N}_'\u2018\u2019\u2010\u2011-"

FOLD_V1 = Profile(
    name="fold1",
    pattern=regex.compile(rf"[{_WORD}][{_WORD}\p{{M}}]*"),
    normalizer=ICU_FOLD,
    strip="'-",
)
"""Words of letters, digits, `_`, apostrophes and hyphens (typographic ones
count as `'` and `-`), with combining marks kept inside them (Devanagari vowel
signs, Arabic harakat, decomposed accents), each folded with
[ICU_FOLD][shingles.normalize.ICU_FOLD]; whitespace that normalization
introduces is removed and `'` / `-` are stripped from both ends. Tokens with an
empty form are dropped. juditha stores persist its output: changing it requires
rebuilding them."""


def tokenize(text: str, profile: Profile = FOLD_V1) -> list[Token]:
    """Split `text` into normalized tokens with offsets into `text`.

    Args:
        text: Original text.
        profile: Tokenizer profile.

    Returns:
        Tokens in text order.

    Example:
        ```python
        tokenize("Müller, Straße")
        # [Token(form="muller", original="Müller", start=0, end=6),
        #  Token(form="strasse", original="Straße", start=8, end=14)]
        ```
    """
    tokens: list[Token] = []
    for match in profile.pattern.finditer(text):
        original = match.group()
        form = _form(original, profile)
        if form:
            tokens.append(Token(form, original, match.start(), match.end()))
    return tokens


def _hash8(text: str) -> str:
    return xxhash.xxh3_64_hexdigest(text.encode())[:8]


# surface forms follow Zipf's law, so a bounded memo hits most calls
@lru_cache(maxsize=2**17)
def _form(original: str, profile: Profile) -> str:
    # NFKC expands a few characters into several words (U+FDFA) or a space
    # plus a mark (isolated Arabic harakat); forms never contain whitespace
    form = "".join(profile.normalizer(original).split())
    return form.strip(profile.strip)


def tokenize_forms(text: str, profile: Profile = FOLD_V1) -> tuple[str, ...]:
    """Normalized forms of the tokens in `text`.

    Use this when offsets aren't needed, e.g. for building patterns.

    Args:
        text: Original text.
        profile: Tokenizer profile.

    Returns:
        Token forms in text order.
    """
    return tuple(t.form for t in tokenize(text, profile))
