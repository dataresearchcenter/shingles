from typing import Iterable

import xxhash

from shingles.tokenize import FOLD_V1, Profile, tokenize


def exact(text: str, profile: Profile = FOLD_V1) -> str:
    """Fingerprint of the token forms of `text`, as a dedup or cache key.

    Texts that differ only in whitespace, punctuation, case or accents get the
    same fingerprint, and so do inflections under a lemma profile. Texts
    without tokens all share one fingerprint. The profile tag is part of the
    key, so keys from a changed profile never match old ones.

    Args:
        text: Original text.
        profile: Tokenizer profile.

    Returns:
        `exact:{profile tag}:{32 hex digits}`

    Example:
        ```python
        exact("Müller, Straße!") == exact("MULLER strasse")  # True
        exact("Владимира Путина", profile_for("ru")) == exact(
            "Владимир Путин", profile_for("ru")
        )  # True
        ```
    """
    return exact_forms([t.form for t in tokenize(text, profile)], profile.tag)


def exact_forms(forms: Iterable[str], tag: str) -> str:
    """[exact][shingles.fingerprint.exact] for token forms already at hand.

    The hash is xxh3-128 (seed 0) of the forms joined by single spaces, UTF-8
    encoded, as hex.

    Args:
        forms: Token forms in text order.
        tag: Tag of the profile the forms come from (`Profile.tag`).

    Returns:
        `exact:{tag}:{32 hex digits}`
    """
    digest = xxhash.xxh3_128_hexdigest(" ".join(forms).encode())
    return f"exact:{tag}:{digest}"
