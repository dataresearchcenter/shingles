from shingles.match import Match, PhraseMatcher, phrase_mask, phrase_patterns
from shingles.normalize import ICU_FOLD, Normalizer, icu_normalize
from shingles.tokenize import FOLD_V1, Profile, tokenize, tokenize_forms
from shingles.types import Span, Token

__all__ = [
    "FOLD_V1",
    "ICU_FOLD",
    "Match",
    "Normalizer",
    "PhraseMatcher",
    "Profile",
    "Span",
    "Token",
    "icu_normalize",
    "phrase_mask",
    "phrase_patterns",
    "tokenize",
    "tokenize_forms",
]

__version__ = "0.0.0"
