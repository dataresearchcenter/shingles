from hypothesis import given
from hypothesis import strategies as st
from rigour.text.normalize import Normalize

from shingles.fingerprint import exact, exact_forms
from shingles.normalize import Normalizer
from shingles.tokenize import FOLD_V1, Profile, tokenize_forms


def test_exact_golden():
    # the byte layout is fixed: changing it breaks persisted cache keys
    key = exact_forms(["muller", "strasse"], "t")
    assert key == "exact:t:45bcb42df5c92267b2d9f5f6c1c02c20"
    assert exact_forms([], "t") == "exact:t:99aa06d3014798d86001c324468d497f"


def test_exact():
    key = exact("Müller, Straße!")
    assert key.startswith(f"exact:{FOLD_V1.tag}:")
    assert key == exact("  MULLER\n strasse ") == exact("Müller; Straße")
    assert key == exact_forms(["muller", "strasse"], FOLD_V1.tag)
    assert key != exact("Straße Müller")
    assert key != exact("Müller Straße Berlin")
    assert exact("") == exact("...!") == exact_forms([], FOLD_V1.tag)


def test_exact_profile_in_key():
    cased = Profile("cased", FOLD_V1.pattern, Normalizer(Normalize.NFKC))
    assert exact("Berlin", cased) != exact("Berlin")
    assert exact("Berlin", cased).startswith(f"exact:{cased.tag}:")


@given(st.text())
def test_exact_forms_matches_exact(text):
    assert exact(text) == exact_forms(tokenize_forms(text), FOLD_V1.tag)
