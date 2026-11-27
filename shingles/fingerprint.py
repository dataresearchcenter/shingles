from dataclasses import dataclass
from functools import cache, cached_property
from typing import Container, Iterable, Sequence

import numpy as np
import numpy.typing as npt
import xxhash

from shingles.tokenize import FOLD_V1, Profile, tokenize
from shingles.types import Token

Signature = npt.NDArray[np.uint64]
"""MinHash values, one per hash function."""

_M64 = (1 << 64) - 1
_EMPTY = np.uint64(_M64)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
# shingles hashed per numpy pass: bounds memory to num_perm x _BATCH values
_BATCH = 2048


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


def shingle_hashes(forms: Sequence[str], k: int = 5) -> list[int]:
    """Hashes of every run of `k` consecutive forms (shingle), or of all forms
    for texts shorter than `k` tokens.

    The hash is xxh3-64 (seed 0) of the forms joined by single spaces, UTF-8
    encoded.

    Args:
        forms: Token forms in text order.
        k: Shingle length in tokens.

    Returns:
        Hashes in text order, none for no forms.
    """
    if k < 1:
        raise ValueError(f"Invalid shingle length: {k}")
    count = max(len(forms) - k + 1, 1) if forms else 0
    return [
        xxhash.xxh3_64_intdigest(" ".join(forms[i : i + k]).encode())
        for i in range(count)
    ]


@dataclass(frozen=True, slots=True)
class Shingle:
    """A shingle selected by [winnow][shingles.fingerprint.winnow].

    Attributes:
        hash: Shingle hash (see [shingle_hashes][shingles.fingerprint.shingle_hashes]).
        first: Index of its first token.
        last: Index of its last token (inclusive).
        start: Offset of the shingle in the original text.
        end: Offset after the shingle in the original text.
    """

    hash: int
    first: int
    last: int
    start: int
    end: int


def winnow(tokens: Sequence[Token], k: int = 5, window: int = 5) -> list[Shingle]:
    """Winnowing fingerprints (Schleimer et al. 2003): the shingle with the
    smallest hash in every `window` consecutive shingles, each selected once.

    A passage of at least `window + k - 1` tokens that two texts share gives
    them at least one common fingerprint, a passage shorter than `k` tokens
    none. About `2 / (window + 1)` of all shingles are selected. Hashes are
    comparable only between texts tokenized with the same profile and `k`:
    store both with the hashes.

    Args:
        tokens: Tokens of one text.
        k: Shingle length in tokens.
        window: Shingles per window.

    Returns:
        Selected shingles in text order.

    Example:
        ```python
        seen: set[int] = set()
        for text in texts:
            tokens = tokenize(text)
            shingles = winnow(tokens)
            quoted = seen_mask(shingles, seen)
            seen.update(s.hash for s in shingles)
        ```
    """
    if window < 1:
        raise ValueError(f"Invalid window: {window}")
    hashes = shingle_hashes([t.form for t in tokens], k)
    if not hashes:
        return []
    picked: list[int] = []
    for start in range(max(len(hashes) - window + 1, 1)):
        candidates = hashes[start : start + window]
        low = min(candidates)
        # robust winnowing: keep the previous pick while it is still a minimum
        if picked and picked[-1] >= start and hashes[picked[-1]] == low:
            continue
        picked.append(start + len(candidates) - 1 - candidates[::-1].index(low))
    shingles: list[Shingle] = []
    for first in picked:
        last = min(first + k, len(tokens)) - 1
        shingles.append(
            Shingle(hashes[first], first, last, tokens[first].start, tokens[last].end)
        )
    return shingles


def seen_mask(
    shingles: Iterable[Shingle], seen: Container[int]
) -> list[tuple[int, int]]:
    """Token ranges of the shingles whose hash is in `seen`, merged where they
    overlap or touch: the passages a text shares with texts seen before, e.g.
    quoted replies in an email thread.

    A range can miss up to `window - 1` shingles at either end of a shared
    passage. With `window <= k` (the default) a shared passage gives one range,
    with a larger window it can come out in pieces.

    Args:
        shingles: Output of [winnow][shingles.fingerprint.winnow] for one text.
        seen: Hashes of the shingles of other texts.

    Returns:
        Inclusive `(first, last)` token indexes in text order, as `mask` for
        [NgramCounter.update][shingles.stats.NgramCounter.update].
    """
    ranges: list[tuple[int, int]] = []
    for shingle in shingles:
        if shingle.hash not in seen:
            continue
        if ranges and shingle.first <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], shingle.last))
        else:
            ranges.append((shingle.first, shingle.last))
    return ranges


def minhash(hashes: Iterable[int], num_perm: int = 128, seed: int = 0) -> Signature:
    """MinHash signature of a set of shingle hashes: for each of `num_perm` hash
    functions, the smallest value over the set.

    Hash function `i` maps `h` to the splitmix64 finalizer of `h ^ s_i`, where
    `s_i` is the `i`-th output of splitmix64 seeded with `seed`. An empty set
    gives `2^64 - 1` everywhere.

    Args:
        hashes: Shingle hashes, e.g. from
            [shingle_hashes][shingles.fingerprint.shingle_hashes].
        num_perm: Number of hash functions.
        seed: Seed of the hash functions.

    Returns:
        `num_perm` unsigned 64-bit values.
    """
    if num_perm < 1:
        raise ValueError(f"Invalid number of hash functions: {num_perm}")
    values = np.fromiter(set(hashes), dtype=np.uint64)
    seeds = _seeds(num_perm, seed)[:, None]
    signature = np.full(num_perm, _EMPTY, dtype=np.uint64)
    for i in range(0, len(values), _BATCH):
        mixed = _mix(seeds ^ values[i : i + _BATCH])
        np.minimum(signature, mixed.min(axis=1), out=signature)
    return signature


def similarity(a: Signature, b: Signature) -> float:
    """Jaccard similarity of two shingle sets, estimated from their MinHash
    signatures: the fraction of equal values. The standard error is
    `sqrt(s * (1 - s) / num_perm)`, 0.044 at `s = 0.5` with 128 values.

    Raises:
        ValueError: The signatures differ in length.
    """
    if a.shape != b.shape:
        raise ValueError(f"Can't compare signatures of shape {a.shape} and {b.shape}")
    return int(np.count_nonzero(a == b)) / len(a)


@dataclass(frozen=True)
class MinHashLSH:
    """MinHash signatures and locality sensitive hashing (LSH) keys for finding
    near-duplicate texts, e.g. forwarded emails, OCR variants of one scan or
    filled-in templates.

    Texts become candidates when they share a band key. For a Jaccard
    similarity `s` of their shingle sets that happens with probability
    `1 - (1 - s^rows)^bands`, which rises steeply around
    `(1 / bands)^(1 / rows)`: 0.71 for the default 16 bands of 8 rows. Confirm
    candidates with [similarity][shingles.fingerprint.similarity]. Keys carry
    the profile tag and every parameter, so keys made with other settings never
    match.

    Attributes:
        profile: Tokenizer profile.
        k: Shingle length in tokens.
        bands: Number of bands.
        rows: Values per band; signatures have `bands * rows` values.
        seed: Seed of the MinHash functions.

    Example:
        ```python
        lsh = MinHashLSH()
        buckets: dict[str, list[int]] = defaultdict(list)
        signatures = []
        for i, text in enumerate(texts):
            signature = lsh.signature(text)
            candidates: set[int] = set()
            for key in lsh.keys(signature):
                candidates.update(buckets[key])
                buckets[key].append(i)
            for j in sorted(candidates):
                if similarity(signatures[j], signature) >= 0.8:
                    print(i, "is a near-duplicate of", j)
            signatures.append(signature)
        ```
    """

    profile: Profile = FOLD_V1
    k: int = 5
    bands: int = 16
    rows: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.k < 1 or self.bands < 1 or self.rows < 1:
            raise ValueError(f"Invalid parameters: {self}")

    @cached_property
    def tag(self) -> str:
        """`{profile tag}.k{k}.b{bands}r{rows}.s{seed}`"""
        params = f"k{self.k}.b{self.bands}r{self.rows}.s{self.seed}"
        return f"{self.profile.tag}.{params}"

    def signature(self, text: str) -> Signature:
        """MinHash signature of the shingles of `text`."""
        forms = [t.form for t in tokenize(text, self.profile)]
        hashes = shingle_hashes(forms, self.k)
        return minhash(hashes, self.bands * self.rows, self.seed)

    def keys(self, signature: Signature) -> list[str]:
        """Band keys `lsh:{tag}:{band}:{16 hex digits}`, none for a text without
        tokens. The band hash is xxh3-64 (seed 0) of the band's values as
        little-endian unsigned 64-bit integers.

        Raises:
            ValueError: The signature doesn't have `bands * rows` values.
        """
        if signature.shape != (self.bands * self.rows,):
            raise ValueError(f"Invalid signature shape: {signature.shape}")
        if bool((signature == _EMPTY).all()):
            return []
        keys: list[str] = []
        for band in range(self.bands):
            values = signature[band * self.rows : (band + 1) * self.rows]
            digest = xxhash.xxh3_64_hexdigest(values.astype("<u8").tobytes())
            keys.append(f"lsh:{self.tag}:{band}:{digest}")
        return keys


@cache
def _seeds(num_perm: int, seed: int) -> Signature:
    seeds = []
    state = seed & _M64
    for _ in range(num_perm):
        state = (state + 0x9E3779B97F4A7C15) & _M64
        seeds.append(_mix_int(state))
    return np.array(seeds, dtype=np.uint64)


def _mix_int(z: int) -> int:
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def _mix(z: Signature) -> Signature:
    # the splitmix64 finalizer, in place; uint64 arithmetic wraps
    z ^= z >> np.uint64(30)
    z *= _MIX1
    z ^= z >> np.uint64(27)
    z *= _MIX2
    z ^= z >> np.uint64(31)
    return z
