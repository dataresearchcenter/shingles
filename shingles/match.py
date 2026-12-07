import json
from array import array
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Self, Sequence

import numpy as np
import numpy.typing as npt
import xxhash
from anystore.io import smart_open, smart_read, smart_write
from anystore.logic.uri import UriHandler
from anystore.types import Uri
from anystore.util import join_uri, path_from_uri

from shingles.normalize import _PUNCTUATION
from shingles.tokenize import FOLD_V1, Profile, tokenize, tokenize_forms
from shingles.types import Token

Keys = npt.NDArray[np.uint64]

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
# patterns hashed per numpy pass: bounds build memory besides the trie itself
_BATCH = 1 << 20
# pattern indexes are int32
_MAX_PATTERNS = 1 << 31
_KEYS = "keys.npy"
_VALUES = "values.npy"
_MANIFEST = "matcher.json"


@dataclass(frozen=True, slots=True)
class Match:
    """A phrase found in a token sequence.

    Attributes:
        pattern: Index of the matched pattern, in build order.
        first: Index of the first matched token.
        last: Index of the last matched token (inclusive).
        start: Offset of the match in the original text.
        end: Offset after the match in the original text.
    """

    pattern: int
    first: int
    last: int
    start: int
    end: int


class PhraseMatcher:
    """Matcher for phrases of normalized token forms.

    Matches are leftmost-longest, non-overlapping and aligned to whole tokens.
    Patterns and tokens must come from the same tokenizer profile.

    The phrases form a token trie, held as two sorted numpy arrays: the 64-bit
    keys of its nodes and, per node, the index of the pattern ending there (-1
    for none). A node's key mixes its parent's key with the xxh3-64 of its
    form. Memory is about 12 bytes per trie node, independent of how long the
    forms are.

    Exact up to 64-bit key collisions (about 1 build in 2,000 at 133M nodes).

    With `gaps`, the text between tokens must match too, minus whitespace;
    patterns alternate forms and that text ("support @ microsoft . com").

    Args:
        patterns: Phrases as token forms joined by single spaces, e.g. from
            [phrase_patterns][shingles.match.phrase_patterns]. Consumed once,
            so a generator avoids holding a second copy of large pattern lists.
        tag: Tag of the profile the patterns come from (`Profile.tag`), saved
            with the matcher.
        gaps: Match the text between tokens too.

    Raises:
        ValueError: A pattern is empty or has a leading, trailing or double
            space (with `gaps`: an empty form), or there are more than 2^31
            patterns.

    Example:
        ```python
        matcher = PhraseMatcher(["european parliament", "european council"])
        text = "The European Parliament and the European Council met."
        for m in matcher.find(tokenize(text)):
            print(m.pattern, text[m.start : m.end])
        ```
    """

    keys: Keys
    values: npt.NDArray[np.int32]
    tag: str
    gaps: bool

    def __init__(
        self, patterns: Iterable[str], tag: str = "", gaps: bool = False
    ) -> None:
        builder = PhraseMatcherBuilder(tag, gaps)
        for pattern in patterns:
            builder.add(pattern)
        built, _ = builder.finish()
        self.keys = built.keys
        self.values = built.values
        self.tag = tag
        self.gaps = gaps

    @classmethod
    def load(cls, uri: Uri, mmap: bool = True, tag: str | None = None) -> Self:
        """Load a matcher written by [save][shingles.match.PhraseMatcher.save].

        Args:
            uri: Directory of the saved matcher, local or remote.
            mmap: For a local `uri`, map the arrays read-only instead of
                reading them, so processes loading the same matcher share its
                memory.
            tag: If given, the profile tag the matcher must have been built
                with.

        Raises:
            ValueError: The matcher has another tag.
        """
        manifest = json.loads(smart_read(join_uri(uri, _MANIFEST), "rb"))
        if tag is not None and manifest["tag"] != tag:
            raise ValueError(f"Matcher tag {manifest['tag']!r} is not {tag!r}: {uri}")
        matcher = cls.__new__(cls)
        matcher.keys = load_array(join_uri(uri, _KEYS), mmap)
        matcher.values = load_array(join_uri(uri, _VALUES), mmap)
        matcher.tag = manifest["tag"]
        matcher.gaps = manifest["gaps"]
        return matcher

    def save(self, uri: Uri) -> None:
        """Write the matcher into directory `uri`: its arrays as `.npy` files
        and `matcher.json` with its settings. No process may have a matcher at
        `uri` loaded: a mapped one crashes when its files are overwritten."""
        save_array(join_uri(uri, _KEYS), self.keys)
        save_array(join_uri(uri, _VALUES), self.values)
        manifest = {"tag": self.tag, "gaps": self.gaps}
        smart_write(join_uri(uri, _MANIFEST), json.dumps(manifest).encode())

    def find(self, tokens: Sequence[Token], text: str | None = None) -> Iterator[Match]:
        """Find all pattern occurrences in `tokens`.

        Args:
            tokens: Tokens of one text, in text order.
            text: The text `tokens` come from, required with `gaps`.

        Returns:
            Matches in text order.

        Raises:
            ValueError: `text` is missing for a matcher with `gaps`.
        """
        if self.gaps and text is None:
            raise ValueError("A matcher with gaps needs the text")
        n = len(tokens)
        if not n or not self.keys.size:
            return
        forms = _keys([_hash(t.form) for t in tokens])
        steps = forms
        if text is not None and self.gaps:
            # after the first token of a match, each step also hashes the gap
            # before its token
            gaps = [
                _hash(_gap_key(text[a.end : b.start]))
                for a, b in zip(tokens, tokens[1:])
            ]
            steps = _node_key(_keys([0, *gaps]), forms)
        last_end = np.full(n, -1, np.int64)
        last_pattern = np.full(n, -1, np.int64)
        # walk the trie from every token at once, one token deeper per step
        starts = np.arange(n)
        node = np.zeros(n, np.uint64)
        top = self.keys.size - 1
        depth = 0
        while starts.size:
            node = _node_key(node, (steps if depth else forms)[starts + depth])
            i = np.minimum(np.searchsorted(self.keys, node), top)
            hit = self.keys[i] == node
            starts, node, i = starts[hit], node[hit], i[hit]
            pattern = self.values[i]
            ends = pattern >= 0
            last_end[starts[ends]] = starts[ends] + depth
            last_pattern[starts[ends]] = pattern[ends]
            depth += 1
            more = starts + depth < n
            starts, node = starts[more], node[more]
        free = 0
        for first in np.flatnonzero(last_end >= 0).tolist():
            if first >= free:
                last = int(last_end[first])
                pattern = int(last_pattern[first])
                yield Match(pattern, first, last, tokens[first].start, tokens[last].end)
                free = last + 1


class PhraseMatcherBuilder:
    """Builds a [PhraseMatcher][shingles.match.PhraseMatcher] from patterns
    added one at a time, e.g. while another pass over the data runs.

    Args:
        tag: Tag of the profile the patterns come from (`Profile.tag`).
        gaps: See [PhraseMatcher][shingles.match.PhraseMatcher].

    Example:
        ```python
        builder = PhraseMatcherBuilder(profile.tag)
        for name in names:
            builder.add(name)
        matcher, kept = builder.finish()
        ```
    """

    def __init__(self, tag: str = "", gaps: bool = False) -> None:
        self.tag = tag
        self.gaps = gaps
        self._batch: list[str] = []
        self._nodes: list[Keys] = []
        self._ends: list[Keys] = []
        self._count = 0
        self._finished = False

    def add(self, pattern: str) -> None:
        """Add a pattern (see [PhraseMatcher][shingles.match.PhraseMatcher]).
        Its index is the number of patterns added before it.

        Raises:
            ValueError: The pattern is invalid (see
                [PhraseMatcher][shingles.match.PhraseMatcher]), or 2^31
                patterns were added already.
            RuntimeError: The builder is finished.
        """
        if self._finished:
            raise RuntimeError("The builder is finished")
        if self.gaps:
            fields = pattern.split(" ")
            invalid = not len(fields) % 2 or not all(fields[0::2])
        else:
            invalid = not pattern or "  " in pattern
            invalid = invalid or pattern[0] == " " or pattern[-1] == " "
        if invalid:
            raise ValueError(f"Invalid pattern {self._count}: {pattern!r}")
        if self._count >= _MAX_PATTERNS:
            raise ValueError(f"More than {_MAX_PATTERNS} patterns")
        self._batch.append(pattern)
        self._count += 1
        if len(self._batch) >= _BATCH:
            self._flush()

    def finish(self) -> tuple[PhraseMatcher, npt.NDArray[np.int32]]:
        """Build the matcher. Equal patterns share one entry, the first one
        added wins. The builder can't be used afterwards.

        Returns:
            The matcher, and per added pattern the index of the pattern kept
                for it (its own index, or that of the first equal one).

        Raises:
            RuntimeError: The builder is finished.
        """
        if self._finished:
            raise RuntimeError("The builder is finished")
        self._finished = True
        self._flush()
        keys = np.concatenate(self._nodes) if self._nodes else _keys([])
        self._nodes = []
        keys.sort()
        if keys.size:
            keys = keys[np.concatenate(([True], keys[1:] != keys[:-1]))]
        values = np.full(keys.size, -1, np.int32)
        ends = np.concatenate(self._ends) if self._ends else _keys([])
        self._ends = []
        # positions in `ends` are pattern indexes; np.unique sorts stably for
        # return_index, so `first` is the first of equal patterns
        end_keys, first, inverse = np.unique(
            ends, return_index=True, return_inverse=True
        )
        del ends
        values[np.searchsorted(keys, end_keys)] = first
        matcher = PhraseMatcher.__new__(PhraseMatcher)
        matcher.keys = keys
        matcher.values = values
        matcher.tag = self.tag
        matcher.gaps = self.gaps
        return matcher, first[inverse].astype(np.int32)

    def _flush(self) -> None:
        if self._batch:
            nodes, ends = _trie(self._batch, self.gaps)
            self._nodes.append(nodes)
            self._ends.append(ends)
            self._batch = []


def _node_key(parent: Keys, form: Keys) -> Keys:
    # the splitmix64 finalizer of `parent * golden + form`; uint64 arithmetic
    # wraps. Saved matchers hold these keys: never change them
    z = parent * _GOLDEN + form
    z ^= z >> np.uint64(30)
    z *= _MIX1
    z ^= z >> np.uint64(27)
    z *= _MIX2
    z ^= z >> np.uint64(31)
    return z


def _trie(patterns: list[str], gaps: bool) -> tuple[Keys, Keys]:
    # unique node keys of `patterns` and the key of each pattern's last node
    flat = array("Q")
    flat_gaps = array("Q")
    lengths = array("I")
    for pattern in patterns:
        fields = pattern.split(" ")
        forms = fields[0::2] if gaps else fields
        flat.extend(map(_hash, forms))
        if gaps:
            flat_gaps.append(0)
            flat_gaps.extend(map(_hash, fields[1::2]))
        lengths.append(len(forms))
    forms_ = np.frombuffer(flat, np.uint64)
    steps = forms_
    if gaps:
        steps = _node_key(np.frombuffer(flat_gaps, np.uint64), forms_)
    sizes = np.frombuffer(lengths, np.uint32).astype(np.int64)
    offsets = np.cumsum(sizes) - sizes
    ends = np.zeros(sizes.size, np.uint64)
    levels: list[Keys] = []
    active = np.arange(sizes.size)
    node = np.zeros(sizes.size, np.uint64)
    depth = 0
    while active.size:
        node = _node_key(node, (steps if depth else forms_)[offsets[active] + depth])
        levels.append(np.unique(node))
        done = sizes[active] == depth + 1
        ends[active[done]] = node[done]
        active, node = active[~done], node[~done]
        depth += 1
    return np.unique(np.concatenate(levels)), ends


def load_array(uri: Uri, mmap: bool = True) -> npt.NDArray[Any]:
    """Read a `.npy` file, mapped read-only if local and `mmap`."""
    array: npt.NDArray[Any]
    if mmap and UriHandler(uri).is_local:
        array = np.load(path_from_uri(uri), mmap_mode="r")
    else:
        with smart_open(uri, "rb") as fh:
            array = np.load(fh)
    return array


def save_array(uri: Uri, array: npt.NDArray[Any]) -> None:
    """Write `array` as a `.npy` file."""
    with smart_open(uri, "wb") as fh:
        np.save(fh, array)


def _hash(form: str) -> int:
    return xxhash.xxh3_64_intdigest(form.encode("utf-8", "surrogatepass"))


def _keys(values: list[int]) -> Keys:
    return np.array(values, np.uint64)


def _gap_key(gap: str) -> str:
    # gap mode keys: saved matchers hold them, never change them
    return "".join(gap.split()).translate(_PUNCTUATION)


def phrase_patterns(
    phrases: Iterable[str], profile: Profile = FOLD_V1, gaps: bool = False
) -> list[str]:
    """[PhraseMatcher][shingles.match.PhraseMatcher] patterns for phrases as
    written, tokenized with `profile`.

    Args:
        phrases: Phrases in any form.
        profile: Tokenizer profile of the texts to match.
        gaps: Patterns for a matcher with `gaps`.

    Returns:
        Sorted unique patterns, without phrases that have no tokens.
    """
    if not gaps:
        return sorted({" ".join(tokenize_forms(p, profile)) for p in phrases} - {""})
    patterns = set()
    for phrase in phrases:
        tokens = tokenize(phrase, profile)
        fields = [t.form for t in tokens[:1]]
        for a, b in zip(tokens, tokens[1:]):
            fields += [_gap_key(phrase[a.end : b.start]), b.form]
        patterns.add(" ".join(fields))
    return sorted(patterns - {""})


def phrase_mask(
    tokens: Sequence[Token], phrases: Iterable[str], profile: Profile = FOLD_V1
) -> list[tuple[int, int]]:
    """Token ranges where any of `phrases` occurs, to leave out of counting,
    translating or vectorizing, e.g. the names a document mentions (ftm-analyze
    `peopleMentioned`) or known entities. Phrases are tokenized with `profile`,
    which must be the profile `tokens` come from: under a lemma profile the
    nominative "Анна Каренина" also finds "Анны Карениной".

    Args:
        tokens: Tokens of one text.
        phrases: Phrases as written, in any form.
        profile: Tokenizer profile of `tokens`.

    Returns:
        Inclusive `(first, last)` token indexes, in text order, as `mask` for
        [NgramCounter.update][shingles.stats.NgramCounter.update].

    Example:
        ```python
        tokens = tokenize(text, profile)
        mask = phrase_mask(tokens, entity.get("peopleMentioned"), profile)
        counter.update([t.form for t in tokens], breaks, mask)
        ```
    """
    patterns = phrase_patterns(phrases, profile)
    if not patterns or not tokens:
        return []
    return [(m.first, m.last) for m in PhraseMatcher(patterns).find(tokens)]
