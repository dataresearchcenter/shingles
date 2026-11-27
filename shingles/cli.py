import heapq
import io
from collections import defaultdict
from typing import Annotated, Any, Iterable, Iterator, Literal

import typer
from anystore.cli import ErrorHandler
from anystore.io import Writer, logged_items, smart_open
from anystore.logging import configure_logging, get_logger
from anystore.settings import Settings
from rich import print

from shingles import __version__
from shingles.chunk import chunk_text
from shingles.fingerprint import (
    MinHashLSH,
    Signature,
    exact,
    seen_mask,
    similarity,
    winnow,
)
from shingles.match import PhraseMatcher, phrase_patterns
from shingles.segment import paragraphs, sentences
from shingles.stats import NgramCounter, score, token_breaks
from shingles.tokenize import FOLD_V1, Profile, tokenize

try:
    from shingles.lemma.profiles import profile_for

    _LEMMA = True
except ImportError:  # the lemma extra is not installed
    _LEMMA = False

settings = Settings()
log = get_logger(__name__)
cli = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=settings.debug)

In = Annotated[str, typer.Option("-i", help="Input uri, default stdin")]
Out = Annotated[str, typer.Option("-o", help="Output uri, default stdout")]
Lang = Annotated[
    str | None,
    typer.Option(
        help="ISO 639-1 or 639-3 code: punkt model and, with --lemma, lemmatizer"
    ),
]
Lemma = Annotated[
    bool, typer.Option(help="Lemmatize tokens (shingles[lemma], needs --lang)")
]
Lines = Annotated[bool, typer.Option(help="Each input line is a text of its own")]


@cli.callback(invoke_without_command=True)
def cli_shingles(
    version: Annotated[bool, typer.Option("--version", help="Show version")] = False,
) -> None:
    if version:
        print(__version__)
        raise typer.Exit()
    configure_logging()


@cli.command("tag")
def cli_tag(lang: Lang = None, lemma: Lemma = False) -> None:
    """Show the tag of the tokenizer profile."""
    typer.echo(_profile(lang, lemma).tag)


@cli.command("tokenize")
def cli_tokenize(
    i: In = "-",
    o: Out = "-",
    lang: Lang = None,
    lemma: Lemma = False,
    lines: Lines = False,
    forms: Annotated[
        bool, typer.Option(help="Only the forms, one line per text, space separated")
    ] = False,
) -> None:
    """Tokens as JSON lines (`form`, `original`, `start`, `end`)."""
    with ErrorHandler():
        profile = _profile(lang, lemma)
        texts = ((n, tokenize(text, profile)) for n, text in _texts(i, lines))
        if forms:
            _write_lines(o, (" ".join(t.form for t in tokens) for _, tokens in texts))
        else:
            _write_rows(
                o,
                (
                    _row(n, form=t.form, original=t.original, start=t.start, end=t.end)
                    for n, tokens in texts
                    for t in tokens
                ),
            )


@cli.command("sentences")
def cli_sentences(
    i: In = "-",
    o: Out = "-",
    lang: Lang = None,
    lines: Lines = False,
    by_paragraph: Annotated[
        bool, typer.Option("--paragraphs", help="Paragraphs instead of sentences")
    ] = False,
    squash: Annotated[
        bool,
        typer.Option(help="Squash whitespace runs in `text` to one space"),
    ] = False,
) -> None:
    """Sentences as JSON lines (`start`, `end`, `text`)."""
    with ErrorHandler():
        _write_rows(
            o,
            (
                _row(n, start=start, end=end, text=_text(text[start:end], squash))
                for n, text in _texts(i, lines)
                for start, end in (
                    paragraphs(text) if by_paragraph else sentences(text, lang)
                )
            ),
        )


@cli.command("chunk")
def cli_chunk(
    i: In = "-",
    o: Out = "-",
    lang: Lang = None,
    lines: Lines = False,
    target_chars: Annotated[
        int, typer.Option(help="Size to pack paragraphs and sentences up to")
    ] = 1500,
    max_chars: Annotated[int, typer.Option(help="Largest paragraph kept whole")] = 3000,
    overlap_chars: Annotated[
        int, typer.Option(help="Approximate overlap of consecutive chunks")
    ] = 100,
) -> None:
    """Chunks on paragraph and sentence boundaries as JSON lines (`index`,
    `start`, `end`, `text`), `text` with whitespace squashed."""
    with ErrorHandler():
        _write_rows(
            o,
            (
                _row(n, index=c.index, start=c.start, end=c.end, text=c.text)
                for n, text in _texts(i, lines)
                for c in chunk_text(text, lang, target_chars, max_chars, overlap_chars)
            ),
        )


@cli.command("match")
def cli_match(
    phrases: Annotated[
        str, typer.Option("-p", "--phrases", help="Phrases uri, one per line")
    ],
    i: In = "-",
    o: Out = "-",
    lang: Lang = None,
    lemma: Lemma = False,
    lines: Lines = False,
) -> None:
    """Occurrences of phrases as JSON lines (`phrase`, `start`, `end`, `text`),
    `phrase` in token forms."""
    with ErrorHandler():
        profile = _profile(lang, lemma)
        patterns = phrase_patterns((p for _, p in _texts(phrases, True)), profile)
        matcher = PhraseMatcher(patterns)
        _write_rows(
            o,
            (
                _row(
                    n,
                    phrase=patterns[m.pattern],
                    start=m.start,
                    end=m.end,
                    text=text[m.start : m.end],
                )
                for n, text in _texts(i, lines)
                for m in matcher.find(tokenize(text, profile))
            ),
        )


@cli.command("fingerprint")
def cli_fingerprint(
    i: In = "-",
    o: Out = "-",
    lang: Lang = None,
    lemma: Lemma = False,
    lines: Lines = False,
    by_sentence: Annotated[
        bool,
        typer.Option(
            "--sentences",
            help="Each sentence, as JSON lines (`start`, `end`, `fingerprint`)",
        ),
    ] = False,
) -> None:
    """Exact fingerprint, one line per text."""
    with ErrorHandler():
        profile = _profile(lang, lemma)
        if not by_sentence:
            _write_lines(o, (exact(text, profile) for _, text in _texts(i, lines)))
            return
        _write_rows(
            o,
            (
                _row(
                    n, start=start, end=end, fingerprint=exact(text[start:end], profile)
                )
                for n, text in _texts(i, lines)
                for start, end in sentences(text, lang)
            ),
        )


@cli.command("overlap")
def cli_overlap(
    i: In = "-",
    o: Out = "-",
    lang: Lang = None,
    lemma: Lemma = False,
    k: Annotated[int, typer.Option("-k", help="Shingle length in tokens")] = 5,
    window: Annotated[int, typer.Option(help="Shingles per window")] = 5,
) -> None:
    """Passages each input line shares with earlier lines (winnowing), as JSON
    lines (`line`, `start`, `end`, `text`). One text per line."""
    with ErrorHandler():
        profile = _profile(lang, lemma)
        texts = (text for _, text in _texts(i, True))
        _write_rows(o, _overlaps(texts, profile, k, window))


@cli.command("neardup")
def cli_neardup(
    i: In = "-",
    o: Out = "-",
    lang: Lang = None,
    lemma: Lemma = False,
    k: Annotated[int, typer.Option("-k", help="Shingle length in tokens")] = 5,
    bands: Annotated[int, typer.Option(help="LSH bands")] = 16,
    rows: Annotated[int, typer.Option(help="MinHash values per band")] = 8,
    threshold: Annotated[
        float, typer.Option(help="Least estimated Jaccard similarity")
    ] = 0.8,
) -> None:
    """Near-duplicates of earlier input lines (MinHash + LSH), as JSON lines
    (`line`, `similar_to`, `similarity`). One text per line; signatures stay in
    memory (1 KB per line by default)."""
    with ErrorHandler():
        lsh = MinHashLSH(_profile(lang, lemma), k, bands, rows)
        texts = (text for _, text in _texts(i, True))
        _write_rows(o, _near_duplicates(texts, lsh, threshold))


@cli.command("count")
def cli_count(
    i: In = "-",
    o: Out = "-",
    lang: Lang = None,
    lemma: Lemma = False,
    lines: Lines = False,
    n: Annotated[int, typer.Option("-n", help="Longest n-gram, in tokens")] = 3,
    max_terms: Annotated[
        int, typer.Option(help="Distinct n-grams to hold before pruning")
    ] = 5_000_000,
    by_sentence: Annotated[
        bool,
        typer.Option("--sentences/--no-sentences", help="Never count across sentences"),
    ] = True,
    mask: Annotated[
        str | None,
        typer.Option(help="Uri of phrases to leave out (e.g. names), one per line"),
    ] = None,
) -> None:
    """Count n-grams, one document per text, as TSV (`forms`, `tf`, `df`)."""
    with ErrorHandler():
        profile = _profile(lang, lemma)
        counter = NgramCounter(n, max_terms, profile.tag)
        masker = None
        if mask:
            masker = PhraseMatcher(
                phrase_patterns((p for _, p in _texts(mask, True)), profile)
            )
        texts = logged_items(
            _texts(i, lines), "Count", item_name="Document", logger=log
        )
        for _, text in texts:
            tokens = tokenize(text, profile)
            breaks = token_breaks(tokens, sentences(text, lang)) if by_sentence else []
            masked = [(m.first, m.last) for m in masker.find(tokens)] if masker else []
            counter.update([t.form for t in tokens], breaks, masked)
        counter.save(o)


@cli.command("merge")
def cli_merge(
    uris: Annotated[list[str], typer.Argument(help="Counts from `shingles count`")],
    o: Out = "-",
) -> None:
    """Merge n-gram counts of the same profile, e.g. of shards."""
    with ErrorHandler():
        counter = NgramCounter.load(uris[0])
        for uri in uris[1:]:
            counter.merge(NgramCounter.load(uri))
        counter.save(o)


@cli.command("score")
def cli_score(
    i: Annotated[str, typer.Option("-i", help="Counts uri, default stdin")] = "-",
    o: Out = "-",
    measure: Annotated[
        Literal["npmi", "llr"], typer.Option(help="Collocation measure")
    ] = "npmi",
    min_count: Annotated[int, typer.Option(help="Skip n-grams counted less often")] = 5,
    limit: Annotated[int | None, typer.Option(help="Only the best scored")] = None,
) -> None:
    """Collocation scores of counted n-grams as JSON lines (`phrase`, `score`,
    `tf`, `df`), best first."""
    with ErrorHandler():
        phrases = score(NgramCounter.load(i), measure, min_count)
        if limit is None:
            best = sorted(phrases, key=lambda p: p.score, reverse=True)
        else:
            best = heapq.nlargest(limit, phrases, key=lambda p: p.score)
        _write_rows(
            o,
            (
                {"phrase": " ".join(p.forms), "score": p.score, "tf": p.tf, "df": p.df}
                for p in best
            ),
        )


def _profile(lang: str | None, lemma: bool) -> Profile:
    if not lemma:
        return FOLD_V1
    if not _LEMMA:
        raise typer.BadParameter(
            "needs the lemma extra: pip install 'shingles[lemma]'", param_hint="--lemma"
        )
    if not lang:
        raise typer.BadParameter("needs --lang", param_hint="--lemma")
    profile = profile_for(lang)
    if profile is FOLD_V1:
        log.warning("No lemmatizer for this language", lang=lang)
    return profile


def _texts(uri: str, lines: bool) -> Iterator[tuple[int | None, str]]:
    """The input as one text, or each line as a text with its line number."""
    with smart_open(uri, "rb") as fh:
        # utf-8 whatever the locale; newline="" splits lines on "\r", "\n" and
        # "\r\n" but keeps them, so offsets index the input
        text = io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace", newline="")
        if not lines:
            yield None, text.read()
            return
        for n, line in enumerate(text):
            yield n, line.rstrip("\r\n")


def _overlaps(
    texts: Iterable[str], profile: Profile, k: int, window: int
) -> Iterator[dict[str, Any]]:
    seen: set[int] = set()
    for n, text in enumerate(texts):
        tokens = tokenize(text, profile)
        shingles = winnow(tokens, k, window)
        for first, last in seen_mask(shingles, seen):
            start, end = tokens[first].start, tokens[last].end
            yield {"line": n, "start": start, "end": end, "text": text[start:end]}
        seen.update(s.hash for s in shingles)


def _near_duplicates(
    texts: Iterable[str], lsh: MinHashLSH, threshold: float
) -> Iterator[dict[str, Any]]:
    buckets: defaultdict[str, list[int]] = defaultdict(list)
    signatures: dict[int, Signature] = {}
    for n, text in enumerate(texts):
        signature = lsh.signature(text)
        candidates: set[int] = set()
        for key in lsh.keys(signature):
            candidates.update(buckets[key])
            buckets[key].append(n)
        for m in sorted(candidates):
            score = similarity(signatures[m], signature)
            if score >= threshold:
                yield {"line": n, "similar_to": m, "similarity": score}
        signatures[n] = signature


def _text(text: str, squash: bool) -> str:
    return " ".join(text.split()) if squash else text


def _row(line: int | None, **data: Any) -> dict[str, Any]:
    return data if line is None else {"line": line, **data}


def _write_rows(uri: str, rows: Iterable[dict[str, Any]]) -> None:
    with Writer(uri) as writer:
        for row in rows:
            writer.write(row)


def _write_lines(uri: str, lines: Iterable[str]) -> None:
    with smart_open(uri, "wb") as fh:
        for line in lines:
            fh.write(f"{line}\n".encode())
