import heapq
from typing import Annotated, Any, Iterable, Iterator, Literal

import typer
from anystore.cli import ErrorHandler
from anystore.io import Writer, logged_items, smart_open, smart_stream
from anystore.logging import configure_logging, get_logger
from anystore.settings import Settings
from rich import print

from shingles import __version__
from shingles.fingerprint import exact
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
) -> None:
    """Sentences as JSON lines (`start`, `end`, `text`)."""
    with ErrorHandler():
        _write_rows(
            o,
            (
                _row(n, start=start, end=end, text=text[start:end])
                for n, text in _texts(i, lines)
                for start, end in (
                    paragraphs(text) if by_paragraph else sentences(text, lang)
                )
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
    if not lines:
        with smart_open(uri, "r") as fh:
            yield None, fh.read()
        return
    for n, line in enumerate(smart_stream(uri, mode="r")):
        yield n, line.rstrip("\r\n")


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
