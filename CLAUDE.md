# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Behaviour rules for code agents

1. Don’t assume. Don’t hide confusion. Surface tradeoffs.
2. Minimum code that solves the problem. Nothing speculative.
3. Touch only what you must. Clean up only your own mess.
4. Define success criteria. Loop until verified.

## Conventions

- Keep docstrings and docs short, only the essentials; the audience is developers. No reasoning essays. Inline comments only where the code would surprise otherwise. Docstrings carry Args / Returns only for public API documented in `docs/` (rendered via mkdocstrings, see `docs/reference/`); keep their `Example(s):` sections.
- No section banners (`# --- ... ---`, `// --- ... ---`) in code or tests: a comment explains surprising code, it doesn't divide a file.
- Never use em-dashes (`—`) in prose (docstrings, comments, docs, commit messages, PR text). Use a normal hyphen (`-`) or restructure the sentence.
- In `docs/` markdown prose, keep each paragraph on a single line (do not hard-wrap; one line per paragraph, separated by blank lines). Code docstrings and comments wrap normally.
- Import at module top level. Use a function-local (inline) import only to break a genuine circular dependency; a type-only import belongs under `if TYPE_CHECKING:` instead.
- `__init__.py` files only re-export: imports, `__all__` and `__version__`, never logic (functions, classes, constants, setup code). Put the code in a module (e.g. `main.py`, as in `ftmq/query/main.py`) and re-export it from `__init__.py`.

## Environment

Use the virtualenv at `.venv` for all commands (`.venv/bin/python`, `.venv/bin/pytest`). Poetry manages dependencies (`make install` = `poetry install --with dev --all-extras`). normality (via rigour) requires PyICU, which builds from source: a fresh environment needs `libicu-dev pkg-config build-essential`.

## Common Commands

```bash
make install      # poetry install --with dev --all-extras
make test         # pytest with coverage
make lint         # flake8
make typecheck    # mypy --strict shingles
make pre-commit   # all pre-commit hooks (needs a git repo)
make release      # cz bump: version, CHANGELOG.md, tag vX.Y.Z (pushing the tag publishes to PyPI)
make documentation  # zensical build + putfs sync to darc.li/docs/shingles
```

## Project

`shingles` provides document and corpus scale text primitives: tokenization, sentence segmentation, chunking, fingerprinting, lemma hooks, streaming n-gram statistics and phrase matching. rigour covers short entity values (names, addresses, identifiers) and is used here for normalization and transliteration; everything at document and corpus scale lives here. The design and its rationale are in `DRAFT.md`.

Out of scope: machine translation, embeddings, NER, FollowTheMoney entities, and selection policy (which phrases to translate, which chunks to embed). Those belong to the consumers.

Consumers, in integration order: juditha (its offset-preserving tokenizer and Aho-Corasick matching move here), ftm-translate (gloss mode: corpus phrase table), ftm-vectorize (chunker, chunk fingerprints as embedding cache keys, frequency tables), ftm-analyze (shared chunking and segmentation, dedup of repeated text).

## Design rules

- Every function returns spans with `[start, end)` codepoint offsets into the original string.
- Normalization is versioned: a profile tag goes into every fingerprint and matcher, so a normalizer change can't silently break cache keys or pattern files.
- Streaming API (iterator in, iterator out), deterministic, no global state.
- Pure-Python reference implementation first, with columnar batch outputs where volume matters. A Rust core (maturin, following rigour's setup) may replace hot paths later behind the same API; the Python code then stays as fallback and test oracle.
- Language specific components are optional extras.
- `shingles/__init__.py` holds only `__version__`. Every module is independent and imported as `shingles.<module>`, so that using one doesn't load the dependencies of the others (numpy, nltk, anystore). `tests/test_package.py` checks that `import shingles` loads nothing else.

## Modules

| Module | Status | Purpose |
|---|---|---|
| `types` | done | `Token` (form, original, start, end), `Span` |
| `normalize` | done | `Normalizer` (rigour flags + optional `maybe_ascii`, memoized per surface form; with `ascii` the typographic apostrophes and hyphens U+2018, U+2019, U+2010, U+2011 become `'` and `-` in every script, before lemmatizing), `ICU_FOLD` |
| `tokenize` | done | `Profile`, `FOLD_V1` (words of `[\p{L}\p{N}_'-]` plus typographic apostrophes and hyphens, with combining marks inside, via the `regex` package), `tokenize`, `tokenize_forms`; per-surface form cache; `Profile.tag` (`{name}.{config}.{canary}`) versions a profile's behaviour |
| `canary` | done | `CANARY` text: tricky samples, every 31st codepoint of planes 0-3 and every codepoint of the Latin, Greek, Cyrillic, Armenian and Georgian blocks (the alphabets rigour transliterates letter by letter); profile tags hash the output on it |
| `match` | done | `PhraseMatcher`: token trie as two sorted numpy arrays (64-bit node keys, splitmix64 of parent key and xxh3-64 of the form; pattern index per node), built in batches by `PhraseMatcherBuilder` (`add` one pattern at a time, `finish` returns the matcher and per added pattern the index kept for it: equal patterns share the first one's), which `PhraseMatcher(patterns)` wraps, matched leftmost-longest by walking from every token at once (vectorized per depth), `Match` with token indexes and original offsets; rejects empty patterns and stray spaces (at `add`), more than 2^31 patterns, and use after `finish`. Exact up to 64-bit key collisions (documented odds). Opt-in `gaps=True` (matcher, builder, `phrase_patterns(..., gaps=True)`, `find(tokens, text)`): the text between tokens must equal the pattern's, whitespace removed and U+2018, U+2019, U+2010, U+2011 folded (`_gap_key`); patterns alternate forms and gap keys (`"jane  doe"`, `"support @ microsoft . com"`); after a match's first token each step hashes `_node_key(hash(gap key), hash(form))`; edges are not checked. Gap-mode keys are pinned too. Matcher and builder carry a profile `tag`. `save` / `load`: `keys.npy`, `values.npy` and `matcher.json` (tag) in a directory at any anystore uri; `load(tag=...)` checks the tag; mmapped when local (`load_array` / `save_array`). Built once at rest: consumers stop all readers, rebuild, then start new ones (saving over a loaded matcher crashes its readers; an interrupted save is redone by the operator). About 12 bytes per trie node: juditha's 64M names need 133M nodes. `tests/reference/juditha_v1.py` (ahocorasick-rs, dev dependency) is the parity oracle. `phrase_patterns(phrases, profile)` builds patterns from phrases as written. `phrase_mask(tokens, phrases, profile)`: token ranges of phrases the consumer passes in (names from NER, known entities) for `NgramCounter.update(mask=...)`; shingles doesn't detect names itself |
| `segment` | done | `paragraphs`, `sentences` (never cross paragraphs), `SentenceSplitter` protocol, `PunktSplitter` (nltk punkt per language, ISO 639-1/-3 codes, English fallback). |
| `lemma` | done | `Lemmatizer` protocol in `lemma/main.py` (`id` + `__call__`), plugged into `Normalizer` between rigour normalization and `maybe_ascii`. `[lemma]` extra: `lemma.russian.RussianLemmatizer` (pymorphy3, Russian letters only; knows names), `lemma.simple.SimplemmaLemmatizer` (54 languages incl. Ukrainian, output casefolded), `lemma.profiles.profile_for(lang)` picks the backend and returns one cached `fold1-{code}` profile per language, `FOLD_V1` for unsupported languages. Not re-exported from `shingles.lemma`, which `normalize` imports. The lemmatizer id (backend + dictionary version) is part of the profile tag |
| `stats` | done | `NgramCounter` (1..n-grams over token forms per document, TF + DF, never across `breaks` or `mask` ranges, gensim-style pruning above `max_terms`, `merge` for shards, TSV `save` / `load` with profile tag), `token_breaks` (sentence spans -> token indexes), `score` (NPMI or signed LLR, weakest binary split). Ranking and selection stay with consumers |
| `fingerprint` | done | `exact(text, profile)` / `exact_forms(forms, tag)`: `exact:{tag}:{xxh3-128 hex}` over the forms joined by single spaces. `shingle_hashes(forms, k)`: xxh3-64 per run of k forms (all forms for shorter texts). `winnow(tokens, k, window)` -> `Shingle(hash, first, last, start, end)` (robust winnowing), `seen_mask(shingles, seen)` -> token ranges shared with a consumer-held hash set. `minhash(hashes, num_perm, seed)` (numpy, splitmix64 finalizer of `h ^ s_i`), `similarity`, `MinHashLSH(profile, k, bands, rows, seed)` with `.tag`, `.signature(text)`, `.keys(signature)` -> `lsh:{tag}:{band}:{hex}`. All byte layouts pinned in `tests/test_fingerprint.py` |
| `duplicates` | done | In-memory compositions of the fingerprint primitives over a list of texts, each compared with the ones before it: `overlaps(texts, profile, k, window)` -> `Overlap(index, start, end, text)` (winnow + seen_mask), `near_duplicates(texts, lsh, threshold)` -> `NearDuplicate(index, similar_to, similarity)` (MinHash + LSH). The CLI `overlap` and `neardup` commands only format their output |
| `chunk` | done | `chunk_text(text, lang, target_chars, max_chars, overlap_chars, splitter)` -> `Chunk(text, index, start, end)`: port of ftm-vectorize's chunker (same names and defaults, drop-in), packs paragraphs, splits oversized ones on sentences, then words, then hard slices, overlaps by about one sentence; `text` is NFKC + squashed whitespace. `tests/reference/ftm_vectorize_chunking.py` is the frozen original, `tests/test_chunk.py` checks parity |
| `cli` | done | typer app `shingles` (`tag`, `tokenize`, `sentences`, `chunk`, `match`, `fingerprint`, `overlap`, `neardup`, `count`, `merge`, `score`) on text from stdin or anystore uris, JSON lines out, `--lines` for one text per line. `--lemma` needs the `[lemma]` extra, which `cli.py` imports optionally. Docs in `docs/cli.md` |

## Persisted behaviour

juditha stores `FOLD_V1` output (its automaton, a saved `PhraseMatcher`, and the index's `tokens` field), so any change to `FOLD_V1` or `PhraseMatcher` output requires rebuilding juditha stores; call it out in the changelog. Saved matchers hold `PhraseMatcher` node keys, pinned in `tests/test_match.py`: never change them. `tests/reference/juditha_v1.py` is a frozen copy of the juditha 4.8.1 tokenizer and matcher. `tests/test_tokenize.py` and `tests/test_match.py` compare against it (hypothesis, plus a sweep over every codepoint) for all text except the characters `FOLD_V1` handles differently on purpose: combining marks (kept inside words), typographic apostrophes and hyphens (word characters, folded to `'` and `-`), word characters whose normalization contains whitespace (removed from forms) and characters only the `regex` package's newer Unicode tables assign. Those get their own tests. Never edit the reference to make a test pass.

`Profile.tag` makes such changes visible: it hashes a profile's settings and its output on `CANARY`, so it changes when a rigour, regex or Unicode update changes tokenization, and stays put when an update changes nothing. `tests/test_tag.py` pins `FOLD_V1.tag`: when it fails after a dependency bump, tokenization changed. Update the pinned value deliberately and note in the changelog that juditha stores need a rebuild.

Consumers persist fingerprints: `exact` keys as cache and dedup keys, winnowing hashes and LSH keys in their indexes. `tests/test_fingerprint.py` pins every byte layout (shingle hashes, MinHash functions, band keys): never change them, add a new fingerprint kind instead.

`chunk_text` must keep producing ftm-vectorize's chunks, except for single `\r\n` line breaks, which ftm-vectorize wrongly treated as paragraph breaks. Never edit `tests/reference/ftm_vectorize_chunking.py` to make a test pass.

## Releases

Commit messages follow Conventional Commits; the commitizen `commit-msg` hook checks them, and `CHANGELOG.md` is generated from them by `make release`. A change that makes stored data stale (tags, fingerprints, juditha stores) carries a `BREAKING CHANGE:` footer saying what to rebuild, which is how it gets into the changelog.

## Testing

`make test` (or `.venv/bin/pytest`). If rigour fails to import with `ZoneInfoNotFoundError`, the environment has a POSIX `TZ` value (e.g. `CET-1`) that rigour passes to `ZoneInfo`: run with `TZ=UTC`.
