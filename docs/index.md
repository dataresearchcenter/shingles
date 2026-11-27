# shingles

Document and corpus scale text primitives for the [OpenAleph](https://openaleph.org) stack: tokenization, sentence segmentation, chunking, fingerprinting, lemma hooks, streaming n-gram statistics and phrase matching. Every result carries `(start, end)` character offsets into the original text.

`shingles` complements [rigour](https://github.com/opensanctions/rigour), which normalizes short entity values (names, addresses, identifiers), with everything that works at document and corpus scale.

!!! warning
    The API is not stable yet and can change between 0.x releases.

## Modules

| Module | What it is for | Main API |
|---|---|---|
| [tokenize](reference/tokenize.md) | Words with offsets and normalized forms, the input of everything below | `tokenize`, `tokenize_forms`, `Profile`, `FOLD_V1` |
| [lemma](reference/lemma.md) | Profiles whose forms collapse inflections, per language (`shingles[lemma]`) | `profile_for` |
| [segment](reference/segment.md) | Paragraph and sentence spans | `paragraphs`, `sentences` |
| [chunk](reference/chunk.md) | Pieces up to a size budget, cut on paragraph and sentence boundaries, for embedding or NER | `chunk_text` |
| [match](reference/match.md) | Known phrases (names, terms) in a text, and masks to leave them out | `PhraseMatcher`, `phrase_patterns`, `phrase_mask` |
| [fingerprint](reference/fingerprint.md) | Cache keys, exact and near-duplicate texts, passages shared between texts | `exact`, `MinHashLSH`, `winnow`, `seen_mask` |
| [duplicates](reference/duplicates.md) | Near-duplicates and shared passages across a list of texts, held in memory | `near_duplicates`, `overlaps` |
| [stats](reference/stats.md) | N-gram counts over a corpus and collocation scores, e.g. to find the phrases to translate | `NgramCounter`, `token_breaks`, `score` |
| [normalize](reference/normalize.md) | The per-token normalizers profiles are made of | `Normalizer`, `ICU_FOLD` |

Import from the module you need, e.g. `from shingles.tokenize import tokenize`. `shingles` itself exports nothing, so a module only loads its own dependencies.

The [guide](guide.md) shows how they chain, the [command line](cli.md) runs them on text files.

## Concepts

**Offsets.** Spans are `[start, end)` codepoint offsets into the original text. Normalized forms never replace the text, so every result maps back to it, e.g. for highlighting.

**Forms and profiles.** A `Profile` splits text into tokens and normalizes each one into a form: `FOLD_V1` casefolds and transliterates ("Müller" -> `muller`, "Путина" -> `putina`), `profile_for("ru")` also lemmatizes ("Путина" -> `putin`). Matching, fingerprints and counts compare forms, so both sides of a comparison must use the same profile.

**Tags.** `Profile.tag` versions a profile's behaviour. Fingerprints, LSH keys and n-gram counts carry it, and a different tag means data from another profile or a changed dependency: rebuild it.

**Masks.** A mask is a list of inclusive `(first, last)` token index ranges. `phrase_mask` (known names) and `seen_mask` (passages seen in other texts) produce them, `NgramCounter.update` leaves them out, and consumers can use them to skip spans, e.g. not translating names or not embedding quoted replies again. Masks from several sources can be concatenated.
