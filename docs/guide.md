# Guide

How the modules chain into the tasks they were built for. The examples use a Russian corpus; any language works, and `FOLD_V1` (no lemmas) works without the `lemma` extra.

## Pick a profile

```python
from shingles import tokenize
from shingles.lemma.profiles import profile_for

profile = profile_for("ru")  # FOLD_V1 for languages without a lemmatizer
tokens = tokenize(text, profile)
[t.form for t in tokens]  # ["nalogovy", "sluzhba", "provesti", ...]
profile.tag  # "fold1-ru.5628e92c.93fc5e80", store it with anything derived
```

Use one profile per corpus and language, and the same one for everything you compare: the phrases you match, the texts you fingerprint, the documents you count.

## Phrases worth translating

Count n-grams over the corpus and score them as collocations, leaving out names and text already counted elsewhere (quoted replies, boilerplate):

```python
import heapq

from shingles import phrase_mask, tokenize
from shingles.fingerprint import seen_mask, winnow
from shingles.segment import sentences
from shingles.stats import NgramCounter, score, token_breaks

counter = NgramCounter(n=3, tag=profile.tag)
seen: set[int] = set()
for text, names in documents:  # names e.g. from NER (`peopleMentioned`)
    tokens = tokenize(text, profile)
    shingles = winnow(tokens)
    breaks = token_breaks(tokens, sentences(text, "ru"))
    mask = phrase_mask(tokens, names, profile) + seen_mask(shingles, seen)
    seen.update(s.hash for s in shingles)
    counter.update([t.form for t in tokens], breaks, mask)
counter.save("counts.tsv")

phrases = score(NgramCounter.load("counts.tsv"), "npmi", min_count=20)
top = heapq.nlargest(1000, phrases, key=lambda p: p.score)
```

`breaks` keeps n-grams inside sentences. Counters of corpus shards merge with `counter.merge(other)` if their tags are equal. `score` leaves ranking and selection to you: NPMI favours fixed expressions, LLR frequent ones.

## Cache keys

`exact` gives the same key to texts that differ only in whitespace, punctuation, case or accents, and under a lemma profile in inflection. Key a translation cache by sentence, where repeats are common:

```python
from shingles.fingerprint import exact

for start, end in sentences(text, "ru"):
    sentence = text[start:end]
    key = exact(sentence, profile)
    if key not in cache:
        cache[key] = translate(sentence)
```

Key an embedding cache by chunk:

```python
from shingles.chunk import chunk_text

for chunk in chunk_text(text, "ru"):
    key = exact(chunk.text)
    vector = cache.get(key) or embed(chunk.text)
    raw = text[chunk.start : chunk.end]  # the original span
```

## Duplicates

Exact duplicates share an `exact` key. Near-duplicate documents (forwarded mails, OCR variants of one scan, filled-in templates) share LSH band keys; confirm the candidates with `similarity`:

```python
from collections import defaultdict

from shingles.fingerprint import MinHashLSH, similarity

lsh = MinHashLSH(profile)
buckets: dict[str, list[int]] = defaultdict(list)  # or an anystore store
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

Passages shared by otherwise different texts (quoted replies, copied sections) come from `winnow` and `seen_mask`, as in the counting loop above: `seen_mask` returns the token ranges whose fingerprints are in `seen`, `tokens[first].start` to `tokens[last].end` in characters.

## Known phrases

For one list of phrases, e.g. a watchlist, build the matcher once and run it over every text:

```python
from shingles import PhraseMatcher, phrase_patterns

patterns = phrase_patterns(names, profile)
matcher = PhraseMatcher(patterns)
for m in matcher.find(tokenize(text, profile)):
    print(patterns[m.pattern], text[m.start : m.end])  # anna karenin Анны Карениной
```

`phrase_mask(tokens, phrases, profile)` does the same for a few phrases that differ per text, and returns a mask.
