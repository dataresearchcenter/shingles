# Command line

`shingles` runs every primitive on text from stdin or any [anystore](https://darc.li/docs/anystore) uri (`-i`, local paths, `s3://`, `http://`, ...) and writes to stdout or a uri (`-o`). Records are JSON lines, offsets are `[start, end)` codepoints into the input text.

Input is read as UTF-8 regardless of the locale: a leading byte order mark is skipped and not counted in offsets, invalid bytes become `U+FFFD`, and line breaks are kept as they are.

```bash
shingles --help
shingles <command> --help
```

## Options shared by most commands

`--lines` treats each input line (ending in `\n`, `\r\n` or `\r`) as a text of its own: offsets are relative to the line and every record gets a `line` number (from 0). Without it the whole input is one text.

`--lang` is an ISO 639-1 or 639-3 code. It selects the punkt model for sentence splitting and, together with `--lemma`, the lemmatizer (needs `shingles[lemma]`). Without `--lemma` tokens use `FOLD_V1`.

## Tokens

```bash
echo "Müller, Straße" | shingles tokenize
# {"form":"muller","original":"Müller","start":0,"end":6}
# {"form":"strasse","original":"Straße","start":8,"end":14}

echo "Владимира Путина" | shingles tokenize --forms --lang ru --lemma
# vladimir putin

shingles tag --lang ru --lemma
# fold1-ru.101e51b6.10950231
```

`--forms` writes only the forms, one line per text. `tag` shows the profile tag that fingerprints and n-gram counts carry.

## Sentences

```bash
shingles sentences -i report.txt --lang de
# {"start":0,"end":33,"text":"..."}
```

`--paragraphs` gives blank-line separated paragraphs instead. `text` is the raw span, line breaks included; `--squash` turns every run of whitespace into a single space and leaves all other characters alone, so that `jq -r .text` writes one sentence per line. `start` and `end` index the input either way.

## Chunks

```bash
shingles chunk -i report.txt --lang de --target-chars 1500 --max-chars 3000 --overlap-chars 100
# {"index":0,"start":0,"end":1482,"text":"..."}
```

Chunks cut on paragraph and sentence boundaries, as [chunk_text][shingles.chunk.chunk_text]. `text` is NFKC normalized with whitespace squashed, `start` and `end` index the input.

## Phrases

```bash
shingles match -p names.txt -i report.txt
# {"phrase":"european parliament","start":4,"end":23,"text":"European Parliament"}
```

`-p` holds one phrase per line, as written. `phrase` is the matched phrase in token forms. With `--gaps` the text between tokens must match too, ignoring whitespace: `Jane Doe` then doesn't match `Jane. Doe`, and `phrase` alternates forms and the text between them (`jane  doe`, `support @ microsoft . com`).

## Fingerprints

```bash
printf 'Müller, Straße!\nMULLER strasse\n' | shingles fingerprint --lines
# exact:fold1.29ba554e.e7e62b80:45bcb42df5c92267b2d9f5f6c1c02c20
# exact:fold1.29ba554e.e7e62b80:45bcb42df5c92267b2d9f5f6c1c02c20

shingles fingerprint --sentences --lang de -i report.txt
# {"start":0,"end":33,"fingerprint":"exact:fold1.29ba554e.e7e62b80:..."}
```

One fingerprint per text, or with `--sentences` one record per sentence.

## Shared passages and near-duplicates

```bash
shingles overlap -i mails.txt
# {"line":1,"start":16,"end":83,"text":"team, the quarterly budget report is attached and needs approval by"}

shingles neardup -i mails.txt --threshold 0.8
# {"line":1,"similar_to":0,"similarity":0.9296875}
```

Both read one text per line and compare each line with the lines before it. `overlap` reports the passages a line shares with earlier ones (winnowing, `-k` tokens per shingle, `--window` shingles per window), such as quoted replies. `neardup` reports earlier lines whose estimated Jaccard similarity reaches `--threshold` (MinHash with `--bands` x `--rows` values, LSH bands as candidates). It keeps every signature in memory, about 1 KB per line with the defaults.

## N-gram statistics

```bash
shingles count -i corpus.txt --lines --lang de --lemma --mask names.txt -o counts.tsv
shingles merge counts-1.tsv counts-2.tsv -o counts.tsv
shingles score -i counts.tsv --measure npmi --min-count 20 --limit 1000
# {"phrase":"frankfurt am main","score":0.993,"tf":32,"df":2}
```

`count` counts 1 to `-n` token n-grams, one document per text, never across sentences (`--no-sentences` turns that off) or phrases from `--mask`, and writes the TSV of [NgramCounter.save][shingles.stats.NgramCounter.save]. `merge` adds up counts of the same profile, e.g. of shards counted in parallel. `score` writes the collocation scores, best first.

## Chaining

Every command reads stdin and writes stdout by default, so they chain with pipes and with standard tools such as `jq`, `sort` and `xargs`.

Collocations of a corpus, one document per line:

```bash
shingles count -i corpus.txt --lines --lang de --lemma | shingles score --min-count 20 --limit 100
```

The same, counted in parallel shards and merged:

```bash
ls shards/*.txt | xargs -P 4 -I{} shingles count -i {} --lines -o {}.tsv
shingles merge shards/*.tsv | shingles score --min-count 20 --limit 100
```

Sentences that repeat within a document, one per line:

```bash
shingles sentences -i report.txt --lang de --squash | jq -r .text | sort | uniq -cd | sort -rn | head
```

Most frequent forms of a document:

```bash
shingles tokenize --forms -i report.txt | tr ' ' '\n' | sort | uniq -c | sort -rn | head
```

Lines without duplicates, keeping the first of each fingerprint:

```bash
shingles fingerprint --lines -i lines.txt | paste - lines.txt | awk -F'\t' '!seen[$1]++' | cut -f2-
```

Chunks of several documents, one per line (chunk text has no line breaks), then the chunks that repeat across them, nearly or in part:

```bash
for f in reports/*.txt; do shingles chunk -i "$f" --lang de | jq -r .text; done > chunks.txt
shingles neardup -i chunks.txt
shingles overlap -i chunks.txt
```
