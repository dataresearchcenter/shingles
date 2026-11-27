# Command line

`shingles` runs every primitive on text from stdin or any [anystore](https://darc.li/docs/anystore) uri (`-i`, local paths, `s3://`, `http://`, ...) and writes to stdout or a uri (`-o`). Records are JSON lines, offsets are `[start, end)` codepoints into the input text.

```bash
shingles --help
shingles <command> --help
```

## Options shared by most commands

`--lines` treats each input line as a text of its own: offsets are relative to the line and every record gets a `line` number (from 0). Without it the whole input is one text.

`--lang` is an ISO 639-1 or 639-3 code. It selects the punkt model for sentence splitting and, together with `--lemma`, the lemmatizer (needs `shingles[lemma]`). Without `--lemma` tokens use `FOLD_V1`.

## Tokens

```bash
echo "Müller, Straße" | shingles tokenize
# {"form":"muller","original":"Müller","start":0,"end":6}
# {"form":"strasse","original":"Straße","start":8,"end":14}

echo "Владимира Путина" | shingles tokenize --forms --lang ru --lemma
# vladimir putin

shingles tag --lang ru --lemma
# fold1-ru.5628e92c.93fc5e80
```

`--forms` writes only the forms, one line per text. `tag` shows the profile tag that fingerprints and n-gram counts carry.

## Sentences

```bash
shingles sentences -i report.txt --lang de
# {"start":0,"end":33,"text":"..."}
```

`--paragraphs` gives blank-line separated paragraphs instead.

## Phrases

```bash
shingles match -p names.txt -i report.txt
# {"phrase":"european parliament","start":4,"end":23,"text":"European Parliament"}
```

`-p` holds one phrase per line, as written. `phrase` is the matched phrase in token forms.

## Fingerprints

```bash
printf 'Müller, Straße!\nMULLER strasse\n' | shingles fingerprint --lines
# exact:fold1.d29730e4.11206f62:45bcb42df5c92267b2d9f5f6c1c02c20
# exact:fold1.d29730e4.11206f62:45bcb42df5c92267b2d9f5f6c1c02c20

shingles fingerprint --sentences --lang de -i report.txt
# {"start":0,"end":33,"fingerprint":"exact:fold1.d29730e4.11206f62:..."}
```

One fingerprint per text, or with `--sentences` one record per sentence.

## N-gram statistics

```bash
shingles count -i corpus.txt --lines --lang de --lemma --mask names.txt -o counts.tsv
shingles merge counts-1.tsv counts-2.tsv -o counts.tsv
shingles score -i counts.tsv --measure npmi --min-count 20 --limit 1000
# {"phrase":"frankfurt am main","score":0.993,"tf":32,"df":2}
```

`count` counts 1 to `-n` token n-grams, one document per text, never across sentences (`--no-sentences` turns that off) or phrases from `--mask`, and writes the TSV of [NgramCounter.save][shingles.stats.NgramCounter.save]. `merge` adds up counts of the same profile, e.g. of shards counted in parallel. `score` writes the collocation scores, best first.
