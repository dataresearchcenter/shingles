# Quickstart

## Installation

Requires Python 3.11 or later.

```bash
pip install shingles
```

Lemmatization is an extra: `pip install "shingles[lemma]"` adds pymorphy3 (Russian) and simplemma (54 other languages), used through `shingles.lemma.profiles.profile_for(lang)`.

The [guide](guide.md) shows how the modules chain. The `shingles` command runs every primitive on text from stdin or a uri, see [Command line](cli.md).
