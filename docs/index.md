# shingles

Document and corpus scale text primitives for the [OpenAleph](https://openaleph.org) stack: tokenization, sentence segmentation, chunking, fingerprinting, lemma hooks, streaming n-gram statistics and phrase matching. Every result carries `(start, end)` character offsets into the original text.

`shingles` complements [rigour](https://github.com/opensanctions/rigour), which normalizes short entity values (names, addresses, identifiers), with everything that works at document and corpus scale.

!!! warning
    Early development, no release yet. The API is not stable.
