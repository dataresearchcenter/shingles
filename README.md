[![Docs](https://img.shields.io/badge/docs-live-brightgreen)](https://darc.li/docs/shingles/)
[![shingles on pypi](https://img.shields.io/pypi/v/shingles)](https://pypi.org/project/shingles/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/shingles)](https://pypi.org/project/shingles/)
[![Python test and package](https://github.com/dataresearchcenter/shingles/actions/workflows/python.yml/badge.svg)](https://github.com/dataresearchcenter/shingles/actions/workflows/python.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Coverage Status](https://coveralls.io/repos/github/dataresearchcenter/shingles/badge.svg?branch=main)](https://coveralls.io/github/dataresearchcenter/shingles?branch=main)
[![AGPLv3+ License](https://img.shields.io/pypi/l/shingles)](./LICENSE)

# shingles

Document and corpus scale text primitives for the [OpenAleph](https://openaleph.org) stack: tokenization, sentence segmentation, chunking, fingerprinting, lemma hooks, streaming n-gram statistics and phrase matching. Every result carries `(start, end)` character offsets into the original text.

`shingles` complements [rigour](https://github.com/opensanctions/rigour), which normalizes short entity values (names, addresses, identifiers), with everything that works at document and corpus scale. It is used by [juditha](https://github.com/dataresearchcenter/juditha), [ftm-translate](https://github.com/openaleph/ftm-translate), [ftm-vectorize](https://github.com/openaleph/ftm-vectorize) and [ftm-analyze](https://github.com/openaleph/ftm-analyze).

## Installation

```bash
pip install shingles
```

Lemmatization is an extra: `pip install "shingles[lemma]"`. See the [documentation](https://darc.li/docs/shingles/) for a guide and the command line.

## Design rules

- Every function returns spans with `(start, end)` character offsets into the original text.
- Normalization is versioned, and the version goes into every fingerprint, so changing the normalizer can't silently break cache keys.
- Texts are processed one at a time, so a corpus streams through. Results are deterministic, and the only module state is caches.
- Language specific components are optional extras.

## License

`shingles` is licensed under the [GNU Affero General Public License 3.0 or later](./LICENSE) and developed at the [Data and Research Center - DARC](https://dataresearchcenter.org).
