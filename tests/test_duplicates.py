from shingles.duplicates import NearDuplicate, Overlap, near_duplicates, overlaps
from shingles.fingerprint import MinHashLSH
from shingles.tokenize import FOLD_V1

MAILS = [
    "Hello team, the quarterly budget report is attached and needs approval by Friday.",
    "Thanks! > Hello team, the quarterly budget report is attached and needs approval by Friday.",
    "Something entirely different about a shipping company registered in Cyprus.",
    "The quick brown fox jumps over the lazy dog near the river bank today and tomorrow.",
    "The quick brown fox jumps over the lazy dog near the river bank today, and tomorrow!",
]


def test_overlaps():
    found = list(overlaps(iter(MAILS)))
    assert found == [
        Overlap(1, 16, 83, MAILS[1][16:83]),
        Overlap(4, 20, 63, "jumps over the lazy dog near the river bank"),
    ]
    assert "quarterly budget report" in found[0].text
    # with every shingle selected the passage is the whole quoted mail
    quoted, _ = overlaps(MAILS, FOLD_V1, k=5, window=1)
    assert quoted.text == MAILS[0].rstrip(".")
    assert list(overlaps([])) == list(overlaps(["", "...", "one two"])) == []


def test_near_duplicates():
    found = list(near_duplicates(iter(MAILS), threshold=0.5))
    assert [(d.index, d.similar_to) for d in found] == [(1, 0), (4, 3)]
    assert found[1] == NearDuplicate(4, 3, 1.0)
    assert 0.5 <= found[0].similarity < 1
    assert [d.index for d in near_duplicates(MAILS, threshold=0.95)] == [4]
    # signatures of one value agree or don't
    coarse = MinHashLSH(k=2, bands=1, rows=1)
    assert {d.similarity for d in near_duplicates(MAILS, coarse, 0.1)} == {1.0}
    # texts without tokens never match each other
    assert list(near_duplicates(["", "...", ""], threshold=0)) == []
