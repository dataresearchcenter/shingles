import orjson
import pytest
from typer.testing import CliRunner

from shingles import __version__, cli
from shingles.cli import cli as app
from shingles.fingerprint import exact
from shingles.stats import NgramCounter
from shingles.tokenize import FOLD_V1

runner = CliRunner()


def _invoke(*args, input=None):
    res = runner.invoke(app, list(args), input=input)
    assert res.exit_code == 0, res.output
    return res.stdout


def _rows(stdout):
    return [orjson.loads(line) for line in stdout.splitlines()]


def test_cli_base():
    assert runner.invoke(app, "--help").exit_code == 0
    assert _invoke("--version").strip() == __version__
    assert _invoke("tag").strip() == FOLD_V1.tag


def test_cli_tokenize():
    rows = _rows(_invoke("tokenize", input="Müller, Straße"))
    assert rows == [
        {"form": "muller", "original": "Müller", "start": 0, "end": 6},
        {"form": "strasse", "original": "Straße", "start": 8, "end": 14},
    ]
    assert _invoke("tokenize", "--forms", input="Müller, Straße") == "muller strasse\n"
    out = _invoke("tokenize", "--forms", "--lines", input="A b\n\nC\n")
    assert out == "a b\n\nc\n"
    rows = _rows(_invoke("tokenize", "--lines", input="a\nb c\n"))
    assert [(r["line"], r["form"], r["start"]) for r in rows] == [
        (0, "a", 0),
        (1, "b", 0),
        (1, "c", 2),
    ]


def test_cli_sentences():
    text = "Erster Satz. Zweiter Satz.\n\nAbsatz."
    rows = _rows(_invoke("sentences", "--lang", "de", input=text))
    assert [r["text"] for r in rows] == ["Erster Satz.", "Zweiter Satz.", "Absatz."]
    assert all(text[r["start"] : r["end"]] == r["text"] for r in rows)
    rows = _rows(_invoke("sentences", "--paragraphs", input=text))
    assert [r["text"] for r in rows] == ["Erster Satz. Zweiter Satz.", "Absatz."]
    text = "Ein hart\r\numbrochener  Satz. Noch\neiner."
    raw = _rows(_invoke("sentences", input=text))
    assert [r["text"] for r in raw] == [
        "Ein hart\r\numbrochener  Satz.",
        "Noch\neiner.",
    ]
    assert all(text[r["start"] : r["end"]] == r["text"] for r in raw)
    rows = _rows(_invoke("sentences", "--squash", input=text))
    assert [r["text"] for r in rows] == ["Ein hart umbrochener Satz.", "Noch einer."]
    assert [(r["start"], r["end"]) for r in rows] == [(0, 28), (29, 40)]
    # only whitespace: zero-width non-joiner and space stay
    text = "Ein\u200cWort,\u00a0\u200bzwei\n Wörter."
    rows = _rows(_invoke("sentences", "--squash", input=text))
    assert [r["text"] for r in rows] == ["Ein\u200cWort, \u200bzwei Wörter."]


def test_cli_input(tmp_path):
    path = tmp_path / "text.txt"
    text = "Ein hart\r\numbrochener  Satz. Noch\reiner."
    path.write_bytes(text.encode())
    rows = _rows(_invoke("sentences", "-i", str(path)))
    assert [(r["start"], r["end"]) for r in rows] == [(0, 28), (29, 40)]
    assert all(text[r["start"] : r["end"]] == r["text"] for r in rows)
    lines = b"A.\rB.\r\nC.\n"
    path.write_bytes(lines)
    for args, input in ((("-i", str(path)), None), ((), lines)):
        rows = _rows(_invoke("sentences", "--lines", *args, input=input))
        assert [(r["line"], r["text"], r["end"]) for r in rows] == [
            (0, "A.", 2),
            (1, "B.", 2),
            (2, "C.", 2),
        ]
    # a byte order mark is not part of the text
    rows = _rows(_invoke("sentences", input=b"\xef\xbb\xbfHello world.\n"))
    assert rows == [{"start": 0, "end": 12, "text": "Hello world."}]
    rows = _rows(_invoke("sentences", "--lines", input=b"good\nM\xfcller here\n"))
    assert [r["text"] for r in rows] == ["good", "M\ufffdller here"]


def test_cli_match(tmp_path):
    phrases = tmp_path / "phrases.txt"
    phrases.write_text("European Parliament\neuropean council\n\n")
    text = "The European Parliament and the EUROPEAN COUNCIL met."
    rows = _rows(_invoke("match", "-p", str(phrases), input=text))
    assert rows == [
        {
            "phrase": "european parliament",
            "start": 4,
            "end": 23,
            "text": "European Parliament",
        },
        {
            "phrase": "european council",
            "start": 32,
            "end": 48,
            "text": "EUROPEAN COUNCIL",
        },
    ]
    phrases.write_bytes(b"European Parliament\reuropean council\r")
    assert _rows(_invoke("match", "-p", str(phrases), input=text)) == rows
    rows = _rows(_invoke("match", "-p", str(phrases), "--lines", input=f"x\n{text}\n"))
    assert [r["line"] for r in rows] == [1, 1]
    phrases.write_text("Jane Doe\nJane\n")
    text = "Jane Doe met Jane. Doe"
    rows = _rows(_invoke("match", "-p", str(phrases), "--gaps", input=text))
    assert [(r["phrase"], r["text"]) for r in rows] == [
        ("jane  doe", "Jane Doe"),
        ("jane", "Jane"),
    ]


def test_cli_fingerprint():
    out = _invoke("fingerprint", input="Müller, Straße!")
    assert out == f"{exact('Müller Straße')}\n"
    out = _invoke(
        "fingerprint", "--lines", input="Müller, Straße!\nMULLER strasse\n\nb\n"
    )
    keys = out.splitlines()
    assert len(keys) == 4 and keys[0] == keys[1] and keys[2] == exact("")
    text = "One sentence. Another one."
    rows = _rows(_invoke("fingerprint", "--sentences", input=text))
    assert [(r["start"], r["end"]) for r in rows] == [(0, 13), (14, 26)]
    assert rows[0]["fingerprint"] == exact("one sentence")


def test_cli_count_merge_score(tmp_path):
    docs = "new york is big. new york city.\nin new york\nyork\n"
    a, b, ab = tmp_path / "a.tsv", tmp_path / "b.tsv", tmp_path / "ab.tsv"
    _invoke("count", "--lines", "-n", "2", "-o", str(a), input=docs)
    counter = NgramCounter.load(a)
    assert counter.docs == 3 and counter.tag == FOLD_V1.tag
    assert counter.tf[("new", "york")] == 3 and counter.df[("new", "york")] == 2
    assert ("big", "new") not in counter.tf
    _invoke("count", "--no-sentences", "-n", "2", "-o", str(b), input=docs)
    assert ("big", "new") in NgramCounter.load(b).tf

    names = tmp_path / "names.txt"
    names.write_text("New York\n")
    out = _invoke("count", "--lines", "--mask", str(names), input=docs)
    assert out.startswith("# {")
    assert "new york\t" not in out and "\nnew\t" not in out

    _invoke("merge", str(a), str(b), "-o", str(ab))
    merged = NgramCounter.load(ab)
    assert merged.docs == 4 and merged.tf[("new", "york")] == 6

    rows = _rows(_invoke("score", "-i", str(ab), "--min-count", "1"))
    assert rows and all(set(r) == {"phrase", "score", "tf", "df"} for r in rows)
    assert [r["score"] for r in rows] == sorted(
        (r["score"] for r in rows), reverse=True
    )
    rows = _rows(_invoke("score", "-i", str(ab), "--min-count", "1", "--limit", "1"))
    assert len(rows) == 1
    rows = _rows(
        _invoke("score", "--measure", "llr", "--min-count", "1", input=ab.read_text())
    )
    assert rows


def test_cli_lemma(monkeypatch):
    res = runner.invoke(app, ["tag", "--lemma"])
    assert res.exit_code == 2 and "--lang" in res.output
    monkeypatch.setattr(cli, "_LEMMA", False)
    res = runner.invoke(app, ["tag", "--lemma", "--lang", "ru"])
    assert res.exit_code == 2 and "shingles[lemma]" in res.output


def test_cli_lemma_profiles():
    pytest.importorskip("pymorphy3")
    pytest.importorskip("simplemma")
    assert _invoke("tag", "--lang", "rus", "--lemma").startswith("fold1-ru.")
    out = _invoke(
        "tokenize", "--forms", "--lang", "ru", "--lemma", input="Владимира Путина"
    )
    assert out == "vladimir putin\n"
    # languages without a lemmatizer fall back to FOLD_V1
    assert _invoke("tag", "--lang", "ja", "--lemma").strip() == FOLD_V1.tag


def test_cli_chunk():
    text = "\n\n".join(f"Paragraph {i} talks about topic {i}." for i in range(6))
    rows = _rows(_invoke("chunk", "--target-chars", "70", input=text))
    assert [r["index"] for r in rows] == list(range(len(rows))) and len(rows) > 1
    assert rows[0] == {
        "index": 0,
        "start": 0,
        "end": 66,
        "text": text[:66].replace("\n\n", " "),
    }
    assert rows[1]["start"] < rows[0]["end"]
    rows = _rows(_invoke("chunk", "--lines", input="One.\nTwo.\n"))
    assert [(r["line"], r["text"]) for r in rows] == [(0, "One."), (1, "Two.")]


_MAILS = """Hello team, the quarterly budget report is attached and needs approval by Friday.
Thanks! > Hello team, the quarterly budget report is attached and needs approval by Friday.
Something entirely different about a shipping company registered in Cyprus.
The quick brown fox jumps over the lazy dog near the river bank today and tomorrow.
The quick brown fox jumps over the lazy dog near the river bank today, and tomorrow!
"""


def test_cli_overlap():
    rows = _rows(_invoke("overlap", input=_MAILS))
    assert [r["line"] for r in rows] == [1, 4]
    line = _MAILS.splitlines()[1]
    assert line[rows[0]["start"] : rows[0]["end"]] == rows[0]["text"]
    assert "quarterly budget report" in rows[0]["text"]


def test_cli_neardup():
    rows = _rows(_invoke("neardup", "--threshold", "0.5", input=_MAILS))
    assert [(r["line"], r["similar_to"]) for r in rows] == [(1, 0), (4, 3)]
    assert rows[1]["similarity"] == 1.0


def test_cli_errors(tmp_path, monkeypatch):
    missing = str(tmp_path / "missing.txt")
    for args, input in (
        (("tokenize", "-i", missing), None),
        (("score",), ""),
        (("chunk", "--target-chars", "0"), "text"),
    ):
        monkeypatch.setattr(cli.settings, "debug", False)
        res = runner.invoke(app, list(args), input=input)
        assert res.exit_code == 1
        assert res.output.startswith("Error: ") and "Traceback" not in res.output
        monkeypatch.setattr(cli.settings, "debug", True)
        res = runner.invoke(app, list(args), input=input)
        assert isinstance(res.exception, (OSError, ValueError))
