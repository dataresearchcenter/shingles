from itertools import chain
from typing import Iterable

_SAMPLES = (
    "Müller-Lüdenscheidt O'Brien Jean-Pierre Straße STRASSE ﬁnance ǅemal İstanbul",
    "Владимир Путин Їжак ґанок Ёлка ёж ΣΊΣΥΦΟΣ Ελληνική ὁ ᾄδων ͺ",
    "Владимира Путина налоговой проверки Анны Карениной Москвы Газпрома стали",
    "Հայաստան საქართველო 대한민국 ᄒᆞᆫ 中华人民共和国 東京都 𠀀",
    "مُحَمَّد بن سلمان ﷺ ﷻ ﹰ ٱلله ١٢٣ יִשְׂרָאֵל",
    "हिन्दी বাংলা தமிழ் ไทยแลนด์ မြန်မာ",
    "１２３ＡＢＣ ² ½ ⑴ Ⅻ ℡ № 3.14 1,000",
    "co­operation a‍b a‌b x‐y o’neil 'quoted' -dash-",
    "‘quoted’ non‑breaking צ’יפס ‘שלום’ ก‐ข",
    "a b a　b a\tb Café ñ ́x",
    "👍🏽 ❤️ #hash @user under_score",
)


# blocks of the alphabets rigour transliterates letter by letter (Latin, Greek,
# Cyrillic, Armenian, Georgian); Hangul is romanized by rule
_ALPHABETS = (
    range(0x0000, 0x0590),  # Basic Latin to Armenian
    range(0x10A0, 0x1100),  # Georgian
    range(0x1C80, 0x1CC0),  # Cyrillic Extended-C, Georgian Extended
    range(0x1D00, 0x2000),  # Phonetic Extensions to Greek Extended
    range(0x2C60, 0x2C80),  # Latin Extended-C
    range(0x2D00, 0x2D30),  # Georgian Supplement
    range(0xA640, 0xA6A0),  # Cyrillic Extended-B
    range(0xA720, 0xA800),  # Latin Extended-D
)


def _words(codepoints: Iterable[int]) -> str:
    """Each character inside a word and on its own."""
    chars = (chr(cp) for cp in codepoints if not 0xD800 <= cp <= 0xDFFF)
    return " ".join(f"a{c}b {c}" for c in chars)


CANARY = "\n".join(
    (
        *_SAMPLES,
        # a sample of all of planes 0 to 3, so that Unicode table updates (new
        # letters, marks, case mappings) show up
        _words(range(0, 0x40000, 31)),
        # every letter of those alphabets, so that a changed romanization of a
        # single one shows up
        _words(chain(*_ALPHABETS)),
    )
)
"""Text exercising every moving part of a tokenizer profile: its pattern, its
normalization and transliteration, and the Unicode tables behind them. Profile
tags hash the profile's output on it. Changing it changes every tag."""


LEMMA_CANARY = "\n".join(
    (
        "Verkehr verkehren Stelle stellen Kosten kosten Essen essen Leben leben Reisen",
        "Ermittlungen Häuser gezahlt Unternehmen the US Will will Bill bills Companies were",
        "ПУТИНА Владимира налоговой проверки Анны Карениной стали Газпрома",
        "у Харкові Львова Києва м'яса п'ятниці Зеленського",
        "Les sociétés étaient sous enquête las empresas fueron investigadas",
    )
)
"""Extra text for profiles with a lemmatizer: words whose lemma depends on case
or inflection, in the languages the lemma backends cover."""
