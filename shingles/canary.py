_SAMPLES = (
    "Müller-Lüdenscheidt O'Brien Jean-Pierre Straße STRASSE ﬁnance ǅemal İstanbul",
    "Владимир Путин Їжак ґанок Ёлка ёж ΣΊΣΥΦΟΣ Ελληνική ὁ ᾄδων ͺ",
    "Владимира Путина налоговой проверки Анны Карениной Москвы Газпрома стали",
    "Հայաստան საქართველო 대한민국 ᄒᆞᆫ 中华人民共和国 東京都 𠀀",
    "مُحَمَّد بن سلمان ﷺ ﷻ ﹰ ٱلله ١٢٣ יִשְׂרָאֵל",
    "हिन्दी বাংলা தமிழ் ไทยแลนด์ မြန်မာ",
    "１２３ＡＢＣ ² ½ ⑴ Ⅻ ℡ № 3.14 1,000",
    "co­operation a‍b a‌b x‐y o’neil 'quoted' -dash-",
    "a b a　b a\tb Café ñ ́x",
    "👍🏽 ❤️ #hash @user under_score",
)


def _codepoints(step: int = 31) -> str:
    # a sample of all of planes 0 to 3 in and around words, so that Unicode
    # table updates (new letters, marks, case mappings) show up
    chars = (chr(cp) for cp in range(0, 0x40000, step) if not 0xD800 <= cp <= 0xDFFF)
    return " ".join(f"a{c}b {c}" for c in chars)


CANARY = "\n".join(_SAMPLES) + "\n" + _codepoints()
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
