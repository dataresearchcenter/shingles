from dataclasses import dataclass

Span = tuple[int, int]
"""`[start, end)` codepoint offsets into the original text."""


@dataclass(frozen=True, slots=True)
class Token:
    """A normalized token and its position in the original text.

    Attributes:
        form: Normalized form, used for matching and counting.
        original: Surface form as it appears in the original text.
        start: Offset of the first character in the original text.
        end: Offset after the last character in the original text.
    """

    form: str
    original: str
    start: int
    end: int
