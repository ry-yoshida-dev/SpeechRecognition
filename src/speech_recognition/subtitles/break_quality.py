import unicodedata
from enum import IntEnum
from typing import Self


class BreakQuality(IntEnum):
    """
    How well a text can be broken between two pieces, the higher the better.

    Attributes
    ----------
    INSIDE_WORD : int
        Within a word, or before punctuation.
    ANYWHERE : int
        Between characters of a script without spaces.
    BETWEEN_WORDS : int
        At a space, or in Japanese where hiragana, which ends most phrases, is followed by another script.
    AFTER_COMMA : int
        After punctuation within a sentence.
    AFTER_SENTENCE : int
        After the end of a sentence.
    """

    INSIDE_WORD = 0
    ANYWHERE = 1
    BETWEEN_WORDS = 2
    AFTER_COMMA = 3
    AFTER_SENTENCE = 4

    @classmethod
    def between(cls, earlier: str, later: str) -> Self:
        """
        Judge the place between two texts.

        Parameters
        ----------
        earlier : str
            Text before the place, not empty.
        later : str
            Text after it, not empty.

        Returns
        -------
        Self
            Quality of the place.
        """
        is_spaced: bool = earlier[-1].isspace() or later[0].isspace()
        last: str = earlier.rstrip()[-1:]
        first: str = later.lstrip()[:1]
        if not last or not first:
            return cls(cls.BETWEEN_WORDS)
        if first in "、。，．,.!?！？…」』）)】〉》ー々ぁぃぅぇぉっゃゅょァィゥェォッャュョ":
            return cls(cls.INSIDE_WORD)
        if is_spaced and earlier.split()[-1] in {"Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "St."}:
            return cls(cls.INSIDE_WORD)
        # Marks of scripts written with spaces also stand inside numbers and names, as in 3.5.
        if last in "。！？" or (is_spaced and last in ".!?"):
            return cls(cls.AFTER_SENTENCE)
        if last in "、，；：" or (is_spaced and last in ",;:"):
            return cls(cls.AFTER_COMMA)
        if is_spaced or (cls._is_hiragana(last) and not cls._is_hiragana(first)):
            return cls(cls.BETWEEN_WORDS)
        if last in "「『（(【〈《" or not (cls._is_wide(last) or cls._is_wide(first)):
            return cls(cls.INSIDE_WORD)
        return cls(cls.ANYWHERE)

    @staticmethod
    def _is_hiragana(character: str) -> bool:
        return unicodedata.name(character, "").startswith("HIRAGANA")

    @staticmethod
    def _is_wide(character: str) -> bool:
        return unicodedata.east_asian_width(character) in {"W", "F"}
