from collections.abc import Sequence
from difflib import SequenceMatcher

from ....results import TimedText


class TimedTextBuilder:
    """
    Gives a transcript the times of its words.

    The words the model times lack the punctuation, and in Chinese and Japanese the characters without a piece of their
    own in the vocabulary. What lies between two timed words goes to the earlier.
    """

    @classmethod
    def build(cls, text: str, words: Sequence[TimedText], duration_seconds: float) -> tuple[TimedText, ...]:
        """
        Cut a transcript where the timed words start.

        Parameters
        ----------
        text : str
            Transcript of one chunk, without space at its ends.
        words : Sequence[TimedText]
            Words of the transcript with their times, in order.
        duration_seconds : float
            Length of the chunk.

        Returns
        -------
        tuple[TimedText, ...]
            Pieces that joined give the transcript; one over the whole chunk if it holds none of the words.
        """
        if not text:
            return ()
        starts: dict[int, int] = cls._starts(text, [word.text.strip() for word in words])
        if not starts:
            return (TimedText(text=text, start_seconds=0.0, end_seconds=duration_seconds),)
        found: list[int] = sorted(starts)
        # The space before a word belongs to it, and what comes before the first word to the first.
        cuts: list[int] = [
            0,
            *(starts[index] - int(text[starts[index] - 1].isspace()) for index in found[1:]),
            len(text),
        ]
        return tuple(
            TimedText(
                text=text[cuts[position] : cuts[position + 1]],
                start_seconds=words[index].start_seconds,
                end_seconds=words[index].end_seconds,
            )
            for position, index in enumerate(found)
        )

    @staticmethod
    def _starts(text: str, words: Sequence[str]) -> dict[int, int]:
        # Matching all words at once, the longest runs first, keeps a common character from being taken for another one
        # of its kind where words are missing.
        owners: list[int] = [index for index, word in enumerate(words) for _ in word]
        starts: dict[int, int] = {}
        for block in SequenceMatcher(None, "".join(words), text, autojunk=False).get_matching_blocks():
            for offset in range(block.size):
                starts.setdefault(owners[block.a + offset], block.b + offset)
        return starts
