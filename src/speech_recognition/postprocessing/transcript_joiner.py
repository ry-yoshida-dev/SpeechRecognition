import unicodedata
from collections import Counter
from collections.abc import Iterable
from typing import ClassVar

from ..results import SpokenLanguage, TimedText, Transcript


class TranscriptJoiner:
    """
    Joins the transcripts of the chunks of one recording.
    """

    UNSPACED_SCRIPTS: ClassVar[tuple[str, ...]] = ("THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN")
    """Scripts written without spaces between words, besides Chinese characters and kana."""

    @classmethod
    def join(cls, chunks: Iterable[tuple[float, Transcript]], duration_seconds: float) -> Transcript:
        """
        Put chunks one after another, with a space between them where their script takes one.

        Parameters
        ----------
        chunks : Iterable[tuple[float, Transcript]]
            Start of every chunk in the recording, in seconds, and its transcript, in order.
        duration_seconds : float
            Length of the recording.

        Returns
        -------
        Transcript
            Transcript of the recording, in the language most of its speech is in.
        """
        pieces: list[TimedText] = []
        languages: Counter[SpokenLanguage] = Counter()
        for start, transcript in chunks:
            if transcript.language is not None:
                languages[transcript.language] += len(transcript.text)
            for index, piece in enumerate(transcript):
                shifted: TimedText = piece.shifted(start)
                if index == 0 and pieces and cls._is_space_missing(pieces[-1].text[-1], piece.text[0]):
                    shifted = TimedText(
                        text=f" {shifted.text}", start_seconds=shifted.start_seconds, end_seconds=shifted.end_seconds
                    )
                pieces.append(shifted)
        return Transcript(
            pieces=tuple(pieces),
            language=languages.most_common(1)[0][0] if languages else None,
            duration_seconds=duration_seconds,
        )

    @classmethod
    def _is_space_missing(cls, last: str, first: str) -> bool:
        return not (last.isspace() or first.isspace() or cls._is_unspaced(last) or cls._is_unspaced(first))

    @classmethod
    def _is_unspaced(cls, character: str) -> bool:
        name: str = unicodedata.name(character, "")
        is_wide: bool = unicodedata.east_asian_width(character) in {"W", "F"} and not name.startswith("HANGUL")
        return is_wide or name.startswith(cls.UNSPACED_SCRIPTS)
