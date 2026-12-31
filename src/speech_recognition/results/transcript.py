from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

from .spoken_language import SpokenLanguage
from .timed_text import TimedText


@dataclass(frozen=True, kw_only=True)
class Transcript:
    """
    What was said in a recording, and when.

    Attributes
    ----------
    pieces : tuple[TimedText, ...]
        The text in the smallest pieces the model times: tokens of a few characters, words, or, with Whisper, phrases.
        Joined without anything between them they give the whole text.
    language : SpokenLanguage | None
        Language of the speech, or None where it was neither given nor told by the model.
    duration_seconds : float
        Length of the recording.

    Raises
    ------
    ValueError
        If ``duration_seconds`` is negative, or the pieces are not in the order of their starts.
    """

    pieces: tuple[TimedText, ...]
    language: SpokenLanguage | None
    duration_seconds: float

    def __post_init__(self) -> None:
        if self.duration_seconds < 0:
            raise ValueError(f"duration_seconds must not be negative. got {self.duration_seconds}")
        if any(later.start_seconds < earlier.start_seconds for earlier, later in pairwise(self.pieces)):
            raise ValueError("pieces must be in the order of their starts.")

    def __iter__(self) -> Iterator[TimedText]:
        return iter(self.pieces)

    def __len__(self) -> int:
        return len(self.pieces)

    @property
    def text(self) -> str:
        """
        The whole text.

        Returns
        -------
        str
            The pieces joined; empty when nothing was said.
        """
        return "".join(piece.text for piece in self.pieces)
