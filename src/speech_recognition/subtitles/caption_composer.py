import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..results import TimedText, Transcript
from .break_quality import BreakQuality
from .caption_settings import CaptionSettings


@dataclass(frozen=True, kw_only=True)
class CaptionComposer:
    """
    Gathers the pieces of a transcript into captions of a length that can be read.

    A caption ends with a sentence or at a pause. A longer sentence is broken where it reads best, into parts of similar
    length. Pieces are never cut, so with Whisper, whose pieces are phrases, a caption can be longer than asked.

    Attributes
    ----------
    settings : CaptionSettings
        How much a caption holds.
    """

    settings: CaptionSettings = field(default_factory=CaptionSettings)

    def compose(self, transcript: Transcript) -> tuple[TimedText, ...]:
        """
        Compose the captions of a transcript.

        Parameters
        ----------
        transcript : Transcript
            Transcript of a recording.

        Returns
        -------
        tuple[TimedText, ...]
            Captions in order, which do not overlap.
        """
        parts: list[Sequence[TimedText]] = [
            part for sentence in self._sentences(transcript.pieces) for part in self._parts(sentence)
        ]
        texts: list[str] = ["".join(piece.text for piece in part).strip() for part in parts]
        captions: list[TimedText] = []
        for index, (part, text) in enumerate(zip(parts, texts, strict=True)):
            if not text:
                continue
            start: float = part[0].start_seconds
            limit: float = parts[index + 1][0].start_seconds if index + 1 < len(parts) else transcript.duration_seconds
            end: float = max(max(piece.end_seconds for piece in part), start + self.settings.minimum_seconds)
            captions.append(TimedText(text=text, start_seconds=start, end_seconds=max(start, min(end, limit))))
        return tuple(captions)

    def _sentences(self, pieces: Sequence[TimedText]) -> list[Sequence[TimedText]]:
        sentences: list[Sequence[TimedText]] = []
        start: int = 0
        for index in range(1, len(pieces)):
            earlier, later = pieces[index - 1], pieces[index]
            quality: BreakQuality = BreakQuality.between(earlier.text, later.text)
            is_paused: bool = later.start_seconds - earlier.end_seconds >= self.settings.pause_seconds
            if quality is BreakQuality.AFTER_SENTENCE or (is_paused and quality is not BreakQuality.INSIDE_WORD):
                sentences.append(pieces[start:index])
                start = index
        if pieces:
            sentences.append(pieces[start:])
        return sentences

    def _parts(self, sentence: Sequence[TimedText]) -> list[Sequence[TimedText]]:
        parts: list[Sequence[TimedText]] = []
        rest: Sequence[TimedText] = sentence
        while len(rest) > 1 and self._fill(rest) > 1:
            cut: int = self._best_cut(rest)
            parts.append(rest[:cut])
            rest = rest[cut:]
        parts.append(rest)
        return parts

    def _best_cut(self, pieces: Sequence[TimedText]) -> int:
        # Parts as many as needed, each filled alike: a sentence just too long gives two halves, not a rest of one word.
        whole: float = self._fill(pieces)
        aim: float = whole / -(-whole // 1)
        best: int = 1
        best_score: tuple[int, float] = (-1, 0.0)
        for cut in range(1, len(pieces)):
            fill: float = self._fill(pieces[:cut])
            if fill > 1:
                break
            quality: BreakQuality = BreakQuality.between(pieces[cut - 1].text, pieces[cut].text)
            # A good place far from the aim would leave a caption nearly empty.
            score: tuple[int, float] = (int(quality) if fill >= aim / 2 else -1, -abs(fill - aim))
            if score > best_score or cut == 1:
                best, best_score = cut, score
        return best

    def _fill(self, pieces: Sequence[TimedText]) -> float:
        # Share of the room of a caption the pieces take, by their width or their time, whichever is larger.
        text: str = "".join(piece.text for piece in pieces).strip()
        width: int = sum(2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1 for character in text)
        seconds: float = pieces[-1].end_seconds - pieces[0].start_seconds
        return max(width / self.settings.maximum_width, seconds / max(self.settings.maximum_seconds, 1e-9))
