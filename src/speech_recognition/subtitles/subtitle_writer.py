import html
from collections.abc import Sequence
from pathlib import Path

from ..results import TimedText
from .subtitle_format import SubtitleFormat


class SubtitleWriter:
    """
    Writes captions as subtitle files.
    """

    @classmethod
    def write(cls, captions: Sequence[TimedText], path: Path) -> None:
        """
        Write a file, replacing one that exists.

        Parameters
        ----------
        captions : Sequence[TimedText]
            Captions in order.
        path : Path
            File, whose extension tells the format.

        Raises
        ------
        ValueError
            If the extension is of no known format.
        """
        subtitles: str = cls.render(captions, SubtitleFormat(path.suffix.lower().removeprefix(".")))
        path.write_text(subtitles, encoding="utf-8")

    @classmethod
    def render(cls, captions: Sequence[TimedText], subtitle_format: SubtitleFormat) -> str:
        """
        Write captions as text.

        Parameters
        ----------
        captions : Sequence[TimedText]
            Captions in order.
        subtitle_format : SubtitleFormat
            Format of the text.

        Returns
        -------
        str
            Content of a subtitle file.
        """
        blocks: list[str] = []
        for number, caption in enumerate(captions, start=1):
            start: str = cls._time(caption.start_seconds, subtitle_format)
            end: str = cls._time(caption.end_seconds, subtitle_format)
            match subtitle_format:
                case SubtitleFormat.SRT:
                    blocks.append(f"{number}\n{start} --> {end}\n{caption.text}\n")
                case SubtitleFormat.VTT:
                    blocks.append(f"{start} --> {end}\n{html.escape(caption.text, quote=False)}\n")
        match subtitle_format:
            case SubtitleFormat.SRT:
                return "\n".join(blocks)
            case SubtitleFormat.VTT:
                return "\n".join(["WEBVTT\n", *blocks])

    @staticmethod
    def _time(seconds: float, subtitle_format: SubtitleFormat) -> str:
        minutes, milliseconds = divmod(round(seconds * 1000), 60000)
        return (
            f"{minutes // 60:02d}:{minutes % 60:02d}:{milliseconds // 1000:02d}"
            + f"{subtitle_format.decimal_mark}{milliseconds % 1000:03d}"
        )
