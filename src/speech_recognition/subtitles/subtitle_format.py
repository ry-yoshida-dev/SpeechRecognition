from enum import StrEnum


class SubtitleFormat(StrEnum):
    """
    Formats of subtitle files, by their extension.

    Attributes
    ----------
    SRT : str
        SubRip, which nearly every player and editor reads.
    VTT : str
        WebVTT, the format of web browsers.
    """

    SRT = "srt"
    VTT = "vtt"

    @property
    def decimal_mark(self) -> str:
        """
        Character before the milliseconds of a time.

        Returns
        -------
        str
            A comma or a point.
        """
        match self:
            case SubtitleFormat.SRT:
                return ","
            case SubtitleFormat.VTT:
                return "."
