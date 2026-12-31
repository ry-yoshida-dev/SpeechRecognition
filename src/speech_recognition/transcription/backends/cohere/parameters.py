from dataclasses import dataclass

from ...transcript_style import TranscriptStyle


@dataclass(frozen=True, kw_only=True)
class CohereParameters:
    """
    The ``parameters`` section of ``SpeechTranscriberSettings`` with ``backend: cohere``.

    Attributes
    ----------
    style : TranscriptStyle
        Whether fillers and false starts are written.
    """

    style: TranscriptStyle = TranscriptStyle.VERBATIM
