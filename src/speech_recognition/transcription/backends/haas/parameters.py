from dataclasses import dataclass

from ...transcript_style import TranscriptStyle


@dataclass(frozen=True, kw_only=True)
class HaasParameters:
    """
    The ``parameters`` section of ``SpeechTranscriberSettings`` with ``backend: haas``.

    Attributes
    ----------
    style : TranscriptStyle
        Whether fillers and false starts are written; ``CLEAN`` is what the model calls intended.
    """

    style: TranscriptStyle = TranscriptStyle.VERBATIM
