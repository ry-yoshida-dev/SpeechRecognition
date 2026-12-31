from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .backends.cohere.transcriber import CohereTranscriber
    from .backends.haas.transcriber import HaasTranscriber
    from .backends.whisper.transcriber import WhisperTranscriber


class SpeechTranscriberBackend(StrEnum):
    """
    Implementations ``SpeechTranscriberSettings`` chooses from, each with a folder of its own under ``backends``.

    Attributes
    ----------
    HAAS : str
        Haas-ja, for Japanese, in ONNX Runtime.
    COHERE : str
        Cohere Transcribe 2, for 14 languages, in PyTorch.
    WHISPER : str
        Whisper, for 100 languages, in PyTorch.
    """

    HAAS = "haas"
    COHERE = "cohere"
    WHISPER = "whisper"

    @property
    def transcriber_class(self) -> type[HaasTranscriber] | type[CohereTranscriber] | type[WhisperTranscriber]:
        """
        Transcriber of the backend, importing this backend only.

        Returns
        -------
        type[HaasTranscriber] | type[CohereTranscriber] | type[WhisperTranscriber]
            The class, whose ``load`` takes the settings and a downloader.
        """
        match self:
            case SpeechTranscriberBackend.HAAS:
                from .backends.haas.transcriber import HaasTranscriber

                return HaasTranscriber
            case SpeechTranscriberBackend.COHERE:
                from .backends.cohere.transcriber import CohereTranscriber

                return CohereTranscriber
            case SpeechTranscriberBackend.WHISPER:
                from .backends.whisper.transcriber import WhisperTranscriber

                return WhisperTranscriber
