"""
Writing down the speech of recordings, with the time of every piece of text, and subtitles made from it.

Results, subtitles and backend names import without ``torch``; everything else is imported on first access.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .preprocessing import ChunkingSettings
from .results import SpokenLanguage, TimedText, Transcript
from .subtitles import CaptionComposer, CaptionSettings, SubtitleFormat, SubtitleWriter
from .transcription import SpeechTranscriberBackend, TranscriptStyle

if TYPE_CHECKING:
    from .transcription.loader import SpeechTranscriberLoader
    from .transcription.presets import TRANSCRIBER_PRESETS
    from .transcription.settings import SpeechTranscriberSettings
    from .transcription.transcriber import SpeechTranscriber
    from .transcription.weights import TRANSCRIPTION_WEIGHTS

_LAZY_MODULES: dict[str, str] = {
    "TRANSCRIBER_PRESETS": f"{__name__}.transcription.presets",
    "TRANSCRIPTION_WEIGHTS": f"{__name__}.transcription.weights",
    "SpeechTranscriber": f"{__name__}.transcription.transcriber",
    "SpeechTranscriberLoader": f"{__name__}.transcription.loader",
    "SpeechTranscriberSettings": f"{__name__}.transcription.settings",
}


def __getattr__(name: str) -> object:
    if name not in _LAZY_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_LAZY_MODULES[name]), name)


__all__ = [
    "TRANSCRIBER_PRESETS",
    "TRANSCRIPTION_WEIGHTS",
    "CaptionComposer",
    "CaptionSettings",
    "ChunkingSettings",
    "SpeechTranscriber",
    "SpeechTranscriberBackend",
    "SpeechTranscriberLoader",
    "SpeechTranscriberSettings",
    "SpokenLanguage",
    "SubtitleFormat",
    "SubtitleWriter",
    "TimedText",
    "Transcript",
    "TranscriptStyle",
]
