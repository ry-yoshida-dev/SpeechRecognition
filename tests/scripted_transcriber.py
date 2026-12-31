from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import override

from array_type import Float32Array
from inference_engine import RuntimeSettings
from license_kit import License
from model_downloader import WeightsSettings

from speech_recognition import (
    ChunkingSettings,
    SpeechTranscriber,
    SpeechTranscriberBackend,
    SpeechTranscriberSettings,
    SpokenLanguage,
    TimedText,
    Transcript,
)


@dataclass(frozen=True, eq=False, kw_only=True)
class ScriptedTranscriber(SpeechTranscriber):
    """A transcriber that writes the length of every chunk, and keeps the lengths of the chunks of every pass."""

    batches: list[list[int]] = field(default_factory=list[list[int]])

    @classmethod
    def create(cls, batch_size: int = 2) -> "ScriptedTranscriber":
        return cls(
            settings=SpeechTranscriberSettings(
                backend=SpeechTranscriberBackend.WHISPER,
                weights=WeightsSettings(name="scripted"),
                execution=RuntimeSettings(batch_size=batch_size),
                chunking=ChunkingSettings(chunk_seconds=4.0, search_seconds=1.0),
            ),
            license=License.MIT,
            languages=frozenset({SpokenLanguage.ENGLISH, SpokenLanguage.JAPANESE}),
        )

    @override
    def _transcribe(self, chunks: Sequence[Float32Array], language: SpokenLanguage | None) -> list[Transcript]:
        self.batches.append([len(chunk) for chunk in chunks])
        return [
            Transcript(
                pieces=(TimedText(text=str(len(chunk)), start_seconds=0.5, end_seconds=1.0),),
                language=language,
                duration_seconds=len(chunk) / 16000,
            )
            for chunk in chunks
        ]
