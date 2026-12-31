from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import ClassVar

from array_type import Float32Array
from audio_container import NumpyAudioContainer
from audio_handler import AudioBackend
from license_kit import LicenseExpression

from ..postprocessing import TranscriptJoiner
from ..preprocessing import SpeechConverter, SpeechFileReader, SpeechSplitter
from ..results import SpokenLanguage, Transcript
from .settings import SpeechTranscriberSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class SpeechTranscriber(ABC):
    """
    A loaded model, which writes down the speech of recordings of any length.

    Attributes
    ----------
    settings : SpeechTranscriberSettings
        Settings the transcriber was loaded with.
    license : LicenseExpression
        License of the weights.
    languages : frozenset[SpokenLanguage]
        Languages the model knows.
    """

    settings: SpeechTranscriberSettings
    license: LicenseExpression
    languages: frozenset[SpokenLanguage]
    SHORTEST_SECONDS: ClassVar[float] = 0.1
    """Length below which a recording or its rest is not heard; no word is that short."""

    @abstractmethod
    def _transcribe(self, chunks: Sequence[Float32Array], language: SpokenLanguage | None) -> list[Transcript]:
        """
        Transcribe chunks in one forward pass.

        Parameters
        ----------
        chunks : Sequence[Float32Array]
            One to ``settings.execution.batch_size`` chunks of shape (N,) at 16 kHz, the longest first.
        language : SpokenLanguage | None
            Language of all of them, or None if unknown.

        Returns
        -------
        list[Transcript]
            Transcript of every chunk, timed from its start, without space at its ends.
        """

    def transcribe(self, recording: NumpyAudioContainer, language: SpokenLanguage | None = None) -> Transcript:
        """
        Transcribe one recording.

        Parameters
        ----------
        recording : NumpyAudioContainer
            Recording of any length, rate, channel count and sample format.
        language : SpokenLanguage | None
            Language spoken; None lets the model find it.

        Returns
        -------
        Transcript
            The text and its times.

        Raises
        ------
        ValueError
            If the model does not know the language, or a sample is not finite.
        """
        (transcript,) = self.transcribe_recordings([recording], language)
        return transcript

    def transcribe_file(
        self,
        path: Path,
        language: SpokenLanguage | None = None,
        audio_backend: AudioBackend = AudioBackend.SOUNDFILE,
    ) -> Transcript:
        """
        Transcribe a file.

        Parameters
        ----------
        path : Path
            Audio file, or a video with ``audio_backend`` ``TORCHCODEC``.
        language : SpokenLanguage | None
            Language spoken; None lets the model find it.
        audio_backend : AudioBackend
            Library that decodes the file.

        Returns
        -------
        Transcript
            The text and its times.

        Raises
        ------
        ValueError
            If the model does not know the language, or a sample is not finite.
        FileNotFoundError
            If there is no such file.
        ModuleNotFoundError
            If ``audio_backend`` is not installed.
        """
        self._check_language(language)
        return self.transcribe(SpeechFileReader(backend=audio_backend).read(path), language)

    def transcribe_recordings(
        self, recordings: Sequence[NumpyAudioContainer], language: SpokenLanguage | None = None
    ) -> tuple[Transcript, ...]:
        """
        Transcribe several recordings, whose chunks share forward passes.

        Parameters
        ----------
        recordings : Sequence[NumpyAudioContainer]
            Recordings of any lengths, rates, channel counts and sample formats; none gives no transcripts.
        language : SpokenLanguage | None
            Language spoken in all of them; None lets the model find it, for every chunk by itself.

        Returns
        -------
        tuple[Transcript, ...]
            Transcripts in input order.

        Raises
        ------
        ValueError
            If the model does not know the language, or a sample is not finite.
        """
        self._check_language(language)
        splitter: SpeechSplitter = SpeechSplitter(settings=self.settings.chunking)
        shortest: float = self.SHORTEST_SECONDS * SpeechConverter.SAMPLE_RATE
        chunks: list[Float32Array] = []
        starts: list[list[float]] = []
        for recording in recordings:
            samples: Float32Array = SpeechConverter.convert(recording)
            ranges: list[slice] = [part for part in splitter.split(samples) if part.stop - part.start >= shortest]
            chunks.extend(samples[part] for part in ranges)
            starts.append([part.start / SpeechConverter.SAMPLE_RATE for part in ranges])
        transcripts: list[Transcript] = self._transcribe_all(chunks, language)
        joined: list[Transcript] = []
        position: int = 0
        for recording, offsets in zip(recordings, starts, strict=True):
            parts: list[Transcript] = transcripts[position : position + len(offsets)]
            position += len(offsets)
            joined.append(TranscriptJoiner.join(zip(offsets, parts, strict=True), recording.duration_seconds))
        return tuple(joined)

    def _transcribe_all(self, chunks: Sequence[Float32Array], language: SpokenLanguage | None) -> list[Transcript]:
        # Chunks of similar length are heard together to keep padding short.
        order: list[int] = sorted(range(len(chunks)), key=lambda index: -len(chunks[index]))
        transcripts: dict[int, Transcript] = {}
        for batch in batched(order, self.settings.execution.batch_size):
            transcripts.update(zip(batch, self._transcribe([chunks[index] for index in batch], language), strict=True))
        return [transcripts[index] for index in range(len(chunks))]

    def _check_language(self, language: SpokenLanguage | None) -> None:
        if language is not None and language not in self.languages:
            known: str = ", ".join(sorted(self.languages))
            raise ValueError(f"{self.settings.weights.name} does not know the language {language.value}, only {known}.")

    @staticmethod
    def _check_chunking(settings: SpeechTranscriberSettings, longest_seconds: float) -> None:
        if settings.chunking.longest_seconds > longest_seconds:
            raise ValueError(
                f"the {settings.backend.value} backend hears up to {longest_seconds} s at once, but chunks can be "
                + f"{settings.chunking.longest_seconds} s long. Lower chunking.chunk_seconds."
            )
