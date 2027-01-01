from pathlib import Path

import pytest
from hugging_face_account import HubSettings
from inference_engine import Device, RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader, WeightsSettings
from speech_factory import SpeechFactory
from whisper_checkpoint import WhisperCheckpoint

from speech_recognition import (
    ChunkingSettings,
    SpeechTranscriber,
    SpeechTranscriberBackend,
    SpeechTranscriberLoader,
    SpeechTranscriberSettings,
    SpokenLanguage,
)
from speech_recognition.transcription.backends.whisper.parameters import WhisperParameters

SCRIPT: tuple[str, ...] = (
    *("<|0.00|>", "Ġ", "Hello", "Ġworld", "Ġ", "<|1.00|>"),
    *("<|1.00|>", "Ġ", "<|1.20|>"),
    *("<|1.20|>", "Ġworld", "<|1.50|>"),
    *("<|1.50|>", "again", "<|5.00|>"),
)


class TestWhisperParameters:
    def test_temperatures(self) -> None:
        assert WhisperParameters(temperatures=(0.0,)).temperatures == (0.0,)
        for temperatures in ((), (0.0, -0.2)):
            with pytest.raises(ValueError, match="temperatures"):
                WhisperParameters(temperatures=temperatures)


class TestWhisperTranscriber:
    @staticmethod
    def _load(
        directory: Path, parameters: dict[str, object | None], chunking: ChunkingSettings | None = None
    ) -> SpeechTranscriber:
        return SpeechTranscriberLoader.load(
            SpeechTranscriberSettings(
                backend=SpeechTranscriberBackend.WHISPER,
                parameters=parameters,
                weights=WeightsSettings(name=str(directory), license=License.MIT),
                execution=RuntimeSettings(device=Device.CPU, batch_size=2),
                chunking=ChunkingSettings() if chunking is None else chunking,
            ),
            ModelDownloader(hub_settings=HubSettings(is_offline=True)),
        )

    @pytest.mark.parametrize("parameters", [{}, {"temperatures": [0.0]}])
    def test_phrases(self, tmp_path: Path, parameters: dict[str, object | None]) -> None:
        WhisperCheckpoint.save(tmp_path, "<|ja|>", SCRIPT)
        transcriber: SpeechTranscriber = self._load(tmp_path, parameters)
        assert transcriber.license == License.MIT
        assert transcriber.languages == {SpokenLanguage.ENGLISH, SpokenLanguage.JAPANESE}
        long, short = transcriber.transcribe_recordings([SpeechFactory.recording(6.0), SpeechFactory.recording(2.0)])
        # The space before the first phrase goes, that between phrases stays, and a phrase of spaces is none.
        assert [piece.text for piece in short] == ["Hello world", " world", "again"]
        assert [piece.start_seconds for piece in short] == pytest.approx([0.0, 1.2, 1.5])
        assert [piece.end_seconds for piece in short] == pytest.approx([1.0, 1.5, 2.0])
        assert [piece.end_seconds for piece in long] == pytest.approx([1.0, 1.5, 5.0])
        assert short.language is SpokenLanguage.JAPANESE

    @pytest.mark.parametrize(("temperatures", "count"), [([0.0], 3), ([0.0, 0.2], 0), ([0.0, 0.2, 0.4], 0)])
    def test_more_than_one_temperature_turns_the_checks_on(
        self, tmp_path: Path, temperatures: list[float], count: int
    ) -> None:
        WhisperCheckpoint.save(tmp_path, "<|ja|>", SCRIPT)
        # Every transcript counts as a guess, and every chunk as silent enough to drop it.
        transcriber: SpeechTranscriber = self._load(
            tmp_path,
            {
                "temperatures": temperatures,
                "minimum_log_probability": 1.0,
                "maximum_silence_probability": -1.0,
            },
        )
        assert len(transcriber.transcribe(SpeechFactory.recording(6.0))) == count

    def test_phrases_out_of_order_are_put_after_each_other(self, tmp_path: Path) -> None:
        script: tuple[str, ...] = ("<|1.00|>", "Hello", "<|3.00|>", "<|3.00|>", "again", "<|4.00|>")
        WhisperCheckpoint.save(tmp_path, "<|ja|>", script)
        transcript = self._load(tmp_path, {}).transcribe(SpeechFactory.recording(2.0))
        assert [(piece.start_seconds, piece.end_seconds) for piece in transcript] == [(1.0, 2.0), (2.0, 2.0)]

    def test_named_language_is_not_detected(self, tmp_path: Path) -> None:
        WhisperCheckpoint.save(tmp_path, "<|ja|>", SCRIPT)
        transcriber: SpeechTranscriber = self._load(tmp_path, {})
        recording = SpeechFactory.recording(1.0)
        assert transcriber.transcribe(recording, SpokenLanguage.ENGLISH).language is SpokenLanguage.ENGLISH

    def test_model_without_languages(self, tmp_path: Path) -> None:
        WhisperCheckpoint.save(tmp_path, "<|ja|>", SCRIPT, is_language_named=False)
        with pytest.raises(ValueError, match="languages"):
            self._load(tmp_path, {})

    def test_chunks_of_exactly_the_longest_length(self, tmp_path: Path) -> None:
        WhisperCheckpoint.save(tmp_path, "<|ja|>", SCRIPT)
        longest = ChunkingSettings(chunk_seconds=27.5, search_seconds=2.25, quiet_window_seconds=0.25)
        assert self._load(tmp_path, {}, longest).settings.chunking.longest_seconds == 30.0
