from dataclasses import replace

import pytest
from inference_engine import RuntimeKind, RuntimeSettings
from speech_factory import SpeechFactory

from speech_recognition import (
    TRANSCRIBER_PRESETS,
    TRANSCRIPTION_WEIGHTS,
    ChunkingSettings,
    SpeechTranscriberLoader,
    SpeechTranscriberSettings,
)


class TestSpeechTranscriberLoader:
    @pytest.mark.parametrize("name", TRANSCRIBER_PRESETS.names())
    def test_weights_are_in_the_catalog(self, name: str) -> None:
        assert TRANSCRIBER_PRESETS.load(name).weights.name in TRANSCRIPTION_WEIGHTS

    @pytest.mark.parametrize(
        ("name", "runtime", "seconds"),
        [
            ("haas_ja_int8", RuntimeKind.PYTORCH, 400.0),
            ("cohere", RuntimeKind.ONNX, 34.0),
            ("whisper_small", RuntimeKind.ONNX, 29.0),
        ],
    )
    def test_settings_are_checked_before_downloading(self, name: str, runtime: RuntimeKind, seconds: float) -> None:
        settings: SpeechTranscriberSettings = TRANSCRIBER_PRESETS.load(f"transcriber/{name}")
        with pytest.raises(ValueError, match="only"):
            SpeechTranscriberLoader.load(replace(settings, execution=RuntimeSettings(runtime=runtime)))
        with pytest.raises(ValueError, match="at once"):
            SpeechTranscriberLoader.load(replace(settings, chunking=ChunkingSettings(chunk_seconds=seconds)))
        with pytest.raises((TypeError, ValueError)):
            SpeechTranscriberLoader.load(replace(settings, parameters={"unknown": 1}))

    @pytest.mark.pretrained
    @pytest.mark.parametrize("name", ["haas_ja_int8", "cohere_nano", "whisper_small"])
    def test_noise_is_heard(self, name: str) -> None:
        transcript = SpeechTranscriberLoader.load(TRANSCRIBER_PRESETS.load(f"transcriber/{name}")).transcribe(
            SpeechFactory.recording(2.0)
        )
        assert transcript.duration_seconds == 2.0
