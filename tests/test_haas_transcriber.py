from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fixed_runtime import FixedRuntime
from haas_folder import HaasFolder
from hugging_face_account import HubSettings
from inference_engine import Array, Device, RuntimeKind, RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader, WeightsSettings
from speech_factory import SpeechFactory

from speech_recognition import (
    SpeechTranscriberBackend,
    SpeechTranscriberLoader,
    SpeechTranscriberSettings,
    SpokenLanguage,
    Transcript,
)
from speech_recognition.transcription.backends.haas.transcriber import HaasTranscriber


class TestHaasTranscriber:
    @staticmethod
    def _load(folder: Path, parameters: dict[str, object | None]) -> HaasTranscriber:
        HaasFolder.save(folder)
        transcriber = SpeechTranscriberLoader.load(
            SpeechTranscriberSettings(
                backend=SpeechTranscriberBackend.HAAS,
                parameters=parameters,
                weights=WeightsSettings(name=str(folder), license=License.MIT),
                execution=RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX, batch_size=4),
            ),
            ModelDownloader(hub_settings=HubSettings(is_offline=True)),
        )
        assert isinstance(transcriber, HaasTranscriber)
        return transcriber

    @pytest.mark.parametrize(("style", "text"), [("verbatim", "東東"), ("clean", "京京")])
    def test_every_valid_frame_is_read_in_the_style(self, tmp_path: Path, style: str, text: str) -> None:
        transcriber: HaasTranscriber = self._load(tmp_path, {"style": style})
        transcript: Transcript = transcriber.transcribe(SpeechFactory.recording(0.125))
        assert transcript.text == text
        assert transcript.language is SpokenLanguage.JAPANESE
        # A frame is 8 hops of 160 samples, 0.08 s; the second ends with the recording.
        assert [piece.start_seconds for piece in transcript] == pytest.approx([0.0, 0.08])
        assert [piece.end_seconds for piece in transcript] == pytest.approx([0.08, 0.125])

    def test_settings_of_the_loaded_model(self, tmp_path: Path) -> None:
        transcriber: HaasTranscriber = self._load(tmp_path, {})
        assert transcriber.license == License.MIT
        assert transcriber.languages == {SpokenLanguage.JAPANESE}
        # The encoder takes one chunk at a time.
        assert transcriber.settings.execution.batch_size == 1

    def test_encoder_follows_every_speaker(self, tmp_path: Path) -> None:
        def answer(_: dict[str, Array]) -> dict[str, Array]:
            return {
                "encoded_projected": np.zeros((1, 1, 1), dtype=np.float32),
                "encoded_length": np.array([1], dtype=np.int64),
            }

        encoder: FixedRuntime = FixedRuntime(("mel", "speaker_embedding", "speaker_weight"), answer)
        replace(self._load(tmp_path, {}), encoder=encoder).transcribe(SpeechFactory.recording(1.0))
        (inputs,) = encoder.inputs
        assert inputs["mel"].shape == (1, 4, 100)
        assert inputs["speaker_embedding"].tolist() == [[0.0, 0.0]]
        assert inputs["speaker_weight"].tolist() == [0.0]
