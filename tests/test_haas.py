import json
from pathlib import Path

import numpy as np
import pytest
from array_type import Float64Array
from fixed_runtime import FixedRuntime
from inference_engine import Array
from speech_factory import SpeechFactory

from speech_recognition.transcription.backends.haas.configuration import HaasConfiguration
from speech_recognition.transcription.backends.haas.label_decoder import LabelDecoder
from speech_recognition.transcription.backends.haas.piece_kind import PieceKind
from speech_recognition.transcription.backends.haas.spectrogram_extractor import SpectrogramExtractor
from speech_recognition.transcription.backends.haas.spectrogram_settings import SpectrogramSettings
from speech_recognition.transcription.backends.haas.vocabulary import Vocabulary

BLANK: int = 9
SPECTROGRAM: SpectrogramSettings = SpectrogramSettings(
    n_fft=512, hop=160, preemph=0.97, log_guard=2.0**-24, std_eps=1e-5, n_mels=4
)


@pytest.fixture
def configuration() -> HaasConfiguration:
    return HaasConfiguration(
        format=1,
        sample_rate=16000,
        mel=SPECTROGRAM,
        subsampling=8,
        blank_id=BLANK,
        durations=(0, 1, 2),
        max_symbols=3,
        state_size=1,
        modes=("verbatim", "intended"),
        speaker_embedding_dim=2,
        punctuation=("、", "。"),
    )


class TestHaasConfiguration:
    def test_read(self, tmp_path: Path) -> None:
        path: Path = tmp_path / "config.json"
        fields: dict[str, object] = {
            "format": 1,
            "model": "unused",
            "sample_rate": 16000,
            "mel": {"n_fft": 512, "hop": 160, "preemph": 0.97, "log_guard": 1e-8, "std_eps": 1e-5, "n_mels": 128},
            "subsampling": 8,
            "blank_id": 3072,
            "durations": [0, 1, 2, 3, 4],
            "max_symbols": 10,
            "state_size": 48640,
            "modes": ["verbatim", "intended"],
            "speaker_embedding_dim": 192,
            "punctuation": ["、"],
        }
        path.write_text(json.dumps(fields), encoding="utf-8")
        configuration: HaasConfiguration = HaasConfiguration.read(tmp_path)
        assert (configuration.mel.n_mels, configuration.durations) == (128, (0, 1, 2, 3, 4))
        path.write_text(json.dumps(fields | {"format": 2}), encoding="utf-8")
        with pytest.raises(ValueError, match="layout"):
            HaasConfiguration.read(tmp_path)


class TestSpectrogramExtractor:
    def test_bands_are_normalized(self, tmp_path: Path) -> None:
        np.hanning(400).astype("<f4").tofile(tmp_path / "mel_window.f32")
        np.random.default_rng(0).uniform(size=(4, 257)).astype("<f4").tofile(tmp_path / "mel_filterbank.f32")
        extractor: SpectrogramExtractor = SpectrogramExtractor.read(tmp_path, SPECTROGRAM)
        spectrogram: Array = extractor.extract(SpeechFactory.noise(1.0))
        assert spectrogram.shape == (4, 100)
        assert spectrogram.dtype == np.dtype(np.float32)
        assert spectrogram.mean(axis=1) == pytest.approx(0, abs=1e-5)
        assert spectrogram.std(axis=1, ddof=1) == pytest.approx(1, abs=1e-3)

    def test_silence_is_flat(self, tmp_path: Path) -> None:
        np.hanning(400).astype("<f4").tofile(tmp_path / "mel_window.f32")
        np.ones((4, 257), dtype="<f4").tofile(tmp_path / "mel_filterbank.f32")
        spectrogram: Array = SpectrogramExtractor.read(tmp_path, SPECTROGRAM).extract(np.zeros(1600, dtype=np.float32))
        assert spectrogram == pytest.approx(np.zeros((4, 10)), abs=1e-5)

    def test_bands_are_the_logarithm_of_the_filtered_power(self, tmp_path: Path) -> None:
        window = np.hanning(400)
        filters = np.random.default_rng(0).uniform(size=(4, 257))
        window.astype("<f4").tofile(tmp_path / "mel_window.f32")
        filters.astype("<f4").tofile(tmp_path / "mel_filterbank.f32")
        samples = SpeechFactory.noise(0.04)
        # The same by the definition of the transform: frames of 512 samples around every 160th one, of which the
        # window covers the 400 in the middle.
        emphasized = np.concatenate((samples[:1], samples[1:] - 0.97 * samples[:-1]))
        bands: list[Float64Array] = []
        for center in range(0, 640, 160):
            positions = np.arange(center - 200, center + 200)
            is_inside = (positions >= 0) & (positions < 640)
            frame = np.where(is_inside, emphasized[np.clip(positions, 0, 639)], 0.0) * window
            turns = np.exp(-2j * np.pi * np.outer(np.arange(257), np.arange(400)) / 512)
            bands.append(np.log(filters @ np.abs(turns @ frame) ** 2 + 2.0**-24))
        expected: Float64Array = np.stack(bands, axis=1)
        expected -= expected.mean(axis=1, keepdims=True)
        expected /= expected.std(axis=1, ddof=1, keepdims=True) + 1e-5
        spectrogram: Array = SpectrogramExtractor.read(tmp_path, SPECTROGRAM).extract(samples)
        assert spectrogram == pytest.approx(expected, abs=1e-3)

    def test_files_of_another_size(self, tmp_path: Path) -> None:
        np.ones(400, dtype="<f4").tofile(tmp_path / "mel_window.f32")
        np.ones(10, dtype="<f4").tofile(tmp_path / "mel_filterbank.f32")
        with pytest.raises(ValueError, match="do not match"):
            SpectrogramExtractor.read(tmp_path, SPECTROGRAM)


class TestLabelDecoder:
    @staticmethod
    def _decode(
        configuration: HaasConfiguration, answers: dict[tuple[int, int], tuple[int, int]], frames: int
    ) -> list[tuple[int, int, int]]:
        """Decode with a model whose answer depends on the frame and on the number of labels it was fed before."""

        def answer(frame: int, state: int) -> dict[str, Array]:
            label, duration = answers.get((frame, state), (BLANK, 1))
            return {
                "token": np.array([label], dtype=np.int32),
                "duration": np.array([duration], dtype=np.int32),
                "decoder_projected": np.array([[state]], dtype=np.float32),
                "next_decoder_state": np.array([[state]], dtype=np.float32),
            }

        def step(inputs: dict[str, Array]) -> dict[str, Array]:
            is_start: bool = int(inputs["label"][0]) == BLANK
            return answer(
                int(inputs["encoded_projected"][0, 0]), 0 if is_start else int(inputs["decoder_state"][0, 0]) + 1
            )

        def joint(inputs: dict[str, Array]) -> dict[str, Array]:
            return answer(int(inputs["encoded_projected"][0, 0]), int(inputs["decoder_projected"][0, 0]))

        decoder: LabelDecoder = LabelDecoder(
            configuration=configuration,
            step=FixedRuntime(("label", "decoder_state", "mode", "encoded_projected"), step),
            joint=FixedRuntime(("encoded_projected", "decoder_projected"), joint),
        )
        spoken = decoder.decode(np.arange(frames, dtype=np.float32)[:, None], 0)
        return [(label.label, label.frame, label.duration) for label in spoken]

    def test_labels_and_blanks(self, configuration: HaasConfiguration) -> None:
        answers: dict[tuple[int, int], tuple[int, int]] = {
            (0, 0): (BLANK, 2),
            (2, 0): (5, 0),
            (2, 1): (6, 2),
            (4, 2): (BLANK, 0),
            (5, 2): (7, 1),
        }
        assert self._decode(configuration, answers, 6) == [(5, 2, 0), (6, 2, 2), (7, 5, 1)]

    def test_a_frame_holds_a_limited_number_of_labels(self, configuration: HaasConfiguration) -> None:
        answers: dict[tuple[int, int], tuple[int, int]] = {(0, state): (1, 0) for state in range(9)}
        # The frame after it is heard next.
        answers[1, 3] = (2, 1)
        assert self._decode(configuration, answers, 3) == [*[(1, 0, 0)] * 3, (2, 1, 1)]

    def test_nothing_said(self, configuration: HaasConfiguration) -> None:
        assert self._decode(configuration, {}, 4) == []


class TestVocabulary:
    PIECES: tuple[str, ...] = ("<unk>", "<s>", "▁", "▁東", "京", "、", "▁is", "<0xE7>", "<0x8C>", "<0xAB>")
    VOCABULARY: Vocabulary = Vocabulary(
        pieces=PIECES,
        kinds=(PieceKind.UNKNOWN, PieceKind.CONTROL, *[PieceKind.NORMAL] * 5, *[PieceKind.BYTE] * 3),
        punctuation=frozenset({"、"}),
    )

    @pytest.mark.parametrize(
        ("pieces", "expected"),
        [
            (("▁東", "京", "▁is"), ["東", "京", " is"]),
            (("▁", "▁東", "▁", "、"), ["", "東", "", "、"]),
            (("<s>", "京", "▁"), ["", "京", ""]),
            (("<0xE7>", "<0x8C>", "<0xAB>", "京"), ["猫", "", "", "京"]),
            (("<0xE7>", "京", "<unk>"), ["\ufffd", "京", "\ufffd"]),
            ((), []),
        ],
    )
    def test_write(self, pieces: tuple[str, ...], expected: list[str]) -> None:
        assert self.VOCABULARY.write([self.PIECES.index(piece) for piece in pieces]) == expected

    def test_read(self, tmp_path: Path) -> None:
        entries: list[tuple[str, float, str]] = [("<unk>", 0.0, "unknown"), ("東", -1.0, "normal")]
        (tmp_path / "tokenizer.json").write_text(json.dumps({"pieces": entries}), encoding="utf-8")
        vocabulary: Vocabulary = Vocabulary.read(tmp_path, frozenset())
        assert vocabulary.pieces == ("<unk>", "東")
        assert vocabulary.kinds == (PieceKind.UNKNOWN, PieceKind.NORMAL)
