from pathlib import Path

import numpy as np
import pytest
from array_type import Float32Array
from audio_container import NumpyAudioContainer, SampleLayout
from audio_handler import AudioWriteParameters, SoundFileAudioWriter
from speech_factory import SpeechFactory

from speech_recognition import ChunkingSettings
from speech_recognition.preprocessing import SpeechConverter, SpeechFileReader, SpeechSplitter


class TestChunkingSettings:
    @pytest.mark.parametrize(
        "values",
        [
            {"chunk_seconds": 0.0},
            {"chunk_seconds": 3.0},
            {"search_seconds": 0.05},
            {"search_seconds": np.nan},
            {"chunk_seconds": np.inf},
        ],
    )
    def test_validation(self, values: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            ChunkingSettings(**values)


class TestSpeechSplitter:
    def test_short_speech_stays_whole(self) -> None:
        assert SpeechSplitter().split(SpeechFactory.noise(27.0)) == [slice(0, 27 * 16000)]
        assert SpeechSplitter().split(SpeechFactory.noise(0.0)) == []

    def test_cuts_are_in_the_quiet(self) -> None:
        samples: Float32Array = SpeechFactory.noise(70.0)
        samples[26 * 16000 : 26 * 16000 + 3200] = 0
        first, second, third = SpeechSplitter().split(samples)
        assert 26.0 <= first.stop / 16000 <= 26.2
        assert (first.start, second.start, third.start, third.stop) == (0, first.stop, second.stop, len(samples))

    @pytest.mark.parametrize("seconds", [27.01, 28.0, 60.0, 200.0])
    def test_no_chunk_is_longer_than_told(self, seconds: float) -> None:
        settings: ChunkingSettings = ChunkingSettings()
        chunks: list[slice] = SpeechSplitter(settings=settings).split(SpeechFactory.noise(seconds))
        assert max(chunk.stop - chunk.start for chunk in chunks) <= settings.longest_seconds * 16000
        assert all(earlier.stop == later.start for earlier, later in zip(chunks, chunks[1:], strict=False))


class TestSpeechConverter:
    def test_channels_are_mixed_and_resampled(self) -> None:
        stereo: NumpyAudioContainer = NumpyAudioContainer.from_layout(
            np.stack([np.full(44100, 16384, dtype=np.int16), np.zeros(44100, dtype=np.int16)]),
            44100,
            SampleLayout.CHANNEL_FIRST,
        )
        samples: Float32Array = SpeechConverter.convert(stereo)
        assert samples.shape == (16000,)
        assert samples.dtype == np.dtype(np.float32)
        assert samples[4000:12000] == pytest.approx(0.25, abs=1e-3)

    def test_samples_must_be_finite(self) -> None:
        silence: Float32Array = np.zeros(1600, dtype=np.float32)
        silence[3] = np.nan
        with pytest.raises(ValueError, match="finite"):
            SpeechConverter.convert(NumpyAudioContainer.from_layout(silence, 16000, SampleLayout.MONO))


class TestSpeechFileReader:
    def test_channels_are_mixed(self, tmp_path: Path) -> None:
        path: Path = tmp_path / "speech.wav"
        samples: Float32Array = SpeechFactory.noise(3.0)
        with SoundFileAudioWriter(str(path), AudioWriteParameters(sample_rate=16000, channel_count=2)) as writer:
            writer.write(np.stack([samples, np.zeros_like(samples)]))
        recording: NumpyAudioContainer = SpeechFileReader().read(path)
        assert (recording.sample_rate, recording.channel_count) == (16000, 1)
        assert recording.to_layout(SampleLayout.MONO) == pytest.approx(samples / 2, abs=1e-4)

    def test_files_longer_than_a_block(self, tmp_path: Path) -> None:
        path: Path = tmp_path / "speech.wav"
        samples: Float32Array = SpeechFactory.noise(1.0)
        # Whole blocks of silence before a second of noise.
        silence: Float32Array = np.zeros(SpeechFileReader.BLOCK_SIZE, dtype=np.float32)
        with SoundFileAudioWriter(str(path), AudioWriteParameters(sample_rate=16000, channel_count=1)) as writer:
            writer.write(np.concatenate((silence, samples))[None])
        read: np.ndarray = SpeechFileReader().read(path).to_layout(SampleLayout.MONO)
        assert len(read) == len(silence) + len(samples)
        assert read[len(silence) :] == pytest.approx(samples, abs=1e-4)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            SpeechFileReader().read(tmp_path / "none.wav")
