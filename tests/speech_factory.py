import numpy as np
from array_type import Float32Array
from audio_container import NumpyAudioContainer, SampleLayout


class SpeechFactory:
    """Makes recordings of noise, which no test understands as speech."""

    @staticmethod
    def noise(seconds: float, sample_rate: int = 16000) -> Float32Array:
        generator: np.random.Generator = np.random.default_rng(0)
        return generator.uniform(-0.5, 0.5, round(seconds * sample_rate)).astype(np.float32)

    @classmethod
    def recording(cls, seconds: float, sample_rate: int = 16000) -> NumpyAudioContainer:
        return NumpyAudioContainer.from_layout(cls.noise(seconds, sample_rate), sample_rate, SampleLayout.MONO)
