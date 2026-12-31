from typing import ClassVar

import numpy as np
from array_type import Float32Array
from audio_container import NumpyAudioContainer, SampleFormat, SampleLayout


class SpeechConverter:
    """
    Converts recordings to what every model hears: one channel of ``float32`` at 16 kHz.
    """

    SAMPLE_RATE: ClassVar[int] = 16000

    @classmethod
    def convert(cls, recording: NumpyAudioContainer) -> Float32Array:
        """
        Mix the channels and resample.

        Parameters
        ----------
        recording : NumpyAudioContainer
            Recording of any rate, channel count and sample format.

        Returns
        -------
        Float32Array
            Samples of shape (N,), full scale being 1.

        Raises
        ------
        ValueError
            If a sample is not finite.
        """
        samples: np.ndarray = (
            recording.to_sample_format(SampleFormat.FLOAT32)
            .downmix_to_mono()
            .resample(cls.SAMPLE_RATE)
            .to_layout(SampleLayout.MONO)
        )
        if not np.isfinite(samples).all():
            raise ValueError("the recording holds samples that are not finite.")
        return np.ascontiguousarray(samples, dtype=np.float32)
