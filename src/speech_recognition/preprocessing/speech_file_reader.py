from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from array_type import Float32Array
from audio_container import NumpyAudioContainer, SampleLayout
from audio_handler import AudioBackend, AudioReaderFactory, AudioReadParameters, LastBlockPolicy


@dataclass(frozen=True, kw_only=True)
class SpeechFileReader:
    """
    Reads the speech of a file, mixing its channels while reading, so that only one is held in memory.

    Attributes
    ----------
    backend : AudioBackend
        Library that decodes: ``SOUNDFILE`` for WAV, FLAC, OGG and MP3, or ``TORCHCODEC`` for everything FFmpeg reads,
        videos included, which needs the extra ``video``.
    """

    backend: AudioBackend = AudioBackend.SOUNDFILE
    BLOCK_SIZE: ClassVar[int] = 1 << 20

    def read(self, path: Path) -> NumpyAudioContainer:
        """
        Read a file.

        Parameters
        ----------
        path : Path
            Audio file, or a video with the backend ``TORCHCODEC``.

        Returns
        -------
        NumpyAudioContainer
            One channel at the rate of the file.

        Raises
        ------
        FileNotFoundError
            If there is no such file.
        ModuleNotFoundError
            If the backend is not installed.
        """
        if not path.is_file():
            raise FileNotFoundError(f"no file at {path}")
        parameters: AudioReadParameters = AudioReadParameters(
            block_size=self.BLOCK_SIZE, last_block_policy=LastBlockPolicy.KEEP
        )
        with AudioReaderFactory(self.backend).build(str(path), parameters) as reader:
            channels: list[Float32Array] = [np.asarray(block, dtype=np.float32).mean(axis=0) for block in reader]
            return NumpyAudioContainer.from_layout(
                np.concatenate(channels) if channels else np.empty(0, dtype=np.float32),
                reader.metadata.sample_rate,
                SampleLayout.MONO,
            )
