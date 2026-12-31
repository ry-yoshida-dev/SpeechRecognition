from dataclasses import dataclass, field

import numpy as np
from array_type import Float32Array, Float64Array

from .chunking_settings import ChunkingSettings
from .speech_converter import SpeechConverter


@dataclass(frozen=True, kw_only=True)
class SpeechSplitter:
    """
    Cuts long speech where it is quiet, so that no word is cut.

    Attributes
    ----------
    settings : ChunkingSettings
        Lengths of the chunks and of the search for quiet.
    """

    settings: ChunkingSettings = field(default_factory=ChunkingSettings)

    def split(self, samples: Float32Array) -> list[slice]:
        """
        Find the chunks.

        Parameters
        ----------
        samples : Float32Array
            Speech of shape (N,) at 16 kHz.

        Returns
        -------
        list[slice]
            Ranges of samples that cover the speech in order without gaps; none for no samples.
        """
        chunk: int = self._sample_count(self.settings.chunk_seconds)
        search: int = self._sample_count(self.settings.search_seconds)
        window: int = self._sample_count(self.settings.quiet_window_seconds)
        chunks: list[slice] = []
        start: int = 0
        while len(samples) - start > chunk:
            low: int = start + chunk - search
            high: int = min(start + chunk + search, len(samples))
            cut: int = low + self._quietest(samples[low:high], window) + window // 2
            chunks.append(slice(start, cut))
            start = cut
        if start < len(samples):
            chunks.append(slice(start, len(samples)))
        return chunks

    @staticmethod
    def _sample_count(seconds: float) -> int:
        return round(seconds * SpeechConverter.SAMPLE_RATE)

    @staticmethod
    def _quietest(samples: Float32Array, window: int) -> int:
        energies: Float64Array = np.concatenate(([0.0], np.cumsum(samples.astype(np.float64) ** 2)))
        return int(np.argmin(energies[window:] - energies[:-window]))
