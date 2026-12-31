from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from array_type import Complex64Array, Float32Array, Float64Array

from .spectrogram_settings import SpectrogramSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class SpectrogramExtractor:
    """
    Computes the logarithmic mel spectrogram the encoder takes, each band of it normalized over the chunk.

    Attributes
    ----------
    settings : SpectrogramSettings
        Settings of the model.
    window : Float32Array
        Weights of the samples of a frame, shape (n_fft,).
    filters : Float32Array
        Weights of the frequencies in every band, shape (n_mels, n_fft // 2 + 1).
    """

    settings: SpectrogramSettings
    window: Float32Array
    filters: Float32Array

    @classmethod
    def read(cls, folder: Path, settings: SpectrogramSettings) -> Self:
        """
        Read the window and the filters published with a model.

        Parameters
        ----------
        folder : Path
            Folder of the model.
        settings : SpectrogramSettings
            Settings of the model.

        Returns
        -------
        Self
            Extractor of the model.

        Raises
        ------
        FileNotFoundError
            If a file is missing.
        ValueError
            If a file has another size than the settings say.
        """
        window: np.ndarray = np.fromfile(folder / "mel_window.f32", dtype="<f4").astype(np.float32)
        filters: np.ndarray = np.fromfile(folder / "mel_filterbank.f32", dtype="<f4").astype(np.float32)
        bins: int = settings.n_fft // 2 + 1
        if window.size > settings.n_fft or filters.size != settings.n_mels * bins:
            raise ValueError(f"the window and the filters in {folder} do not match {settings}.")
        left: int = (settings.n_fft - window.size) // 2
        return cls(
            settings=settings,
            window=np.pad(window, (left, settings.n_fft - window.size - left)),
            filters=filters.reshape(settings.n_mels, bins),
        )

    def extract(self, samples: Float32Array) -> Float32Array:
        """
        Compute the spectrogram of a chunk.

        Parameters
        ----------
        samples : Float32Array
            Speech of shape (N,), of at least one hop.

        Returns
        -------
        Float32Array
            Spectrogram of shape (n_mels, N // hop).
        """
        half: int = self.settings.n_fft // 2
        emphasized: Float32Array = np.zeros(len(samples) + 2 * half, dtype=np.float32)
        emphasized[half : half + len(samples)] = samples
        emphasized[half + 1 : half + len(samples)] -= np.float32(self.settings.preemph) * samples[:-1]
        frames: Float32Array = np.lib.stride_tricks.sliding_window_view(emphasized, self.settings.n_fft)[
            :: self.settings.hop
        ][: len(samples) // self.settings.hop]
        spectrum: Complex64Array = np.fft.rfft(frames * self.window, axis=1).astype(np.complex64)
        power: Float32Array = spectrum.real.astype(np.float32) ** 2 + spectrum.imag.astype(np.float32) ** 2
        bands: Float64Array = np.log(self.filters @ power.T + np.float32(self.settings.log_guard)).astype(np.float64)
        centered: Float64Array = bands - bands.mean(axis=1, keepdims=True)
        deviations: Float64Array = np.sqrt((centered**2).sum(axis=1, keepdims=True) / max(bands.shape[1] - 1, 1))
        return (centered / (deviations + self.settings.std_eps)).astype(np.float32)
