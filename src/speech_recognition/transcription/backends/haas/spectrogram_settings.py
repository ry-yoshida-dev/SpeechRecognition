from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class SpectrogramSettings:
    """
    The ``mel`` section of the ``config.json`` of a model.

    Attributes
    ----------
    n_fft : int
        Samples per Fourier transform.
    hop : int
        Samples between the starts of frames.
    preemph : float
        Share of the previous sample subtracted from each.
    log_guard : float
        Power added before taking the logarithm.
    std_eps : float
        Value added to the standard deviations that divide the bands.
    n_mels : int
        Frequency bands.
    """

    n_fft: int
    hop: int
    preemph: float
    log_guard: float
    std_eps: float
    n_mels: int
