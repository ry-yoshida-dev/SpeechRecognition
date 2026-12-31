from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class WhisperParameters:
    """
    The ``parameters`` section of ``SpeechTranscriberSettings`` with ``backend: whisper``. The defaults are the
    published ones.

    A transcript that fails a check is tried again at the next temperature, where labels are drawn at random, which
    leaves the loops the model can fall into.

    Attributes
    ----------
    temperatures : tuple[float, ...]
        Temperatures to try in turn; 0 takes the most probable label. One value turns the checks off.
    maximum_compression_ratio : float
        Ratio of the size of the labels to their compressed size above which a transcript repeats itself.
    minimum_log_probability : float
        Mean logarithmic probability of the labels below which a transcript is a guess.
    maximum_silence_probability : float
        Probability of silence above which a guess is dropped instead of tried again.

    Raises
    ------
    ValueError
        If ``temperatures`` is empty, or holds a negative value.
    """

    temperatures: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    maximum_compression_ratio: float = 1.35
    minimum_log_probability: float = -1.0
    maximum_silence_probability: float = 0.6

    def __post_init__(self) -> None:
        if not self.temperatures or min(self.temperatures) < 0:
            raise ValueError(f"temperatures must hold values of at least 0. got {self.temperatures}")
