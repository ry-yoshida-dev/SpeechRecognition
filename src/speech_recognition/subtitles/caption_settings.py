import math
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class CaptionSettings:
    """
    How much a caption holds.

    Attributes
    ----------
    maximum_width : int
        Longest text, counted in half-width characters: a Japanese character counts as two.
    maximum_seconds : float
        Longest time a caption covers.
    minimum_seconds : float
        Time a caption is shown at least, if the next does not start before.
    pause_seconds : float
        Silence that ends a caption.

    Raises
    ------
    ValueError
        If ``maximum_width`` is below 2, a time is negative or not finite, or ``minimum_seconds`` is above
        ``maximum_seconds``.
    """

    maximum_width: int = 60
    maximum_seconds: float = 7.0
    minimum_seconds: float = 1.0
    pause_seconds: float = 0.6

    def __post_init__(self) -> None:
        if self.maximum_width < 2:
            raise ValueError(f"maximum_width must be at least 2. got {self.maximum_width}")
        times: tuple[float, ...] = (self.maximum_seconds, self.minimum_seconds, self.pause_seconds)
        if not all(math.isfinite(time) and time >= 0 for time in times):
            raise ValueError(f"the seconds must be finite and not negative. got {self}")
        if self.minimum_seconds > self.maximum_seconds:
            raise ValueError(f"minimum_seconds must not exceed maximum_seconds. got {self}")
