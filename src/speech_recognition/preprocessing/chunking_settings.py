import math
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ChunkingSettings:
    """
    How long recordings are cut into the chunks a model hears at once. Every cut is made where it is quiet.

    Attributes
    ----------
    chunk_seconds : float
        Aimed length of a chunk; recordings up to it are not cut.
    search_seconds : float
        How far before or after its aimed place a cut may be.
    quiet_window_seconds : float
        Length of the stretch whose loudness is compared; the cut is at the center of the quietest.

    Raises
    ------
    ValueError
        If a value is not positive and finite, or ``search_seconds`` is over half of ``chunk_seconds`` or shorter than
        ``quiet_window_seconds``.
    """

    chunk_seconds: float = 27.0
    search_seconds: float = 2.0
    quiet_window_seconds: float = 0.1

    def __post_init__(self) -> None:
        values: tuple[float, ...] = (self.chunk_seconds, self.search_seconds, self.quiet_window_seconds)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError(f"the seconds must be positive and finite. got {self}")
        if not self.quiet_window_seconds <= self.search_seconds <= self.chunk_seconds / 2:
            raise ValueError(f"quiet_window_seconds <= search_seconds <= chunk_seconds / 2 must hold. got {self}")

    @property
    def longest_seconds(self) -> float:
        """
        Length no chunk exceeds.

        Returns
        -------
        float
            Length of a chunk cut as late as allowed.
        """
        return self.chunk_seconds + self.search_seconds + self.quiet_window_seconds
