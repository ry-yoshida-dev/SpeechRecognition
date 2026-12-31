from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class TimedText:
    """
    Text with the time it is spoken.

    Attributes
    ----------
    text : str
        The text, with the space before it where one belongs between it and the text it follows.
    start_seconds : float
        Start, from the start of the recording.
    end_seconds : float
        End, no earlier than the start.

    Raises
    ------
    ValueError
        If ``text`` is empty, or not ``0 <= start_seconds <= end_seconds``.
    """

    text: str
    start_seconds: float
    end_seconds: float

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError("text must not be empty.")
        if not 0 <= self.start_seconds <= self.end_seconds:
            raise ValueError(
                f"0 <= start_seconds <= end_seconds must hold. got {self.start_seconds} and {self.end_seconds}"
            )

    def shifted(self, seconds: float) -> "TimedText":
        """
        Move the text in time.

        Parameters
        ----------
        seconds : float
            Seconds added to both times.

        Returns
        -------
        TimedText
            The same text at its new time.
        """
        return TimedText(
            text=self.text, start_seconds=self.start_seconds + seconds, end_seconds=self.end_seconds + seconds
        )
