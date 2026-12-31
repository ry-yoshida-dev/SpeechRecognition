from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class SpokenLabel:
    """
    A label the model heard.

    Attributes
    ----------
    label : int
        Number of its piece in the vocabulary.
    frame : int
        Frame of the encoder it was heard in.
    duration : int
        Frames until the model listens for the next.
    """

    label: int
    frame: int
    duration: int
