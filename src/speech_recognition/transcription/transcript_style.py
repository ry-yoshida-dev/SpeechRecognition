from enum import StrEnum


class TranscriptStyle(StrEnum):
    """
    How closely a transcript keeps to what was said, for the models that offer a choice.

    Attributes
    ----------
    VERBATIM : str
        Every word, with fillers, repetitions and false starts.
    CLEAN : str
        What the speaker meant to say, without them.
    """

    VERBATIM = "verbatim"
    CLEAN = "clean"
