from enum import StrEnum


class PieceKind(StrEnum):
    """
    What a piece of the vocabulary stands for, as SentencePiece tells them apart.

    Attributes
    ----------
    NORMAL : str
        Text, in which ``▁`` stands for a space.
    USER_DEFINED : str
        Text that is never cut.
    BYTE : str
        One byte of a character without a piece of its own.
    CONTROL : str
        A mark that is no text.
    UNKNOWN : str
        A character the vocabulary lacks.
    """

    NORMAL = "normal"
    USER_DEFINED = "user_defined"
    BYTE = "byte"
    CONTROL = "control"
    UNKNOWN = "unknown"
