import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

from .piece_kind import PieceKind


@dataclass(frozen=True, kw_only=True)
class Vocabulary:
    """
    Writes labels as text.

    Attributes
    ----------
    pieces : tuple[str, ...]
        Piece of every label.
    kinds : tuple[PieceKind, ...]
        Kind of every piece.
    punctuation : frozenset[str]
        Characters that take no space before them.
    """

    pieces: tuple[str, ...]
    kinds: tuple[PieceKind, ...]
    punctuation: frozenset[str]
    SPACE: ClassVar[str] = "▁"
    REPLACEMENT: ClassVar[str] = "\ufffd"

    @classmethod
    def read(cls, folder: Path, punctuation: frozenset[str]) -> Self:
        """
        Read the vocabulary of a model.

        Parameters
        ----------
        folder : Path
            Folder of the model, with its ``tokenizer.json``.
        punctuation : frozenset[str]
            Characters that take no space before them.

        Returns
        -------
        Self
            Vocabulary of the model.

        Raises
        ------
        FileNotFoundError
            If the folder has no ``tokenizer.json``.
        """
        entries: list[tuple[str, float, str]] = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))[
            "pieces"
        ]
        return cls(
            pieces=tuple(piece for piece, _, _ in entries),
            kinds=tuple(PieceKind(kind) for _, _, kind in entries),
            punctuation=punctuation,
        )

    def write(self, labels: Sequence[int]) -> list[str]:
        """
        Write labels as text, keeping what each of them adds.

        Parameters
        ----------
        labels : Sequence[int]
            Labels in the order spoken.

        Returns
        -------
        list[str]
            Text of every label, which joined give the whole text without space at its ends. A character of several
            bytes is the text of the label of its first byte; the others are empty.
        """
        characters: list[tuple[str, int]] = [
            (character, index) for index, text in enumerate(self._texts(labels)) for character in text
        ]
        texts: list[str] = [""] * len(labels)
        is_started: bool = False
        for position, (character, index) in enumerate(characters):
            if character.isspace():
                # The rest being space only, or punctuation, takes no space before it.
                following: str = characters[position + 1][0] if position + 1 < len(characters) else ""
                is_kept: bool = is_started and bool(following) and following not in self.punctuation
                if not is_kept or following.isspace():
                    continue
            is_started = True
            texts[index] += character
        return texts

    def _texts(self, labels: Sequence[int]) -> list[str]:
        texts: list[str] = []
        run: list[int] = []
        for index, label in enumerate(labels):
            match self.kinds[label]:
                case PieceKind.NORMAL | PieceKind.USER_DEFINED:
                    texts.append(self.pieces[label].replace(self.SPACE, " "))
                case PieceKind.UNKNOWN:
                    texts.append(self.REPLACEMENT)
                case PieceKind.CONTROL:
                    texts.append("")
                case PieceKind.BYTE:
                    texts.append("")
                    run.append(index)
                    if index + 1 == len(labels) or self.kinds[labels[index + 1]] is not PieceKind.BYTE:
                        # Pieces of bytes are written <0x1F>.
                        data: bytes = bytes(int(self.pieces[labels[position]][3:5], 16) for position in run)
                        texts[run[0]] = data.decode("utf-8", errors="replace")
                        run.clear()
        return texts
