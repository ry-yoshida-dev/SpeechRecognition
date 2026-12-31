import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

from dataclass_initializer import DataclassInitializer

from .spectrogram_settings import SpectrogramSettings


@dataclass(frozen=True, kw_only=True)
class HaasConfiguration:
    """
    The fields of the ``config.json`` of a model this package uses.

    Attributes
    ----------
    format : int
        Version of the layout of the folder.
    sample_rate : int
        Rate of the speech in hertz.
    mel : SpectrogramSettings
        How the spectrogram is computed.
    subsampling : int
        Spectrogram frames per frame of the encoder.
    blank_id : int
        Label that stands for no text.
    durations : tuple[int, ...]
        Frames a label may last, by the class the model answers with.
    max_symbols : int
        Most labels in one frame.
    state_size : int
        Size of the state of the prediction network.
    modes : tuple[str, ...]
        Styles of transcripts, by the number the model takes.
    speaker_embedding_dim : int
        Size of the vector that names a speaker to follow.
    punctuation : tuple[str, ...]
        Characters that take no space before them.
    """

    format: int
    sample_rate: int
    mel: SpectrogramSettings
    subsampling: int
    blank_id: int
    durations: tuple[int, ...]
    max_symbols: int
    state_size: int
    modes: tuple[str, ...]
    speaker_embedding_dim: int
    punctuation: tuple[str, ...]
    FILE_NAME: ClassVar[str] = "config.json"
    FORMAT: ClassVar[int] = 1

    @classmethod
    def read(cls, folder: Path) -> Self:
        """
        Read the configuration of a model.

        Parameters
        ----------
        folder : Path
            Folder of the model.

        Returns
        -------
        Self
            Its configuration.

        Raises
        ------
        FileNotFoundError
            If the folder has no ``config.json``.
        ValueError
            If the folder has another layout.
        """
        fields: dict[str, object] = json.loads((folder / cls.FILE_NAME).read_text(encoding="utf-8"))
        if fields.get("format") != cls.FORMAT:
            raise ValueError(f"{folder} must have the layout {cls.FORMAT}. got {fields.get('format')}")
        return DataclassInitializer.build(
            cls, {name: value for name, value in fields.items() if name in cls.__dataclass_fields__}
        )
