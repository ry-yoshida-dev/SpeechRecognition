from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ..preprocessing import ChunkingSettings
from .backend import SpeechTranscriberBackend


@dataclass(frozen=True, kw_only=True)
class SpeechTranscriberSettings:
    """
    Everything needed to load and run a transcriber.

    Attributes
    ----------
    backend : SpeechTranscriberBackend
        Implementation that runs the model.
    parameters : dict[str, object | None]
        Fields of the parameter dataclass of the backend; missing ones take their defaults.
    weights : WeightsSettings
        Weights to load: those of ``TRANSCRIPTION_WEIGHTS``, or others in the form the backend takes.
    execution : RuntimeSettings
        Device, precision and chunks per forward pass.
    chunking : ChunkingSettings
        How long recordings are cut.
    """

    backend: SpeechTranscriberBackend
    parameters: dict[str, object | None] = field(default_factory=dict, hash=False)
    weights: WeightsSettings
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
