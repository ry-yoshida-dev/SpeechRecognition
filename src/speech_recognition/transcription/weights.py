"""The weights every backend offers, in one catalog."""

from model_downloader import ModelCatalog

from .backends.cohere.weights import COHERE_WEIGHTS
from .backends.haas.weights import HAAS_WEIGHTS
from .backends.whisper.weights import WHISPER_WEIGHTS

TRANSCRIPTION_WEIGHTS: ModelCatalog = ModelCatalog(weights=(*HAAS_WEIGHTS, *COHERE_WEIGHTS, *WHISPER_WEIGHTS))
"""All weights the presets name, with their pinned files, digests, license and origin."""
