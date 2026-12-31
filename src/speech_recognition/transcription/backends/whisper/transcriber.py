from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, cast, override

import torch
from array_type import Float32Array
from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeKind, TorchDevicePlacement
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from transformers import BatchFeature, WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

from ....preprocessing import SpeechConverter
from ....results import SpokenLanguage, TimedText, Transcript
from ...settings import SpeechTranscriberSettings
from ...transcriber import SpeechTranscriber
from ...weights import TRANSCRIPTION_WEIGHTS
from .parameters import WhisperParameters


@dataclass(frozen=True, eq=False, kw_only=True)
class WhisperTranscriber(SpeechTranscriber):
    """
    Transcriber of the ``whisper`` backend, which times phrases rather than words.

    Attributes
    ----------
    parameters : WhisperParameters
        Parameters of the settings.
    extractor : WhisperFeatureExtractor
        Spectrogram the network takes.
    tokenizer : WhisperTokenizer
        Text of the labels.
    model : WhisperForConditionalGeneration
        The network, on the device of ``placement``.
    placement : TorchDevicePlacement
        Device and precision of the network.
    language_labels : dict[int, SpokenLanguage]
        Languages by the label the network names them with.
    """

    parameters: WhisperParameters
    extractor: WhisperFeatureExtractor
    tokenizer: WhisperTokenizer
    model: WhisperForConditionalGeneration
    placement: TorchDevicePlacement
    language_labels: dict[int, SpokenLanguage]
    LONGEST_SECONDS: ClassVar[float] = 30.0
    """What the network hears at once."""

    @classmethod
    def load(cls, settings: SpeechTranscriberSettings, model_downloader: ModelDownloader) -> "WhisperTranscriber":
        """
        Load the checkpoint ``settings.weights`` names, a ``transformers`` folder or Hub repository.

        Parameters
        ----------
        settings : SpeechTranscriberSettings
            Settings with ``backend: whisper``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        WhisperTranscriber
            Loaded transcriber.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If a parameter is invalid, ``runtime`` is not ``pytorch``, chunks can be over 30 seconds long, or the
            checkpoint knows one language only.
        OSError
            If the checkpoint cannot be found.
        """
        parameters: WhisperParameters = DataclassInitializer.build(WhisperParameters, settings.parameters)
        if settings.execution.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"whisper runs in PyTorch only. got runtime {settings.execution.runtime.value}")
        cls._check_chunking(settings, cls.LONGEST_SECONDS)
        placement: TorchDevicePlacement = TorchDevicePlacement(settings.execution.device, settings.execution.precision)
        location: TransformersLocation = model_downloader.locate(TRANSCRIPTION_WEIGHTS, settings.weights)
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        model: WhisperForConditionalGeneration = loader.load_model(
            WhisperForConditionalGeneration, dtype=placement.dtype
        )
        labels: dict[str, int] = getattr(model.generation_config, "lang_to_id", {})
        if not labels:
            raise ValueError(f"{loader.location} does not tell the labels of its languages.")
        placement.prepare_model(model)
        # The labels of languages are written <|ja|>.
        languages: dict[int, SpokenLanguage] = {
            label: SpokenLanguage(token.strip("<|>")) for token, label in labels.items()
        }
        return cls(
            settings=settings,
            license=location.license,
            languages=frozenset(languages.values()),
            parameters=parameters,
            extractor=WhisperFeatureExtractor.from_pretrained(**location.keywords),
            tokenizer=cast(WhisperTokenizer, loader.load_tokenizer()),
            model=model,
            placement=placement,
            language_labels=languages,
        )

    @override
    def _transcribe(self, chunks: Sequence[Float32Array], language: SpokenLanguage | None) -> list[Transcript]:
        # The 30 seconds are heard once. Going on where the last phrase ended, as transformers does with longer input,
        # makes the network write farewells into the silence at the end of nearly every chunk.
        inputs: BatchFeature = self.extractor(
            list(chunks),
            sampling_rate=SpeechConverter.SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )
        features: torch.Tensor = self.placement.to_model_input(inputs["input_features"])
        is_checked: bool = len(self.parameters.temperatures) > 1
        with torch.inference_mode():
            languages: list[SpokenLanguage] = [language] * len(chunks) if language else self._languages(features)
            outputs: Mapping[str, object] = cast(
                Mapping[str, object],
                self.model.generate(
                    input_features=features,
                    attention_mask=self.placement.to_device(inputs["attention_mask"]),
                    language=[spoken.value for spoken in languages],
                    task="transcribe",
                    return_timestamps=True,
                    return_segments=True,
                    temperature=self.parameters.temperatures if is_checked else self.parameters.temperatures[0],
                    compression_ratio_threshold=self.parameters.maximum_compression_ratio if is_checked else None,
                    logprob_threshold=self.parameters.minimum_log_probability if is_checked else None,
                    no_speech_threshold=self.parameters.maximum_silence_probability if is_checked else None,
                ),
            )
        segments: list[list[dict[str, torch.Tensor]]] = cast(list[list[dict[str, torch.Tensor]]], outputs["segments"])
        return [
            self._transcript(phrases, spoken, len(chunk) / SpeechConverter.SAMPLE_RATE)
            for phrases, spoken, chunk in zip(segments, languages, chunks, strict=True)
        ]

    def _languages(self, features: torch.Tensor) -> list[SpokenLanguage]:
        labels: list[int] = cast(list[int], self.model.detect_language(features).tolist())
        return [self.language_labels[label] for label in labels]

    def _transcript(
        self, phrases: list[dict[str, torch.Tensor]], language: SpokenLanguage, seconds: float
    ) -> Transcript:
        pieces: list[TimedText] = []
        for phrase in phrases:
            text: str = self.tokenizer.decode(
                phrase["tokens"], skip_special_tokens=True, clean_up_tokenization_spaces=False
            ).rstrip()
            text = text if pieces else text.lstrip()
            if not text:
                continue
            # The network can time a phrase before the one it follows, or in the silence the chunk is filled up with.
            earliest: float = pieces[-1].start_seconds if pieces else 0.0
            start: float = min(max(float(phrase["start"]), earliest), seconds)
            pieces.append(
                TimedText(text=text, start_seconds=start, end_seconds=min(max(float(phrase["end"]), start), seconds))
            )
        return Transcript(pieces=tuple(pieces), language=language, duration_seconds=seconds)
