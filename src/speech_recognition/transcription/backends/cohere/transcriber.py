from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, cast, override

import torch
from array_type import Float32Array
from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeKind, TorchDevicePlacement
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from transformers import BatchFeature, CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
    CohereAsrV2AlignmentLogits,
    CohereAsrV2GenerateOutput,
)

from ....preprocessing import SpeechConverter
from ....results import SpokenLanguage, TimedText, Transcript
from ...settings import SpeechTranscriberSettings
from ...transcriber import SpeechTranscriber
from ...weights import TRANSCRIPTION_WEIGHTS
from .parameters import CohereParameters
from .timed_text_builder import TimedTextBuilder


@dataclass(frozen=True, eq=False, kw_only=True)
class CohereTranscriber(SpeechTranscriber):
    """
    Transcriber of the ``cohere`` backend. It does not tell which language it heard.

    Attributes
    ----------
    parameters : CohereParameters
        Parameters of the settings.
    processor : CohereAsrV2Processor
        Prepares speech and prompts, writes labels as text and times words.
    model : CohereAsrV2ForConditionalGeneration
        The network, on the device of ``placement``.
    placement : TorchDevicePlacement
        Device and precision of the network.
    """

    parameters: CohereParameters
    processor: CohereAsrV2Processor
    model: CohereAsrV2ForConditionalGeneration
    placement: TorchDevicePlacement
    LANGUAGES: ClassVar[frozenset[SpokenLanguage]] = frozenset(
        {
            SpokenLanguage.ARABIC,
            SpokenLanguage.CHINESE,
            SpokenLanguage.DUTCH,
            SpokenLanguage.ENGLISH,
            SpokenLanguage.FRENCH,
            SpokenLanguage.GERMAN,
            SpokenLanguage.GREEK,
            SpokenLanguage.ITALIAN,
            SpokenLanguage.JAPANESE,
            SpokenLanguage.KOREAN,
            SpokenLanguage.POLISH,
            SpokenLanguage.PORTUGUESE,
            SpokenLanguage.SPANISH,
            SpokenLanguage.VIETNAMESE,
        }
    )
    LONGEST_SECONDS: ClassVar[float] = 35.0
    """Longest chunk the processor does not cut."""

    @classmethod
    def load(cls, settings: SpeechTranscriberSettings, model_downloader: ModelDownloader) -> "CohereTranscriber":
        """
        Load the checkpoint ``settings.weights`` names, a ``transformers`` folder or Hub repository.

        Parameters
        ----------
        settings : SpeechTranscriberSettings
            Settings with ``backend: cohere``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        CohereTranscriber
            Loaded transcriber.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If a parameter is invalid, ``runtime`` is not ``pytorch``, or chunks can be over 35 seconds long.
        OSError
            If the checkpoint cannot be found.
        """
        parameters: CohereParameters = DataclassInitializer.build(CohereParameters, settings.parameters)
        if settings.execution.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"cohere runs in PyTorch only. got runtime {settings.execution.runtime.value}")
        cls._check_chunking(settings, cls.LONGEST_SECONDS)
        placement: TorchDevicePlacement = TorchDevicePlacement(settings.execution.device, settings.execution.precision)
        location: TransformersLocation = model_downloader.locate(TRANSCRIPTION_WEIGHTS, settings.weights)
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        model: CohereAsrV2ForConditionalGeneration = loader.load_model(
            CohereAsrV2ForConditionalGeneration, dtype=placement.dtype
        )
        placement.prepare_model(model)
        return cls(
            settings=settings,
            license=location.license,
            languages=cls.LANGUAGES,
            parameters=parameters,
            processor=CohereAsrV2Processor.from_pretrained(**location.keywords),
            model=model,
            placement=placement,
        )

    @override
    def _transcribe(self, chunks: Sequence[Float32Array], language: SpokenLanguage | None) -> list[Transcript]:
        code: str | None = None if language is None else language.value
        inputs: BatchFeature = cast(
            BatchFeature,
            self.processor.apply_transcription_request(
                list(chunks), language=code, transcript_mode=self.parameters.style.value
            ),
        )
        mask: torch.Tensor = self.placement.to_device(inputs["attention_mask"])
        with torch.inference_mode():
            outputs: CohereAsrV2GenerateOutput = cast(
                CohereAsrV2GenerateOutput,
                self.model.generate(
                    input_features=self.placement.to_model_input(inputs["input_features"]),
                    attention_mask=mask,
                    decoder_input_ids=self.placement.to_device(inputs["decoder_input_ids"]),
                    return_alignment_logits=True,
                ),
            )
        texts: list[str] = cast(list[str], self.processor.decode(outputs.sequences, skip_special_tokens=True))
        alignments: list[dict[str, list[dict[str, object]]]] = cast(
            list[dict[str, list[dict[str, object]]]],
            self.processor.align_word_timestamps(
                texts, cast(CohereAsrV2AlignmentLogits, outputs.alignment_logits), mask, language=code
            ),
        )
        return [
            self._transcript(text, alignment["chunks"], language, len(chunk) / SpeechConverter.SAMPLE_RATE)
            for text, alignment, chunk in zip(texts, alignments, chunks, strict=True)
        ]

    @staticmethod
    def _transcript(
        text: str, words: list[dict[str, object]], language: SpokenLanguage | None, seconds: float
    ) -> Transcript:
        timed: list[TimedText] = []
        for word in words:
            start, end = cast(tuple[float, float], word["timestamp"])
            timed.append(
                TimedText(
                    text=cast(str, word["text"]), start_seconds=min(start, seconds), end_seconds=min(end, seconds)
                )
            )
        return Transcript(
            pieces=TimedTextBuilder.build(text, timed, seconds), language=language, duration_seconds=seconds
        )
