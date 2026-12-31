from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from array_type import Float32Array
from dataclass_initializer import DataclassInitializer
from inference_engine import Array, Device, ModelRuntime, OnnxRuntimeOptions, RuntimeKind, RuntimeSettings
from model_downloader import DownloadedModel, ModelDownloader

from ....preprocessing import SpeechConverter
from ....results import SpokenLanguage, TimedText, Transcript
from ...settings import SpeechTranscriberSettings
from ...transcriber import SpeechTranscriber
from ...transcript_style import TranscriptStyle
from ...weights import TRANSCRIPTION_WEIGHTS
from .configuration import HaasConfiguration
from .label_decoder import LabelDecoder
from .parameters import HaasParameters
from .spectrogram_extractor import SpectrogramExtractor
from .spoken_label import SpokenLabel
from .vocabulary import Vocabulary


@dataclass(frozen=True, eq=False, kw_only=True)
class HaasTranscriber(SpeechTranscriber):
    """
    Transcriber of the ``haas`` backend, whose encoder takes one chunk at a time.

    Attributes
    ----------
    parameters : HaasParameters
        Parameters of the settings.
    configuration : HaasConfiguration
        Configuration of the model.
    extractor : SpectrogramExtractor
        Spectrogram the encoder takes.
    encoder : ModelRuntime
        The network that hears the speech.
    decoder : LabelDecoder
        Finds the labels in the output of the encoder.
    vocabulary : Vocabulary
        Text of the labels.
    """

    parameters: HaasParameters
    configuration: HaasConfiguration
    extractor: SpectrogramExtractor
    encoder: ModelRuntime
    decoder: LabelDecoder
    vocabulary: Vocabulary
    LONGEST_SECONDS: ClassVar[float] = 300.0
    """Longest chunk the publishers allow."""

    @classmethod
    def load(cls, settings: SpeechTranscriberSettings, model_downloader: ModelDownloader) -> "HaasTranscriber":
        """
        Open the model ``settings.weights`` names, a folder as published in ``third-intelligence/Haas-ja-v1.5-ONNX``.

        Parameters
        ----------
        settings : SpeechTranscriberSettings
            Settings with ``backend: haas``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        HaasTranscriber
            Loaded transcriber.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If a parameter is invalid, ``runtime`` is not ``onnx``, chunks can be over five minutes long, or the folder
            has another layout.
        FileNotFoundError
            If the weights are neither in the catalog nor a folder, or a file is missing.
        """
        parameters: HaasParameters = DataclassInitializer.build(HaasParameters, settings.parameters)
        if settings.execution.runtime is not RuntimeKind.ONNX:
            raise ValueError(f"haas runs in ONNX Runtime only. got runtime {settings.execution.runtime.value}")
        cls._check_chunking(settings, cls.LONGEST_SECONDS)
        files: DownloadedModel = model_downloader.resolve(TRANSCRIPTION_WEIGHTS, settings.weights)
        folder: Path = files.weights_path if files.weights_path.is_dir() else files.weights_path.parent
        configuration: HaasConfiguration = HaasConfiguration.read(folder)
        # The decoder is small and called once per label, which costs more to send to a GPU than to compute.
        cpu: RuntimeSettings = replace(settings.execution, device=Device.CPU, onnx_runtime=OnnxRuntimeOptions())
        return cls(
            settings=replace(settings, execution=replace(settings.execution, batch_size=1)),
            license=files.license,
            languages=frozenset({SpokenLanguage.JAPANESE}),
            parameters=parameters,
            configuration=configuration,
            extractor=SpectrogramExtractor.read(folder, configuration.mel),
            encoder=settings.execution.open_model(folder, "encoder.onnx"),
            decoder=LabelDecoder(
                configuration=configuration,
                step=cpu.open_model(folder, "decoder_step.onnx"),
                joint=cpu.open_model(folder, "decoder_joint.onnx"),
            ),
            vocabulary=Vocabulary.read(folder, frozenset(configuration.punctuation)),
        )

    @override
    def _transcribe(self, chunks: Sequence[Float32Array], language: SpokenLanguage | None) -> list[Transcript]:
        return [self._transcribe_chunk(chunk) for chunk in chunks]

    def _transcribe_chunk(self, chunk: Float32Array) -> Transcript:
        seconds: float = len(chunk) / SpeechConverter.SAMPLE_RATE
        # A weight of zero tells the encoder to follow every speaker.
        answer: dict[str, Array] = self.encoder.run(
            {
                "mel": self.extractor.extract(chunk)[None],
                "speaker_embedding": np.zeros((1, self.configuration.speaker_embedding_dim), dtype=np.float32),
                "speaker_weight": np.zeros(1, dtype=np.float32),
            }
        )
        frames: Float32Array = answer["encoded_projected"][0, : int(answer["encoded_length"][0])].astype(np.float32)
        spoken: list[SpokenLabel] = self.decoder.decode(frames, self._mode)
        frame_seconds: float = self.configuration.subsampling * self.configuration.mel.hop / SpeechConverter.SAMPLE_RATE
        pieces: list[TimedText] = [
            TimedText(
                text=text,
                start_seconds=min(label.frame * frame_seconds, seconds),
                end_seconds=min((label.frame + label.duration) * frame_seconds, seconds),
            )
            for label, text in zip(spoken, self.vocabulary.write([label.label for label in spoken]), strict=True)
            if text
        ]
        return Transcript(pieces=tuple(pieces), language=SpokenLanguage.JAPANESE, duration_seconds=seconds)

    @property
    def _mode(self) -> int:
        match self.parameters.style:
            case TranscriptStyle.VERBATIM:
                return self.configuration.modes.index("verbatim")
            case TranscriptStyle.CLEAN:
                return self.configuration.modes.index("intended")
