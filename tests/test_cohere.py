from types import SimpleNamespace
from typing import cast

import pytest
import torch
from array_type import Float32Array
from inference_engine import Device, Precision, RuntimeSettings, TorchDevicePlacement
from license_kit import License
from model_downloader import WeightsSettings
from speech_factory import SpeechFactory
from transformers import BatchFeature, CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor

from speech_recognition import SpeechTranscriberBackend, SpeechTranscriberSettings, SpokenLanguage, TimedText
from speech_recognition.transcription.backends.cohere.parameters import CohereParameters
from speech_recognition.transcription.backends.cohere.timed_text_builder import TimedTextBuilder
from speech_recognition.transcription.backends.cohere.transcriber import CohereTranscriber
from speech_recognition.transcription.transcript_style import TranscriptStyle


class TestTimedTextBuilder:
    @pytest.mark.parametrize(
        ("text", "words", "expected"),
        [
            ("Hello, big world.", ["Hello", " big", "world"], ["Hello,", " big", " world."]),
            ("「今日」は、晴れ。", ["今日", "は", "晴れ"], ["「今日」", "は、", "晴れ。"]),
            ("a b a", ["a", "x", "a"], ["a b", " a"]),
            ("a b a", ["a", "b", "a"], ["a", " b", " a"]),
            ("Well... no", ["x"], ["Well... no"]),
            (
                "砂浜で泳ぐことができ、木陰が日焼け",
                ["砂", "浜", "で", "ぐ", "ことが", "でき", "木", "が", "日"],
                ["砂", "浜", "で泳", "ぐ", "ことが", "でき、", "木陰", "が", "日焼け"],
            ),
            ("", ["x"], []),
        ],
    )
    def test_build(self, text: str, words: list[str], expected: list[str]) -> None:
        timed: list[TimedText] = [
            TimedText(text=word, start_seconds=float(index), end_seconds=index + 0.5)
            for index, word in enumerate(words)
        ]
        pieces: tuple[TimedText, ...] = TimedTextBuilder.build(text, timed, 9.0)
        assert [piece.text for piece in pieces] == expected
        assert "".join(expected) == text

    def test_a_transcript_without_times_covers_the_chunk(self) -> None:
        (piece,) = TimedTextBuilder.build("Hm", [], 9.0)
        assert (piece.start_seconds, piece.end_seconds) == (0.0, 9.0)


class ScriptedProcessor:
    """Stands in for the processor: writes what it is told, and keeps what it was asked."""

    def __init__(self, text: str, words: list[dict[str, object]]) -> None:
        self.text: str = text
        self.words: list[dict[str, object]] = words
        self.requests: list[tuple[int, str | None, str]] = []

    def apply_transcription_request(
        self, audio: list[Float32Array], language: str | None, transcript_mode: str
    ) -> BatchFeature:
        self.requests.append((len(audio), language, transcript_mode))
        return BatchFeature(
            {
                "input_features": torch.ones(len(audio), 5, 4),
                "attention_mask": torch.ones(len(audio), 5, dtype=torch.long),
                "decoder_input_ids": torch.full((len(audio), 2), 7),
            }
        )

    def decode(self, sequences: torch.Tensor, skip_special_tokens: bool) -> list[str]:
        assert skip_special_tokens
        return [self.text] * len(sequences)

    def align_word_timestamps(
        self, texts: list[str], logits: torch.Tensor, mask: torch.Tensor, language: str | None
    ) -> list[dict[str, list[dict[str, object]]]]:
        assert logits.tolist() == [3.0] and len(mask) == len(texts)
        return [{"chunks": self.words} for _ in texts]


class ScriptedModel:
    """Stands in for the network: echoes the prompt and keeps its type of features."""

    def __init__(self) -> None:
        self.feature_types: list[torch.dtype] = []

    def generate(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        return_alignment_logits: bool,
    ) -> SimpleNamespace:
        assert return_alignment_logits and len(attention_mask) == len(input_features)
        self.feature_types.append(input_features.dtype)
        return SimpleNamespace(sequences=decoder_input_ids, alignment_logits=torch.tensor([3.0]))


class TestCohereTranscriber:
    @staticmethod
    def _transcriber(processor: ScriptedProcessor, model: ScriptedModel, style: TranscriptStyle) -> CohereTranscriber:
        return CohereTranscriber(
            settings=SpeechTranscriberSettings(
                backend=SpeechTranscriberBackend.COHERE,
                weights=WeightsSettings(name="scripted"),
                execution=RuntimeSettings(batch_size=2),
            ),
            license=License.MIT,
            languages=CohereTranscriber.LANGUAGES,
            parameters=CohereParameters(style=style),
            processor=cast(CohereAsrV2Processor, cast(object, processor)),
            model=cast(CohereAsrV2ForConditionalGeneration, cast(object, model)),
            placement=TorchDevicePlacement(Device.CPU, Precision.BFLOAT16),
        )

    def test_words_end_with_their_recording(self) -> None:
        processor = ScriptedProcessor(
            "Hello, world.",
            [{"text": "Hello", "timestamp": (0.5, 1.2)}, {"text": "world", "timestamp": (2.5, 3.0)}],
        )
        model = ScriptedModel()
        long, short = self._transcriber(processor, model, TranscriptStyle.CLEAN).transcribe_recordings(
            [SpeechFactory.recording(4.0), SpeechFactory.recording(1.0)], SpokenLanguage.ENGLISH
        )
        assert [piece.text for piece in long] == ["Hello,", " world."]
        assert [(piece.start_seconds, piece.end_seconds) for piece in long] == [(0.5, 1.2), (2.5, 3.0)]
        assert [(piece.start_seconds, piece.end_seconds) for piece in short] == [(0.5, 1.0), (1.0, 1.0)]
        assert long.language is SpokenLanguage.ENGLISH
        assert processor.requests == [(2, "en", "clean")]
        assert model.feature_types == [torch.bfloat16]

    def test_unnamed_language(self) -> None:
        processor = ScriptedProcessor("", [])
        transcript = self._transcriber(processor, ScriptedModel(), TranscriptStyle.VERBATIM).transcribe(
            SpeechFactory.recording(1.0)
        )
        assert (transcript.pieces, transcript.language) == ((), None)
        assert processor.requests == [(1, None, "verbatim")]
