import numpy as np
import pytest
from audio_container import NumpyAudioContainer, SampleLayout
from scripted_transcriber import ScriptedTranscriber
from speech_factory import SpeechFactory

from speech_recognition import SpokenLanguage, TimedText, Transcript
from speech_recognition.postprocessing import TranscriptJoiner


class TestSpeechTranscriber:
    def test_chunks_are_batched_by_length_and_put_back(self) -> None:
        transcriber: ScriptedTranscriber = ScriptedTranscriber.create()
        transcripts: tuple[Transcript, ...] = transcriber.transcribe_recordings(
            [SpeechFactory.recording(1.0), SpeechFactory.recording(3.0), SpeechFactory.recording(2.0)]
        )
        assert transcriber.batches == [[48000, 32000], [16000]]
        assert [transcript.text for transcript in transcripts] == ["16000", "48000", "32000"]

    def test_long_recording(self) -> None:
        transcriber: ScriptedTranscriber = ScriptedTranscriber.create()
        transcript: Transcript = transcriber.transcribe(SpeechFactory.recording(10.0), SpokenLanguage.ENGLISH)
        lengths: list[int] = [int(length) for length in transcript.text.split()]
        assert sum(lengths) == 160000
        assert [piece.start_seconds for piece in transcript] == pytest.approx(
            [0.5 + sum(lengths[:index]) / 16000 for index in range(len(lengths))]
        )
        assert (transcript.language, transcript.duration_seconds) == (SpokenLanguage.ENGLISH, 10.0)

    @pytest.mark.parametrize("sample_count", [0, 100])
    def test_nothing_to_hear(self, sample_count: int) -> None:
        transcriber: ScriptedTranscriber = ScriptedTranscriber.create()
        silence: NumpyAudioContainer = NumpyAudioContainer.from_layout(
            np.zeros(sample_count, dtype=np.float32), 16000, SampleLayout.MONO
        )
        assert transcriber.transcribe(silence).pieces == ()
        assert transcriber.batches == []

    def test_unknown_language(self) -> None:
        with pytest.raises(ValueError, match="language fr, only en, ja"):
            ScriptedTranscriber.create().transcribe(SpeechFactory.recording(1.0), SpokenLanguage.FRENCH)


class TestTranscriptJoiner:
    @pytest.mark.parametrize(
        ("first", "second", "expected"),
        [
            ("Hello.", "World", "Hello. World"),
            ("こんにちは。", "世界", "こんにちは。世界"),
            ("안녕", "세계", "안녕 세계"),
            ("สวัสดี", "โลก", "สวัสดีโลก"),
        ],
    )
    def test_space_between_chunks(self, first: str, second: str, expected: str) -> None:
        chunks: list[tuple[float, Transcript]] = [
            (
                start,
                Transcript(
                    pieces=(TimedText(text=text, start_seconds=0.0, end_seconds=1.0),),
                    language=language,
                    duration_seconds=1.0,
                ),
            )
            for start, text, language in [
                (0.0, first, SpokenLanguage.ENGLISH),
                (1.0, second, None),
            ]
        ]
        joined: Transcript = TranscriptJoiner.join(chunks, 2.0)
        assert joined.text == expected
        assert joined.language is SpokenLanguage.ENGLISH
        assert joined.pieces[1].start_seconds == 1.0
