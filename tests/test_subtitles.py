from collections.abc import Sequence
from pathlib import Path

import pytest

from speech_recognition import (
    CaptionComposer,
    CaptionSettings,
    SubtitleFormat,
    SubtitleWriter,
    TimedText,
    Transcript,
)
from speech_recognition.subtitles.break_quality import BreakQuality


class TestBreakQuality:
    @pytest.mark.parametrize(
        ("earlier", "later", "expected"),
        [
            ("です。", "次", BreakQuality.AFTER_SENTENCE),
            ("It ends.", " Then", BreakQuality.AFTER_SENTENCE),
            (" Dr.", " Smith", BreakQuality.INSIDE_WORD),
            ("3.", "5", BreakQuality.INSIDE_WORD),
            ("しかし、", "次", BreakQuality.AFTER_COMMA),
            ("東京は", "日本", BreakQuality.BETWEEN_WORDS),
            ("Hello", " world", BreakQuality.BETWEEN_WORDS),
            ("Hel", "lo", BreakQuality.INSIDE_WORD),
            ("東", "京", BreakQuality.ANYWHERE),
            ("です", "。", BreakQuality.INSIDE_WORD),
            ("「", "東", BreakQuality.INSIDE_WORD),
            ("デ", "ータ", BreakQuality.INSIDE_WORD),
        ],
    )
    def test_between(self, earlier: str, later: str, expected: BreakQuality) -> None:
        assert BreakQuality.between(earlier, later) is expected


class TestCaptionComposer:
    @staticmethod
    def _captions(texts: Sequence[str], settings: CaptionSettings, seconds: float = 0.2) -> tuple[TimedText, ...]:
        pieces: tuple[TimedText, ...] = tuple(
            TimedText(text=text, start_seconds=index * seconds, end_seconds=(index + 1) * seconds)
            for index, text in enumerate(texts)
        )
        transcript: Transcript = Transcript(pieces=pieces, language=None, duration_seconds=len(texts) * seconds)
        return CaptionComposer(settings=settings).compose(transcript)

    def test_sentences_end_captions(self) -> None:
        captions: tuple[TimedText, ...] = self._captions(["雨", "です", "。", "晴れ", "です", "。"], CaptionSettings())
        assert [caption.text for caption in captions] == ["雨です。", "晴れです。"]
        assert captions[1].start_seconds == pytest.approx(0.6)

    def test_long_sentence_is_broken_after_a_comma(self) -> None:
        captions = self._captions([*"明日は雨が降るので、傘を持って行く"], CaptionSettings(maximum_width=20))
        assert [caption.text for caption in captions] == ["明日は雨が降るので、", "傘を持って行く"]

    def test_parts_are_of_similar_length(self) -> None:
        captions = self._captions([f" word{index}" for index in range(9)], CaptionSettings(maximum_width=50))
        assert [len(caption.text.split()) for caption in captions] in ([4, 5], [5, 4])

    def test_pause_ends_a_caption(self) -> None:
        transcript: Transcript = Transcript(
            pieces=(
                TimedText(text="はい", start_seconds=0.0, end_seconds=0.4),
                TimedText(text="そう", start_seconds=2.0, end_seconds=2.4),
            ),
            language=None,
            duration_seconds=2.5,
        )
        first, second = CaptionComposer().compose(transcript)
        assert (first.start_seconds, first.end_seconds) == (0.0, 1.0)
        assert (second.start_seconds, second.end_seconds) == (2.0, 2.5)

    def test_long_time_is_broken(self) -> None:
        captions = self._captions([*"あいうえおかきくけこ"], CaptionSettings(maximum_seconds=5.0), seconds=1.0)
        assert [caption.text for caption in captions] == ["あいうえお", "かきくけこ"]

    def test_nothing_said(self) -> None:
        assert CaptionComposer().compose(Transcript(pieces=(), language=None, duration_seconds=1.0)) == ()

    def test_a_long_piece_is_not_cut(self) -> None:
        assert [caption.text for caption in self._captions(["長い" * 30], CaptionSettings())] == ["長い" * 30]


class TestSubtitleWriter:
    CAPTIONS: tuple[TimedText, ...] = (
        TimedText(text="a < b", start_seconds=0.0, end_seconds=1.5),
        TimedText(text="次", start_seconds=3661.0004, end_seconds=3662.9996),
    )

    def test_srt(self) -> None:
        assert SubtitleWriter.render(self.CAPTIONS, SubtitleFormat.SRT) == (
            "1\n00:00:00,000 --> 00:00:01,500\na < b\n\n2\n01:01:01,000 --> 01:01:03,000\n次\n"
        )

    def test_vtt(self) -> None:
        assert SubtitleWriter.render(self.CAPTIONS, SubtitleFormat.VTT) == (
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\na &lt; b\n\n01:01:01.000 --> 01:01:03.000\n次\n"
        )

    def test_write_follows_the_extension(self, tmp_path: Path) -> None:
        SubtitleWriter.write(self.CAPTIONS, tmp_path / "speech.VTT")
        assert (tmp_path / "speech.VTT").read_text(encoding="utf-8").startswith("WEBVTT")
        with pytest.raises(ValueError):
            SubtitleWriter.write(self.CAPTIONS, tmp_path / "speech.txt")
