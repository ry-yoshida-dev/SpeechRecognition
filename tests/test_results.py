import pytest

from speech_recognition import SpokenLanguage, TimedText, Transcript


class TestTimedText:
    @pytest.mark.parametrize(("text", "start", "end"), [("", 0.0, 1.0), ("a", -1.0, 1.0), ("a", 2.0, 1.0)])
    def test_validation(self, text: str, start: float, end: float) -> None:
        with pytest.raises(ValueError):
            TimedText(text=text, start_seconds=start, end_seconds=end)

    def test_shifted(self) -> None:
        shifted: TimedText = TimedText(text="a", start_seconds=1.0, end_seconds=2.0).shifted(3.0)
        assert (shifted.start_seconds, shifted.end_seconds) == (4.0, 5.0)


class TestTranscript:
    def test_text_joins_the_pieces(self) -> None:
        transcript: Transcript = Transcript(
            pieces=(
                TimedText(text="Hello", start_seconds=0.0, end_seconds=0.5),
                TimedText(text=" world", start_seconds=0.5, end_seconds=1.0),
            ),
            language=SpokenLanguage.ENGLISH,
            duration_seconds=1.0,
        )
        assert transcript.text == "Hello world"
        assert [piece.text for piece in transcript] == ["Hello", " world"]
        assert len(transcript) == 2

    def test_order(self) -> None:
        late: TimedText = TimedText(text="a", start_seconds=1.0, end_seconds=2.0)
        early: TimedText = TimedText(text="b", start_seconds=0.0, end_seconds=2.0)
        with pytest.raises(ValueError, match="order"):
            Transcript(pieces=(late, early), language=None, duration_seconds=2.0)

    def test_negative_duration(self) -> None:
        with pytest.raises(ValueError, match="duration_seconds"):
            Transcript(pieces=(), language=None, duration_seconds=-0.1)
