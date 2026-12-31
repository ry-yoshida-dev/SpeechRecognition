import pytest

from speech_recognition import TimedText
from speech_recognition.transcription.backends.cohere.timed_text_builder import TimedTextBuilder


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
