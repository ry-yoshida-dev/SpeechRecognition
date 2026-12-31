# SpeechRecognition

## Overview

`speech_recognition` writes down the speech of recordings of any length, with the time of every piece of text, and makes subtitles from it. The model is chosen by configuration.

| Backend | Models | Languages | Pieces it times | Runs in | License of the weights |
| ------- | ------ | --------- | --------------- | ------- | ---------------------- |
| `haas` | [Haas-ja-v1.5](https://github.com/third-intelligence/Haas-ASR), 8 bit for the CPU and 16 bit for the GPU | Japanese | Tokens of a few characters | ONNX Runtime | Apache-2.0 |
| `cohere` | [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), full and nano | 14: Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese | Words | PyTorch | Apache-2.0 |
| `whisper` | [Whisper](https://github.com/openai/whisper) small, large-v3, large-v3-turbo | 100 | Phrases | PyTorch | Apache-2.0, MIT for large-v3-turbo |

For Japanese take `haas`, for the other languages of Cohere `cohere`, and `whisper` for the rest. Whisper writes sentences nobody said into silence and noise, and can leave out speech in long recordings.

Who is speaking is not told, and recordings are transcribed as a whole, not while they are made.

## Installation

Python 3.12 or newer.

```bash
uv pip install -e . --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

The extra `video` reads videos and every audio format FFmpeg knows, and needs FFmpeg.

The package on PyPI named `SpeechRecognition` is another project that is imported under the same name; the two cannot be installed together.

## Usage

```python
from pathlib import Path

from speech_recognition import (
    TRANSCRIBER_PRESETS,
    CaptionComposer,
    SpeechTranscriberLoader,
    SpokenLanguage,
    SubtitleWriter,
)

transcriber = SpeechTranscriberLoader.load(TRANSCRIBER_PRESETS.load("transcriber/haas_ja_int8"))
transcript = transcriber.transcribe_file(Path("meeting.wav"), SpokenLanguage.JAPANESE)

print(transcript.text)
for piece in transcript:
    print(piece.start_seconds, piece.end_seconds, piece.text)

SubtitleWriter.write(CaptionComposer().compose(transcript), Path("meeting.srt"))
```

Without a language, the model finds it. Recordings in memory are transcribed with `transcribe`, and several at once with `transcribe_recordings`, whose parts share forward passes:

```python
from audio_container import NumpyAudioContainer, SampleLayout

recording = NumpyAudioContainer.from_layout(samples, 48000, SampleLayout.CHANNEL_FIRST)
transcript = transcriber.transcribe(recording)
```

The [presets](src/speech_recognition/config/README.md) are YAML files that Hydra configs can build on. Weights are downloaded on first use at pinned versions and verified.
