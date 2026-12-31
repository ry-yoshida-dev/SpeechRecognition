# transcription

## Overview

Transcribes recordings with interchangeable models.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `SpeechTranscriberBackend`, the choice of implementation. |
| [backends/](./backends/) | One folder per implementation. |
| [loader.py](./loader.py) | `SpeechTranscriberLoader`, which loads the transcriber of its settings. |
| [presets.py](./presets.py) | `TRANSCRIBER_PRESETS`. |
| [settings.py](./settings.py) | `SpeechTranscriberSettings`. |
| [transcriber.py](./transcriber.py) | `SpeechTranscriber`, the interface of every transcriber. |
| [transcript_style.py](./transcript_style.py) | `TranscriptStyle`, with or without fillers. |
| [weights.py](./weights.py) | `TRANSCRIPTION_WEIGHTS`, the catalog of weights. |
