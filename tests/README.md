# tests

## Overview

Unit tests. `--run-pretrained` also downloads and runs one model of every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The option `--run-pretrained`. |
| [fixed_runtime.py](./fixed_runtime.py) | Model with scripted answers. |
| [haas_folder.py](./haas_folder.py) | Files of a Haas model that hears one label per frame. |
| [scripted_transcriber.py](./scripted_transcriber.py) | Transcriber that writes the length of what it hears. |
| [speech_factory.py](./speech_factory.py) | Recordings of noise. |
| [test_cohere.py](./test_cohere.py) | Times of the words of Cohere, and its transcripts. |
| [test_haas.py](./test_haas.py) | Parts of the Haas backend. |
| [test_haas_transcriber.py](./test_haas_transcriber.py) | Haas transcription from a folder of files. |
| [test_loading.py](./test_loading.py) | Presets, checks of settings and real models. |
| [test_preprocessing.py](./test_preprocessing.py) | Reading, conversion and cutting. |
| [test_results.py](./test_results.py) | Results. |
| [test_subtitles.py](./test_subtitles.py) | Captions and files. |
| [test_transcriber.py](./test_transcriber.py) | Batching, long recordings and joining. |
| [test_whisper.py](./test_whisper.py) | Whisper transcription from a checkpoint. |
| [whisper_checkpoint.py](./whisper_checkpoint.py) | Files of a Whisper model that says a script. |
