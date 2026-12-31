# tests

## Overview

Unit tests. `--run-pretrained` also downloads and runs one model of every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The option `--run-pretrained`. |
| [fixed_runtime.py](./fixed_runtime.py) | Model with scripted answers. |
| [scripted_transcriber.py](./scripted_transcriber.py) | Transcriber that writes the length of what it hears. |
| [speech_factory.py](./speech_factory.py) | Recordings of noise. |
| [test_cohere.py](./test_cohere.py) | Times of the words of Cohere. |
| [test_haas.py](./test_haas.py) | Parts of the Haas backend. |
| [test_loading.py](./test_loading.py) | Presets, checks of settings and real models. |
| [test_preprocessing.py](./test_preprocessing.py) | Reading, conversion and cutting. |
| [test_results.py](./test_results.py) | Results. |
| [test_subtitles.py](./test_subtitles.py) | Captions and files. |
| [test_transcriber.py](./test_transcriber.py) | Batching, long recordings and joining. |
