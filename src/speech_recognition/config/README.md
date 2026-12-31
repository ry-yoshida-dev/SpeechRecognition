# config

## Overview

YAML presets of `SpeechTranscriberSettings`, loaded with `TRANSCRIBER_PRESETS.load("transcriber/haas_ja_int8")` or with `config@_global_: transcriber/haas_ja_int8` in the defaults list of a Hydra config whose `hydra.searchpath` holds `pkg://speech_recognition`. Every field is written out, so an override of any needs no `+`.

## Components

| Component | Model | Size of the weights |
| --------- | ----- | ------------------- |
| [transcriber/haas_ja_int8.yaml](./transcriber/haas_ja_int8.yaml) | Haas-ja-v1.5 for the CPU | 0.7 GB |
| [transcriber/haas_ja_fp16.yaml](./transcriber/haas_ja_fp16.yaml) | Haas-ja-v1.5 for the GPU | 1.3 GB |
| [transcriber/cohere.yaml](./transcriber/cohere.yaml) | Cohere Transcribe 2 | 4.3 GB |
| [transcriber/cohere_nano.yaml](./transcriber/cohere_nano.yaml) | Cohere Transcribe 2 nano | 0.9 GB |
| [transcriber/whisper_small.yaml](./transcriber/whisper_small.yaml) | Whisper small | 1.0 GB |
| [transcriber/whisper_large_v3.yaml](./transcriber/whisper_large_v3.yaml) | Whisper large-v3 | 3.1 GB |
| [transcriber/whisper_large_v3_turbo.yaml](./transcriber/whisper_large_v3_turbo.yaml) | Whisper large-v3-turbo | 1.6 GB |

On a GPU, `execution.precision: float16` halves the memory of the PyTorch models.
