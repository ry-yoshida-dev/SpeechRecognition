# haas

## Overview

Haas-ja, a token-and-duration transducer, in ONNX Runtime. Adapted from the publisher's own runner.

## Components

| Component | Description |
| --------- | ----------- |
| [configuration.py](./configuration.py) | The `config.json` of a model. |
| [label_decoder.py](./label_decoder.py) | Finds the labels in the output of the encoder. |
| [parameters.py](./parameters.py) | Style of the transcript. |
| [piece_kind.py](./piece_kind.py) | Kinds of pieces of the vocabulary. |
| [spectrogram_extractor.py](./spectrogram_extractor.py) | Spectrogram the encoder takes. |
| [spectrogram_settings.py](./spectrogram_settings.py) | How it is computed. |
| [spoken_label.py](./spoken_label.py) | A label with its time. |
| [transcriber.py](./transcriber.py) | `HaasTranscriber`. |
| [vocabulary.py](./vocabulary.py) | Writes labels as text. |
| [weights.py](./weights.py) | Pinned ONNX files. |
