# preprocessing

## Overview

Prepares recordings for the models.

## Components

| Component | Description |
| --------- | ----------- |
| [chunking_settings.py](./chunking_settings.py) | `ChunkingSettings`, the lengths of the parts of a recording. |
| [speech_converter.py](./speech_converter.py) | One channel at 16 kHz. |
| [speech_file_reader.py](./speech_file_reader.py) | Reads audio files and videos. |
| [speech_splitter.py](./speech_splitter.py) | Cuts long speech where it is quiet. |
