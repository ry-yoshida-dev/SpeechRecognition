# speech_recognition

## Overview

Package that writes down speech and makes subtitles from it.

## Components

| Component | Description |
| --------- | ----------- |
| [transcription/](./transcription/) | Loads a model and transcribes recordings with it. |
| [preprocessing/](./preprocessing/) | Reads, converts and cuts recordings. |
| [postprocessing/](./postprocessing/) | Joins the transcripts of the parts of a recording. |
| [subtitles/](./subtitles/) | Captions and subtitle files. |
| [results/](./results/) | Transcripts, timed text and languages. |
| [config/](./config/) | YAML presets. |
