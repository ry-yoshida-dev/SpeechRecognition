# subtitles

## Overview

Makes subtitles from transcripts.

## Components

| Component | Description |
| --------- | ----------- |
| [break_quality.py](./break_quality.py) | How well a text can be broken at a place. |
| [caption_composer.py](./caption_composer.py) | `CaptionComposer`, which gathers timed text into captions. |
| [caption_settings.py](./caption_settings.py) | `CaptionSettings`, the length of a caption. |
| [subtitle_format.py](./subtitle_format.py) | `SubtitleFormat`, SubRip or WebVTT. |
| [subtitle_writer.py](./subtitle_writer.py) | `SubtitleWriter`, which writes the files. |
