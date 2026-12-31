"""The packaged presets, each naming a model with the settings it runs with."""

from dictconfig_handler import PresetCatalog

from .settings import SpeechTranscriberSettings

TRANSCRIBER_PRESETS: PresetCatalog[SpeechTranscriberSettings] = PresetCatalog(
    SpeechTranscriberSettings, package="speech_recognition", section="transcriber"
)
"""
The YAML presets under ``config``, by ``transcriber/<name>``.

``SpeechTranscriberLoader.load(TRANSCRIBER_PRESETS.load("transcriber/haas_ja_int8"))`` is the shortest way to a
transcriber.
"""
