"""
Haas-ja-v1.5 in ONNX, published by Third Intelligence.

Files: https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX, pinned to the commit read in December 2026.
License: Apache-2.0, as its model card declares. The digests of the large files are the Hub's LFS object ids, the others
the sha256 of the downloaded files.
"""

from file_downloader import HuggingFaceSource, RemoteFile
from license_kit import License, WorkOrigin
from model_downloader import ModelWeights, WeightFormat


def _file(folder: str, filename: str, sha256: str, size_bytes: int) -> RemoteFile:
    return RemoteFile(
        filename=filename,
        sources=(
            HuggingFaceSource(
                repository_id="third-intelligence/Haas-ja-v1.5-ONNX",
                filename=f"{folder}/{filename}",
                revision="c456bae7792f550169e40c6141ce311f112795c7",
            ),
        ),
        sha256=sha256,
        size_bytes=size_bytes,
    )


def _weights(folder: str, encoder: RemoteFile, encoder_data: RemoteFile, config: RemoteFile) -> ModelWeights:
    return ModelWeights(
        name=folder.lower(),
        file=encoder,
        weight_format=WeightFormat.ONNX,
        weights_license=License.APACHE_2_0,
        origin=WorkOrigin(authors="Third Intelligence", project_url="https://github.com/third-intelligence/Haas-ASR"),
        companions=(
            encoder_data,
            config,
            _file(
                folder,
                "decoder_step.onnx",
                sha256="37b3ee9e7b6b122ec78921d335aac36974c71e1d189db7bc16bc3fc5013581ea",
                size_bytes=25046229,
            ),
            _file(
                folder,
                "decoder_joint.onnx",
                sha256="4b3e45d2570df3050f403e4394738910d6ee91c252701e2c87ff82712adfa871",
                size_bytes=7893705,
            ),
            _file(
                folder,
                "mel_window.f32",
                sha256="6a66c2c694505b41b8987c4885a618e1a32612b43a4935a208a3c9c956b22d02",
                size_bytes=1600,
            ),
            _file(
                folder,
                "mel_filterbank.f32",
                sha256="eb5cf9eb93b8038062ebc849b14ec85098abe1c915bc22262be8ad336bcf563a",
                size_bytes=131584,
            ),
            _file(
                folder,
                "tokenizer.json",
                sha256="84b89b105a1fad5df41331da14326f3edb80ecb9970a9bda5f1892b5c278a832",
                size_bytes=405686,
            ),
        ),
    )


HAAS_WEIGHTS: tuple[ModelWeights, ...] = (
    _weights(
        "Haas-ja-v1.5-int8",
        encoder=_file(
            "Haas-ja-v1.5-int8",
            "encoder.onnx",
            sha256="b273cdd8d185dfcac1814fde5bf7065af3f0f98fd699ddc6eb796c31fbbd80a1",
            size_bytes=1046376,
        ),
        encoder_data=_file(
            "Haas-ja-v1.5-int8",
            "encoder_weights.bin",
            sha256="5bdc29727071800d5164282b04024703d8bda5e4eeae5b8d5db9a57f3fc9072d",
            size_bytes=655100928,
        ),
        config=_file(
            "Haas-ja-v1.5-int8",
            "config.json",
            sha256="e3ccbbed7eb0e69088bfe80bf33a5daa1784875af8fda99095614c22bcd5c7b9",
            size_bytes=829,
        ),
    ),
    _weights(
        "Haas-ja-v1.5-fp16",
        encoder=_file(
            "Haas-ja-v1.5-fp16",
            "encoder.onnx",
            sha256="146c53ca49e05d8c0d5ad2615cba02ea693b0c8a733617973ac7f50e0402df50",
            size_bytes=591746,
        ),
        encoder_data=_file(
            "Haas-ja-v1.5-fp16",
            "encoder_weights.bin",
            sha256="d2debf7b13558399f71ea0fd8ff912c6099de684c43bb45e00ef6a224d5defd5",
            size_bytes=1241037824,
        ),
        config=_file(
            "Haas-ja-v1.5-fp16",
            "config.json",
            sha256="e6a0b67e08529654b0f2af918b6f750f502828da2e51bf0fac9e7bad265b6404",
            size_bytes=829,
        ),
    ),
)
"""The model with an encoder of 8 bit integers, for the CPU, and of 16 bit floating-point numbers, for the GPU."""
