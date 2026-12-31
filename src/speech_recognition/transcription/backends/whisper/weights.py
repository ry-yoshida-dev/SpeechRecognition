"""
Whisper in the format of ``transformers``, published by OpenAI.

Files: https://huggingface.co/openai/whisper-small, ``-large-v3`` and ``-large-v3-turbo``, pinned to the commits read in
December 2026. Licenses: as their model cards declare, MIT for the turbo model and Apache-2.0 for the others. The digest
of ``model.safetensors`` is the Hub's LFS object id, the others the sha256 of the downloaded files.
"""

from license_kit import License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_ORIGIN: WorkOrigin = WorkOrigin(
    authors="OpenAI",
    project_url="https://github.com/openai/whisper",
    paper_url="https://arxiv.org/abs/2212.04356",
)
_APACHE_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="openai", origin=_ORIGIN, weights_license=License.APACHE_2_0
)
_MIT_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="openai", origin=_ORIGIN, weights_license=License.MIT
)

WHISPER_WEIGHTS: tuple[ModelWeights, ...] = (
    _APACHE_FACTORY.weights(
        "whisper-small",
        "973afd24965f72e36ca33b3055d56a652f456b4d",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
                size_bytes=966995080,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4",
                size_bytes=1967,
            ),
            SnapshotFile(
                path=TransformersFile.GENERATION_CONFIG,
                sha256="71565b8ef50d0bf7a1193ed4bbed195b94e70c18894d81bba2f1233dcec3ab53",
                size_bytes=3868,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
                size_bytes=184990,
            ),
            SnapshotFile(
                path=TransformersFile.TOKENIZER,
                sha256="27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
                size_bytes=2480466,
            ),
            SnapshotFile(
                path=TransformersFile.TOKENIZER_CONFIG,
                sha256="2a4c4281cf9f51ac6ccc406fdc711a087afe6530f671fa7b80953edc498275ce",
                size_bytes=282683,
            ),
        ),
    ),
    _APACHE_FACTORY.weights(
        "whisper-large-v3",
        "06f233fe06e710322aca913c1bc4249a0d71fce1",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95",
                size_bytes=3087130976,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="ad0e8d1e46f4d01f7861a21509e5d0f977d6cc1f367a370603c92541d819807b",
                size_bytes=1272,
            ),
            SnapshotFile(
                path=TransformersFile.GENERATION_CONFIG,
                sha256="fbdfa70135de9b1d31553393f14e80aaeb1936ea36576b2ba864055943c09d23",
                size_bytes=3903,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
                size_bytes=340,
            ),
            SnapshotFile(
                path=TransformersFile.TOKENIZER,
                sha256="6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
                size_bytes=2480617,
            ),
            SnapshotFile(
                path=TransformersFile.TOKENIZER_CONFIG,
                sha256="844b642c73a91359722f47b35705f7174686df33d252695d8572cf9ac03a6389",
                size_bytes=282843,
            ),
        ),
    ),
    _MIT_FACTORY.weights(
        "whisper-large-v3-turbo",
        "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
                size_bytes=1617824864,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a",
                size_bytes=1256,
            ),
            SnapshotFile(
                path=TransformersFile.GENERATION_CONFIG,
                sha256="cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c",
                size_bytes=3772,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
                size_bytes=340,
            ),
            SnapshotFile(
                path=TransformersFile.TOKENIZER,
                sha256="297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
                size_bytes=2710337,
            ),
            SnapshotFile(
                path=TransformersFile.TOKENIZER_CONFIG,
                sha256="844b642c73a91359722f47b35705f7174686df33d252695d8572cf9ac03a6389",
                size_bytes=282843,
            ),
        ),
    ),
)
"""The small model, the largest, and the turbo model, which is nearly as accurate as the largest and much faster."""
