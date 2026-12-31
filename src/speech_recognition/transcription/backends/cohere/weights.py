"""
Cohere Transcribe 2 in the format of ``transformers``, published by Cohere.

Files: https://huggingface.co/CohereLabs/cohere-transcribe-2.0 and ``-nano``, pinned to the commits read in December
2026. License: Apache-2.0, as their model cards declare. The digest of ``model.safetensors`` is the Hub's LFS object id,
the others the sha256 of the downloaded files.
"""

from license_kit import License, WorkOrigin
from model_downloader import HubSnapshot, ModelWeights, SnapshotFile, TransformersFile, WeightFormat


def _weights(name: str, revision: str, model: SnapshotFile, config: SnapshotFile) -> ModelWeights:
    return ModelWeights.from_hub_snapshot(
        name=name,
        snapshot=HubSnapshot(
            repository_id=f"CohereLabs/{name}",
            revision=revision,
            files=(
                model,
                config,
                SnapshotFile(
                    path=TransformersFile.GENERATION_CONFIG,
                    sha256="66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4",
                    size_bytes=250,
                ),
                SnapshotFile(
                    path=TransformersFile.PROCESSOR,
                    sha256="c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
                    size_bytes=1187,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER,
                    sha256="e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
                    size_bytes=1816684,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3",
                    size_bytes=4238,
                ),
                SnapshotFile(
                    path=TransformersFile.SPECIAL_TOKENS,
                    sha256="d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf",
                    size_bytes=4086,
                ),
                SnapshotFile(
                    path="chat_template.jinja",
                    sha256="54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c",
                    size_bytes=1921,
                ),
                SnapshotFile(
                    path=f"alignment_tokenizer/{TransformersFile.TOKENIZER}",
                    sha256="f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
                    size_bytes=1639617,
                ),
                SnapshotFile(
                    path=f"alignment_tokenizer/{TransformersFile.TOKENIZER_CONFIG}",
                    sha256="0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68",
                    size_bytes=269,
                ),
            ),
        ),
        weight_format=WeightFormat.SAFETENSORS,
        weights_license=License.APACHE_2_0,
        origin=WorkOrigin(authors="Cohere", project_url="https://cohere.com/blog/transcribe-2"),
    )


COHERE_WEIGHTS: tuple[ModelWeights, ...] = (
    _weights(
        "cohere-transcribe-2.0",
        "e7a14c47621a0b2f905fe22e42f601ac0e218201",
        model=SnapshotFile(
            path=TransformersFile.WEIGHTS,
            sha256="fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
            size_bytes=4294823566,
        ),
        config=SnapshotFile(
            path=TransformersFile.CONFIG,
            sha256="ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68",
            size_bytes=1938,
        ),
    ),
    _weights(
        "cohere-transcribe-2.0-nano",
        "d99838e261282b5198596c33d7a106ca66230ff0",
        model=SnapshotFile(
            path=TransformersFile.WEIGHTS,
            sha256="4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14",
            size_bytes=912147414,
        ),
        config=SnapshotFile(
            path=TransformersFile.CONFIG,
            sha256="257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95",
            size_bytes=1936,
        ),
    ),
)
"""The full model and the small one."""
