import json
from pathlib import Path

import numpy as np
import onnx
from array_type import Float32Array


class HaasFolder:
    """
    Makes a folder in the layout of the Haas models, whose networks hear one label per frame whatever is said.

    The label is the number of the style plus one, and the encoder gives one frame more than it says are valid.
    """

    PIECES: tuple[tuple[str, float, str], ...] = (
        ("<unk>", 0.0, "unknown"),
        ("東", -1.0, "normal"),
        ("京", -1.0, "normal"),
    )
    BLANK: int = 3
    VALID_FRAMES: int = 2
    DURATION: int = 1

    @classmethod
    def save(cls, folder: Path) -> None:
        """Write all files of a model."""
        configuration: dict[str, object] = {
            "format": 1,
            "sample_rate": 16000,
            "mel": {"n_fft": 512, "hop": 160, "preemph": 0.97, "log_guard": 1e-8, "std_eps": 1e-5, "n_mels": 4},
            "subsampling": 8,
            "blank_id": cls.BLANK,
            "durations": [0, 1, 2],
            "max_symbols": 3,
            "state_size": 1,
            "modes": ["verbatim", "intended"],
            "speaker_embedding_dim": 2,
            "punctuation": ["、"],
        }
        (folder / "config.json").write_text(json.dumps(configuration), encoding="utf-8")
        (folder / "tokenizer.json").write_text(json.dumps({"pieces": cls.PIECES}), encoding="utf-8")
        np.hanning(400).astype("<f4").tofile(folder / "mel_window.f32")
        np.random.default_rng(0).uniform(size=(4, 257)).astype("<f4").tofile(folder / "mel_filterbank.f32")
        number = onnx.TensorProto.INT32
        real = onnx.TensorProto.FLOAT
        zeros: Float32Array = np.zeros((1, 1), dtype=np.float32)
        duration = np.array([cls.DURATION], dtype=np.int32)
        cls._save_model(
            folder / "encoder.onnx",
            [("mel", real, (1, 4, "T")), ("speaker_embedding", real, (1, 2)), ("speaker_weight", real, (1,))],
            [],
            {
                "encoded_projected": np.zeros((1, cls.VALID_FRAMES + 1, 1), dtype=np.float32),
                "encoded_length": np.array([cls.VALID_FRAMES], dtype=np.int64),
            },
        )
        cls._save_model(
            folder / "decoder_step.onnx",
            [
                ("label", number, (1,)),
                ("decoder_state", real, (1, 1)),
                ("mode", number, (1,)),
                ("encoded_projected", real, (1, 1)),
            ],
            [onnx.helper.make_node("Add", ["mode", "one"], ["token"])],
            {"duration": duration, "decoder_projected": zeros, "next_decoder_state": zeros},
        )
        cls._save_model(
            folder / "decoder_joint.onnx",
            [("encoded_projected", real, (1, 1)), ("decoder_projected", real, (1, 1))],
            [],
            {"token": np.array([cls.BLANK], dtype=np.int32), "duration": duration},
        )

    @staticmethod
    def _save_model(
        path: Path,
        inputs: list[tuple[str, int, tuple[int | str, ...]]],
        nodes: list[onnx.NodeProto],
        answers: dict[str, np.ndarray],
    ) -> None:
        constants: list[onnx.NodeProto] = [
            onnx.helper.make_node("Constant", [], [name], value=onnx.numpy_helper.from_array(values))
            for name, values in answers.items()
        ]
        outputs: list[onnx.ValueInfoProto] = [
            onnx.helper.make_tensor_value_info(
                name, onnx.helper.np_dtype_to_tensor_dtype(values.dtype), list(values.shape)
            )
            for name, values in answers.items()
        ]
        if nodes:
            outputs.append(onnx.helper.make_tensor_value_info("token", onnx.TensorProto.INT32, [1]))
        graph: onnx.GraphProto = onnx.helper.make_graph(
            [*constants, *nodes],
            path.stem,
            [onnx.helper.make_tensor_value_info(name, kind, shape) for name, kind, shape in inputs],
            outputs,
            [onnx.numpy_helper.from_array(np.array([1], dtype=np.int32), "one")],
        )
        onnx.save(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=8), path)
