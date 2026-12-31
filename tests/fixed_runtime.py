from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import override

import torch
from inference_engine import Array, ModelRuntime


@dataclass(frozen=True, eq=False)
class FixedRuntime(ModelRuntime):
    """A model answering with a function of its inputs, which keeps the inputs it was given."""

    names: tuple[str, ...]
    answer: Callable[[dict[str, Array]], dict[str, Array]]
    inputs: list[dict[str, Array]] = field(default_factory=list[dict[str, Array]])

    @property
    @override
    def input_names(self) -> tuple[str, ...]:
        return self.names

    @property
    @override
    def output_names(self) -> tuple[str, ...]:
        return ()

    @property
    @override
    def tensor_device(self) -> torch.device:
        return torch.device("cpu")

    @override
    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @override
    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        self.inputs.append(inputs)
        return self.answer(inputs)
