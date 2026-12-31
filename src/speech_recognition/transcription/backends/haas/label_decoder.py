from dataclasses import dataclass

import numpy as np
from array_type import Float32Array
from inference_engine import Array, ModelRuntime

from .configuration import HaasConfiguration
from .spoken_label import SpokenLabel


@dataclass(frozen=True, eq=False, kw_only=True)
class LabelDecoder:
    """
    Finds the labels in the output of the encoder, taking the most probable at every step.

    The model is a token-and-duration transducer: at a frame it answers with a label and the number of frames to skip.
    A label other than the blank changes the state of the prediction network, which the next answer depends on.

    Attributes
    ----------
    configuration : HaasConfiguration
        Configuration of the model.
    step : ModelRuntime
        The prediction network fed with a label, and the answer at the frame after it.
    joint : ModelRuntime
        The answer at another frame, the state being as before.
    """

    configuration: HaasConfiguration
    step: ModelRuntime
    joint: ModelRuntime

    def decode(self, frames: Float32Array, mode: int) -> list[SpokenLabel]:
        """
        Decode one chunk.

        Parameters
        ----------
        frames : Float32Array
            Output of the encoder, shape (T, D), of at least one frame.
        mode : int
            Number of the style of the transcript.

        Returns
        -------
        list[SpokenLabel]
            Labels in the order spoken.
        """
        blank: int = self.configuration.blank_id
        state: Array = np.zeros((1, self.configuration.state_size), dtype=np.float32)
        answer: dict[str, Array] = self._step(blank, state, mode, frames[0])
        state, prediction = answer["next_decoder_state"], answer["decoder_projected"]
        spoken: list[SpokenLabel] = []
        frame: int = 0
        count: int = 0
        while frame < len(frames):
            label, duration = self._read(answer)
            if label == blank:
                # A blank that lasts no frame would be heard forever.
                frame += max(duration, 1)
                count = 0
                if frame < len(frames):
                    answer = self.joint.run(
                        {"encoded_projected": frames[frame : frame + 1], "decoder_projected": prediction}
                    )
                continue
            spoken.append(SpokenLabel(label=label, frame=frame, duration=duration))
            count += 1
            if duration == 0 and count >= self.configuration.max_symbols:
                duration = 1
            if duration > 0:
                frame += duration
                count = 0
            if frame < len(frames):
                answer = self._step(label, state, mode, frames[frame])
                state, prediction = answer["next_decoder_state"], answer["decoder_projected"]
        return spoken

    def _step(self, label: int, state: Array, mode: int, frame: Float32Array) -> dict[str, Array]:
        return self.step.run(
            {
                "label": np.array([label], dtype=np.int32),
                "decoder_state": state,
                "mode": np.array([mode], dtype=np.int32),
                "encoded_projected": frame[None],
            }
        )

    def _read(self, answer: dict[str, Array]) -> tuple[int, int]:
        return int(answer["token"][0]), self.configuration.durations[int(answer["duration"][0])]
