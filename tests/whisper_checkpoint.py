from pathlib import Path

import torch
from transformers import (
    GenerationConfig,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperTokenizer,
)


class WhisperCheckpoint:
    """
    Makes a Whisper model that says a script whatever it hears, in the file format of the published ones.

    Every layer adds nothing, so that the output at a position is the embedding of that position, which is made that of
    the label to write there.
    """

    WORDS: tuple[str, ...] = ("Hello", "Ġworld", "Ġ", "again")
    SPECIAL: tuple[str, ...] = (
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|en|>",
        "<|ja|>",
        "<|translate|>",
        "<|transcribe|>",
        "<|startofprev|>",
        "<|notimestamps|>",
        *(f"<|{index * 0.02:.2f}|>" for index in range(1501)),
    )
    LABELS: dict[str, int] = {token: label for label, token in enumerate((*WORDS, *SPECIAL))}
    # The start, the language and the task come before what is written.
    PROMPT_LENGTH: int = 3
    WIDTH: int = 64

    @classmethod
    def save(cls, directory: Path, language: str, script: tuple[str, ...], is_language_named: bool = True) -> None:
        """Save a model that hears ``language`` and writes the tokens of ``script``."""
        model: WhisperForConditionalGeneration = WhisperForConditionalGeneration(
            WhisperConfig(
                vocab_size=len(cls.LABELS),
                num_mel_bins=8,
                d_model=cls.WIDTH,
                encoder_layers=1,
                decoder_layers=1,
                encoder_attention_heads=2,
                decoder_attention_heads=2,
                encoder_ffn_dim=8,
                decoder_ffn_dim=8,
                max_target_positions=32,
                pad_token_id=cls.LABELS["<|endoftext|>"],
                bos_token_id=cls.LABELS["<|endoftext|>"],
                eos_token_id=cls.LABELS["<|endoftext|>"],
                decoder_start_token_id=cls.LABELS["<|startoftranscript|>"],
            )
        ).eval()
        cls._write_script(model, language, script)
        model.generation_config = cls._generation_config(is_language_named)
        model.save_pretrained(directory)
        WhisperFeatureExtractor(feature_size=8).save_pretrained(directory)
        tokenizer: WhisperTokenizer = WhisperTokenizer(
            vocab={**{word: label for label, word in enumerate(cls.WORDS)}, "<|endoftext|>": len(cls.WORDS)}, merges=[]
        )
        tokenizer.add_special_tokens({"additional_special_tokens": list(cls.SPECIAL[1:])})
        tokenizer.save_pretrained(directory)

    @classmethod
    def _write_script(cls, model: WhisperForConditionalGeneration, language: str, script: tuple[str, ...]) -> None:
        generator: torch.Generator = torch.Generator().manual_seed(0)
        embeddings: torch.Tensor = torch.randn(len(cls.LABELS), cls.WIDTH, generator=generator)
        embeddings = torch.nn.functional.layer_norm(embeddings, (cls.WIDTH,))
        end: int = cls.LABELS["<|endoftext|>"]
        positions: list[int] = [end] * 32
        positions[0] = cls.LABELS[language]
        positions[cls.PROMPT_LENGTH - 1 : cls.PROMPT_LENGTH - 1 + len(script)] = [cls.LABELS[token] for token in script]
        with torch.no_grad():
            for name, values in model.model.decoder.named_parameters():
                if "out_proj" in name or "fc2" in name:
                    values.zero_()
            model.model.decoder.embed_tokens.weight.copy_(embeddings)
            model.model.decoder.embed_positions.weight.copy_(20 * embeddings[positions])

    @classmethod
    def _generation_config(cls, is_language_named: bool) -> GenerationConfig:
        end: int = cls.LABELS["<|endoftext|>"]
        languages: dict[str, int] = {token: cls.LABELS[token] for token in ("<|en|>", "<|ja|>")}
        return GenerationConfig(
            max_length=32,
            pad_token_id=end,
            bos_token_id=end,
            eos_token_id=end,
            decoder_start_token_id=cls.LABELS["<|startoftranscript|>"],
            prev_sot_token_id=cls.LABELS["<|startofprev|>"],
            no_timestamps_token_id=cls.LABELS["<|notimestamps|>"],
            max_initial_timestamp_index=50,
            is_multilingual=True,
            lang_to_id=languages if is_language_named else {},
            task_to_id={"translate": cls.LABELS["<|translate|>"], "transcribe": cls.LABELS["<|transcribe|>"]},
        )
