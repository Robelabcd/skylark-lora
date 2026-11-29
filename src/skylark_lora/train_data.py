"""Turn training examples into token IDs and labels, and pad them into batches.

One example becomes one row of tokens:

    prompt (exactly what the exam shows)    answer (the correct call + end of turn)
    [p1 p2 ... p1430]                        [a1 a2 ... a15]
    labels: -100 everywhere on the prompt    labels: the answer tokens

Label -100 means "don't grade this position" (PyTorch's cross-entropy skips it),
so the model is only trained on writing the answer, never on reciting the prompt.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from skylark_lora.datagen.build import TrainCase
from skylark_lora.prompting import build_prompt, to_chat_messages

IGNORE = -100
END_OF_TURN = "<|im_end|>"  # Qwen's end-of-message token: teaches the model to stop


@dataclass(frozen=True)
class Encoded:
    """One training example as token IDs. labels[i] is the token expected at position i."""

    id: str
    input_ids: list[int]
    labels: list[int]
    prompt_length: int

    @property
    def n_graded(self) -> int:
        """Answer tokens the loss is computed on (all positions but the first can be graded)."""
        return sum(label != IGNORE for label in self.labels[1:])


def answer_text(expected: dict[str, Any]) -> str:
    """The training target: the call as one JSON object, then the end-of-turn token."""
    return json.dumps(expected) + END_OF_TURN


def encode(
    example: dict[str, Any], tokenizer: Any, max_length: int = 2048
) -> Encoded | None:
    """Prompt + answer as token IDs with the prompt masked. None if longer than max_length."""
    case = TrainCase.model_validate(example)
    prompt = build_prompt(tokenizer, to_chat_messages(case))
    # Same call as run_local.py, so the prompt tokens are identical to the exam's.
    prompt_ids = list(tokenizer(prompt)["input_ids"])
    answer_ids = list(
        tokenizer(answer_text(example["expected"]), add_special_tokens=False)[
            "input_ids"
        ]
    )
    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_length:
        return None  # skipped, never cut: cutting would chop off the answer
    labels = [IGNORE] * len(prompt_ids) + answer_ids
    return Encoded(case.id, input_ids, labels, len(prompt_ids))


def encode_all(
    examples: Iterable[dict[str, Any]], tokenizer: Any, max_length: int = 2048
) -> tuple[list[Encoded], list[str]]:
    """Encode every example. Returns (encoded, ids of examples skipped for length)."""
    encoded, skipped = [], []
    for example in examples:
        item = encode(example, tokenizer, max_length)
        if item is None:
            skipped.append(example["id"])
        else:
            encoded.append(item)
    return encoded, skipped


def collate(batch: list[Encoded], pad_id: int) -> dict[str, Any]:
    """Pad a list of examples on the right into equal-length tensors.

    input_ids: padded with pad_id. attention_mask: 1 = real token, 0 = padding.
    labels: -100 on padding, so padding is never graded.
    """
    import torch

    width = max(len(item.input_ids) for item in batch)
    input_ids, attention_mask, labels = [], [], []
    for item in batch:
        pad = width - len(item.input_ids)
        input_ids.append(item.input_ids + [pad_id] * pad)
        attention_mask.append([1] * len(item.input_ids) + [0] * pad)
        labels.append(item.labels + [IGNORE] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention_mask),
        "labels": torch.tensor(labels),
    }
