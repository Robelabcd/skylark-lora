"""Checks for turning examples into training rows: the prompt mask, the answer, padding.

Uses a small stand-in tokenizer (one token per character, Qwen's special tokens,
a Qwen-style chat template) built with the real Hugging Face classes, so nothing
is downloaded. The notebook shows the same thing with the real Qwen tokenizer.
"""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from skylark_lora.datagen.build import TrainCase, exam_user_messages, generate
from skylark_lora.prompting import build_prompt, to_chat_messages
from skylark_lora.train_data import (
    END_OF_TURN,
    IGNORE,
    answer_text,
    collate,
    encode,
    encode_all,
)

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]

CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n"
    "{% endif %}{% endif %}"
)


@pytest.fixture(scope="module")
def tokenizer():
    chars = [chr(i) for i in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, **{c: i + 1 for i, c in enumerate(chars)}}
    model = tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    core = tokenizers.Tokenizer(model)
    core.pre_tokenizer = tokenizers.pre_tokenizers.Split(
        tokenizers.Regex("."), behavior="isolated"
    )
    core.decoder = tokenizers.decoders.Fuse()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, unk_token="<unk>", pad_token="<|endoftext|>"
    )
    tok.add_special_tokens({"additional_special_tokens": SPECIALS[1:]})
    tok.chat_template = CHAT_TEMPLATE
    return tok


@pytest.fixture(scope="module")
def examples():
    rows, _ = generate(40, seed=1, split="train", forbidden=exam_user_messages())
    return rows


BIG = 100_000  # the stand-in tokenizer is one token per character, so prompts are long


def test_prompt_is_masked_and_answer_is_kept(tokenizer, examples):
    for example in examples:
        item = encode(example, tokenizer, max_length=BIG)
        p = item.prompt_length
        assert len(item.input_ids) == len(item.labels)
        assert all(label == IGNORE for label in item.labels[:p])
        assert item.labels[p:] == item.input_ids[p:]
        assert item.n_graded == len(item.input_ids) - p


def test_answer_is_the_expected_call_then_end_of_turn(tokenizer, examples):
    for example in examples:
        item = encode(example, tokenizer, max_length=BIG)
        answer = tokenizer.decode(item.input_ids[item.prompt_length :])
        assert answer == json.dumps(example["expected"]) + END_OF_TURN
        assert json.loads(answer.removesuffix(END_OF_TURN)) == example["expected"]


def test_answer_ends_with_the_single_end_of_turn_token(tokenizer, examples):
    end_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    item = encode(examples[0], tokenizer, max_length=BIG)
    assert item.input_ids[-1] == end_id
    assert item.labels[-1] == end_id


def test_training_prompt_is_exactly_the_exam_prompt(tokenizer, examples):
    """Same tokens as run_local.py builds for the same conversation."""
    for example in examples:
        item = encode(example, tokenizer, max_length=BIG)
        messages = to_chat_messages(TrainCase.model_validate(example))
        exam_ids = tokenizer(build_prompt(tokenizer, messages))["input_ids"]
        assert item.input_ids[: item.prompt_length] == exam_ids


def test_prompt_uses_zero_shot_and_no_thinking(tokenizer, examples):
    messages = to_chat_messages(TrainCase.model_validate(examples[0]))
    prompt = build_prompt(tokenizer, messages)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "Examples:" not in prompt


def test_too_long_examples_are_skipped_not_cut(tokenizer, examples):
    assert encode(examples[0], tokenizer, max_length=50) is None
    encoded, skipped = encode_all(examples, tokenizer, max_length=50)
    assert encoded == [] and skipped == [e["id"] for e in examples]
    encoded, skipped = encode_all(examples, tokenizer, max_length=BIG)
    assert len(encoded) == len(examples) and skipped == []


def test_collate_pads_on_the_right_and_masks_padding(tokenizer, examples):
    items = [encode(e, tokenizer, max_length=BIG) for e in examples[:3]]
    pad = tokenizer.pad_token_id
    batch = collate(items, pad)
    width = max(len(i.input_ids) for i in items)
    for name in ("input_ids", "attention_mask", "labels"):
        assert batch[name].shape == (3, width)
    for row, item in enumerate(items):
        n = len(item.input_ids)
        assert batch["input_ids"][row, :n].tolist() == item.input_ids
        assert batch["labels"][row, :n].tolist() == item.labels
        assert batch["attention_mask"][row, :n].tolist() == [1] * n
        assert batch["input_ids"][row, n:].tolist() == [pad] * (width - n)
        assert batch["attention_mask"][row, n:].tolist() == [0] * (width - n)
        assert batch["labels"][row, n:].tolist() == [IGNORE] * (width - n)


def test_answer_text_format():
    expected = {"name": "list_bookings", "arguments": {}}
    assert (
        answer_text(expected) == '{"name": "list_bookings", "arguments": {}}<|im_end|>'
    )
