"""Checks for the hand-written training loop, on a tiny random Qwen3 model.

Same architecture and code path as Qwen3-1.7B, just 2 blocks wide 64, so every
check runs on a laptop CPU in seconds. Training bugs are usually silent (the loss
still falls, an adapter is still saved), so each test targets one such bug.
"""

import copy
import json
import random
from itertools import pairwise

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from skylark_lora.lora import ATTENTION, add_lora, load_lora, lora_layers
from skylark_lora.train import (
    TrainConfig,
    accumulate_gradients,
    answer_only_loss,
    enable_checkpointing,
    evaluate,
    full_loss,
    learning_rate_factor,
    train_loop,
    trainable_parameters,
)
from skylark_lora.train_data import IGNORE, Encoded, collate

VOCAB, PAD = 64, 0


def tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    return transformers.Qwen3ForCausalLM(config)


def with_lora(seed: int = 0, dropout: float = 0.0):
    model = tiny_model(seed)
    torch.manual_seed(seed + 100)
    add_lora(model, ATTENTION, r=4, alpha=8, dropout=dropout)
    return model


def randomize_B(model, seed: int = 2):
    """B starts at zero; give it values so A also gets gradients."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for layer in lora_layers(model):
            layer.lora_B.normal_(std=0.05)


def make_examples(n: int, seed: int = 0) -> list[Encoded]:
    """Random 'prompts' (masked) followed by random 'answers' (graded)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        prompt = [rng.randrange(1, VOCAB) for _ in range(rng.randint(8, 20))]
        answer = [rng.randrange(1, VOCAB) for _ in range(rng.randint(2, 6))]
        labels = [IGNORE] * len(prompt) + answer
        out.append(Encoded(f"train-{i:05d}", prompt + answer, labels, len(prompt)))
    return out


def config(**changes) -> TrainConfig:
    settings = {
        "r": 4,
        "alpha": 8,
        "dropout": 0.0,
        "epochs": 1,
        "micro_batch": 4,
        "accumulation": 2,
        "eval_batch": 8,
        "lr": 1e-3,
        "eval_every": 1000,
        "log_every": 1000,
        "seed": 7,
    }
    settings.update(changes)
    return TrainConfig(**settings)


def base_weights(model) -> dict[str, torch.Tensor]:
    return {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if "lora_" not in name
    }


def lora_weights(model) -> dict[str, torch.Tensor]:
    return {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if "lora_" in name
    }


# ---------- The loss ----------


def test_answer_only_loss_equals_the_textbook_loss():
    model = with_lora().eval()
    randomize_B(model)
    batch = collate(make_examples(6), PAD)
    with torch.no_grad():
        fast, n_fast = answer_only_loss(model, batch)
        slow, n_slow = full_loss(model, batch)
    assert n_fast == n_slow == sum(e.n_graded for e in make_examples(6))
    assert torch.allclose(fast, slow, rtol=1e-5)


def test_only_answer_tokens_count():
    """Changing a prompt token's label would be wrong; changing the prompt itself is context."""
    model = with_lora().eval()
    examples = make_examples(1)
    assert (
        examples[0].n_graded == len(examples[0].input_ids) - examples[0].prompt_length
    )
    _, graded = answer_only_loss(model, collate(examples, PAD))
    assert graded == examples[0].n_graded


def test_padding_does_not_change_any_examples_loss():
    model = with_lora().eval()
    randomize_B(model)
    examples = make_examples(5)
    with torch.no_grad():
        together, _ = answer_only_loss(model, collate(examples, PAD))
        alone = sum(answer_only_loss(model, collate([e], PAD))[0] for e in examples)
    assert torch.allclose(together, alone, rtol=1e-5)


# ---------- Gradients ----------


def test_accumulated_gradients_equal_one_big_batch():
    """4 micro-batches of 4, weighted by answer tokens, == one batch of 16."""
    one = with_lora()
    randomize_B(one)
    many = copy.deepcopy(one)
    group = make_examples(16)
    loss_one, graded_one = accumulate_gradients(one, group, micro_batch=16, pad_id=PAD)
    loss_many, graded_many = accumulate_gradients(
        many, group, micro_batch=4, pad_id=PAD
    )
    assert graded_one == graded_many
    assert loss_one == pytest.approx(loss_many, rel=1e-5)
    for p_one, p_many in zip(trainable_parameters(one), trainable_parameters(many)):
        assert torch.allclose(p_one.grad, p_many.grad, rtol=1e-4, atol=1e-7)


def test_at_the_very_first_step_only_B_gets_a_gradient():
    """B = 0 makes A's gradient exactly zero until B has moved (doc section 8)."""
    model = with_lora()
    accumulate_gradients(model, make_examples(8), micro_batch=4, pad_id=PAD)
    for layer in lora_layers(model):
        assert torch.count_nonzero(layer.lora_A.grad) == 0
        assert torch.count_nonzero(layer.lora_B.grad) > 0


def test_frozen_weights_get_no_gradient():
    model = with_lora()
    randomize_B(model)
    accumulate_gradients(model, make_examples(8), micro_batch=4, pad_id=PAD)
    for name, p in model.named_parameters():
        if "lora_" in name:
            assert p.grad is not None and torch.count_nonzero(p.grad) > 0, name
        else:
            assert p.grad is None, name


def test_gradient_checkpointing_still_reaches_the_adapter():
    plain = with_lora()
    randomize_B(plain)
    checkpointed = copy.deepcopy(plain)
    checkpointed.config.use_cache = False
    enable_checkpointing(checkpointed)
    plain.train()
    checkpointed.train()
    group = make_examples(8)
    accumulate_gradients(plain, group, micro_batch=4, pad_id=PAD)
    accumulate_gradients(checkpointed, group, micro_batch=4, pad_id=PAD)
    for p_plain, p_ckpt in zip(
        trainable_parameters(plain), trainable_parameters(checkpointed)
    ):
        assert torch.count_nonzero(p_ckpt.grad) > 0
        assert torch.allclose(p_plain.grad, p_ckpt.grad, rtol=1e-4, atol=1e-7)


# ---------- Learning rate ----------


def test_learning_rate_warmup_then_cosine():
    warmup, total = 25, 500
    factors = [learning_rate_factor(u, warmup, total) for u in range(1, total + 1)]
    assert factors[0] == pytest.approx(1 / 25)
    assert factors[24] == pytest.approx(1.0)
    assert max(factors) == pytest.approx(1.0)
    assert all(a < b for a, b in pairwise(factors[:25]))
    assert all(a >= b for a, b in pairwise(factors[24:]))
    midpoint = learning_rate_factor(round((warmup + total) / 2), warmup, total)
    assert midpoint == pytest.approx(0.5, abs=0.01)
    assert factors[-1] == pytest.approx(0.0, abs=1e-12)


# ---------- The whole loop ----------


def test_only_the_adapter_changes(tmp_path):
    model = with_lora()
    before_base, before_lora = base_weights(model), lora_weights(model)
    train_loop(
        model, make_examples(16), make_examples(4, seed=9), config(), PAD, tmp_path
    )
    after_base, after_lora = base_weights(model), lora_weights(model)
    for name, tensor in before_base.items():
        assert torch.equal(tensor, after_base[name]), name
    for name, tensor in before_lora.items():
        assert not torch.equal(tensor, after_lora[name]), name


def test_overfits_four_examples(tmp_path):
    """A correct loop must be able to memorise a handful of examples.

    The output layer is scaled up first. A freshly initialized model's output
    layer is tiny (std 0.02) and the final RMSNorm fixes the hidden state's size,
    so its scores can never get confident: its loss is stuck near 2.9 whatever
    the loop does. A trained model like Qwen has a large output layer.
    """
    model = tiny_model()
    with torch.no_grad():
        model.lm_head.weight.mul_(10)
    torch.manual_seed(100)
    add_lora(model, ATTENTION, r=4, alpha=8, dropout=0.0)
    examples = make_examples(4)
    start = evaluate(model, examples, 4, PAD)
    cfg = config(epochs=150, micro_batch=2, accumulation=2, lr=3e-3, eval_every=50)
    summary = train_loop(model, examples, examples, cfg, PAD, tmp_path)
    end = evaluate(model, examples, 4, PAD)
    assert start > 3.0
    assert end < 0.05
    assert summary["best_dev_loss"] == pytest.approx(end, rel=1e-4)


def test_best_adapter_reloads_with_its_logged_dev_loss(tmp_path):
    model = with_lora()
    train, dev = make_examples(32), make_examples(8, seed=5)
    rows = []
    summary = train_loop(
        model, train, dev, config(epochs=3, eval_every=1, lr=5e-3), PAD, tmp_path,
        rows.append,
    )  # fmt: skip
    dev_rows = [r for r in rows if "dev_loss" in r]
    assert len(dev_rows) == summary["updates"]
    best = min(dev_rows, key=lambda r: r["dev_loss"])
    assert best["update"] == summary["best_update"] and best["best"]

    fresh = with_lora(seed=0)
    saved = load_lora(fresh, tmp_path / "best.safetensors")
    assert saved["update"] == best["update"]
    assert (saved["r"], saved["alpha"]) == (4, 8)
    assert evaluate(fresh, dev, 8, PAD) == pytest.approx(
        summary["best_dev_loss"], rel=1e-5
    )


def test_log_rows_and_update_count(tmp_path):
    rows = []
    summary = train_loop(
        with_lora(), make_examples(20), make_examples(4, seed=3),
        config(epochs=2, eval_every=3), PAD, tmp_path, rows.append,
    )  # fmt: skip
    train_rows = [r for r in rows if "train_loss" in r]
    assert summary["updates"] == 2 * 3 == len(train_rows)
    assert [r["update"] for r in train_rows] == list(range(1, 7))
    assert [r["epoch"] for r in train_rows] == [1, 1, 1, 2, 2, 2]
    assert [r["update"] for r in rows if "dev_loss" in r] == [3, 6]
    json.dumps(rows)


def test_same_seed_gives_the_same_run(tmp_path):
    def run(folder):
        rows = []
        torch.manual_seed(123)
        train_loop(
            with_lora(dropout=0.05), make_examples(16), make_examples(4, seed=9),
            config(epochs=2, dropout=0.05), PAD, tmp_path / folder, rows.append,
        )  # fmt: skip
        return [r["train_loss"] for r in rows if "train_loss" in r]

    assert run("a") == run("b")
