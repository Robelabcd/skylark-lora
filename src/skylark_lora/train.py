"""Train the LoRA adapter with a hand-written loop (no Hugging Face Trainer).

Run on a GPU (Colab L4 or A100), after generating the data:

    python -m skylark_lora.datagen.build
    python -m skylark_lora.train --out-dir runs/lora-r16

The loop, per optimizer update (16 examples = 4 micro-batches of 4):
    forward -> loss on answer tokens only -> backward (gradients reach only A and B)
    -> clip the gradient -> AdamW step -> next learning rate (warmup, then cosine)
Every 50 updates it measures the loss on the dev set and saves the adapter if it
is the best so far. The 100-case test set is never touched here.

Outputs in --out-dir: best.safetensors (the adapter), log.jsonl (every loss
value), run_config.json (settings and summary).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from skylark_lora.lora import ATTENTION, add_lora, count_parameters, save_lora
from skylark_lora.train_data import IGNORE, Encoded, collate, encode_all

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "train"


@dataclass
class TrainConfig:
    model: str = "Qwen/Qwen3-1.7B"
    r: int = 16
    alpha: float = 32
    dropout: float = 0.05
    targets: tuple[str, ...] = ATTENTION
    epochs: int = 2
    micro_batch: int = 4
    accumulation: int = 4
    eval_batch: int = 8
    lr: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_length: int = 2048
    eval_every: int = 50
    log_every: int = 10
    seed: int = 6366
    gradient_checkpointing: bool = True

    @property
    def batch_size(self) -> int:
        """Examples behind each optimizer update (the effective batch)."""
        return self.micro_batch * self.accumulation


# ---------- The pieces ----------


def learning_rate_factor(update: int, warmup: int, total: int) -> float:
    """Multiplier on the peak learning rate for update number `update` (1, 2, ..., total).

    Straight line from 1/warmup up to 1 over the first `warmup` updates, then half a
    cosine wave from 1 down to 0 at the last update.
    """
    if update <= warmup:
        return update / warmup
    progress = (update - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def answer_only_loss(
    model: nn.Module, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, int]:
    """Summed cross-entropy over graded (answer) tokens, and how many there were.

    Runs the transformer blocks on every position, but applies the large output
    layer (2,048 -> 151,936 scores) only where a token is graded. Same loss as
    scoring every position and masking afterwards, with far less memory.
    """
    hidden = model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).last_hidden_state
    hidden = hidden[:, :-1]  # position t predicts the token at t + 1
    targets = batch["labels"][:, 1:]
    keep = targets != IGNORE
    logits = model.lm_head(hidden[keep]).float()
    loss_sum = F.cross_entropy(logits, targets[keep], reduction="sum")
    return loss_sum, int(keep.sum())


def full_loss(
    model: nn.Module, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, int]:
    """The textbook version: score every position, then mask. Used to test the fast one."""
    logits = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).logits.float()
    targets = batch["labels"][:, 1:]
    loss_sum = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=IGNORE,
        reduction="sum",
    )
    return loss_sum, int((targets != IGNORE).sum())


def _to(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def accumulate_gradients(
    model: nn.Module, group: list[Encoded], micro_batch: int, pad_id: int
) -> tuple[float, int]:
    """Forward and backward over one update's examples, in micro-batches.

    Each micro-batch's summed loss is divided by the graded tokens of the WHOLE
    group, so the accumulated gradient equals that of one big batch exactly.
    Returns (mean loss per graded token, graded tokens).
    """
    device = next(model.parameters()).device
    graded = sum(item.n_graded for item in group)
    total = 0.0
    for start in range(0, len(group), micro_batch):
        batch = _to(collate(group[start : start + micro_batch], pad_id), device)
        loss_sum, _ = answer_only_loss(model, batch)
        (loss_sum / graded).backward()  # gradients pile up in A.grad and B.grad
        total += loss_sum.item()
    return total / graded, graded


@torch.no_grad()
def evaluate(
    model: nn.Module, examples: list[Encoded], batch_size: int, pad_id: int
) -> float:
    """Mean loss per answer token on a held-out set. Dropout off, no gradients."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    loss_total, graded = 0.0, 0
    for start in range(0, len(examples), batch_size):
        batch = _to(collate(examples[start : start + batch_size], pad_id), device)
        loss_sum, n = answer_only_loss(model, batch)
        loss_total += loss_sum.item()
        graded += n
    model.train(was_training)
    return loss_total / graded


def enable_checkpointing(model: nn.Module) -> None:
    """Gradient checkpointing, non-reentrant so gradients still reach the frozen
    model's LoRA layers. Newer transformers renamed the method; support both."""
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


# ---------- The loop ----------


def train_loop(
    model: nn.Module,
    train: list[Encoded],
    dev: list[Encoded],
    cfg: TrainConfig,
    pad_id: int,
    out_dir: Path,
    log: Callable[[dict[str, Any]], None] = lambda row: None,
) -> dict[str, Any]:
    """Train the LoRA parameters already added to `model`. Returns a summary.

    Saves out_dir/best.safetensors whenever the dev loss reaches a new low.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    params = trainable_parameters(model)
    if not params:
        raise ValueError("no trainable parameters: call add_lora() first")
    optimizer = torch.optim.AdamW(
        params,
        lr=cfg.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=cfg.weight_decay,
    )
    updates_per_epoch = math.ceil(len(train) / cfg.batch_size)
    total_updates = cfg.epochs * updates_per_epoch
    warmup = max(1, round(cfg.warmup_ratio * total_updates))
    adapter_config = {
        "r": cfg.r,
        "alpha": cfg.alpha,
        "dropout": cfg.dropout,
        "targets": list(cfg.targets),
        "base_model": cfg.model,
    }

    best_dev, best_update, update = math.inf, 0, 0
    start_time = time.perf_counter()
    model.train()
    for epoch in range(cfg.epochs):
        order = list(train)
        random.Random(cfg.seed + epoch).shuffle(order)
        for start in range(0, len(order), cfg.batch_size):
            update += 1
            factor = learning_rate_factor(update, warmup, total_updates)
            for group in optimizer.param_groups:
                group["lr"] = cfg.lr * factor
            train_loss, graded = accumulate_gradients(
                model, order[start : start + cfg.batch_size], cfg.micro_batch, pad_id
            )
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            elapsed = time.perf_counter() - start_time
            row = {
                "update": update,
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 6),
                "lr": cfg.lr * factor,
                "grad_norm": round(float(grad_norm), 6),
                "graded_tokens": graded,
                "elapsed_s": round(elapsed, 1),
            }
            log(row)
            if update % cfg.log_every == 0 or update == 1:
                eta = elapsed / update * (total_updates - update) / 60
                print(
                    f"update {update}/{total_updates}  epoch {epoch + 1}  "
                    f"loss {train_loss:.4f}  lr {cfg.lr * factor:.2e}  "
                    f"grad {float(grad_norm):.3f}  ~{eta:.0f} min left",
                    flush=True,
                )

            if update % cfg.eval_every == 0 or update == total_updates:
                dev_loss = evaluate(model, dev, cfg.eval_batch, pad_id)
                is_best = dev_loss < best_dev
                if is_best:
                    best_dev, best_update = dev_loss, update
                    save_lora(
                        model,
                        out_dir / "best.safetensors",
                        {**adapter_config, "update": update, "dev_loss": dev_loss},
                    )
                log({"update": update, "dev_loss": round(dev_loss, 6), "best": is_best})
                print(
                    f"  dev loss {dev_loss:.4f}"
                    + ("  <- best so far, adapter saved" if is_best else ""),
                    flush=True,
                )

    return {
        "updates": total_updates,
        "warmup_updates": warmup,
        "best_update": best_update,
        "best_dev_loss": best_dev,
        "minutes": round((time.perf_counter() - start_time) / 60, 1),
    }


# ---------- Command line (the real run) ----------


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from skylark_lora.datagen.build import load_jsonl

    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train the LoRA adapter.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=defaults.model)
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "train.jsonl")
    parser.add_argument("--dev-file", type=Path, default=DATA_DIR / "dev.jsonl")
    parser.add_argument("--r", type=int, default=defaults.r)
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--targets", nargs="+", default=list(defaults.targets))
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--micro-batch", type=int, default=defaults.micro_batch)
    parser.add_argument("--accumulation", type=int, default=defaults.accumulation)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--max-length", type=int, default=defaults.max_length)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--limit", type=int, help="use only the first N training examples"
    )
    args = parser.parse_args(argv)

    cfg = TrainConfig(
        model=args.model,
        r=args.r,
        alpha=args.alpha,
        dropout=args.dropout,
        targets=tuple(args.targets),
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        accumulation=args.accumulation,
        lr=args.lr,
        max_length=args.max_length,
        eval_every=args.eval_every,
        seed=args.seed,
    )
    if not torch.cuda.is_available():
        raise SystemExit(
            "No GPU found. In Colab: Runtime -> Change runtime type -> GPU."
        )
    torch.manual_seed(cfg.seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    train_rows = load_jsonl(args.train_file)[: args.limit]
    train, skipped_train = encode_all(train_rows, tokenizer, cfg.max_length)
    dev, skipped_dev = encode_all(load_jsonl(args.dev_file), tokenizer, cfg.max_length)
    print(
        f"examples: {len(train)} train, {len(dev)} dev; "
        f"skipped for length: {len(skipped_train)} train, {len(skipped_dev)} dev"
    )

    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16).cuda()
    add_lora(model, cfg.targets, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
    model.config.use_cache = False
    if cfg.gradient_checkpointing:
        enable_checkpointing(model)
    trainable, total = count_parameters(model)
    print(
        f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "log.jsonl"
    log_path.write_text("")
    with log_path.open("a", encoding="utf-8") as log_file:

        def log(row: dict[str, Any]) -> None:
            log_file.write(json.dumps(row) + "\n")
            log_file.flush()

        summary = train_loop(
            model, train, dev, cfg, tokenizer.pad_token_id, args.out_dir, log
        )

    summary.update(
        {
            "trainable_parameters": trainable,
            "train_examples": len(train),
            "dev_examples": len(dev),
            "skipped_for_length": skipped_train + skipped_dev,
            "gpu": torch.cuda.get_device_name(),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
    )
    run = {
        "settings": {**asdict(cfg), "batch_size": cfg.batch_size},
        "summary": summary,
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
