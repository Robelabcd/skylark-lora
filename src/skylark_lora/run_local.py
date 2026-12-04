"""Run an open model (e.g. Qwen3-1.7B) on the test set with Hugging Face transformers.

Run this on a GPU (Colab):

    python -m skylark_lora.run_local --model Qwen/Qwen3-1.7B \\
        --out results/qwen3-1.7b_zero_shot.jsonl

With a trained LoRA adapter (Step 7), add --adapter path/to/best.safetensors.
The adapter is kept unmerged, so the model computes exactly what was trained.

Decoding is greedy (no randomness), so the same model gives the same answers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from skylark_lora.eval_set import EVAL_SET_PATH, load_eval_set
from skylark_lora.predict import Generate, run_predictions
from skylark_lora.prompting import build_prompt


def load_generator(
    model_id: str, max_new_tokens: int = 256, adapter: Path | None = None
) -> Generate:
    """Load a model (plus an optional LoRA adapter) and return a generate function.

    Imports torch only when used.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    if adapter is not None:
        from skylark_lora.lora import add_lora, load_lora, read_lora_config

        config = read_lora_config(adapter)
        add_lora(model, config["targets"], r=config["r"], alpha=config["alpha"])
        load_lora(model, adapter)
    model.eval()

    def generate(messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
        prompt = build_prompt(tokenizer, messages)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text, {
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(new_tokens.shape[0]),
        }

    return generate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run an open model on the test set.")
    parser.add_argument("--model", required=True, help="Hugging Face model ID")
    parser.add_argument(
        "--out", type=Path, required=True, help="Predictions file (JSONL)"
    )
    parser.add_argument("--few-shot", action="store_true", help="Add worked examples")
    parser.add_argument(
        "--test-file",
        type=Path,
        default=EVAL_SET_PATH,
        help="test cases to use (default: data/eval/test_set.json)",
    )
    parser.add_argument(
        "--adapter", type=Path, help="LoRA adapter file (best.safetensors) to add"
    )
    args = parser.parse_args(argv)

    generate = load_generator(args.model, adapter=args.adapter)
    written = run_predictions(
        load_eval_set(args.test_file), generate, args.out, few_shot=args.few_shot
    )
    print(f"Wrote {written} new answers to {args.out}")


if __name__ == "__main__":
    main()
