# Training the LoRA adapter (Step 7)

A hand-written PyTorch loop (no Hugging Face Trainer) trains only the LoRA matrices
A and B from Step 6 on the 4,000 generated examples, keeps the adapter with the
lowest dev loss, and then gives the trained model the same 100-case exam as the
baselines.

## How to run it

On Colab with an L4 GPU: open `notebooks/02_train.ipynb` and run the cells in order.
The same steps by hand:

```
python -m skylark_lora.datagen.build
python -m skylark_lora.train --out-dir runs/lora-r16
python -m skylark_lora.run_local --model Qwen/Qwen3-1.7B --adapter runs/lora-r16/best.safetensors --out results/qwen3-1.7b_lora_r16.jsonl
python -m skylark_lora.scoring results/qwen3-1.7b_lora_r16.jsonl --details results/qwen3-1.7b_lora_r16_scored.jsonl
```

`train` writes three files to `--out-dir`:

| File | What it holds |
|---|---|
| `best.safetensors` | The adapter (A and B, about 26 MB) from the check with the lowest dev loss, plus its settings |
| `log.jsonl` | One line per update (train loss, learning rate, gradient length) and one per dev check |
| `run_config.json` | Every setting and a summary: best update, best dev loss, minutes, peak GPU memory |

## First run (2026-11-29)

| | |
|---|---|
| GPU and time | NVIDIA L4, 143 minutes for 500 updates (including 10 dev checks); peak memory 5.9 GB |
| Data used | 3,994 train and 397 dev examples; 9 were longer than 2,048 tokens and skipped |
| Loss | First training loss 0.61 (plain Qwen); dev loss 0.071 at update 50, 0.0099 at update 450 (kept) |
| Exam | **81%** (plain Qwen 41% zero-shot, 45% few-shot; OpenAI gpt-6.1-terra 98%); format compliance 100%, over-calling 21% |

![Loss curves](../results/training/lora-r16_loss.png)

## Settings

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen3-1.7B in bf16, frozen |
| LoRA | r = 16, alpha = 32, dropout 0.05, on q, k, v, o in all 28 blocks (6,422,528 numbers, fp32) |
| Prompt | Zero-shot, thinking off, built by the same function as the exam (`prompting.build_prompt`) |
| Target | The expected call as JSON, then `<\|im_end\|>` so the model learns to stop |
| Max length | 2,048 tokens; longer examples are skipped and counted, never cut |
| Batch | 4 per micro-batch × 4 accumulation steps = 16 examples per update |
| Updates | 2 epochs × 250 = 500 |
| Optimizer | AdamW (0.9, 0.999), weight decay 0.01, gradient clipping at 1.0, on A and B only |
| Learning rate | Peak 2e-4; linear warmup over the first 5% (25 updates); cosine decay to 0 |
| Dev checks | Every 50 updates and at the end; the adapter is saved at each new lowest dev loss |
| Seed | 6366 (data order and LoRA initialization) |

## How it works

| Piece | Where | Idea |
|---|---|---|
| Encoding | `train_data.encode` | Prompt tokens get label -100 (not graded); answer tokens keep their IDs |
| Batching | `train_data.collate` | Right padding; padding has attention mask 0 and label -100 |
| Loss | `train.answer_only_loss` | Runs the blocks on every position, but the output layer only where an answer token is graded. Same loss as scoring everything and masking afterwards, with far less memory |
| Accumulation | `train.accumulate_gradients` | Each micro-batch's summed loss is divided by the answer tokens of the whole group of 16, so 4 micro-batches equal one batch of 16 exactly |
| Schedule | `train.learning_rate_factor` | Update 1 uses 1/25 of the peak, update 25 the full peak, update 500 zero |
| Memory | `train.enable_checkpointing` | Non-reentrant gradient checkpointing, so gradients still reach the adapter in a frozen model |
| Checkpoints | `train.train_loop` | Dev loss is the only thing used to choose; the test set is never read during training |

## Tests

`tests/test_train_data.py` and `tests/test_train.py` run on a laptop CPU in seconds, using a
tiny random Qwen3 model and a stand-in tokenizer. They check:

- the prompt is masked and the answer is the expected call followed by `<|im_end|>`;
- the training prompt is token-for-token the exam prompt, zero-shot, with thinking off;
- long examples are skipped, and padding is never attended to or graded;
- the answer-only loss equals the textbook loss;
- accumulated gradients equal one big batch;
- at the first step only B gets a gradient (A's is exactly zero, because B starts at zero);
- frozen weights get no gradient and never change, while every A and B does;
- checkpointing gives the same gradients;
- the learning rate schedule;
- the loop can memorize four examples;
- the saved best adapter reloads with exactly its logged dev loss;
- the same seed gives the same run.

Each test was checked by breaking the code on purpose (no shift by one, prompt not masked,
per-micro-batch averaging, no end token, thinking on, no optimizer step, schedule off by one,
saving every check, padding graded): every break makes a test fail.
