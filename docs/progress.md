# Progress log

Read this first at the start of every session. Update it at the end of every session.

## Next session starts here

**Step 9 is done; Step 10 (presentation, Wed Dec 9) is next.** All runs and the fresh-case check are in (`docs/error_analysis.md` sections 7–10).

1. Fill the slide placeholders with the final numbers (slides 11, 12, 14).
2. Decide with Anjali who presents which slides.
3. Mon Dec 7: final deck edits; test the live demo from a fresh start (README, "Running on an M1 Mac").
4. Tue Dec 8: timed rehearsal of the full 20 minutes.

Before starting: activate the environment and confirm `(.venv)` in the prompt (see Things to remember).

## Where things stand (2026-12-04)

| Step | What | Status |
|---|---|---|
| 0 | Project setup: repo, package, tests, lint, secrets | ✅ Done |
| 1 | Tool contract: 7 tools + clarify/decline/respond, strict validation | ✅ Done |
| 2 | Test set: 100 cases in 10 categories, frozen | ✅ Done |
| 3 | Scorer: parse → validate → action → arguments | ✅ Done |
| 4 | Baselines: prompt builder, model runners, Colab notebook; OpenAI baseline (Anjali) | ✅ Done |
| 5 | Training data generator: 4,000 train + 400 dev, 10 held-out airports | ✅ Done |
| 6 | LoRA from scratch, verified against PEFT | ✅ Done |
| 7 | Training loop and first run | ✅ Done: 81% |
| 8 | Evaluation and error analysis | ✅ Done |
| 9 | Data v2 and ablations (data size, rank), fresh cases | ✅ Done: v2 91%, 1,000 examples 74%, rank 4 85%, fresh 83% |
| 10 | Slides and demo (presentation **Dec 9**) | 🔄 Live demo works on the M1; deck drafted |

## Results so far

100-case test set, after the `simple_search-002` fix (2026-11-29):

| Model | Run | Accuracy | Format compliance | Over-calling | Median latency |
|---|---|---|---|---|---|
| Qwen3-1.7B (before LoRA) | Zero-shot | 41% | 100% | 39% | 4.6 s (T4) |
| Qwen3-1.7B (before LoRA) | Few-shot | 45% | 100% | 50% | 5.3 s (T4) |
| Qwen3-1.7B + LoRA r=16 (v1 data) | Zero-shot | 81% | 100% | 21% | 2.4 s (L4) |
| **Qwen3-1.7B + LoRA r=16 (data v2)** | Zero-shot | **91%** | 100% | 4% | 2.4 s (L4) |
| Qwen3-1.7B + LoRA r=16, 1,000 examples (v1 data) | Zero-shot | 74% | 100% | 29% | (L4) |
| Qwen3-1.7B + LoRA r=4 (v1 data) | Zero-shot | 85% | 100% | 14% | (L4) |
| OpenAI gpt-6.1-terra | Zero-shot | 98% | 100% | 4% | 1.6 s ($0.88 per 1,000 requests) |
| OpenAI gpt-6.1-terra | Few-shot | 98% | 100% | 4% | 1.5 s ($1.01 per 1,000 requests) |

Fresh hand-written cases (30, `data/eval/fresh_set.json`): base Qwen 27%, LoRA v1 80%, data v2 83%, 1,000 examples 77%, rank 4 83%, OpenAI 100%.

LoRA model by category: city_airport, follow_up and respond 100% (respond was 0/6 before training); bookings and decline 88%; simple_search and relative_date 80%; messy 75%; search_options 58%; clarify 57%. Errors: 10 wrong action, 6 wrong arguments, 3 invalid arguments. Under-calling 3%.

OpenAI's 2 remaining errors: Portland (assumed PDX instead of asking) and an exit-row request (`respond` instead of `decline`).

Main failure patterns: invented airport codes (Orlando → ORL), wrong dates (year rollover, weekdays), `clarify` instead of `decline`, never `respond` (0/6), acting when it should ask. Formatting is not the problem.

## Key numbers to remember

| | |
|---|---|
| Training data | 4,000 train + 400 dev, seed 6366, 38% clarify/decline/respond |
| Held-out airports | MSY, KEF, CUN, ADD, PIT, ANC, LIS, AMS, DUB, SAN (9 test cases use them) |
| LoRA settings | q, k, v, o in all 28 blocks; r = 16, α = 32 (scaling 2), dropout 0.05 |
| Trainable parameters | 6,422,528 (~0.4% of the model); adapter file ~26 MB |
| Tests | 462 passing, 1 skipped |
| First training run | L4, 143 min, peak GPU memory 5.9 GB; dev loss 0.071 → 0.0099 (best at update 450 of 500); 3,994 train / 397 dev used, 9 skipped for length |

## Session log

### 2026-12-05: Step 9 run 3 (rank 4) and fresh cases

- Rank 4 on all 4,000 v1 examples: 85% (77–91%), over-calling 14%, 1,605,632 trainable parameters, 142 min. Against rank 16: 5 fixed, 1 broken, p = 0.22. A quarter of the capacity is enough.
- The first rank-4 attempt was cut off by a Colab disconnect; `run_config.json` (written only at the end) was missing on Drive, which showed it was incomplete. Rerun from scratch.
- Anjali's 30 fresh cases merged (PR #2) after checks: all valid, 3 per category, no overlap with the test set. Her OpenAI run merged (PR #3): 30/30.
- Fresh results: base 27%, v1 80%, v2 83%, 1,000 examples 77%, rank 4 83%, OpenAI 100%. The training effect holds (base → v2: 17 fixed, 0 broken); most of v2's extra gain was test-set specific (v2 vs v1: 1 fixed, 0 broken).
- Demo: "valid call" pill renamed "well-formed"; README note for running the demo on an M1 (PyTorch 2.6.0, float16, separate environment).

### 2026-12-05: Step 10 live demo

- 20-minute presentation; Anjali presents the OpenAI part. Demo plan: (1) prepared examples on slides (must have), (2) a live demo on the laptop (should have), (3) the Figma website wired to the live model (stretch, only if time).
- `demo.py` + `demo_page.html`: a local web page (`python -m skylark_lora.demo --adapter ...`) that answers each request with the adapter on and off, side by side, using the exam's prompt and the tool contract. One copy of the model in memory: "off" sets every LoRA scaling to 0, which gives exactly the base model's output (checked on a tiny model).
- No new dependencies (Python's built-in web server). Runs on Apple MPS in bfloat16 (`--dtype float16` as a fallback).
- Robel's Figma prototype answers "Two of us flying Boston to Denver" with 1 adult: exactly the mistake data v2 fixed. A good demo moment.
- 9 new tests (474 total).

### 2026-12-05: Step 9 run 2 (1,000 examples)

- L4, 37 minutes, 126 updates, peak 5.9 GB; 998 train / 397 dev used. Dev loss 0.064 → 0.043 (best at the last update).
- Exam: **74%** (95% range 65–82%), over-calling 29%. Against base Qwen: 38 fixed, 5 broken. Against 4,000 examples: 3 fixed, 10 broken, McNemar p = 0.092 (not significant with 100 cases).
- Finding: 1,000 examples give 33 of the 40 points for a quarter of the training time; the extra data mainly improves judgment (clarify 43% → 57%).
- Notebook cell 11 fixed: `git pull` failed because this session had already written result files that were committed later. The cell now fetches only `data/eval/fresh_set.json`.

### 2026-12-04/05: Step 9 run 1 (data v2)

- L4, 143 minutes, peak 5.9 GB; 3,994 train / 398 dev used (8 skipped for length). Dev loss fell at every check, 0.072 → 0.0089 (best at the last update, 500).
- Exam: **91%** (95% range 84–95%), over-calling 21% → 4%, format 100%. Against the first adapter: 14 fixed, 4 broken, McNemar p = 0.031.
- Labelled failures fixed by v2: travellers 4/4, acts-instead-of-asking 4/5, asks-instead-of-acting 3/3, "cheap" 2/2, date/city 1/2, unseen airports 0/3 (held out on purpose). The Step 8 prediction held.
- Two of the 4 broken cases are overcorrections caused by the v2 fixes: "with friends" → invented `adults: 3`; "track that ticket" → asked for a fare.

### 2026-12-04: Step 9 code (data v2)

- `datagen/scenarios_v2.py`: v2 = the v1 builders plus new scenarios for the three Step 8 gaps (travellers woven into the sentence, price words in first messages, more clarify phrasings), each balanced with complete requests. Same categories, mix, size and seed. `build.py --version v2` writes `data/train_v2/`.
- v1 is unchanged: a test checks its SHA-256 fingerprint against the data that trained the first adapter.
- v2 coverage: travellers stated in 447 of 1,720 searches (205 at the start of the sentence, v1: 0); price words in 239 first messages (v1: 0); held-out airports still 0.
- `--test-file` for `run_local`, `run_openai` and `scoring`, for Anjali's fresh cases.
- `analysis.py`: new runs are compared with the first adapter (fixed/broken, McNemar, how many of the 19 labelled failures each fixes), v2 data coverage, fresh-case scores, and a third chart (every run with its 95% range).
- Notebook: cell 0 chooses the run (name, data version, example limit, rank); cell 11 runs every saved adapter on the fresh cases.
- 14 new tests (463 total); 6 deliberate bugs were all caught.

### 2026-12-04: Step 8 error analysis

- `analysis.py`: re-scores every run, compares them case by case, McNemar's exact test, 95% (Wilson) ranges, held-out-airport slice, failure groups, and training-data coverage checks counted by code. `--charts` draws two slide charts.
- Training effect: 44 cases fixed, 4 broken (McNemar p ≈ 1.5e-9). Held-out airports: 2/9 → 6/9 (OpenAI 9/9).
- 19 failures labelled in `results/analysis/failure_labels.json` (drafted by Claude, reviewed by Robel): acts when it should ask 5, drops travellers 4, unseen airport 3, asks when it should act 3, "cheap" triggers price lookup 2, date or city mix-up 2.
- Main findings: traveller counts appear 264 times in training but never at the start of a sentence (7 of 9 test cases put them there); "cheap/expensive" appears 113 times but never in a first message.
- My first look on Nov 29 said the templates state travellers "only one way"; the coverage check showed several phrasings exist, all tacked on at the end. The write-up uses the measured version.
- 14 new tests (449 total); 6 deliberate bugs in the analysis code were all caught.
- Anjali to be asked for about 30 fresh hand-written test cases (due Saturday evening) for an honest v2 score.

### 2026-11-29: Step 7 first training run

- L4 and A100 were unavailable at first (Colab fell back to T4); an L4 came free later.
- Notebook bug: the notebook itself couldn't import `skylark_lora` after installing it during the run (`!python` commands could). Fixed by adding `src/` to `sys.path` in cell 3.
- Training: 500 updates in 143 minutes. The first loss was 0.61 (plain Qwen on our answers), the dev loss fell every check, and the adapter from update 450 was kept. No sign of overfitting.
- My time estimate (about 40 minutes of training) was 3.5 times too optimistic: by the FLOP count, the GPU ran at roughly 10% of its peak speed, not the 40% I assumed (the L4 has fairly slow memory, and micro-batches of 4 keep it from staying busy). The memory estimate (6 to 7 GB) was right: 5.9 GB.
- 9 examples (6 train, 3 dev) were longer than 2,048 tokens and skipped, not the 0 I expected. 0.2% of the data, so no effect on the result.
- Exam: **81%** (41% before training, 98% for OpenAI). Format 100%, action accuracy 90%, over-calling 39% → 21%.

### 2026-11-29: Step 7 code (training loop)

- Wrote the explainer doc "Step 7 Explained: Training the LoRA Adapter, End to End" (in Claude) covering tokens, masking, loss, AdamW, the schedule, accumulation, memory, checkpoints and the time estimate.
- `prompting.build_prompt`: one function now builds the prompt for both the exam and training, so they can't drift apart.
- `train_data.py`: prompt masked with -100, answer = expected call + `<|im_end|>`, right padding, long examples skipped (never cut).
- `train.py`: hand-written loop; answer-only output scores (same loss, far less memory); exact token-weighted gradient accumulation; AdamW on A and B only; warmup + cosine; dev loss every 50 updates; best adapter saved; `log.jsonl` and `run_config.json`.
- `run_local.py --adapter`: the exam with the trained adapter (unmerged).
- `lora.read_lora_config`: reads an adapter's saved settings.
- 21 new tests (435 total). Breaking the code on purpose in 9 ways made a test fail every time.
- `notebooks/02_train.ipynb`: GPU check, Drive, data, one example with the real tokenizer, train, loss plot, exam, score, download.

### 2026-11-23 to 2026-11-29: Deliverable II, OpenAI baseline, test-set fix

- Deliverable II submitted on Blackboard (repo link, README with summary, team and data sources).
- Professor Klein replied (Nov 24): GPU plan fine; team (Robel + Anjali) already on record, so no Deliverable 01 resubmission. Sent a clarification that the 100 cases are the test set only and the training data is generated by code.
- Anjali's OpenAI baseline (PR #1) reviewed (numbers re-scored and verified) and merged.
- Her analysis found `simple_search-002` ambiguous ("have to be in Phoenix January 9" can mean an arrival deadline). Reworded it, removed the matching generator template, logged the change in `decisions.md`, and re-ran that one case for all four baselines using the runner's resume feature. Qwen 40/44% → 41/45%, OpenAI 97% → 98%.
- The Qwen re-run of that one case ran on CPU (no GPU runtime selected), so its latency is an outlier; medians are unaffected.

### 2026-11-22: Steps 5–6

**Step 5: training data generator** (`src/skylark_lora/datagen/`)

- Code picks the facts, code computes the correct call, a template writes the message, and the test-set checker validates every example. Answers are correct by construction.
- `airports.json` (109 airports, 6 metros, 5 ambiguous cities), `places.py`, `dates.py`, `world.py`, `text.py`, `scenarios.py` (one builder per category), `build.py` (mix, checks, output).
- Guards: no test-set message reused, no duplicates, 10 airports held out, same seed gives the same data. My Mac reproduced the exact files (rejected 330 / 44).
- Run with `python -m skylark_lora.datagen.build`. Output goes to `data/train/`, which is not committed.

**Step 6: LoRA from scratch** (`src/skylark_lora/lora.py`)

- `h = W₀x + (α/r)·B(Ax)`: W₀ frozen, A random, B starts at zero, so the model starts identical to the original.
- `LoRALinear`, `add_lora` (fails loudly on a typo), `merge`/`unmerge`, `save_lora`/`load_lora` (adapter only, refuses the wrong rank).
- Proven against Hugging Face PEFT on a tiny random Qwen3 model: same parameter count, same outputs (to 1e-5), same merged weights. Deliberately breaking the layer made the tests fail, so they catch real bugs.

**Environment lesson:** a new terminal started without `(.venv)`, so pip installed into Anaconda's base environment. Repaired it: removed the project and openai packages from base, restored h11 0.14.0, and `pip check` now shows only Anaconda's pre-existing conflicts.

### 2026-11-21: Steps 0–4

- Set up the repo `Robelabcd/skylark-lora` (src layout, pytest, ruff, `.env` for secrets).
- Defined the tool contract (`tools.py`) and the test-set format and checker (`eval_set.py`).
- Completed the 100-case test set: answers drafted with Claude, every user message rewritten by me, all reviewed by me. Frozen.
- Built the scorer (`scoring.py`): all-or-nothing, lenient parsing, format compliance reported separately.
- Built the prompt builder, the runners and the baseline notebook; ran the Qwen3-1.7B baselines (results above).
- Set up the Hugging Face token (Colab Secrets) and the OpenAI key (`.env`, ignored by git).
- Answered the professor's follow-up questions on dataset and GPU; a new teammate joined, who owns the OpenAI baseline (guide written).

## Loose ends

- [x] Teammate added; OpenAI baseline delivered and merged
- [x] Professor email sent; reply received Nov 24 (see session log)
- [ ] OpenAI: auto-reload off or monthly budget set; old `llm_project` key deleted if unused
- [ ] VS Code: Python: Select Interpreter → `.venv`, so new terminals start with `(.venv)`
- [ ] Optional: delete `~/.git-home-backup`; switch the VS Code GitHub account to Robelabcd

## Things to remember

- **Check for `(.venv)` in the prompt before any pip or python command.** If it's missing: `source .venv/bin/activate`, then `which python` should end in `skylark-lora/.venv/bin/python`.
- Run tests with `python -m pytest`, not `pytest`.
- Install with `python -m pip install -e ".[dev,openai,train]"`.
- Rebuild training data with `python -m skylark_lora.datagen.build`.
- Secrets live only in `.env` (⚙️ tab) and Colab Secrets, never in `.env.example` or code.
- Baseline notebook: https://colab.research.google.com/github/Robelabcd/skylark-lora/blob/main/notebooks/01_baselines.ipynb
- Training notebook: https://colab.research.google.com/github/Robelabcd/skylark-lora/blob/main/notebooks/02_train.ipynb
- The trained adapter (`best.safetensors`) stays on Google Drive (`MyDrive/skylark-lora/runs/`); `*.safetensors` files are never committed.
- Every decision and its reason goes in `docs/decisions.md`.
- In Colab, check cell 1 shows a GPU name before running; `nvidia-smi: command not found` means you're on CPU.
- Delete downloaded files after using them (`rm ~/Downloads/baseline_results*.zip`), so the next download isn't saved as "(1)" and the old file used by mistake.
