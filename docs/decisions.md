# Decision log

| Date | Decision | Why |
|---|---|---|
| 2026-11-18 | Public repo `Robelabcd/skylark-lora`, MIT license | Portfolio + course deliverable; secrets kept out via .gitignore |
| 2026-11-18 | Code in `src/` package, thin notebooks | Reproducible, testable, readable |
| 2026-11-18 | Base model: Qwen instruct, 1.5–4B (confirm at Step 4) | Strong small models with tool-calling support |
| 2026-11-18 | Teacher for training data: an open model, not GPT | No terms restrictions; data and model can be published and used commercially |
| 2026-11-21 | 7 tools, including `list_bookings` | Users say "cancel my SFO trip", not a booking ID; the model needs a way to look bookings up |
| 2026-11-21 | `clarify`, `decline`, `respond` as explicit outcomes | Knowing when *not* to call a tool is scored exactly like a tool call |
| 2026-11-21 | Strict validation: no type coercion, no extra arguments, IATA codes, YYYY-MM-DD dates | One correct answer per request, so scoring is exact; no payment fields can slip in |
| 2026-11-21 | Lean inputs: adults only, no children/infants or flexible dates | Fewer arguments means cleaner results within the course timeline; can be added later |
| 2026-11-21 | Multi-airport cities use IATA metro codes (WAS, NYC, CHI) | Matches how real flight search works; no needless questions to the user |
| 2026-11-21 | Test set: 100 cases in 10 categories, finished before any training data exists | A fair exam: never trained on, not shaped by the data generator, frozen before scoring |
| 2026-11-21 | Test set stored as a pretty-printed JSON list, checked on load | Easy to write by hand; mistakes in the answer key fail loudly |
| 2026-11-21 | Test set complete: 100 cases. Answers drafted with Claude; every user message rewritten by Robel; all 100 reviewed by Robel | Fast enough for the course timeline while keeping human phrasing and human review; stated openly |
| 2026-11-21 | Scoring: all-or-nothing per case, no partial credit | A search with a wrong date is a wrong search; matches standard tool-calling benchmarks |
| 2026-11-21 | Lenient parsing, with format compliance reported separately | Grades reasoning fairly while still showing formatting gains from LoRA |
| 2026-11-21 | Calls compared with defaults filled in; outcome text not scored | Same meaning scores the same; clarify/decline/respond wording has no single right answer |
| 2026-11-21 | Base model: Qwen/Qwen3-1.7B (Apache 2.0), non-thinking mode, greedy decoding | Text-only with standard attention, so a hand-written LoRA layer drops cleanly into q/k/v/o; deterministic answers |
| 2026-11-21 | One shared prompt and JSON output format for every model; tool results shown as user messages | Same exam for all models; works with any chat API; the scorer needs no per-model code |
| 2026-11-21 | Baselines: Qwen zero-shot, Qwen few-shot (4 examples not from the test set), one OpenAI model | Measures the starting point, whether better prompting is enough, and a commercial reference |
| 2026-11-22 | Training data from code + templates (no teacher model yet); answers computed by code | Every answer is correct by construction; fast and reproducible; paraphrasing kept as a stretch and ablation |
| 2026-11-22 | 4,000 train + 400 dev, 38% clarify/decline/respond, seed 6366, rebuilt not committed | Targets the baseline's weaknesses; one command reproduces the exact files |
| 2026-11-22 | 10 airports held out of training (MSY, KEF, CUN, ADD, PIT, ANC, LIS, AMS, DUB, SAN) | Measures generalization to unseen airports on 9 test cases |
| 2026-11-22 | Training examples use the test-set format and checker, and are rejected if any user message matches the test set | One set of rules for both; no exam text in training |
| 2026-11-22 | LoRA on attention q, k, v, o in all 28 blocks; r = 16, alpha = 32, dropout 0.05 | Classic setup, ~6.4M trainable parameters (~0.4%); feed-forward layers and ranks 4/8 become Step 9 ablations |
| 2026-11-22 | Base model in bf16 on an L4/A100, adapters in fp32; no 4-bit QLoRA | 1.7B fits without quantization; keeps the hand-written layer simple and exactly comparable to PEFT |
| 2026-11-22 | Hand-written LoRA verified against PEFT on a tiny random Qwen3 model | Proves correctness (same outputs, merged weights and parameter count) in seconds on a CPU |
| 2026-11-29 | OpenAI baseline: gpt-6.1-terra ($0.50 input / $2.50 output per 1M tokens) | Current, inexpensive model with no announced shutdown date; gpt-5-mini and gpt-5-nano shut down Dec 11, 2026 |
| 2026-11-29 | Test case simple_search-002 reworded to "I want to fly from Atlanta to Phoenix on January 9. What are my options?"; the "I have to be in..." search template removed from the generator | Found in the OpenAI baseline review: "have to be in Phoenix January 9" can mean an arrival deadline, so the case had two defensible answers. Fixed before any LoRA results; that one case re-run for every baseline |
| 2026-11-29 | Step 7 settings: 2 epochs, peak LR 2e-4 with 5% warmup and cosine decay, batch 16 (4 × 4 accumulation), max length 2,048, AdamW weight decay 0.01, gradient clipping 1.0, L4 GPU | Standard LoRA ranges; 500 updates fit in about an hour; batch 16 gives steady updates within L4 memory |
| 2026-11-29 | Train and test with the zero-shot prompt, built by one shared function (`build_prompt`) | The model is tested on exactly the format it was trained on; the training data replaces in-prompt examples |
| 2026-11-29 | Loss on answer tokens only (prompt and padding labelled -100); target ends with `<\|im_end\|>` | The prompt is ~99% of tokens and would drown the signal; the end token teaches the model to stop |
| 2026-11-29 | Output-layer scores computed only at graded positions | Same loss as scoring every position, without ~7 GB of vocabulary scores and their gradient |
| 2026-11-29 | Gradient accumulation weighted by the answer tokens of the whole 16-example group | Makes 4 micro-batches exactly equal to one batch of 16; plain per-micro-batch averaging over-weights short answers |
| 2026-11-29 | Checkpoint chosen by dev loss (every 50 updates); the test set is used once, after training | Keeps the reported score an honest estimate on unseen questions |
| 2026-11-29 | Examples over 2,048 tokens are skipped and counted, never cut | Cutting would remove the answer, which is the only part that is graded |
| 2026-11-29 | No resume-after-crash; the best adapter is saved to Google Drive as training runs | One run is about an hour, so restarting is cheaper than extra code; Drive protects the best adapter |
| 2026-11-29 | Exam with the adapter unmerged | Merging into bf16 weights rounds them; unmerged computes exactly what was trained |
| 2026-11-29 | First adapter kept from update 450 (lowest dev loss, 0.0099); training needs an L4, A100 or G4, not a T4 | The dev loss was still falling slowly at the end, with no overfitting; a T4 has no fast bf16 support |
| 2026-12-04 | Error analysis re-scores every run from its predictions file and reports McNemar's exact test and Wilson 95% ranges | 100 cases is small; paired tests and ranges show which differences are real |
| 2026-12-04 | Failure groups are human labels kept in a file (`failure_labels.json`), checked by code to cover exactly the failed cases | Grouping is judgment; writing it down makes it reviewable and keeps it in sync with the results |
| 2026-12-04 | Data v2 fixes the gaps found in Step 8 but keeps the 10 held-out airports out | Tests whether the failures are data gaps, while keeping a fair generalization slice |
| 2026-12-04 | v2 also scored on fresh hand-written cases (Anjali) if they arrive by Dec 5; otherwise the gain is reported with a note | The gaps were found on the test set, so a v2 gain on the same cases is optimistic |
| 2026-12-04 | Data v2 lives in a separate module and reuses the v1 builders; v1 is fingerprinted by a test | Every earlier result stays reproducible, and v1 cannot drift by accident |
| 2026-12-04 | v2 keeps the size (4,000), category mix and seed of v1 | The v1-versus-v2 comparison then changes what the data says, not how much there is |
| 2026-12-04 | Every new "ask" scenario in v2 has a complete counterpart that must be acted on | Prevents trading over-calling for over-asking |
| 2026-12-04 | Step 9 runs: data v2, then 1,000 examples, then rank 4 if time allows; alpha = 2 × rank in every run | Data v2 tests the main claim; the other two answer common questions cheaply; constant scaling isolates rank |
| 2026-12-05 | The data v2 adapter (91%) becomes the main model for the demo; the v1 adapter stays as the comparison | Higher accuracy and far less over-calling; both adapters are kept on Drive |
| 2026-12-05 | Rank 4 run on all 4,000 v1 examples (not the 1,000-example fallback) once a GPU was available again | Compares directly with the first adapter (rank 16, same data), so only the rank differs |
| 2026-12-05 | Fresh-case scores reported next to the test-set scores in the docs and slides; v2's extra gain described as largely test-set specific | The v2 gaps were found on the test set; the fresh cases are the unbiased check |
