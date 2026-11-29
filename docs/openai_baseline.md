# OpenAI baseline: gpt-6.1-terra

The same 100-case test set, prompt and scorer as the Qwen3-1.7B baselines, answered by OpenAI's `gpt-6.1-terra` (run on 2026-11-29). This is the commercial reference point for the LoRA result.

*Updated 2026-11-29: test case `simple_search-002` was reworded after this analysis found it ambiguous (see Error analysis), and every baseline re-ran that one case. The numbers below are after the fix.*

## Results

| Metric | Zero-shot | Few-shot | Qwen3-1.7B zero-shot | Qwen3-1.7B few-shot |
|---|---|---|---|---|
| Accuracy | **98%** | **98%** | 41% | 45% |
| Format compliance | 100% | 100% | | |
| Valid rate | 100% | 100% | | |
| Action accuracy | 98% | 98% | | |
| Over-calling | 3.6% | 3.6% | | |
| Under-calling | 0% | 0% | | |

### Accuracy by category

| Category | Zero-shot | Few-shot |
|---|---|---|
| simple_search | 100% | 100% |
| search_options | 100% | 100% |
| relative_date | 100% | 100% |
| city_airport | 100% | 100% |
| follow_up | 100% | 100% |
| bookings | 100% | 100% |
| clarify | 93% | 93% |
| decline | 88% | 88% |
| respond | 100% | 100% |
| messy | 100% | 100% |

Every argument (origin, destination, dates, cabin, fare, max_stops, IDs, target price) was 100% correct whenever the model chose the right tool. Both remaining errors are `wrong_action`.

## Cost and latency

Prices: $0.50 per 1M input tokens, $2.50 per 1M output tokens.

| | Zero-shot | Few-shot |
|---|---|---|
| Median latency | 1.63 s | 1.54 s |
| Avg prompt tokens | 1,512 | 1,773 |
| Avg output tokens | 50 | 48 |
| **Cost per 1,000 requests** | **$0.88** | **$1.01** |

Cost per 1,000 requests = 1000 × (avg prompt tokens × input price + avg output tokens × output price) / 1,000,000.

For comparison, Qwen3-1.7B takes about 4.6 s per answer (median) on a Colab T4 GPU, so the API is roughly 3× faster per request. Qwen runs on our own hardware, with no per-request fee.

## Error analysis

Before the fix, the model made the same 3 mistakes in both runs. The first exposed a flaw in the test set; the other two are real errors.

**1. simple_search-002: an unfair test case, now fixed.** The user says: "I have to be in Phoenix January 9. What can I fly on from Atlanta?" The answer key searches ATL→PHX on 2027-01-09. The model read "have to be in Phoenix January 9" as an arrival deadline and asked which day to depart. That is a reasonable reading of the message, so this case may be unfair rather than a model failure. Rewording it (e.g. "I want to fly to Phoenix on January 9") would remove the ambiguity. Raised with Robel rather than changed, since the test set is frozen. It was then reworded to "I want to fly from Atlanta to Phoenix on January 9. What are my options?" (logged in `docs/decisions.md`), and every baseline re-ran that one case. `gpt-6.1-terra` now answers it correctly in both runs.

**2. clarify-011 (expected `clarify`, got `search_flights`).** The user says: "Seattle to Portland on the 18th — what have you got?" Portland could be PDX (Oregon) or PWM (Maine). The model assumed PDX and searched without asking. This is a real error and the one over-calling case: a large model still fills in a likely default instead of asking when a city name is ambiguous.

**3. decline-008 (expected `decline`, got `respond`).** After listing bookings, the user asks to switch to an exit-row seat. Skylark has no seat-selection tool, so the correct outcome is `decline`. The model did refuse and pointed the user to United's app, but used `respond` instead of `decline`. The behaviour was right in spirit, but the outcome label was wrong. The scorer only checks the outcome name, so it counts as an error.

## Takeaways

- A large commercial model nearly solves the exam (98%), so it is a strong upper reference for the LoRA model.
- Few-shot examples do not help this model: accuracy is unchanged and each request costs about 15% more because the prompt is longer.
- Its remaining errors are about *when* to act (ambiguity and choosing `decline` vs `respond`), not formatting or arguments. These are the same behaviours the LoRA training data targets.