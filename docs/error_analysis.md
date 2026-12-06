# Error analysis (Step 8)

What the trained model (Qwen3-1.7B + LoRA r16) learned, what it did not, and why.
All numbers come from `python -m skylark_lora.analysis`, which re-scores every run from
its predictions file and writes `results/analysis/summary.json`.

## 1. Scores with their uncertainty

With only 100 test cases, every score has a range. The 95% ranges (Wilson intervals):

| Model | Accuracy | 95% range | Over-calling |
|---|---|---|---|
| Qwen3-1.7B, zero-shot | 41% | 32–51% | 39% |
| Qwen3-1.7B, few-shot | 45% | 36–55% | 50% |
| **Qwen3-1.7B + LoRA r16** | **81%** | **72–88%** | **21%** |
| OpenAI gpt-6.1-terra, zero-shot | 98% | 93–99% | 4% |

The base and trained ranges do not overlap. The trained and OpenAI ranges do not overlap
either: OpenAI is still clearly better.

## 2. Is the improvement real? (paired comparison)

Every model took the same 100 cases, so they can be compared case by case:

| | LoRA right | LoRA wrong |
|---|---|---|
| **Base right** | 37 | **4 broken** |
| **Base wrong** | **44 fixed** | 15 |

The 40-point gain is 44 fixes minus 4 breaks. McNemar's exact test asks how likely a
44-to-4 split would be if training made no real difference: p ≈ 1.5 × 10⁻⁹. The gain is real.

The same test shows why small differences need care: a later model that fixes 7 cases and
breaks 3 would give p ≈ 0.34, which is not evidence of anything.

**The 4 broken cases** (right before training, wrong after): `search_options-002` (dropped
"two adults"), `clarify-005` and `clarify-008` (acted instead of asking), and
`simple_search-004` (used Boston as both origin and destination). Fine-tuning has side
effects, and these are its cost.

## 3. Slices

| Category | Base | LoRA | OpenAI |
|---|---|---|---|
| simple_search | 47% | 80% | 100% |
| search_options | 25% | 58% | 100% |
| relative_date | 30% | 80% | 100% |
| city_airport | 38% | 100% | 100% |
| follow_up | 73% | 100% | 100% |
| bookings | 88% | 88% | 100% |
| clarify | 43% | 57% | 93% |
| decline | 12% | 88% | 88% |
| respond | 0% | 100% | 100% |
| messy | 0% | 75% | 100% |

LoRA raised 9 of 10 categories (bookings stayed at 88%). Categories have 4 to 15 cases, so
one case moves a category by 7 to 25 points: read them as patterns, not precise numbers.

**Held-out airports.** 9 test cases use airports that never appear in training (MSY, KEF,
DUB, AMS, ...). The base model gets 2 of 9, LoRA 6 of 9, OpenAI 9 of 9. The model partly
generalizes to cities it was never trained on, and all 3 of its airport-name mistakes are in
this slice. This is the clearest picture of where training stops helping.

![Score by category](../results/analysis/category_accuracy.png)

## 4. The 19 failures, grouped

Each failure has one human-reviewed label in `results/analysis/failure_labels.json`.

![Failure groups](../results/analysis/failure_groups.png)

### Acts when it should ask (5)

The model fills in missing information instead of asking: no date → tomorrow
(`clarify-004`), "coming back afterward" → an invented return date (`clarify-008`), no fare
chosen → main (`clarify-006`), two bookings → cancels one (`clarify-014`), Portland → PDX
(`clarify-011`; OpenAI makes the same mistake). Training cut over-calling from 39% to 21%
but did not remove it. For an airline this is the riskiest error: acting on a guess.

### Drops the number of travellers (4)

"My partner and I", "We're two adults", "three seats", "Two of us" → `adults` left out
(`search_options-001, 002, 006, 007`).

**Cause in the data.** Training does state the number of travellers (264 of 1,720 searches),
but always as an option tacked on after the route and date: "…on Jul 9, for 2 adults,
economy". **None** of the 264 puts it at the start of the sentence. In the test set, 7 of
the 9 cases with travellers put it at the start: the model got 2 of those 7 right, and both
of the 2 tacked-on cases right. The model learned a position, not a meaning.

### Unseen airport name or code (3)

New Orleans → `"New Orleans"`, Dublin → `"Dub"`, Reykjavik → an invented `"REY"`. These are
exactly the held-out airports. A 1.7B model does not reliably know every IATA code, and
training taught it codes only for the airports it saw. These stay held out on purpose:
they measure generalization.

### Asks when it should act or decline (3)

"Ditch the Chicago flight" → asks which booking instead of listing them (`bookings-006`); a
complete request → asks how many people (`relative_date-006`); a weather question → asks for
a date instead of declining (`decline-005`). The mirror image of over-calling: a few cases
where training made the model too cautious.

### "Cheap" triggers a made-up price lookup (2)

"Not too expensive" or "cheapest" in a first message → `get_price_advice` with an invented
offer ID (`clarify-005`, `messy-001`).

**Cause in the data.** "Cheap" or "expensive" appears in 113 training examples, but **never**
in a first message: always in a follow-up about offers already shown, where price tools are
correct. The model learned "price word → price tool".

### Date or city mix-up (2)

"This Friday" said on a Tuesday → one day late (`relative_date-001`); the generator and the
test set agree on what "this Friday" means, so this is the model's weekday arithmetic. And
"Valentine's Day in Boston … leaving Nashville" → Boston as both origin and destination
(`simple_search-004`).

## 5. Training-data coverage checks

| Check | Count in 4,000 training examples |
|---|---|
| Searches stating the number of travellers | 264 of 1,720 |
| … with it at the start of the sentence | **0** |
| "my partner and I" | 0 |
| "two of us" / "we're two" at the start | 0 |
| "there are N of us" (the template's own phrasing) | 52 |
| "cheap" or "expensive" in any message | 113 |
| … in a first message | **0** |
| Held-out airport codes in answers | 0 (as intended) |

## 6. What this means for Step 9

Most failures trace to **specific gaps in the generated data**, not to a limit of LoRA. That
gives a testable prediction: fixing the gaps should fix those failures without retraining
anything else. Data v2 should:

1. State the number of travellers in many positions and phrasings, not only tacked on at the end.
2. Put price words ("cheapest", "on a budget", "not too expensive") in first messages, where
   the right answer is a search (or a question, if the date is missing).
3. Add clarify cases where something is missing or ambiguous, balanced with complete requests
   so the model does not swing into over-asking.
4. Keep the 10 held-out airports out, so that slice stays a fair generalization test.

**Caveat.** These gaps were found by studying the test set. A data v2 model scored on the same
100 cases will look somewhat better than it really is. To measure it honestly, v2 is also
scored on a small set of fresh hand-written cases that were not used in this analysis.

## 7. Step 9 result: data v2

Data v2 fills the three gaps above and changes nothing else (same model, settings, seed and 4,000 examples). The prediction was: the targeted failure groups should be fixed, and the untouched one (held-out airports) should not.

| | First adapter (v1 data) | Data v2 |
|---|---|---|
| Accuracy (95% range) | 81% (72–88%) | **91% (84–95%)** |
| Over-calling | 21% | **4%** |
| Under-calling | 3% | 1% |
| Held-out airports | 6/9 | 6/9 |

**Paired comparison** (same 100 cases): 14 fixed, 4 broken, McNemar p = 0.031. A real improvement, but a smaller and less certain one than 41% → 81%.

**The 19 labelled failures of the first adapter, under v2:**

| Group | Fixed by v2 | Targeted by v2? |
|---|---|---|
| Drops the number of travellers | 4 of 4 | Yes |
| Acts when it should ask | 4 of 5 | Yes |
| Asks when it should act or decline | 3 of 3 | Indirectly (complete counterparts) |
| "Cheap" triggers a made-up price lookup | 2 of 2 | Yes |
| Date or city mix-up | 1 of 2 | No |
| Unseen airport name or code | 0 of 3 | No (held out on purpose) |

The prediction held: every targeted group improved, the held-out airports did not. The one "acts when it should ask" case left is the ambiguous Portland, which OpenAI also gets wrong.

**The 4 cases v2 broke**, two of them caused by the v2 fixes themselves:

- `simple_search-007`: "Planning Vegas **with friends**" → v2 invents `adults: 3`. An overcorrection of the travellers fix: the count was never stated.
- `follow_up-009`: "Can you **track** that nonstop ticket?" → v2 asks which fare. An overcorrection of the new "no fare chosen" clarify scenarios: tracking is not booking.
- `city_airport-007`: "Tokyo, specifically Haneda" → the metro code TYO instead of HND.
- `relative_date-009`: "return Sunday" → one day late, the same weekday-arithmetic slip as `relative_date-001`.

**What is left** (9 failures): 3 unseen airports (one now hallucinated as BOS), 3 weekday or airport-detail slips, the Portland ambiguity, and the 2 overcorrections. These would need different fixes: unseen airports need knowledge the model lacks; weekday arithmetic might need the date tool to resolve "this Friday" instead of the model.

**Caveat.** The gaps were found on this test set, so this 91% is somewhat optimistic. The fresh hand-written cases (Anjali) are the honest check.

## 8. Step 9 ablation: how much data is needed?

Same v1 data and settings as the first adapter, but only the first 1,000 of the 4,000 examples (126 updates instead of 500).

| | Base Qwen | LoRA, 1,000 examples | LoRA, 4,000 examples |
|---|---|---|---|
| Accuracy (95% range) | 41% (32–51%) | **74% (65–82%)** | 81% (72–88%) |
| Over-calling | 39% | 29% | 21% |
| Training time (L4) | — | **37 min** | 143 min |
| Best dev loss | — | 0.043 | 0.0099 |

- **Most of the gain comes from the first 1,000 examples.** Against base Qwen: 38 fixed, 5 broken (p ≈ 2.5 × 10⁻⁷). That is 33 of the 40 points for a quarter of the training time.
- **More data still helps, but this test set can't prove it.** 4,000 examples against 1,000: 81% vs 74%, 10 cases better and 3 worse, McNemar p = 0.092. The direction is consistent (lower dev loss, less over-calling, better clarify: 57% vs 43%), but with 100 cases a 7-point gap is not statistically certain.
- **What the extra data buys** is mostly judgment: when to ask (clarify 43% → 57%), follow-ups and bookings. The easy patterns (decline, respond, city codes) are already learned at 1,000.

## 9. Step 9 ablation: how much adapter capacity is needed?

Same v1 data (all 4,000 examples), settings and seed as the first adapter, with rank 4 instead of 16 (α = 8, so the scaling stays 2).

| | LoRA r = 16 | LoRA r = 4 |
|---|---|---|
| Trainable parameters | 6,422,528 | **1,605,632** (4× fewer) |
| Accuracy (95% range) | 81% (72–88%) | **85% (77–91%)** |
| Over-calling | 21% | 14% |
| Held-out airports | 6/9 | 6/9 |
| Training time (L4) | 143 min | 142 min |
| Best dev loss | 0.0099 | 0.0136 |

- **Rank 4 loses nothing.** Against rank 16: 5 fixed, 1 broken (`follow_up-009`), McNemar p = 0.22. It is not significantly better, but a quarter of the capacity is enough for this task.
- **Training time does not shrink with the rank.** Almost all of the computation is the frozen 1.7B model's forward and backward passes; the adapter is small at either rank.
- Rank 4 fixes few of the labelled failure groups (travellers 1/4, cheap 0/2): capacity was not what those failures lacked, which agrees with section 7.

## 10. Fresh hand-written cases

Anjali wrote 30 new cases (3 per category, `data/eval/fresh_set.json`) without seeing this analysis. They test whether the results hold on requests nobody tuned for. One user message ("Book the Delta flight") also appears in the v1 training data, in a different conversation; none appear in v2.

| Model | Test set (100) | Fresh (30), 95% range |
|---|---|---|
| Base Qwen, zero-shot | 41% | 27% (14–44%) |
| LoRA r16, v1 data | 81% | 80% (63–90%) |
| LoRA r16, data v2 | 91% | 83% (66–93%) |
| LoRA r16, 1,000 examples | 74% | 77% (59–88%) |
| LoRA r4 | 85% | 83% (66–93%) |
| OpenAI gpt-6.1-terra | 98% | **100%** (89–100%) |

- **The training effect holds.** Base Qwen → LoRA data v2 on the fresh cases: 17 fixed, 0 broken (p ≈ 1.5 × 10⁻⁵).
- **Most of data v2's extra 10 points was specific to the test set.** On fresh cases v2 vs v1 is 83% vs 80%: 1 fixed (`search_options-103`, "3 of us are flying…", the travellers fix), 0 broken. The fix is real; its size on the test set was inflated, as section 7 warned.
- **OpenAI is clearly ahead on new requests.** 30/30, median 1.5 s. Against data v2: 5 cases OpenAI gets and v2 misses, none the other way (p = 0.0625).
- **30 cases cannot rank the adapters.** One case is about 3 points; all LoRA ranges overlap.

New failures that every adapter makes (none were targeted by v2):

| Case | Request | What the adapters do |
|---|---|---|
| `bookings-101` | "what flights do I have coming up?" | Ask for origin and destination instead of `list_bookings` |
| `follow_up-102` | "let me know if the JetBlue flight goes under $150" | `get_price_advice` instead of `create_price_watch` |
| `relative_date-102` | "this Sunday" | Ask for the date instead of working it out |
| `city_airport-101` | Chicago to New Orleans | "New Orleans" instead of `MSY` (held-out airport) |
| `messy-101` | "nyc to mia sat??" | Sunday instead of Saturday (r16 adapters; r4 and the 1,000-example adapter get it right) |

## Reproduce

```
python -m skylark_lora.analysis --charts
```

The charts need matplotlib: `python -m pip install -e ".[analysis]"`.
