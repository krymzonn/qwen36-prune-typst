# What recovery restored: a final audit of the 100-prompt Typst holdout

**Recovery restored native Typst tables.** On 32 prompts that mentioned tables and had a compilable reference containing one, the intact CPU model wrote a `#table(...)` call on 18 prompts; only one produced a compiled document with a table. Neither unrecovered CPU model wrote such a call or delivered a native table on any of the 32. After Run B recovery, Freq-40 delivered a table on **13** of those prompts, Goodfire-Div-40 on **11**, and EXPERT-TIE on **10**. Whether those tables contained the right data is a separate question.

Two other findings belong alongside that result. Almost all the net gain from the Run B recipe came on prompts with **long reference documents**. And even with the correct held-out answer available for scoring, choosing the Run B arm with the **lowest reference loss per prompt** yielded only **29** text-bearing PDFs: exactly the expectation from choosing an arm uniformly at random.

## What was checked

Ten configurations cover the same 100 distinct `clean-v1` prompts in slices of 25, 25, and 50. Three additional unrecovered GPU controls cover the first 50 only. All use greedy BF16 generation with thinking disabled and a 1,024-new-token cap. I checked the ordered prompts, prompt keys, reference-token counts, and saved reference diffs against the [pinned dataset](https://huggingface.co/datasets/AlvaroCentellas/typst-instruct/tree/eb34b7907a0ebfe1a8601cf33d235ee5490e8d52). All **1,150** extracted-source compile/text grades reproduced with Typst `0.15.1` and `pdftotext`. Loss below is weighted over the same **43,535 original-reference tokens** for each complete configuration. A “text” pass means non-whitespace PDF text. In the recipe names, 384 and 1,024 are training windows; “original” and “bare” distinguish the original reference completion from its extracted Typst body.

| Model / recipe | Compiled / 100 | Text / 100 | Hit cap / 100 | Reference loss ↓ | Native table / 32 |
|---|---:|---:|---:|---:|---:|
| Intact, CPU | 4 | 2 | 55 | **0.750** | 1 |
| Freq-40, unrecovered, CPU | **43** | 21 | 23 | 1.482 | 0 |
| Goodfire-Div-40, unrecovered, CPU | 30 | 26 | 38 | 1.505 | 0 |
| Freq-40, 384 original, GPU | 24 | 22 | 53 | 0.960 | 11 |
| Goodfire-Div-40, 384 original, GPU | 23 | 21 | 46 | 0.954 | 10 |
| EXPERT-TIE, 384 original, GPU | 25 | 23 | 44 | 0.961 | 8 |
| Freq-40 A, 1,024 original, GPU | 28 | 26 | 48 | 0.855 | 9 |
| Freq-40 B, 1,024 bare, GPU | 34 | **32** | 42 | 0.941 | **13** |
| Goodfire-Div-40 B, 1,024 bare, GPU | 27 | 25 | 41 | 0.946 | 11 |
| EXPERT-TIE B, 1,024 bare, GPU | 32 | 30 | 43 | 0.938 | 10 |

The unrecovered CPU compile lead reverses on the text check: of Freq's 43 compiles, 10 contained empty source and 12 only thinking tags; Goodfire's four textless compiles were all empty source. Of the text passes, **11** were shared, **10** were Freq-only, and **15** Goodfire-only. Neither the 13-compile lead nor the five-text-pass lead establishes which model fulfilled more requests.

The generation cap alone cannot explain the intact model's four compiles. Of its **45 answers that stopped before the cap, 41 still failed to compile**. Typst's first diagnostic was “the character `#` is not valid in code” in 12 of those 41 and “expected expression” in six. By comparison, 97 of the full reference bodies compiled in the same environment.

## 1. A structure check changes the interpretation of the scores

I extracted full reference bodies before truncation. **97/100 compiled, 95 had text, and 39 contained a native table.** The two correct graphics-only references are the red rectangle and horizontal line. For a conservative table subset, I intersected those 39 with the 33 prompts containing the whole word `table` or `tables`, ignoring case. That gives 32 prompts selected without consulting model outcomes. I then asked Typst for `query(table).len()` in each compiled candidate.

| On the 32 table prompts | Source contains `#table(`¹ | PDF with text | Compiled PDF contains a native table |
|---|---:|---:|---:|
| Intact CPU | 18 | 1 | 1 |
| Freq-40 CPU, unrecovered | 0 | 8 | 0 |
| Goodfire CPU, unrecovered | 0 | 10 | 0 |
| Freq-40 B | 25 | 15 | 13 |
| Goodfire B | 23 | 11 | 11 |
| EXPERT-TIE B | 24 | 12 | 10 |

¹ Literal `#table\s*\(` in the extracted candidate, including candidates that failed to compile. None of the 32 prompts supplied a literal call of this form to copy. A match is an attempt indicator, not proof of execution.

This result survives two useful checks. **Across all 100**, neither unrecovered CPU arm produced a single native table or heading. Goodfire did produce eight PDFs containing raw code blocks. **Holding the backend fixed**, the first 50 GPU prompts include 13 members of the table subset. Before recovery, none of the three models produced a native table on those 13; after Run B, Freq/Goodfire/TIE did so on **4/5/5**. Meanwhile their text scores across the 50 barely moved: **13→13, 13→15, 15→15**. The 384-token runs already produced native tables, so bare targets cannot take all the credit. All 300 Run B answers gave the same compile and text grades before and after fence extraction.

**Where the structural check succeeds and stops:** On prompt #41, the intact and recovered models built a real Name/Age/City table; both unrecovered CPU models merely printed Markdown pipes. On #23, Freq B and TIE B repeated “Dr.” hundreds of times and never built the budget table. On #53, Freq B and TIE B **did** build conversion tables, yet both gave wrong Celsius-to-kelvin formulas. Freq B's PDF reads `K = (C + 42.0) × 1.67`. Counting a native table catches the printed pipes and the missing budget, but gives this conversion table full credit. Other valid implementations, such as a grid, are also possible.

The text check also misses exact answers: for the intact model **and each of the seven recovered arms**, the *only* two extracted answers that exactly matched their full reference bodies after whitespace normalization were **#25 and #47**. Both got zero text credit. Exact matches are unnecessary for a correct program, but these two correct drawings illustrate why absence of text cannot be a universal penalty.

## 2. Most of the recovery gain came on longer requested documents

Length here is the **full bare reference body** tokenized with the model tokenizer—not prompt length, generated length, or the 512-token reference-loss denominator. The same prompts appear on both sides of every recipe comparison.

| Architecture | Text passes, short reference (<512 tokens; 46 prompts), 384 original → B | Text passes, long reference (≥512; 54 prompts), 384 original → B | Long-reference outputs hitting cap, 384 original → B |
|---|---:|---:|---:|
| Freq-40 | 18 → 19 | **4 → 13** | 45 → 36 |
| Goodfire-Div-40 | 20 → 18 | **1 → 7** | 42 → 35 |
| EXPERT-TIE | 19 → 19 | **4 → 11** | 41 → 37 |

On Freq-40, the intermediate **A** control makes this especially informative: short-reference passes went **18 → 19 → 19** (384 → A → B), while long-reference passes went **4 → 7 → 13**. All six *net* gains from A to B were on long-reference prompts; the individual successful prompts can still change on either side. The pattern persists at a 384-token dividing line: on the longer side the 384→B net changes were **+10/+7/+9**, versus **0/−3/−2** on the shorter side. This is an exploratory split using reference length as a proxy for the requested task, not proof that document length alone caused the gain.

For all three B arms, full reference length correlated **positively with generated length** (Spearman ρ = **0.71–0.80**) but **negatively with per-prompt reference loss** (ρ = **−0.42 to −0.44**). Apparently easy-to-predict reference prefixes can belong to hard-to-finish documents. In fact, **33 bare reference bodies exceeded the 1,024-new-token generation cap**. A model could write a shorter valid answer, but could not reproduce those bodies verbatim within budget.

## 3. Reference loss tracks the reference, not the winning generation

- **Expert selection before recovery:** Freq-40 assigned lower loss than Goodfire-Div-40 to **68/100** references on CPU (no ties; token-weighted advantage **0.0230**). On the first 50 the count was **38/50 on CPU, 35/50 on GPU**; the sign agreed on 45 of the same 50. There is a consistent, modest frequency-selection advantage on this likelihood measure. Yet on the **25** CPU prompts where just one model earned a text pass, the lower-loss model was that model only **12** times. After Run B, Freq's weighted loss advantage over Goodfire narrowed to **0.0049**.
- **Between models:** Intact beat both unrecovered CPU models on reference loss on **100/100 prompts**. Freq and Goodfire B each beat their own unrecovered CPU counterpart on **100/100**. Relative to the token-weighted intact-to-pruned loss increase, B closed about **74%** of that gap for both selections. That is a fraction of the *reference-loss gap*, and the 100-prompt recovery comparison crosses CPU/GPU. On the first 50, each B model also beat its own unrecovered **GPU** control on loss on **all 50 prompts**.
- **Within a prompt:** The three B arms rank the 100 references almost identically by loss (pairwise Spearman ρ = **0.990–0.998**). Yet choosing the lowest-loss arm separately for each prompt gave **29/100** text passes, versus **32** for always taking Freq, **29 expected** for a uniform choice, and **47** if one could choose a text pass wherever one existed. There were no loss ties. In Freq–TIE's 26 disagreements, the lower-loss arm won the text grade only **11** times. The selector uses the gold answer; it is a diagnostic, not a deployable strategy.
- **How strong is the arm ranking?** Freq B beat TIE B on 14 prompts and lost on 12; against Goodfire B it won 15 and lost 8. Two-sided exact paired tests on discordant text grades give *p* = 0.845 and 0.210, respectively. These are descriptive, post-hoc comparisons; the small aggregate leads should not be promoted to a reliable architecture ranking.
- **What was actually scored:** Scoring up to the first 512 original-reference tokens per prompt covers **43,535 of 96,819** original target tokens (45.0%). By tokenizer character offsets, **39,284 of those 43,535** overlap the extracted document body; 4,251 do not. Most scored tokens are inside the document, which can itself contain prose. The reports do not save per-token losses, so they cannot tell us how much of the loss *difference* comes from the wrapper.
- **Why aggregate improvement can mislead:** Against its own 384-token recipe, Freq B lowered reference loss on **42/54 long** references but only **6/46 short** ones. Goodfire: **41/54 vs. 5/46**; TIE: **44/54 vs. 6/46**. The long group supplies 27,648 of the 43,535 scored tokens. A lower aggregate loss here need not mean improvement on most prompts.

## 4. Prompt-disjoint was not document-disjoint

I rebuilt the training cohort from the pinned parquet and verified the ordered hash and token totals against `results/context-preflight.json`. No normalized validation prompt is in the 767-row recovery cohort. **One full bare target is nevertheless identical before clipping:** prompt **#60**, a Gantt chart, asks for the same 1,665-token source as a differently worded training example. Run B actually presented its first **922** answer tokens. A second prompt, **#69**, shares its first **560** bare answer tokens with a presented training example. These are the only two with a shared presented prefix of 512 or more.

**Neither overlap bought a point.** Every one of the ten complete runs hit the cap and failed to compile on both prompts. Dropping them leaves the B numerators **32/25/30** on 98 prompts. This rules out a simple “the two long copied prefixes inflated the pass count” explanation. It does not rule out paraphrases, shared templates or overlap with pretraining.

Three reference bodies themselves failed here: **#18** (unknown symbol modifier), **#42** (invalid selector), **#90** (unexpected closing bracket). A different generated solution can still be valid. As a sensitivity check, excluding those three, the two prefix-overlap prompts, and the five prompts used for TIE bias selection leaves **90** prompts: **30 Freq B, 22 Goodfire B, 28 TIE B** text passes. The ordering survives. The canonical denominator remains 100.

## 5. Systems and routing cross-checks

- **The CPU timing result survives a length-matched comparison.** Across all prompts, generation rates were **7.84 / 7.81 / 7.83 tokens/s** for intact/Freq/Goodfire. On the **same nine prompts** on which all three produced exactly 1,024 tokens, median generation times were **129.6 / 129.5 / 130.1 seconds**. Reference scoring was measurably different: **667 / 489 / 492 seconds** summed over the 100 prompts. These measurements include the `generate` call's prompt processing; they don't establish that larger models in general have the same speed or identify a hardware bottleneck.
- **Backend differences are smaller in loss than in output.** On the matched first 50, CPU/GPU reference-loss ranks for the same unrecovered model correlate at **ρ ≈ 0.999** for both Freq and Goodfire; mean absolute per-prompt differences were **0.0096** and **0.0085**. Nevertheless, only **12/50** decoded responses were identical for each model. This compares the recorded runs, not an isolated kernel experiment; some older GPU slices lack chunk-size metadata.
- **TIE's output improvement didn't require more borrowing overall.** On identical teacher-forced prompt/reference inputs, 384-token TIE borrowed **450,303/16,081,664** sibling assignments (2.800%); B borrowed **431,824/16,081,664** (2.685%), while text passes rose 23→30. The first shared block went **3.38%→3.88%** and the last **3.81%→3.29%**. The reports aggregate routes by block and slice, so they cannot link a particular borrowed expert to a successful free generation.

## Reproduction and reporting scope

From the repo with the saved `results/` reports and the documented Typst/Poppler environment:

```bash
python3 scripts/09_audit_holdout.py --tokenizer /models/qwen3.6
```

The [audit script](../scripts/09_audit_holdout.py) needs only the tokenizer files, the pinned dataset (or `--parquet FILE` for a local copy), and the saved generations; it loads no model weights. It checks the frozen cohort, regrades generated source, queries native tables, and reproduces the length strata, best-loss selector and long training-prefix checks. For this replay the public tokenizer came from snapshot `345d467b117d1fd5eda9b879a5988de9ae5f47a7`; the preflight and all per-prompt reference denominators matched. Prompt numbers are one-based across the 25+25+50 slices. Correlations use one observation per prompt per arm and average ranks for ties. Reference-overlap counts use the full body extracted by `recovery_data.bare_target`; generated answers use the original `clean-v1` extractor.

**Implications for evaluation:** Prompts #41 and #53 illustrate both sides of the grading problem. On #41, recovery restored a document feature; on #53, even a structural check missed the wrong formula inside the table. A future grader can report three checks separately: *does it compile; did the requested element render; is the specified content right?* For #53 the last check can be as concrete as whether the supplied conversion maps 0 °C to 273.15 K. For a drawing, the second check belongs on the graphic, not its text layer.

These are paired observations on one reused validation set and one training seed. They support a task-specific claim about generating executable document structure, not a claim that pruning improves general capability or that the best expert-selection rule has been found.
