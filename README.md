# Pruning Qwen3.6-35B-A3B for executable Typst

I kept 40 of 256 routed experts per layer in the text tower of [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), then fine-tuned the pruned model in BF16 on one AMD RX 7900 XTX (24 GB). The test: give the model a document request, compile its generated Typst, and check the PDF for text.

**All three pruned models produced more PDFs with text after training on longer, bare Typst targets.** On the same 100 held-out prompts, the three models scored **21–23** text passes with the original 384-token recipe and **25–32** with the 1,024-token bare Typst recipe (Run B). Freq-40 also had an intermediate run: extending its training window raised its count from 22 to 26; removing the commentary around the Typst raised it to 32. A text pass alone says little about whether the requested document rendered correctly.

## Research note (29 November) and addendum (1 December 2026)

| Page 1 — Results & grader | Page 2 — Pruning, TIE & compute | Page 3 — Audit & intact baseline |
| :---: | :---: | :---: |
| [![Research note page 1](outcomes/qwen36-typst-page-1.png)](outcomes/qwen36-typst-screen.pdf#page=1) | [![Research note page 2](outcomes/qwen36-typst-page-2.png)](outcomes/qwen36-typst-screen.pdf#page=2) | [![Addendum page 3](outcomes/qwen36-typst-page-3.png)](outcomes/qwen36-typst-screen.pdf#page=3) |

[Download 3-page PDF (screen)](outcomes/qwen36-typst-screen.pdf) · [Download 3-page PDF (600 DPI laser print)](outcomes/qwen36-typst-print.pdf) · [Full 1 December holdout audit](outcomes/holdout-audit-2026-12-01.md) · [29 November abstract & conclusions](outcomes/summary.md) · [Typst source and figure scripts](outcomes/src/)

### Page 3 addendum — Holdout audit & intact baseline

- **Intact baseline and Run B.** The intact 35B model had the lowest reference loss (**0.750**), yet only **4/100** outputs compiled and **2/100** yielded PDF text. In Run B, Freq-40, Goodfire-Div-40 and EXPERT-TIE earned **32, 25 and 30** text passes, respectively.
- **Native tables.** On the 32 table requests with a native table in the compiled reference, neither pruned CPU baseline built one; the three Run B models did so on **13, 11 and 10**. On #41, printed Markdown pipes earned the same text point as a real table. On #53, Freq-40 built the table but printed the wrong formula: `K = (C + 42.0) × 1.67`.
- **Longer references and model choice.** From 384-token training to Run B, Freq-40 gained nine text passes on the 54 long references and one on the 46 short ones. Picking the Run B model with the lowest loss on each reference gave **29/100** passes (the expectation for uniform random choice); always using Freq-40 gave **32**. At least one model passed on **47** prompts.

---

## Results on 100 matched prompts

The first three rows are CPU baselines; the remaining seven are GPU recoveries. All ten had a generation cap of 1,024 new tokens. In the recipe names, 384 and 1,024 are **training** limits for prompt and completion together. Reference loss is mean negative log-likelihood weighted over 43,535 reference tokens (up to 512 per prompt). The last column counts documents containing a native table among the 32 table requests whose compiled reference contained one.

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

Compared with its own 384-token run, Freq-40 B gained text passes on 16 prompts and lost them on six: **a net gain of ten**. Of its 42 outputs that hit the generation cap, four still rendered text.

### Where the failures went in the five November runs

These five recoveries used the same 767 training rows and 500 optimizer steps.

| Recovery run | Nonempty render | Capped failure: repeat flagged | Capped failure: unclassified | Uncapped compile error | Compiled, no text |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Freq-40, 384 original (baseline) | 22 | 9 | 43 | 24 | 2 |
| Goodfire-Div-40, 384 original | 21 | 7 | 39 | 31 | 2 |
| EXPERT-TIE, 384 original | 23 | 6 | 37 | 32 | 2 |
| **Run A:** Freq-40, 1,024 original | 26 | 13 | 32 | 27 | 2 |
| **Run B:** Freq-40, 1,024 bare Typst | 32 | 10 | 28 | 28 | 2 |

The five buckets are exclusive. The repeat flag looks for repeated text near the end of a capped failure; “unclassified” does not imply coherent code. Unclassified capped failures fell from 43 to 32 with the longer training window, then from 32 to 28 with bare Typst targets, while flagged repeats went from 9 to 10 between baseline and Run B. [Machine-readable counts](results/five-arm-wrap.json) · [Example Run B generations and compiler diagnostics](results/freq40-ctx1024-bare-500-clean-v1.json)

---

## Why length and target format mattered

On the first 50 paired prompts, 384-token recovery lowered reference loss from about 1.5 to 0.96 for each pruning or routing method. Yet nonempty renders went **13 → 13** for Freq-40, **13 → 13** for Goodfire-Div-40, and **15 → 12** for EXPERT-TIE. Two observations about the training targets motivated Runs A and B:

| Recovery run (same ordered cohort) | Complete targets, including EOS | Supervised tokens per pass |
| :--- | :---: | :---: |
| Freq-40, 384 original (baseline) | 214/767 (27.9%) | 178,973 |
| **Run A:** Freq-40, 1,024 original | 442/767 (57.6%) | 441,288 |
| **Run B:** Freq-40, 1,024 bare Typst | 471/767 (61.4%) | 400,470 |

At 384 tokens, **553 rows lost their ending**. Run A kept the original rows and formatting but exposed more document content as well as more endings; it does not isolate the effect of EOS alone. The system prompt also requested *only Typst source*, yet **753 targets still had words outside a Typst fence** after the original cleanup. Run B extracted the document body while preserving code examples inside it. None of the 767 rows were dropped: before truncation, 741 extracted targets compiled and 727 rendered text. [Cohort and token counts](results/context-preflight.json) · [Reference compile audit](results/bare-target-compile-audit.json)

Among the seven GPU recoveries, Run A predicted the original references best (**0.855** loss). Freq-40 Run B had higher loss (**0.941**) against those same references, but yielded six more compiles and six more nonempty renders. For this task, likelihood and compilation measure different things.

## Which experts survived, and which were used?

- **Freq-40:** Count top-8 assignments over 200 [Typst-Train](https://huggingface.co/datasets/TechxGenus/Typst-Train) documents on CPU (41,421 tokens). Keep the 40 most-selected experts in each of 40 layers and slice the corresponding router rows. This removes **84.4% of routed expert slots**; top-k stays at 8 and the shared expert in each layer stays intact. The pruned text model has 7.46B parameters (13.90 GiB of BF16 weights).
- **Goodfire-Div-40:** Combine Typst frequency with technical keywords from expert descriptors, then use maximal marginal relevance to discourage similar router rows. This replaced **374 of 1,600 slots (23.4%)** at the same parameter count. [Selected expert IDs](results/goodfire_div40_selection.json) · [Which experts changed](results/goodfire_div40_diff.md)
- **EXPERT-TIE:** Start with the exact Freq-40 experts. In layers 4–35, four consecutive layers share a pool of 160 experts. Each layer retains its own router, initialized with all four sets of keys and a −2.5 bias on sibling slots. Expert storage is shared; expanded routers add 7.87M parameters (~15 MiB in BF16). On 25 identical teacher-forced inputs, GPU-measured sibling borrowing went from **2.62% to 2.80%** after recovery. [Per-block measurements](results/experttie_borrowing.json)

Across these three 384-token runs, 15 prompts rendered text with all three models and 30 with at least one (an *oracle union*). Freq-40 Run B rendered text on 17 of those 30 prompts plus 15 others. The output counts conceal real differences in which prompts worked.

The modest change in overall borrowing hides shifts between individual experts. Below are the largest absolute changes in sibling assignments in the [CPU replay](results/experttie-borrowed-experts-cpu.json), summed across borrowing layers. Labels describe the donor expert; these counts do not attribute document quality to an expert.

| Donor layer / expert | Goodfire semantic descriptor | Before → after (25 prompts) | Δ |
| :--- | :--- | :---: | :---: |
| `L11 / E229` | UI, layout and graphics | 2,207 → 365 | -1,842 |
| `L15 / E133` | Code and document formatting | 1,741 → 638 | -1,103 |
| `L27 / E200` | Math notation and STEM | 175 → 1,028 | +853 |
| `L23 / E19` | Math and LaTeX notation | 794 → 107 | -687 |
| `L13 / E58` | Code syntax skeleton | 0 → 639 | +639 |

---

## Reproduce the results

**From saved outputs (no GPU, weights, or third-party Python packages):** run `python3 scripts/07_audit_recovery.py --wrap` from the repo root. This reconstructs [`five-arm-wrap.json`](results/five-arm-wrap.json): failure counts, cap totals, the original three-way union, EOS counts, and borrowing shifts. The [per-slice reports](results/) contain prompts, decoded generations, compiler diagnostics, loss, and reference-token denominators. To combine slice losses, weight by `loss_tokens`, not by the number of prompts.

**Rerun the model.** The measured setup used a Threadripper 7960X with 128 GB RAM for profiling and surgery, and an RX 7900 XTX for training and evaluation. The container used Python 3.12, PyTorch 2.15 / ROCm 10.2, Transformers 5.24.1, PEFT 0.22.0, TRL 1.19.0, Accelerate 1.16.0, Datasets 5.2.0, Typst 0.15.1 and Poppler's `pdftotext`. Mount the repo at `/workspace`, the original BF16 snapshot at `/models/qwen3.6` (read-only), and a writable volume at `/artifacts` for profiles, pruned weights, and adapters. The dataset loaders use pinned revisions. See the [original experiment plan and environment mounts](PRIMER.md).

To reproduce Freq-40 Run B, which earned the most PDF text passes on this holdout, start from the original checkpoint on a fresh artifact volume:

```bash
cd /workspace
python3 scripts/01_inspect.py
python3 scripts/02_profile_cpu.py
python3 scripts/03_prune.py --keep 40
python3 scripts/05_train_trl.py --max-steps 500 --accumulation 4 \
  --max-length 1024 --cohort-limit 384 --target-format bare \
  --expected-data results/context-preflight.json --output /artifacts/repro-bare-500
python3 scripts/04_eval_typst.py --adapter /artifacts/repro-bare-500 \
  --run-name repro-bare-500 --offset 0 --samples 100 --max-new-tokens 1024

```

The trainer uses batch size 1, accumulation 4, activation checkpointing, BF16, SDPA, and eager routed experts. LoRA (rank 8, alpha 16) adapts attention and shared-expert projections; routers are trainable and routed expert weights stay frozen. `--cohort-limit 384` preserves the original eligibility rule at the longer training length. `--expected-data` checks the ordered cohort hash, row count, EOS count and token totals before loading weights. Use a new adapter path and eval run name for each independent run.

For the other comparisons, see the [Goodfire selection procedure](scripts/goodfire.py), [Stage 3 retrofit](scripts/expert_tie.py) and [CPU warm-start and adapter checks](scripts/06_experttie_check.py). The [A/B runner](scripts/context_ladder.py) shows how the two long-context runs start independently from Freq-40 and how each eval slice is matched to the original control.

**Intact BF16 baseline (CPU).** From the host, start the [CPU launcher](scripts/run_intact_cpu.sh) in the running container; `exec -d` lets you close the terminal:

```bash
podman --root /opt/halo-sprint/podman exec -d -w /workspace halo-rocm bash scripts/run_intact_cpu.sh
```

The launcher evaluates `/models/qwen3.6` with 24 OpenMP threads and the same 1,024-token generation cap. It runs the 25 + 25 + 50 `clean-v1` slices, checking each saved report's settings, ordered prompt keys, and reference-token counts against Freq-40 Run B. Rerunning the command reuses complete matching slices. Follow `logs/intact-bf16-cpu-queue.log` from the repo root; the three reports are written under `results/intact-bf16-cpu-clean-v1*.json`.

Append `--compare-pruning` to the same command to evaluate unrecovered Freq-40 and Goodfire-Div-40 sequentially on CPU. This uses their existing pruned checkpoints without adapters and the same 100 prompts as the intact baseline. Progress goes to `logs/compare-pruning-cpu-queue.log`.

**Replay the 1 December audit without weights.** Run the [holdout audit](scripts/09_audit_holdout.py) from the repo root in the documented environment. It uses the tokenizer, pinned dataset and saved outputs to reproduce all 1,150 compile/text grades, query native tables, and check reference lengths, model selection and training-prefix overlap.

```bash
python3 scripts/09_audit_holdout.py --tokenizer /models/qwen3.6
```

Recomputing descriptor-guided selection or its labeled borrowing replay requires a separately obtained `qwen-experts.json` at `extra-sources/qwen-experts.json`. The CSV is not used. The saved-results audit and recovery from an existing pruned checkpoint do not need either file.

**What `clean-v1` scores.** The [split and chat formatting](scripts/typst_instruct.py) group normalized prompts before holding out validation data from [typst-instruct](https://huggingface.co/datasets/AlvaroCentellas/typst-instruct). An image-file filter is applied after splitting. The evaluator decodes greedily with thinking disabled, grades the raw response, and separately grades source extracted from a single complete Typst fence when available. It does not repair an unclosed fence. The tables use the latter grade: `typst compile` must succeed within 10 seconds, then `pdftotext` must find non-whitespace text for a nonempty render. Reference loss uses the same original targets for every arm, including B. [Grader and generation code](scripts/04_eval_typst.py)

## Scope and next experiment

These are paired observations on one validation set and one training seed. The first validation slices informed failure analysis, and five validation prompts informed the EXPERT-TIE warm start. The addendum checks document structure and inspects examples; it does not establish general capability retention, visual layout quality, or an overall prompt-fulfillment rate. In particular, **66/100** Freq-40 Run B outputs still failed to compile.

The proposed next experiment on [White Circle's Halo](https://github.com/whitecircle/halo) is to train with [GRPO](https://arxiv.org/abs/2402.03300) using compilation, rendered-page layout, and requested content as reward signals for one-page technical reference sheets. Empty documents and literal code blocks can compile, so compile success alone would make a poor reward. No RL results are reported here.

**Authorship & workflow.** I conducted this study with LLM agents assisting with implementation, analysis, and editing. The repository includes the evaluation outputs and scripts used to check the reported results.

**Method references:** [Martin Jaggi, *Tying the Loop — Tied Expert Layers in Mixture-of-Experts Language Models*](https://arxiv.org/abs/2606.16825) inspired the post-hoc pooling experiment. [Lu et al. (ACL 2024), *Not All Experts are Equal: Efficient Expert Pruning and Skipping for Mixture-of-Experts Large Language Models*](https://doi.org/10.18653/v1/2024.acl-long.334) provides related post-training expert-pruning context. Diversity selection uses [Carbonell and Goldstein's maximal marginal relevance](https://doi.org/10.1145/290941.291025).

The expert labels come from a 20 August 2026 survey, rescored on 26 September 2026 according to the descriptor file’s metadata. The [selection manifest](results/goodfire_div40_selection.json) records the retained IDs and the input SHA-256. Goodfire’s [neuron study](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) provides interpretability context.
