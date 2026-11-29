# Goodfire-Guided + Diversity Pruning Primer (`GOODFIRE_PRIMER.md`)

> Historical experiment plan. See README.md and results/ manifests for the exact configuration and measurements run.

## Goal
Build and evaluate `goodfire-div40` — a 40-expert/layer pruned checkpoint of `Qwen/Qwen3.6-35B-A3B` selected by combining:
1. Existing Typst calibration frequencies (`/artifacts/profile_typst.pt`)
2. Router-row cosine diversity (MMR) to avoid keeping near-duplicate experts
3. Automated semantic priors from the Goodfire 10,240-expert JSON in this repo

This runs unattended using the **exact same** pruning, 500-step BF16 TRL recovery, and `clean-v1` Typst eval protocol as `pruned40` (apples-to-apples comparison). It also writes a concise audit report for human semi-manual review afterward.

---

## Step 1 — Inspect the Goodfire JSON & Audit `Freq-40` (CPU, ~1 min)
1. Locate the Goodfire expert descriptors JSON in `/workspace` and inspect its exact schema (layer index, expert index, title/theme, related themes, specificity/coherence tier). Confirm all `40 × 256 = 10,240` experts map cleanly to `(layer, expert_id)`.
2. Cross-reference `/artifacts/profile_typst.pt` (specifically the 40 kept vs. 216 dropped experts per layer in `pruned40`) against the Goodfire JSON.
3. Write a concise Markdown report to `/workspace/results/goodfire_freq40_audit.md` containing:
   - Distribution of Goodfire coherence tiers (`Narrow`, `Broad`, `Unrelated niches`, etc.) in `Freq-40` kept vs. dropped sets.
   - Sample of top-25 most frequent kept experts and top-25 *dropped* experts that match technical/code/markup/math/reasoning keywords (so the human can spot valuable experts that pure frequency missed).
   - Quick summary of any obvious redundancy clusters in `Freq-40`.

---

## Step 2 — Automated `goodfire-div40` Selection (CPU, ~2 min)
Keep the selection script deterministic, logged, and easy to override with a manual allowlist/denylist JSON later (`--manual-overrides overrides.json`, optional).

Per layer $\ell \in \{0..39\}$:
1. **Normalized Typst frequency** $\tilde{f}_j \in [0, 1]$ from `/artifacts/profile_typst.pt` (use `log1p(count)` normalized to `[0, 1]` so extreme hubs don't drown out mid-frequency specialists).
2. **Goodfire semantic score** $s_j \in [-1, +1]$ computed from each expert's title + related themes:
   - **Positive boost** (`+0.35` to `+0.60`, capped): keywords for markup/typesetting (`typst`, `latex`, `tex`, `markdown`, `html`, `xml`, `css`, `table`, `layout`, `format`, `syntax`, `bracket`, `delimiter`, `code`, `programming`, `script`, `math`, `equation`, `formula`, `symbol`, `logic`, `reasoning`, `chain-of-thought`, `discourse`, `structure`, `list`, `citation`, `bibliography`).
   - **Mild penalty** (`-0.25` to `-0.40`): narrow off-domain trivia (non-target foreign languages unrelated to English/code, celebrity/pop-culture/sports trivia, fiction/roleplay) **ONLY when** Typst frequency is low.
   - **Important rule:** Do **NOT** blindly penalize or ban `Unrelated niches` (orange) or grab-bag (gray) coherence tiers — some capture genuine cross-domain causal/structural bridges. Log their counts, don't auto-delete them.
3. **Combined utility:** $u_j = 0.70 \cdot \tilde{f}_j + 0.30 \cdot s_j$ (adjust weights only if needed so semantic boost rescues strong technical experts without overriding heavy Typst hubs).
4. **Greedy MMR Diversity Selection** (select `40` experts per layer):
   - Load layer $\ell$'s original router gate matrix $W_r \in \mathbb{R}^{256 \times 2048}$ from `/models/qwen3.6` (row-normalized to unit L2 norm).
   - Pick the first expert as $\arg\max_j u_j$.
   - Iteratively pick the next expert $j \notin S$ maximizing:
     $$\text{MMR}(j) = \lambda \cdot u_j - (1 - \lambda) \cdot \max_{k \in S} \cos(w_j, w_k)$$
     with $\lambda = 0.75$ (keeps frequency + semantics primary while breaking near-duplicate router pairs).
5. Save the selection manifest to `/workspace/results/goodfire_div40_selection.json` (per-layer kept IDs, how many experts changed vs. `Freq-40`, and a short diff table of top swapped-in vs. swapped-out expert descriptions in `/workspace/results/goodfire_div40_diff.md`).

---

## Step 3 — Prune, Train (500 Steps) & Eval (Unattended Nap Queue)
1. Prune `/models/qwen3.6` on CPU using the `goodfire_div40_selection.json` indices and save to `/artifacts/qwen36-goodfire-div40` (reuse existing pruning logic; verify exact parameter count matches `pruned40`).
2. Queue the GPU run inside `halo-rocm` via `nohup` (matching the exact `pruned40` `clean-v1` protocol):
   - **Base eval (25 prompts, offset 0):** `--run-name goodfire-div40-base-clean-v1`
   - **500-step recovery SFT:** exact same hyperparameters/data as `pruned40-recovery-500`, output to `/artifacts/goodfire-div40-recovery-500`, training summary to `/workspace/results/goodfire-div40-training500.json`
   - **Recovered eval (25 prompts, offset 0):** `--adapter /artifacts/goodfire-div40-recovery-500 --run-name goodfire-div40-recovered500-clean-v1`
   - *(Optional if fast and clean: also run `--offset 25 --samples 25` on the recovered adapter.)*

---

## Step 4 — Quick Side Diagnostic (CPU, 60s, no GPU)
While the GPU runs, inspect 5 of the 26 capped outputs from `pruned40-recovered500-clean-v1` (and `next25`) and write a 10-line note in `/workspace/results/cap_diagnosis.md`:
- Are the 1,024-token cap hits **degenerate repetition loops**, or **legitimate long Typst documents** getting cut off before closing?
- That answer will tell us whether we should touch decoding/stop-criteria or leave `max_new_tokens=1024` as-is for the final EXPERT-TIE run.
