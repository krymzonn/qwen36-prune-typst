# Post-Hoc EXPERT-TIE (Stage 3) Primer (`EXPERT_TIE_PRIMER.md`)

> Historical experiment plan. See README.md and results/ manifests for the exact configuration and measurements run.

## Goal
Build and evaluate **Post-hoc EXPERT-TIE (Stage 3)** on top of the existing `Freq-40` checkpoint (`/artifacts/qwen36-pruned-base` or equivalent 40-expert `Freq-40` dir) under the **exact same** 500-step BF16 TRL recovery budget and `clean-v1` Typst eval protocol.

Keeping `Freq-40`'s exact experts isolates the architecture effect cleanly:
- **Same total parameter count & VRAM** as `Freq-40` (zero extra expert memory)
- **4× effective expert width** (`40 → 160` selectable experts per layer) across all 8 middle 4-layer blocks

---

## 1. Exact Stage 3 Topology on `Qwen3.6-35B-A3B` (40 Layers = 10 × 4-Layer Blocks)
- **Untied Prelude (Block 0, layers `0..3`):** Leave untouched (`40` experts/layer).
- **Untied Coda (Block 9, layers `36..39`):** Leave untouched (`40` experts/layer).
- **Group-Tied Middle Blocks (Blocks 1..8, layers `4..35`, group size `g = 4`):**
  - Keep per-layer attention (3× Gated DeltaNet + 1× Gated Attention), RMSNorms, shared dense expert, and routers **untied**.
  - For each 4-layer block `b` (`layers [4b, 4b+1, 4b+2, 4b+3]`):
    1. Concatenate the 4 layers' fused 3D expert tensors along dim 0:
       - `gate_up_proj`: `4 × [40, ...]` → `[160, ...]`
       - `down_proj`: `4 × [40, ...]` → `[160, ...]`
    2. Create **one** shared `Qwen3_5MoeExperts` module holding those `[160, ...]` tensors and assign `layer.mlp.experts = shared_experts` for all 4 layers in block `b`.
    3. Expand each layer `l` (`slot = l % 4`) router `layer.mlp.gate` from `40` to `160` outputs.

---

## 2. Router Warm-Start (Prevent Both Step-0 Collapse & Dead Sibling Slots)
Do **NOT** zero-init the 120 sibling router rows (zeros beat negative native logits at step 0), and do **NOT** freeze sibling slots at `-10.0` (top-k blocks gradients from ever waking them up).

Instead, wrap or subclass `Qwen3_5MoeTopKRouter` for middle-block layers (`4..35`):
1. **Weights `[160, 2048]`:** Populate each 40-row slice `s ∈ {0, 1, 2, 3}` with the **actual pretrained `Freq-40` router weights** from sibling layer `4b + s` (so every expert already has its calibrated key vector in hidden space).
2. **Learnable additive logit bias `[160]`:** Initialize `0.0` on the layer's own slice `[slot*40 : (slot+1)*40]` and `-2.0` on the other 120 sibling slots.
3. **CPU sanity check before any GPU training:**
   - Run 5 validation prompts through the Stage 3 model at step 0 and compare completion loss + **self-routing fraction** (% of top-8 assignments hitting the layer's own 40 experts) against `Freq-40` base.
   - Target: step-0 self-routing `~90–98%` and step-0 loss within `~0.05` of `Freq-40` base (`1.4915`). If self-routing is `<85%`, tighten initial sibling bias to `-3.0`; if `100.0%` with zero sibling hits, soften to `-1.5`.

---

## 3. Clean Serialization (Avoid `safetensors` Duplicate-Pointer Errors)
Because 4 layers reference the exact same `shared_experts` tensor pointers, `model.save_pretrained()` may fail unless tied keys are handled. Keep it simple and reproducible:
- Build Stage 3 **deterministically in memory** via a reusable helper `apply_stage3_expert_tie(model, sibling_bias=-2.0)` right after loading the standard `Freq-40` base checkpoint.
- Save only the trained PEFT LoRA adapter + unfrozen Stage 3 router weights/biases (e.g., via `modules_to_save` or a tiny `stage3_routers.pt` state dict) into `/artifacts/expert-tie-recovery-500`.
- Verify a full save → reload round-trip produces identical logits on 1 prompt before launching the 500-step run.

---

## 4. Matched 500-Step Training & Evaluation
- **Match `pruned40-recovery-500` hyperparameters** (same 500 steps, BF16, `attn_implementation="sdpa"`, gradient checkpointing, same `typst-instruct` train split, same LoRA targets).
- **Important LR note:** Keep routed experts frozen (or if `pruned40-recovery-500` adapted them, scale tied-expert LR by `0.25×` because 4 layers backprop into each shared pool per step). Keep routers + router biases trainable.
- **Run & log:**
  1. Stage 3 step-0 eval (25 prompts, offset 0): `--run-name experttie-base-clean-v1`
  2. 500-step TRL recovery → `/artifacts/expert-tie-recovery-500`, summary in `/workspace/results/experttie-training500.json`
  3. Stage 3 recovered eval (25 prompts, offset 0, then offset 25 if fast): `--run-name experttie-recovered500-clean-v1` (+ `-next25`)

---

## 5. Extra Diagnostic to Log (High Value for README & Halo Pitch)
At step 0 and after 500 steps, log per-block **cross-layer borrowing rate** (% of top-8 token routes selecting an expert from one of the 3 sibling layers instead of the layer's own 40 experts) into `/workspace/results/experttie_borrowing.json`.
- Showing *how much* layers actually learn to borrow sibling experts (and which middle blocks borrow most) turns this from a black-box number into a real mechanistic result.
