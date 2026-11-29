# Halo Sprint — Agent Primer (`AGENTS.md`)

> Historical experiment plan. See README.md and results/ manifests for the exact configuration and measurements run.

## 1. Mission & Deadline
- **Goal:** Build a tight, reproducible open-source post-training repo on `Qwen/Qwen3.6-35B-A3B` demonstrating **Typst-calibrated MoE expert pruning + nonstandard router/expert retrofit + BF16 recovery fine-tuning** using Hugging Face `transformers`, `peft`, and `trl`.
- **Target deadline:** Sunday, **2026-11-29 23:59 CET** (safe buffer ahead of White Circle's Halo Competition Nov 30 cutoff).
- **Narrative bridge:** This 48h local repo proves single-GPU MoE surgery & recovery on `Qwen3.6-35B-A3B`; the Dec 1–10 competition proposal scales the same pipeline on Halo's multi-node GPUs for verifiable-RL (GRPO) semi-visual technical reference sheet generation.

---

## 2. Environment & Container Split
Two separate environments share this repo:
1. **Local harness (`gward`)**: Edits code, manages git, runs lightweight Python/Typst scripts, inspects logs/JSON metrics, writes README. **Does NOT have ROCm PyTorch or `/models/qwen3.6`.**
2. **Compute container (`halo-rocm`)**: Rootless Podman container (`rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`) with `python3`, PyTorch 2.15 (ROCm 10.2), `transformers 5.24.1`, `accelerate 1.16.0`, `trl 1.19.0`, `peft 0.22.0`, `datasets 5.2.0`, `safetensors`, `typst`, `pdftotext`.
   - Re-enter on host: `podman --root /opt/halo-sprint/podman start -ai halo-rocm`
   - Run one-off command from host: `podman --root /opt/halo-sprint/podman exec -it halo-rocm python3 <script.py>`

### Paths Inside `halo-rocm`
- `/workspace` → `~/git/halo-sprint` (this git repo: scripts, configs, eval JSONs, plots, README)
- `/models/qwen3.6` → `/opt/hf` (**read-only** `Qwen/Qwen3.6-35B-A3B` BF16 weights, ~72 GB)
- `/artifacts` → `/opt/halo-sprint/artifacts` (**write all pruned checkpoints, LoRA adapters, and caches here — NEVER commit multi-GB weights into `/workspace`**)
- `/root/.cache/huggingface` → `/opt/halo-sprint/hf-cache`

---

## 3. Hardware Constraints & Stability Rules (CRITICAL)
- **CPU / RAM:** Threadripper 7960X (24c/48t) + **128 GB DDR5**. Full `Qwen3.6-35B-A3B` in BF16 (~72 GB) fits comfortably in CPU RAM for calibration passes and weight surgery.
- **GPU:** AMD **RX 7900 XTX (24 GB VRAM)** via ROCm (`torch.cuda.is_available() == True`). Note: XTX also drives the desktop compositor (~1–2 GB VRAM overhead), so target **≤16 GB model weights in BF16** for training headroom.
- **Hard ROCm Rules (do not violate):**
  1. **Use `python3`**, not `python`.
  2. **BF16 only** (`torch.bfloat16`). Do **NOT** use 4-bit QLoRA / `bitsandbytes` (unstable with Qwen3.6 hybrid DeltaNet on RDNA3; risks `amdgpu` ring resets).
  3. **Force `attn_implementation="sdpa"`** (do not enable FlashAttention or custom Triton FLA kernels on RX 7900 XTX).
  4. Use `gradient_checkpointing=True` and small micro-batch size (`1`–`2`) with gradient accumulation during TRL SFT.

---

## 4. Target Model Architecture (`Qwen/Qwen3.6-35B-A3B`)
- Published as a unified VL checkpoint (`Qwen3_5MoeForConditionalGeneration`), with a `qwen3_5_moe_text` tower.
- **Load text-only to skip the vision tower:**
  ```python
  from transformers import Qwen3_5MoeForCausalLM, AutoTokenizer
  model = Qwen3_5MoeForCausalLM.from_pretrained(
      "/models/qwen3.6",
      torch_dtype=torch.bfloat16,
      attn_implementation="sdpa",
      device_map="cpu",  # for CPU surgery; use "cuda" after pruning
  )
  ```
- **Geometry:** 40 layers = **10 repeating blocks of 4** (`3 × Gated DeltaNet` linear attention → `1 × Gated Attention`), `hidden_size=2048`.
- **MoE block (`Qwen3_5MoeSparseMoeBlock`):** `256` routed experts + `1` sigmoid-gated shared expert, `top-k = 8`.
- **Chat template:** Always use `tokenizer.apply_chat_template(...)` consistently between SFT and eval (avoid mismatched think-block formatting).
- **Inspect actual attribute names first** with a 5-line introspection script on `/models/qwen3.6` before writing surgery code (confirm exact module paths for router gate and expert weights in `transformers 5.24.1`).

---

## 5. Datasets & Deterministic Typst Eval Harness
- **CPU router calibration:** `TechxGenus/Typst-Train` (e.g., 200–500 Typst samples).
- **SFT recovery set:** `AlvaroCentellas/typst-instruct` (~1.01k instruction→Typst pairs; split train/val cleanly, e.g., 90/10, and never train on eval prompts).
- **Benchmarks / evals (skip Markdown→Typst):**
  - Held-out `typst-instruct` val split + Typst tasks from `StructEval` / `TypstBench` (or `TeXFix-Bench` repair subset if available).
- **Deterministic grading per generated `.typ` output:**
  1. **Compile pass:** `typst compile out.typ out.pdf` exits `0` (timeout 10s).
  2. **Syntax hygiene:** Flag leaked Markdown constructs (`## `, `|---|`, `**...**`) that Typst silently compiles as literal text.
  3. **Rendered text check:** Extract text via `pdftotext out.pdf -` to confirm non-empty, structurally valid output.
- Save every eval run to `/workspace/results/<run_name>.json` with exact hyperparameters, wall-clock time, compile rate, and sample diffs.

---

## 6. Two-Milestone Experiment Plan

### Milestone 1 — Must-Ship Baseline (Complete First)
1. **Introspect & Profile (CPU):** Run forward hooks over `Qwen3.6-35B-A3B` routers on calibration Typst data; save per-layer expert activation counts to `/artifacts/profile_typst.pt`.
2. **Prune (CPU):** Prune experts per layer down to a 7900 XTX-friendly size (e.g., `48` or `64` experts/layer → ~8–10B total params, ~16–20 GB BF16; verify exact VRAM footprint before training). Update `config.num_experts` and slice router gate rows cleanly. Save to `/artifacts/qwen36-pruned-base`.
3. **Evaluate Base Pruned (GPU):** Run Typst eval harness → log pre-recovery compile rate and loss.
4. **TRL SFT Recovery (GPU):** Run `trl.SFTTrainer` in BF16 with PEFT LoRA (attention + MLP projections) + unfrozen MoE routers on `typst-instruct` train split. Evaluate and log delta.

### Milestone 2 — Nonstandard Router / Architecture Ablation (Same Compute Budget)
Pick **one** (or both if time permits) on the exact same pruned checkpoint for an apples-to-apples comparison:
- **Option A — Post-hoc EXPERT-TIE (Stage 3 Cross-Layer Expert Pooling):**
  - Keep prelude (Block 0: layers 0–3) and coda (Block 9: layers 36–39) untied.
  - Keep per-layer attention, norms, and routers untied.
  - In middle 4-layer blocks (Blocks 1–8), pool surviving experts (e.g., 16/layer → 1 shared pool of 64 experts referenced by all 4 layers; **concatenate, do NOT weight-average**).
  - Warm-start each layer's expanded router `(2048, 64)` to **exact identity at step 0** (original rows in its own slice, zeros + negative bias elsewhere).
  - Watch for SafeTensors tied-weight serialization (`_tied_weights_keys` or custom save/load helper) and lower LR on shared experts.
- **Option B — RMoE-lite (Zero-Init Cross-Layer Residual Router):**
  - Maintain a small routing state $s_\ell \in \mathbb{R}^{128}$ updated via a `GRUCell` across layers.
  - Add a **zero-initialized** linear projection to each layer's router logits so step 0 is bit-for-bit identical to the pruned baseline.
  - Track cross-layer routing shift and recovery speed vs. standard independent routers.

---

## 7. Repo Hygiene
- `.gitignore` must exclude `/artifacts`, `*.safetensors`, `*.bin`, `*.pt`, `*.pdf`, `__pycache__/`.
- Keep scripts modular and CLI-driven (`01_inspect.py`, `02_profile_cpu.py`, `03_prune.py`, `04_eval_typst.py`, `05_train_trl.py`).
- Every script prints a short, structured summary and exits non-zero on NaN loss or OOM.
