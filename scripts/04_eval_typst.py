"""Evaluate a local text checkpoint on a fixed, prompt-disjoint Typst holdout."""

import argparse
from contextlib import nullcontext
import difflib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from recovery_checkpoints import publish_json


from typst_instruct import (
    DATASET, REVISION, SYSTEM, eligible_for_clean_eval, extract_source, prompt_key, reference_batch, split_rows,
)


def grade(text):
    result = {
        "compile_pass": False, "rendered_nonempty": False,
        "markdown_leak": bool(re.search(r"(?m)^#{2,6} |\|\s*:?-{3,}|\*\*[^*\n]+\*\*", text)),
    }
    with TemporaryDirectory() as tmp:
        Path(tmp, "out.typ").write_text(text)
        try:
            compile_run = subprocess.run(
                ["typst", "compile", "--root", ".", "out.typ", "out.pdf"],
                cwd=tmp, capture_output=True, timeout=10,
            )
            result["compile_pass"] = compile_run.returncode == 0
            if result["compile_pass"]:
                render = subprocess.run(["pdftotext", "out.pdf", "-"], cwd=tmp, capture_output=True, timeout=10)
                result["rendered_nonempty"] = render.returncode == 0 and bool(render.stdout.strip())
            else:
                result["error"] = compile_run.stderr.decode(errors="replace")[:1500]
        except subprocess.TimeoutExpired as exc:
            result["error"] = f"{exc.cmd[0]} timed out"
    return result


def reference_loss(causal_lm, joined, labels, target_length):
    """Score the completion suffix without materializing [whole sequence, vocabulary] logits."""
    import torch
    if not 0 < target_length < joined.shape[1] or joined.shape[0] != 1:
        raise ValueError("Expected one nonempty prompt and completion")
    hidden = causal_lm.model(joined, use_cache=False).last_hidden_state
    first = joined.shape[1] - target_length
    token_losses = []
    for start in range(first, joined.shape[1], 16):
        end = min(start + 16, joined.shape[1])
        # The hidden state immediately before each target predicts that token.
        logits = causal_lm.lm_head(hidden[0, start - 1:end - 1])
        token_losses.append(torch.nn.functional.cross_entropy(
            logits.float(), labels[0, start:end], reduction="none"))
    return torch.cat(token_losses).mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/artifacts/qwen36-pruned-base")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda",
                        help="Device for BF16 reference scoring and generation (default: cuda)")
    parser.add_argument("--adapter", help="Local recovery adapter for this pruned base")
    parser.add_argument("--stage3-bias", type=float, help="Reconstruct Stage 3 for step-zero evaluation")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--regrade", type=Path, help="Regrade saved generations on CPU instead of generating")
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--offset", type=int, default=0, help="Skip this many eligible validation rows")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+", args.run_name) or min(args.samples, args.max_new_tokens) < 1:
        parser.error("use a plain run name and positive sample and token limits")
    if args.offset < 0:
        parser.error("--offset must be nonnegative")
    output = Path(__file__).resolve().parents[1] / "results" / f"{args.run_name}.json"
    if output.exists():
        parser.error(f"run already exists: {output}")
    for tool in ("typst", "pdftotext"):
        if not shutil.which(tool):
            parser.error(f"{tool} is required")

    if args.regrade:
        original = json.loads(args.regrade.read_text())
        rows = []
        for row in original["results"]:
            extracted, status = extract_source(row["raw"])
            rows.append({"prompt_key": row["prompt_key"], "extraction": status,
                         "original_grade": {k: row[k] for k in ("compile_pass", "rendered_nonempty", "markdown_leak")},
                         "raw_grade": grade(row["raw"]), "extracted_grade": grade(extracted)})
        report = {"original_run": original["run_name"], "typst": subprocess.check_output(
            ["typst", "--version"], text=True).strip(), "results": rows}
        output.parent.mkdir(exist_ok=True)
        publish_json(output, report)
        print(json.dumps({"output": str(output), "compiled": sum(r["extracted_grade"]["compile_pass"] for r in rows),
                          "samples": len(rows)}))
        return

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

    start = time.monotonic()
    _, val = split_rows(load_dataset(DATASET, revision=REVISION, split="train"))
    val = [row for row in val if eligible_for_clean_eval(row)]
    if args.offset + args.samples > len(val):
        parser.error(f"only {len(val)} validation examples")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, info = Qwen3_5MoeForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map=args.device,
        attn_implementation="sdpa", experts_implementation="eager", output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"Incomplete text checkpoint load: {info['missing_keys']=}, {info['mismatched_keys']=}")
    model.eval()
    if args.adapter:
        metadata = Path(args.adapter) / "training.json"
        trained_bias = json.loads(metadata.read_text()).get("stage3_bias") if metadata.exists() else None
        if args.stage3_bias is not None and args.stage3_bias != trained_bias:
            parser.error("Stage 3 bias differs from the adapter's saved training configuration")
        args.stage3_bias = trained_bias
    if args.stage3_bias is not None:
        from expert_tie import apply_stage3_expert_tie, borrowing_report, measure_borrowing
        apply_stage3_expert_tie(model, args.stage3_bias)
        # Pool concatenation leaves large freed blocks in the ROCm allocator.
        if args.device == "cuda":
            torch.cuda.empty_cache()
        layers = model.model.layers
        counts = {}
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, torch_device=args.device,
                                          autocast_adapter_dtype=False).eval()
    # LoRA and modules_to_save are installed on the base model's actual submodules.
    causal_lm = model.get_base_model() if args.adapter else model
    setup_seconds = time.monotonic() - start
    print(json.dumps({"device": args.device, "setup_seconds": setup_seconds}), flush=True)
    results = []
    with torch.inference_mode():
        for row in val[args.offset:args.offset + args.samples]:
            reference_start = time.monotonic()
            ids, ref, joined, labels, target_length = reference_batch(tokenizer, row, args.device)
            with measure_borrowing(layers, counts) if args.stage3_bias is not None else nullcontext():
                loss = reference_loss(causal_lm, joined, labels, target_length)
            if not math.isfinite(loss):
                raise ValueError("Nonfinite reference completion loss")
            generation_start = time.monotonic()
            reference_seconds = generation_start - reference_start
            sequence = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                      num_beams=1, max_new_tokens=args.max_new_tokens, use_cache=True)
            if args.device == "cuda":
                torch.cuda.synchronize()
            generation_seconds = time.monotonic() - generation_start
            tokens = sequence[0, ids.shape[1]:]
            raw = tokenizer.decode(tokens, skip_special_tokens=True)
            typ, extraction = extract_source(raw)
            entry = dict(prompt=row["prompt"], prompt_key=prompt_key(row["prompt"]), raw=raw,
                         raw_grade=grade(raw), extraction=extraction,
                         loss=loss, loss_tokens=target_length, generated_tokens=tokens.numel(),
                         reference_seconds=reference_seconds, generation_seconds=generation_seconds,
                         at_token_limit=tokens.numel() == args.max_new_tokens,
                         diff=list(difflib.unified_diff(ref.splitlines(), typ.splitlines(), lineterm="")),
                         **grade(typ))
            results.append(entry)
            print(json.dumps({"sample": len(results), "compile_pass": entry["compile_pass"],
                              "at_token_limit": entry["at_token_limit"], "generated_tokens": tokens.numel(),
                              "reference_seconds": reference_seconds,
                              "generation_seconds": generation_seconds}), flush=True)

    total_generated = sum(x["generated_tokens"] for x in results)
    generation_seconds = sum(x["generation_seconds"] for x in results)
    summary = {
        "compile_rate": sum(x["compile_pass"] for x in results) / len(results),
        "rendered_nonempty_rate": sum(x["rendered_nonempty"] for x in results) / len(results),
        "completion_loss": sum(x["loss"] * x["loss_tokens"] for x in results) / sum(x["loss_tokens"] for x in results),
        "setup_seconds": setup_seconds, "reference_seconds": sum(x["reference_seconds"] for x in results),
        "generated_tokens": total_generated, "generation_seconds": generation_seconds,
        "generation_tokens_per_second": total_generated / generation_seconds,
        "seconds": time.monotonic() - start,
        "peak_gpu_bytes_allocated": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
    }
    report = {**vars(args), "dataset": DATASET, "revision": REVISION, "validation_size": len(val),
              "eval_protocol": "clean-v1", "reference_loss_token_limit": 512, "loss_chunk_tokens": 16,
              "typst": subprocess.check_output(["typst", "--version"], text=True).strip(),
              "system_prompt": SYSTEM, "enable_thinking": False, "do_sample": False, "num_beams": 1,
              "dtype": "bfloat16", "attention": "sdpa", "experts": "eager", **summary, "results": results}
    if args.stage3_bias is not None:
        report["borrowing"] = borrowing_report(counts)
    output.parent.mkdir(exist_ok=True)
    publish_json(output, report)
    print(json.dumps({"output": str(output), **summary}))


if __name__ == "__main__":
    main()
