"""Measure step-zero routing on CPU, or verify a saved Stage 3 adapter on its training device."""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from typst_instruct import DATASET, REVISION, eligible_for_clean_eval, prompt_key, reference_batch, split_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/artifacts/qwen36-pruned-base")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results/experttie-sanity.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-adapter", type=Path, help="Fresh GPU reload of a probe-bearing smoke adapter")
    mode.add_argument("--refine", action="store_true",
                      help="Reuse the saved five-prompt control and try intermediate biases between -2 and -3")
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM
    from expert_tie import adapter_probe, apply_stage3_expert_tie, borrowing_report, measure_borrowing

    manifest = json.loads((Path(args.model) / "pruning.json").read_text())
    if manifest.get("method") or manifest["parameters"] != 7463826048:
        parser.error("Expected the frequency-selected Freq-40 checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    device = "cuda" if args.verify_adapter else "cpu"
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map=device,
        attn_implementation="sdpa", experts_implementation="eager",
    ).eval()
    if args.verify_adapter:
        from peft import PeftModel
        metadata = json.loads((args.verify_adapter / "training.json").read_text())
        if metadata["model"] != args.model:
            parser.error("Smoke adapter expects a different checkpoint")
        apply_stage3_expert_tie(model, metadata["stage3_bias"])
        model = PeftModel.from_pretrained(model, args.verify_adapter, autocast_adapter_dtype=False)
        expected = torch.load(args.verify_adapter / "roundtrip_logits.pt", weights_only=True, map_location="cpu")
        torch.testing.assert_close(adapter_probe(model, tokenizer), expected, atol=0, rtol=0)
        print(json.dumps({"verified_adapter": str(args.verify_adapter), "identical_logits": True}))
        return

    _, val = split_rows(load_dataset(DATASET, revision=REVISION, split="train"))
    rows = [row for row in val if eligible_for_clean_eval(row)][:5]
    batches = [reference_batch(tokenizer, row, device) for row in rows]

    @torch.inference_mode()
    def score():
        losses = []
        for _, _, joined, labels, n in batches:
            loss = model(joined, labels=labels, use_cache=False).loss.item()
            if not math.isfinite(loss):
                raise RuntimeError("Nonfinite probe loss")
            losses.append((loss, n))
        return sum(loss * n for loss, n in losses) / sum(n for _, n in losses)

    keys = [prompt_key(r["prompt"]) for r in rows]
    if args.refine:
        previous = json.loads(args.output.read_text())
        if (previous["model"] != args.model or previous["revision"] != REVISION
                or previous["prompt_keys"] != keys):
            parser.error("The saved sanity report uses a different model, revision, or prompt set")
        if previous["selected_bias"] is not None:
            print(json.dumps({"selected_bias": previous["selected_bias"], "output": str(args.output)}))
            return
        baseline = previous["freq40_loss"]
        trials = previous["trials"]
        candidates = [-2.5]
    else:
        baseline = score()
        trials = []
        candidates = [-2.0]
    apply_stage3_expert_tie(model, -2.0)
    selected = None
    for bias in candidates:
        trial = next((t for t in trials if t["bias"] == bias), None)
        if trial is None:
            with torch.no_grad():
                for i in range(4, 36):
                    value = model.model.layers[i].mlp.gate.bias
                    value.fill_(bias)
                    value[(i % 4) * 40:(i % 4 + 1) * 40].zero_()
            counts = {}
            with measure_borrowing(model.model.layers, counts):
                loss = score()
            trial = {"bias": bias, "loss": loss, "delta": loss - baseline, **borrowing_report(counts)}
            trials.append(trial)
        own = trial["self_routing_fraction"]
        loss = trial["loss"]
        print(json.dumps({"bias": bias, "baseline_loss": baseline, "loss": loss, "self_fraction": own}), flush=True)
        if 0.90 <= own <= 0.98 and abs(loss - baseline) <= 0.05:
            selected = bias
            break
        if bias == -2.0:
            candidates.extend([-1.5, -3.0] if own > 0.98 else [-3.0, -1.5])
        elif bias == -2.5:
            candidates.append(-2.25 if own > 0.98 else -2.75)
    report = {"model": args.model, "revision": REVISION, "prompt_keys": keys,
              "freq40_loss": baseline, "freq40_self_routing_fraction": 1.0,
              "trials": trials, "selected_bias": selected,
              "stage3_parameters": sum(p.numel() for p in model.parameters())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as tmp:
        tmp.write(json.dumps(report, indent=2) + "\n")
    Path(tmp.name).replace(args.output)
    if selected is None:
        raise SystemExit(f"No bias met both targets; inspect {args.output} before training.")
    print(json.dumps({"selected_bias": selected, "output": str(args.output)}))


if __name__ == "__main__":
    main()
