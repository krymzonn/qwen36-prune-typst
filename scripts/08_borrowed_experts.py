"""Replay the original 25 teacher-forced probes; map sibling routes back to Goodfire IDs."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path

from typst_instruct import DATASET, REVISION, prompt_key, reference_batch, split_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM
    from expert_tie import apply_stage3_expert_tie
    from goodfire import descriptors

    base, recovered = [json.loads((args.results / f"experttie-{n}-clean-v1.json").read_text())
                       for n in ("base", "recovered500")]
    keys = [r["prompt_key"] for r in base["results"]]
    if (keys != [r["prompt_key"] for r in recovered["results"]] or len(keys) != 25
            or base["stage3_bias"] != recovered["stage3_bias"] or base["model"] != recovered["model"]):
        raise ValueError("Expected matched Stage 3 reports")
    kept = json.loads((Path(base["model"]) / "pruning.json").read_text())["original_expert_ids"]
    desc = descriptors(Path(__file__).resolve().parents[1] / "extra-sources/qwen-experts.json")
    tokenizer = AutoTokenizer.from_pretrained(base["model"], local_files_only=True)
    _, val = split_rows(load_dataset(DATASET, revision=REVISION, split="train"))
    rows = {prompt_key(row["prompt"]): row for row in val}
    inputs = [reference_batch(tokenizer, rows[key], args.device)[2] for key in keys]
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        base["model"], dtype=torch.bfloat16, local_files_only=True, device_map=args.device,
        attn_implementation="sdpa", experts_implementation="eager")
    apply_stage3_expert_tie(model, base["stage3_bias"])

    def count(lm):
        # Each row is a consumer layer. Columns follow the block's original concatenation order.
        counts = torch.zeros(40, 160, dtype=torch.long, device=args.device)

        def observe(module, args, output, *, i):
            counts[i] += torch.bincount(output[2].flatten(), minlength=160)

        lm.eval()
        with ExitStack() as stack, torch.inference_mode():
            for i in range(4, 36):
                stack.enter_context(lm.model.layers[i].mlp.gate.register_forward_hook(partial(observe, i=i)))
            for ids in inputs:
                lm.model(ids, use_cache=False)
        if not (counts[4:36].sum(1) == sum(ids.numel() for ids in inputs) * 8).all():
            raise ValueError("Incomplete route capture")
        return counts.cpu().tolist()

    before = count(model)
    peft = PeftModel.from_pretrained(model, recovered["adapter"], autocast_adapter_dtype=False)
    after = count(peft.get_base_model())
    edges = []
    for i in range(4, 36):
        for column in range(160):
            donor = (i // 4) * 4 + column // 40
            if donor == i:
                continue
            expert = kept[donor][column % 40]
            a, b = before[i][column], after[i][column]
            edges.append({"consumer_layer": i, "donor_layer": donor, "original_expert": expert,
                          "principle": desc[donor, expert]["principle"], "before": a, "after": b, "delta": b - a})
    edges.sort(key=lambda e: -e["delta"])
    rates = [sum(e[k] for e in edges) / sum(map(sum, grid)) for k, grid in (("before", before), ("after", after))]
    report = {"device": args.device, "prompt_keys": keys, "before_after_borrowing_rates": rates,
              "original_gpu_rates": [1 - r["borrowing"]["self_routing_fraction"] for r in (base, recovered)],
              "edges": edges}
    out = args.results / f"experttie-borrowed-experts-{args.device}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(out), "rates": rates, "largest_gains": edges[:5]}, indent=2))


if __name__ == "__main__":
    main()
